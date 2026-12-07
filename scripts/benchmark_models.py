# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2,<3", "pyarrow>=19,<24", "soundfile>=0.13,<1", "jiwer>=4,<5", "whisper-normalizer>=0.1.12,<0.2", "soxr>=0.5,<2"]
# ///
"""Prepare a fixed public speech corpus and score model JSONL outputs.

Run with uv: uv run scripts/benchmark_models.py prepare --output <directory>
No private recordings or provider credentials are read by this script.
"""
import argparse
import concurrent.futures
import hashlib
import io
import json
import math
import platform
import random
import re
import statistics
import time
import urllib.request
from collections import Counter
from pathlib import Path

import jiwer
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import soxr
from whisper_normalizer.english import EnglishTextNormalizer

DATASET = "openslr/librispeech_asr"
SEED = 20261002


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_no_speech(audio_dir):
    """Four synthetic no-speech checks; always seeded with SEED so every manifest gets identical files."""
    items = []
    rng = np.random.default_rng(SEED)
    for duration in (2, 8):
        for kind in ("silence", "quiet-noise"):
            samples = np.zeros(duration * 16000, dtype=np.float32)
            if kind == "quiet-noise":
                samples = rng.normal(0, 0.001, len(samples)).astype(np.float32)
            identifier = f"{kind}-{duration}s"
            audio_path = audio_dir / f"{identifier}.wav"
            sf.write(audio_path, samples, 16000, subtype="PCM_16")
            items.append({"id": identifier, "stratum": "no-speech", "speaker": None, "referenceText": "",
                          "audioPath": str(audio_path.resolve()), "durationSeconds": duration, "sha256": sha256(audio_path)})
    return items


def shuffle_speech_first(items, seed):
    random.Random(seed).shuffle(items)
    # Speech first supplies a consistent real-audio warmup to every backend.
    if items[0]["stratum"] == "no-speech":
        index = next(i for i, item in enumerate(items) if item["stratum"] != "no-speech")
        items[0], items[index] = items[index], items[0]


def prepare(output, per_split):
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        raise SystemExit(f"Refusing to replace {manifest_path}")
    revision = json.load(urllib.request.urlopen(f"https://huggingface.co/api/datasets/{DATASET}"))["sha"]
    audio_dir = output / "audio"
    audio_dir.mkdir(exist_ok=True)

    def fetch(split):
        destination = output / f"{split}-test.parquet"
        if not destination.exists():
            print(f"Downloading {split} public test split", flush=True)
            url = f"https://huggingface.co/datasets/{DATASET}/resolve/{revision}/{split}/test/0000.parquet"
            temporary = destination.with_suffix(".partial")
            urllib.request.urlretrieve(url, temporary)
            temporary.replace(destination)
        return split, destination

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        files = list(pool.map(fetch, ("clean", "other")))
    items, sources = [], []
    for split, path in files:
        rows = pq.read_table(path).to_pylist()
        # Order is independent of inference outcomes and spread across speakers.
        rows.sort(key=lambda row: hashlib.sha256(f"{SEED}:{split}:{row['id']}".encode()).hexdigest())
        speakers = Counter()
        count = 0
        for row in rows:
            speaker = str(row["speaker_id"])
            if speakers[speaker] >= 4:
                continue
            samples, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
            duration = len(samples) / rate
            if samples.ndim != 1 or rate != 16000 or not 2 <= duration <= 20:
                continue
            if len(row["text"].split()) < 4:
                continue
            identifier = f"librispeech-{split}-{row['id']}"
            audio_path = audio_dir / f"{identifier}.wav"
            sf.write(audio_path, samples, rate, subtype="PCM_16")
            items.append({
                "id": identifier, "stratum": split, "speaker": speaker,
                "referenceText": row["text"], "audioPath": str(audio_path.resolve()),
                "durationSeconds": duration, "sha256": sha256(audio_path),
            })
            speakers[speaker] += 1
            count += 1
            if count == per_split:
                break
        if count != per_split:
            raise RuntimeError(f"Only found {count} eligible {split} samples")
        sources.append({"split": split, "revision": revision, "parquetSHA256": sha256(path), "speakers": len(speakers)})
        print(f"Selected {count} {split} clips from {len(speakers)} speakers", flush=True)

    items.extend(write_no_speech(audio_dir))
    shuffle_speech_first(items, SEED)
    manifest = {"version": 1, "seed": SEED, "dataset": DATASET, "sources": sources,
                "selection": f"{per_split} per split; max 4 clips per speaker; 2–20 seconds; hash order; no outcome-based selection",
                "referenceProvenance": "LibriSpeech aligned human audiobook transcripts, not app-generated transcripts",
                "limitations": "Read English speech; does not establish personal dictation, punctuation, or conversational accuracy.",
                "gate": {"minimumRelativeWERReduction": 0.10, "pairedSpeakerBootstrapUpperBoundBelowZero": True,
                         "maximumP95LatencyRatio": 1.25, "orMaximumP95Seconds": 1.0,
                         "noAdditionalNoSpeechHallucinations": True},
                "items": items}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"manifest": str(manifest_path.resolve()), "samples": len(items),
                      "audioMinutes": sum(i["durationSeconds"] for i in items) / 60}, indent=2))


# Open ASR Leaderboard test sets (formerly hf-audio/esb-datasets-test-only-sorted), pinned.
LEADERBOARD = "hf-audio/open-asr-leaderboard"
LEADERBOARD_REVISION = "de79e57adf9983993bcc72586d7313460825f5eb"
CONVERSATIONAL_SEED = 20261207
# Config -> (cluster kind, cluster key parsed from the dataset id). Speakers are only labeled in AMI.
CONVERSATIONAL_SOURCES = {
    "ami": ("speaker", lambda i: i.split("_")[3]),  # AMI_<meeting>_<headset>_<speaker>_<start>_<end>
    "earnings22": ("recording", lambda i: i.split("/")[0]),  # <call>/<segment>.wav
    "gigaspeech": ("recording", lambda i: i.split("_")[0]),  # <recording>_S<segment>
    "spgispeech": ("recording", lambda i: i.split("/")[0]),  # <call>/<segment>.wav
    "voxpopuli": ("recording", lambda i: i.rsplit("_", 1)[0]),  # <session>_<speech start time>_<segment>
}


class HTTPRangeFile(io.RawIOBase):
    """Seekable view of a pinned Hub file, so pyarrow downloads only the byte ranges it reads."""

    def __init__(self, url, size):
        super().__init__()
        self.url, self.size, self.position, self.fetched = url, size, 0, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        self.position = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence] + offset
        return self.position

    def readinto(self, buffer):
        count = min(len(buffer), self.size - self.position)
        if count <= 0:
            return 0
        headers = {"Range": f"bytes={self.position}-{self.position + count - 1}"}
        for attempt in range(5):
            try:
                with urllib.request.urlopen(urllib.request.Request(self.url, headers=headers), timeout=180) as response:
                    if response.status != 206:
                        raise OSError(f"Expected a partial response, got HTTP {response.status}")
                    data = response.read()
                if len(data) != count:
                    raise OSError(f"Short range read: {len(data)} of {count} bytes")
                break
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        buffer[:count] = data
        self.position += count
        self.fetched += count
        return count


def prepare_conversational(output, per_source, revision, max_download_gb):
    """Sample dictation-like English clips from the Open ASR Leaderboard test sets using range reads only."""
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        raise SystemExit(f"Refusing to replace {manifest_path}")
    audio_dir = output / "audio"
    audio_dir.mkdir(exist_ok=True)
    base = f"https://huggingface.co/datasets/{LEADERBOARD}"

    def shard_list(config):
        with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{LEADERBOARD}/tree/{revision}/{config}") as response:
            entries = json.load(response)
        return sorted(({"path": e["path"], "lfsSHA256": e["lfs"]["oid"], "bytes": e["size"]}
                       for e in entries if e["path"].endswith(".parquet")), key=lambda e: e["path"])

    def open_shard(shard):
        handle = HTTPRangeFile(f"{base}/resolve/{revision}/{shard['path']}", shard["bytes"])
        return handle, pq.ParquetFile(handle, pre_buffer=True)

    def index_shard(config, shard):
        handle, parquet = open_shard(shard)
        audio_column = parquet.schema_arrow.names.index("audio")  # Leaf 0 is audio.bytes.
        rows = []
        for group in range(parquet.num_row_groups):
            audio_bytes = parquet.metadata.row_group(group).column(audio_column).total_compressed_size
            table = parquet.read_row_group(group, columns=["id", "text", "audio_length_s", "dataset"])
            for offset, row in enumerate(table.to_pylist()):
                rows.append({**row, "config": config, "shard": shard["path"], "rowGroup": group, "row": offset,
                             "rowGroupAudioBytes": audio_bytes})
        return rows, handle.fetched

    shards = {config: shard_list(config) for config in CONVERSATIONAL_SOURCES}
    print(f"Indexing {sum(map(len, shards.values()))} shards at {LEADERBOARD}@{revision}", flush=True)
    rows_by_config, fetched = {config: [] for config in shards}, 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        jobs = [(config, pool.submit(index_shard, config, shard)) for config, entries in shards.items() for shard in entries]
        for config, job in jobs:
            rows, count = job.result()
            rows_by_config[config].extend(rows)
            fetched += count

    def eligible(row):
        return (2 <= row["audio_length_s"] <= 30 and len(row["text"].split()) >= 4
                and not re.search(r"[<>\[\]{}]", row["text"]))

    def fetch_group(shard, group, wanted):
        handle, parquet = open_shard(shard)
        table = parquet.read_row_group(group, columns=["audio", "id"]).to_pylist()
        decoded = {}
        for row in wanted:
            source = table[row["row"]]
            if source["id"] != row["id"]:
                raise RuntimeError(f"Row identity mismatch in {shard['path']} group {group}")
            encoded = source["audio"]["bytes"]
            samples, rate = sf.read(io.BytesIO(encoded), dtype="float32")
            decoded[row["id"]] = (samples, rate, hashlib.sha256(encoded).hexdigest())
        return decoded, handle.fetched

    items, sources, item_sources, planned = [], [], {}, 0
    for config, (cluster_kind, cluster_of) in CONVERSATIONAL_SOURCES.items():
        rows = rows_by_config[config]
        if len({r["id"] for r in rows}) != len(rows):
            raise RuntimeError(f"Duplicate dataset IDs in {config}")
        candidates = sorted((r for r in rows if eligible(r)),
                            key=lambda r: hashlib.sha256(f"{CONVERSATIONAL_SEED}:{config}:{r['id']}".encode()).hexdigest())
        # Sources with few recordings (Earnings-22 has 6 calls) contribute what the per-cluster cap allows.
        target = min(per_source, 3 * len({cluster_of(r["id"]) for r in candidates}))
        rejected, accepted, groups_fetched = {}, {}, set()
        while True:
            chosen, clusters = [], Counter()
            for row in candidates:
                key = cluster_of(row["id"])
                if row["id"] in rejected or clusters[key] >= 3:
                    continue
                chosen.append(row)
                clusters[key] += 1
                if len(chosen) == target:
                    break
            if len(chosen) != target:
                raise RuntimeError(f"Only found {len(chosen)} eligible {config} samples")
            missing = [row for row in chosen if row["id"] not in accepted]
            if not missing:
                break
            groups = {}
            for row in missing:
                groups.setdefault((row["shard"], row["rowGroup"]), []).append(row)
            planned += sum(rows_[0]["rowGroupAudioBytes"] for rows_ in groups.values())
            if planned > max_download_gb * 1e9:
                raise SystemExit(f"Audio download would exceed {max_download_gb} GB; raise --max-download-gb to continue")
            print(f"{config}: fetching {len(missing)} clips from {len(groups)} row groups ({planned / 1e9:.2f} GB planned so far)", flush=True)
            shard_by_path = {s["path"]: s for s in shards[config]}
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                jobs = {key: pool.submit(fetch_group, shard_by_path[key[0]], key[1], wanted) for key, wanted in groups.items()}
                for key, job in jobs.items():
                    decoded, count = job.result()
                    fetched += count
                    groups_fetched.add(key)
                    for row in groups[key]:
                        samples, rate, encoded_sha = decoded[row["id"]]
                        duration = len(samples) / rate
                        channels = 1 if samples.ndim == 1 else samples.shape[1]
                        if not 2 <= duration <= 30:
                            rejected[row["id"]] = f"decoded duration {duration:.3f}s outside 2–30 s"
                        else:
                            # Match datasets' Audio(sampling_rate=16000) decode: average channels, then resample.
                            if channels > 1:
                                samples = samples.mean(axis=1, dtype=np.float32)
                            if rate != 16000:
                                samples = soxr.resample(samples, rate, 16000, quality="HQ").astype(np.float32)
                            accepted[row["id"]] = (samples, encoded_sha, rate, channels)
        for row in chosen:
            samples, encoded_sha, source_rate, source_channels = accepted[row["id"]]
            stem = re.sub(r"\.(wav|flac)$", "", row["id"])
            identifier = f"{config}-" + re.sub(r"[^A-Za-z0-9._-]+", "-", stem)
            audio_path = audio_dir / f"{identifier}.wav"
            if audio_path.exists():
                raise RuntimeError(f"Refusing to replace {audio_path}")
            sf.write(audio_path, samples, 16000, subtype="PCM_16")
            items.append({"id": identifier, "stratum": config, "speaker": cluster_of(row["id"]),
                          "referenceText": row["text"], "audioPath": str(audio_path.resolve()),
                          "durationSeconds": len(samples) / 16000, "sha256": sha256(audio_path)})
            item_sources[identifier] = {"config": config, "datasetId": row["id"], "shard": row["shard"],
                                        "rowGroup": row["rowGroup"], "row": row["row"],
                                        "datasetAudioLengthSeconds": row["audio_length_s"],
                                        "encodedAudioSHA256": encoded_sha, "sourceSampleRate": source_rate,
                                        "sourceChannels": source_channels}
        clusters = Counter(cluster_of(row["id"]) for row in chosen)
        sources.append({"config": config, "split": "test", "revision": revision, "clusterKind": cluster_kind,
                        "rows": len(rows), "eligibleRows": len(candidates),
                        "eligibleClusters": len({cluster_of(r["id"]) for r in candidates}),
                        "selected": len(chosen), "clusters": len(clusters), "maxClipsPerCluster": max(clusters.values()),
                        "sourceFormats": dict(Counter(
                            f"{item_sources[i['id']]['sourceSampleRate']} Hz x{item_sources[i['id']]['sourceChannels']}"
                            for i in items if i["stratum"] == config)),
                        "rejectedAfterDecode": rejected, "rowGroupsFetched": len(groups_fetched), "shards": shards[config]})
        print(f"Selected {len(chosen)} {config} clips from {len(clusters)} {cluster_kind}s "
              f"({len(candidates)} eligible of {len(rows)})", flush=True)
    if len({item["id"] for item in items}) != len(items):
        raise RuntimeError("Duplicate manifest IDs")
    items.extend(write_no_speech(audio_dir))
    shuffle_speech_first(items, CONVERSATIONAL_SEED)
    configs = ", ".join(CONVERSATIONAL_SOURCES)
    manifest = {
        "version": 1, "seed": CONVERSATIONAL_SEED, "dataset": LEADERBOARD, "sources": sources,
        "selection": f"{per_source} test clips from each of {configs} (fewer where the cap allows fewer); at most 3 clips per AMI speaker or per source "
                     "recording elsewhere (call, podcast/video, or parliamentary speech); 2–30 seconds by decoded "
                     "duration so every model receives a single window; at least 4 reference words; no bracketed "
                     "annotations; SHA-256 hash order with the seed; no outcome-based selection. Audio stored above 16 kHz "
                     "or with multiple channels (see itemSources) was channel-averaged and resampled with soxr HQ, as the "
                     "datasets Audio decoder does, then written as 16 kHz mono PCM16. Only footers, text "
                     "columns, and the row groups holding selected clips were downloaded. TED-LIUM is excluded: it was "
                     "removed from the leaderboard dataset in May 2026 for copyright/licensing reasons and was not "
                     "retrieved from history. The four no-speech checks are byte-identical to the LibriSpeech manifest's.",
        "referenceProvenance": "Human reference transcripts shipped with the Open ASR Leaderboard (ESB) test sets, "
                               "unchanged; not app-generated transcripts. Conventions differ by source: AMI and "
                               "Earnings-22 are cased, punctuated, and keep fillers; SPGISpeech is cased and punctuated "
                               "in a professional non-verbatim style; GigaSpeech and VoxPopuli are lowercased with "
                               "restored punctuation.",
        "limitations": "Public segmented English (meetings, earnings calls, podcasts/YouTube, parliament; many non-native "
                       "speakers), not the user's own microphone, vocabulary, or dictation style. Because reference "
                       "conventions differ, only EnglishTextNormalizer-normalized WER is meaningful; this does not "
                       "measure punctuation or casing. Segments are cut from longer recordings and may begin or end "
                       "mid-word. About 30 clips per source (18 from Earnings-22's 6 calls) gives wide per-source intervals; rely on pooled WER and the "
                       "paired cluster bootstrap. Main leaderboard configs are used, not the *_cleaned variants. "
                       "GigaSpeech and SPGISpeech carry upstream terms of use; keep this audio local.",
        "gate": {"minimumRelativeWERReduction": 0.10, "pairedSpeakerBootstrapUpperBoundBelowZero": True,
                 "maximumP95LatencyRatio": 1.25, "orMaximumP95Seconds": 1.0,
                 "noAdditionalNoSpeechHallucinations": True},
        "download": {"rangeRequestBytes": fetched, "plannedAudioRowGroupBytes": planned},
        "itemSources": item_sources,
        "items": items,
    }
    verify_manifest(manifest)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    speech = [i for i in items if i["stratum"] != "no-speech"]
    print(json.dumps({"manifest": str(manifest_path.resolve()), "samples": len(items),
                      "strata": Counter(i["stratum"] for i in items),
                      "speechMinutes": sum(i["durationSeconds"] for i in speech) / 60,
                      "downloadedMB": fetched / 1e6}, indent=2))


def verify_manifest(manifest):
    """Check every item's audio exists, matches its hash, and is 16 kHz mono PCM16 of the recorded duration."""
    ids = [item["id"] for item in manifest["items"]]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate manifest IDs")
    non_speech = is_non_speech_manifest(manifest)
    for item in manifest["items"]:
        missing = {"id", "stratum", "speaker", "referenceText", "audioPath", "durationSeconds", "sha256"} - item.keys()
        if missing:
            raise ValueError(f"{item.get('id')}: missing {sorted(missing)}")
        path = Path(item["audioPath"])
        if sha256(path) != item["sha256"]:
            raise ValueError(f"Audio hash mismatch: {item['id']}")
        info = sf.info(path)
        if info.samplerate != 16000 or info.channels != 1 or info.subtype != "PCM_16":
            raise ValueError(f"Audio is not 16 kHz mono PCM16: {item['id']}")
        if abs(info.frames / info.samplerate - item["durationSeconds"]) > 1 / 16000:
            raise ValueError(f"Duration mismatch: {item['id']}")
        # In a non-speech manifest every reference is empty and the stratum names the sound type instead.
        if not non_speech and (item["stratum"] == "no-speech") != (not item["referenceText"].strip()):
            raise ValueError(f"Reference/stratum mismatch: {item['id']}")
    return len(ids)


def is_non_speech_manifest(manifest):
    """True when every reference is empty: a hallucination check with no words to score."""
    return bool(manifest["items"]) and all(not (item.get("referenceText") or "").strip() for item in manifest["items"])


DEFAULT_GATE = {"minimumRelativeWERReduction": 0.10, "pairedSpeakerBootstrapUpperBoundBelowZero": True,
                "maximumP95LatencyRatio": 1.25, "orMaximumP95Seconds": 1.0,
                "noAdditionalNoSpeechHallucinations": True}


def normalize_items(items):
    """Accept LibriSpeech and generic manifests: id, referenceText, optional stratum and cluster key."""
    normalized = {}
    for item in items:
        reference = item.get("referenceText") or ""
        stratum = item.get("stratum") or ("no-speech" if not reference.strip() else "speech")
        cluster = item.get("speaker") or item.get("cluster") or item.get("clusterKey") or item["id"]
        normalized[item["id"]] = {**item, "referenceText": reference, "stratum": stratum, "cluster": str(cluster)}
    return normalized


def load_result_rows(path, references):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Duplicate sample IDs in {path}")
    if set(r["id"] for r in rows) != set(references):
        raise ValueError(f"Incomplete or mismatched samples in {path}")
    if len({r["model"] for r in rows}) != 1:
        raise ValueError(f"Mixed models in {path}")
    for row in rows:
        if row.get("audioWasTruncated") or row.get("error"):
            raise ValueError(f"Invalid inference result: {row['id']}")
        for field in ("elapsedSeconds", "finalizationSeconds"):
            if field in row and (not math.isfinite(row[field]) or row[field] < 0):
                raise ValueError(f"Invalid {field}: {row['id']}")
    return rows


def score_non_speech(manifest_path, references, result_paths, output):
    """Hallucination report for a manifest whose references are all empty.

    Any output is wrong. A clip counts as hallucinated when its raw transcript is non-empty after trimming
    whitespace, which is what VoiceInk would paste because it drops only empty transcripts. The count after
    EnglishTextNormalizer is reported too, for comparison with the no-speech counts of the speech manifests.
    """
    normalizer = EnglishTextNormalizer()
    strata = sorted({item["stratum"] for item in references.values()})
    summary = {"manifestSHA256": sha256(manifest_path), "platform": platform.platform(), "mode": "non-speech",
               "definition": "clipsWithText: raw transcript non-empty after trimming whitespace (what VoiceInk "
                             "would insert); clipsWithNormalizedText: non-empty after EnglishTextNormalizer",
               "samples": len(references), "strata": {s: sum(i["stratum"] == s for i in references.values()) for s in strata},
               "models": [], "comparisons": []}
    for path in result_paths:
        rows = load_result_rows(path, references)
        scored = []
        for row in rows:
            item = references[row["id"]]
            text = (row["transcript"] or "").strip()
            normalized = normalizer(text).strip()
            scored.append({**row, "stratum": item["stratum"], "speaker": item["cluster"], "normalizedReference": "",
                           "normalizedHypothesis": normalized, "words": 0, "errors": len(normalized.split()),
                           "hasText": bool(text)})
        latency = [r.get("finalizationSeconds", r["elapsedSeconds"]) for r in scored]
        outputs = [{"id": r["id"], "stratum": r["stratum"], "durationSeconds": references[r["id"]].get("durationSeconds"),
                    "transcript": (r["transcript"] or "").strip(), "normalized": r["normalizedHypothesis"]}
                   for r in sorted(scored, key=lambda r: (r["stratum"], r["id"])) if r["hasText"]]
        summary["models"].append({
            "model": rows[0]["model"], "samples": len(rows),
            "clipsWithText": sum(r["hasText"] for r in scored),
            "clipsWithNormalizedText": sum(bool(r["normalizedHypothesis"]) for r in scored),
            "hallucinatedWords": sum(r["errors"] for r in scored),
            "generationLimitReached": sum(bool(r.get("generationLimitReached") or r.get("stopReason") == "maxNewTokens")
                                          for r in scored),
            "byStratum": {s: {"clips": sum(r["stratum"] == s for r in scored),
                              "clipsWithText": sum(r["hasText"] for r in scored if r["stratum"] == s)} for s in strata},
            "medianSeconds": statistics.median(latency), "p95Seconds": float(np.percentile(latency, 95)),
            "totalInferenceSeconds": sum(r["elapsedSeconds"] for r in rows),
            "outputs": outputs, "results": str(path.resolve())})
        path.with_suffix(".scored.json").write_text(json.dumps(scored, indent=2) + "\n")
    baseline = summary["models"][0]
    for candidate in summary["models"][1:]:
        summary["comparisons"].append({"candidate": candidate["model"], "baseline": baseline["model"],
                                       "clipsWithTextDifference": candidate["clipsWithText"] - baseline["clipsWithText"],
                                       "noSpeechPass": candidate["clipsWithText"] <= baseline["clipsWithText"]})
    output.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    for model in summary["models"]:
        print(f"\n{model['model']}: {model['clipsWithText']}/{model['samples']} clips with text "
              f"({model['clipsWithNormalizedText']} after normalization)")
        for entry in model["outputs"]:
            print(f"  {entry['id']} [{entry['stratum']}]: {entry['transcript']!r}")


def score(manifest_path, result_paths, output):
    manifest = json.loads(manifest_path.read_text())
    normalizer = EnglishTextNormalizer()
    references = normalize_items(manifest["items"])
    if len(references) != len(manifest["items"]):
        raise ValueError("Duplicate item IDs in manifest")
    if is_non_speech_manifest(manifest):
        return score_non_speech(manifest_path, references, result_paths, output)
    gate = manifest.get("gate", DEFAULT_GATE)
    speech_strata = sorted({item["stratum"] for item in references.values()} - {"no-speech"},
                           key=lambda s: (s not in ("clean", "other"), s))
    summary = {"manifestSHA256": sha256(manifest_path), "platform": platform.platform(),
               "normalization": "whisper-normalizer EnglishTextNormalizer; pooled word edit distance via jiwer",
               "models": [], "gate": gate, "comparisons": []}
    scored_models = []
    for path in result_paths:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if len({r["id"] for r in rows}) != len(rows):
            raise ValueError(f"Duplicate sample IDs in {path}")
        if set(r["id"] for r in rows) != set(references):
            raise ValueError(f"Incomplete or mismatched samples in {path}")
        if len({r["model"] for r in rows}) != 1:
            raise ValueError(f"Mixed models in {path}")
        scored = []
        for row in rows:
            item = references[row["id"]]
            if row.get("audioWasTruncated") or row.get("error"):
                raise ValueError(f"Invalid inference result: {row['id']}")
            for field in ("elapsedSeconds", "finalizationSeconds"):
                if field in row and (not math.isfinite(row[field]) or row[field] < 0):
                    raise ValueError(f"Invalid {field}: {row['id']}")
            if item["stratum"] != "no-speech" and (
                row.get("generationLimitReached") or row.get("stopReason") == "maxNewTokens"
            ):
                raise ValueError(f"Speech generation reached its token limit: {row['id']}")
            ref, hyp = normalizer(item["referenceText"]), normalizer(row["transcript"] or "")
            if ref.strip():
                metric = jiwer.process_words(ref, hyp)
                errors = metric.substitutions + metric.deletions + metric.insertions
            else:
                errors = len(hyp.split())
            scored.append({**row, "stratum": item["stratum"], "speaker": item["cluster"],
                           "normalizedReference": ref, "normalizedHypothesis": hyp,
                           "words": len(ref.split()), "errors": errors})
        speech = [r for r in scored if r["stratum"] != "no-speech"]
        strata = {}
        for stratum in speech_strata:
            subset = [r for r in speech if r["stratum"] == stratum]
            strata[stratum] = {"wordErrors": sum(r["errors"] for r in subset), "referenceWords": sum(r["words"] for r in subset)}
            strata[stratum]["wer"] = strata[stratum]["wordErrors"] / strata[stratum]["referenceWords"] if strata[stratum]["referenceWords"] else None
        errors, words = sum(r["errors"] for r in speech), sum(r["words"] for r in speech)
        if not words:
            raise ValueError("Manifest has no speech reference words")
        latency = [r.get("finalizationSeconds", r["elapsedSeconds"]) for r in speech]
        result = {"model": rows[0]["model"], "samples": len(rows), "wordErrors": errors, "referenceWords": words,
                  "wer": errors / words, "strata": strata,
                  "medianSeconds": statistics.median(latency), "p95Seconds": float(np.percentile(latency, 95)),
                  "totalInferenceSeconds": sum(r["elapsedSeconds"] for r in rows),
                  "noSpeechHallucinations": sum(bool(r["normalizedHypothesis"]) for r in scored if r["stratum"] == "no-speech"),
                  "results": str(path.resolve())}
        summary["models"].append(result)
        scored_models.append({r["id"]: r for r in scored})
        path.with_suffix(".scored.json").write_text(json.dumps(scored, indent=2) + "\n")
    if len(scored_models) > 1:
        baseline = summary["models"][0]
        for index in range(1, len(scored_models)):
            candidate = summary["models"][index]
            clusters = {}
            for identifier, base in scored_models[0].items():
                if base["stratum"] == "no-speech":
                    continue
                key = (base["stratum"], base["speaker"])  # speaker holds the cluster key
                clusters.setdefault(key, [0, 0, 0])
                clusters[key][0] += base["errors"]
                clusters[key][1] += scored_models[index][identifier]["errors"]
                clusters[key][2] += base["words"]
            values = np.array(list(clusters.values()))
            rng = np.random.default_rng(SEED)
            draws = rng.integers(0, len(values), size=(10000, len(values)))
            totals = values[draws].sum(axis=1)
            differences = (totals[:, 1] - totals[:, 0]) / totals[:, 2]
            low, high = np.percentile(differences, [2.5, 97.5])
            reduction = 1 - candidate["wer"] / baseline["wer"] if baseline["wer"] else 0
            latency_pass = candidate["p95Seconds"] <= max(
                gate["orMaximumP95Seconds"], baseline["p95Seconds"] * gate["maximumP95LatencyRatio"]
            )
            silence_pass = candidate["noSpeechHallucinations"] <= baseline["noSpeechHallucinations"]
            summary["comparisons"].append({"candidate": candidate["model"], "baseline": baseline["model"],
                "relativeWERReduction": reduction, "pairedSpeakerBootstrap95CIDifference": [float(low), float(high)],
                "latencyPass": latency_pass, "noSpeechPass": silence_pass,
                "passesGate": reduction >= gate["minimumRelativeWERReduction"]
                    and bool(high < 0) and latency_pass and silence_pass})
    output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--per-split", type=int, default=100)
    conversational = commands.add_parser("prepare-conversational",
                                         help="Sample Open ASR Leaderboard meeting/call/podcast/parliament clips")
    conversational.add_argument("--output", type=Path, required=True)
    conversational.add_argument("--per-source", type=int, default=30)
    conversational.add_argument("--revision", default=LEADERBOARD_REVISION)
    conversational.add_argument("--max-download-gb", type=float, default=4.0)
    verification = commands.add_parser("verify", help="Check a manifest's audio hashes, format, and durations")
    verification.add_argument("--manifest", type=Path, required=True)
    scoring = commands.add_parser("score")
    scoring.add_argument("--manifest", type=Path, required=True)
    scoring.add_argument("--results", type=Path, nargs="+", required=True, help="Baseline first, then candidates")
    scoring.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.command == "prepare":
        prepare(arguments.output.resolve(), arguments.per_split)
    elif arguments.command == "prepare-conversational":
        prepare_conversational(arguments.output.resolve(), arguments.per_source, arguments.revision,
                               arguments.max_download_gb)
    elif arguments.command == "verify":
        count = verify_manifest(json.loads(arguments.manifest.read_text()))
        print(f"Verified {count} items in {arguments.manifest}")
    else:
        score(arguments.manifest, arguments.results, arguments.output)
