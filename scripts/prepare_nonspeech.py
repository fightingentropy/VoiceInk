# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2,<3", "pyarrow>=19,<24", "soundfile>=0.13,<1", "soxr>=0.5,<2"]
# ///
"""Build a non-speech manifest for testing hallucination on input with no words in it.

Every item has referenceText "" and its stratum names the sound type. ESC-50 clips come from the pinned
Hugging Face mirror ashraq/esc50; the rest are generated from fixed seeds. Every candidate clip is screened
with Silero VAD (run in the mlx-audio environment) and rejected if it detects any speech, so the manifest has
no intelligible speech. Selection is by seeded hash order and never looks at any ASR model's output.

uv run scripts/prepare_nonspeech.py --output <dir> --source-dir <dir with the two ESC-50 parquet shards> \
    --vad-python <mlx-audio venv>/bin/python --vad-model <silero-vad dir> --lock-file <gpu.lock>

Score model outputs with: uv run scripts/benchmark_models.py score --manifest <dir>/manifest.json ...
which switches to a hallucination report when every reference is empty.
"""
import argparse
import fcntl
import hashlib
import io
import json
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import soxr

SEED = 20261207
RATE = 16000
ESC50 = "ashraq/esc50"
ESC50_REVISION = "e3e2a63ffff66b9a9735524551e3818e96af03ee"
ESC50_SHARDS = [
    {"path": "data/train-00000-of-00002-2f1ab7b824ec751f.parquet",
     "lfsSHA256": "01fafd618bad0813b1c844466c35d0aea4ee02aeb0ffcde6e012ca48dcd38dbb", "bytes": 386533721},
    {"path": "data/train-00001-of-00002-27425e5c1846b494.parquet",
     "lfsSHA256": "57786179368a444868a98430314ce762876e170bed9636845773762b9e3ad62d", "bytes": 386787270},
]
VAD_REPO = "mlx-community/silero-vad"
VAD_REVISION = "7bc17f22d3c0451bd3a6cd71e759b009271ff49a"
# Gaussian floor added to every ESC-50 clip so its digitally silent padding looks like a real microphone.
ESC_FLOOR_RMS = 3e-4  # about -70 dBFS
CANDIDATES_PER_CLIP = 8

# (stratum, ESC-50 category, crop) per clip. crop: "full" keeps the 5 s clip, ("loudest", s) keeps the
# s-second window with the most energy, ("tap", s) keeps s seconds starting 50 ms before the loudest sample.
ESC_CLIPS = [
    ("keyboard", "keyboard_typing", "full"),
    ("keyboard", "keyboard_typing", "full"),
    ("keyboard", "keyboard_typing", ("loudest", 2.5)),
    ("mouse-click", "mouse_click", "full"),
    ("mouse-click", "mouse_click", ("loudest", 3.0)),
    ("breathing", "breathing", "full"),
    ("breathing", "breathing", "full"),
    ("cough", "coughing", "full"),
    ("cough", "coughing", "full"),
    ("cough", "coughing", ("loudest", 2.0)),
    ("door-footsteps", "footsteps", "full"),
    ("door-footsteps", "door_wood_knock", ("loudest", 3.0)),
    ("door-footsteps", "door_wood_creaks", "full"),
    ("short", "keyboard_typing", ("tap", 0.6)),
    ("short", "mouse_click", ("tap", 0.4)),
]


def sha256_file(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def seeded(name):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(f"{SEED}:{name}".encode()).digest()[:8], "little"))


def dbfs(samples):
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    return round(20 * np.log10(rms), 1) if rms > 0 else None


def scale_to(samples, target_dbfs):
    rms = np.sqrt(np.mean(np.square(samples, dtype=np.float64)))
    return (samples * (10 ** (target_dbfs / 20) / rms)).astype(np.float32)


def shaped_noise(rng, count, exponent, low=None, high=None):
    """Noise with power spectrum 1/f^exponent (0 white, 1 pink, 2 brown), optionally band-limited."""
    spectrum = np.fft.rfft(rng.standard_normal(count))
    frequencies = np.fft.rfftfreq(count, 1 / RATE)
    gain = np.ones_like(frequencies)
    gain[1:] = frequencies[1:] ** (-exponent / 2)
    gain[0] = 0
    if low:
        gain *= 1 / np.sqrt(1 + (low / np.maximum(frequencies, 1e-3)) ** 4)
    if high:
        gain *= 1 / np.sqrt(1 + (frequencies / high) ** 4)
    return np.fft.irfft(spectrum * gain, count).astype(np.float32)


def lowpass(samples, cutoff):
    spectrum = np.fft.rfft(samples)
    frequencies = np.fft.rfftfreq(len(samples), 1 / RATE)
    return np.fft.irfft(spectrum / np.sqrt(1 + (frequencies / cutoff) ** 8), len(samples)).astype(np.float32)


def hum(count, fundamental, harmonics=(1.0, 0.5, 0.25)):
    t = np.arange(count) / RATE
    return sum(a * np.sin(2 * np.pi * fundamental * (k + 1) * t) for k, a in enumerate(harmonics)).astype(np.float32)


def room_tone(rng, seconds, kind):
    count = round(seconds * RATE)
    t = np.arange(count) / RATE
    if kind == "fan":
        body = shaped_noise(rng, count, 1.6, low=40, high=900)
        body *= 1 + 0.2 * np.sin(2 * np.pi * 17 * t)  # blade-pass flutter
        signal = scale_to(body, -48) + scale_to(hum(count, 120), -62)
    else:  # HVAC: broadband duct rush with slow swell and mains hum
        body = shaped_noise(rng, count, 1.0, low=60, high=2500)
        body *= 1 + 0.15 * np.sin(2 * np.pi * 0.2 * t + rng.uniform(0, 2 * np.pi))
        signal = scale_to(body, -42) + scale_to(hum(count, 60), -64)
    return signal.astype(np.float32)


def distant_music(rng, seconds, variant):
    """Instrumental pop heard through a wall: chords, bass, drums, low-passed and smeared by reverb. No vocals."""
    count = round(seconds * RATE)
    t = np.arange(count) / RATE
    tempo, root, progression = ((100, 261.63, [0, 7, 9, 5]) if variant == 0 else (84, 220.0, [0, 5, 3, 7]))
    beat = 60 / tempo
    music = np.zeros(count, dtype=np.float64)

    def note(start, frequency, length, amplitude, harmonics=4, decay=3.0):
        first = int(start * RATE)
        if first >= count:
            return
        n = min(int(length * RATE), count - first)
        local = np.arange(n) / RATE
        envelope = np.minimum(local / 0.01, 1) * np.exp(-decay * local)
        tone = sum(np.sin(2 * np.pi * frequency * (k + 1) * local) / (k + 1) ** 1.5 for k in range(harmonics))
        music[first:first + n] += amplitude * envelope * tone

    bar = 0
    while bar * 4 * beat < seconds:
        semitone = progression[bar % len(progression)]
        chord_root = root * 2 ** (semitone / 12)
        minor = semitone in (9, 3)
        for interval in (0, 3 if minor else 4, 7):
            note(bar * 4 * beat, chord_root * 2 ** (interval / 12), 4 * beat, 0.15, decay=0.8)
        for step in range(4):
            start = (bar * 4 + step) * beat
            note(start, chord_root / 4, beat, 0.4, harmonics=3, decay=2.5)  # bass
            note(start, 55.0, 0.25, 0.8, harmonics=1, decay=18)  # kick
            if step % 2 == 1:  # snare: noise burst
                first = int(start * RATE)
                n = min(int(0.15 * RATE), count - first)
                if n > 0:
                    music[first:first + n] += 0.3 * rng.standard_normal(n) * np.exp(-30 * np.arange(n) / RATE)
            if variant == 1:  # plucked lead line
                note(start + beat / 2, chord_root * 2 * 2 ** (rng.choice([0, 2, 4, 7]) / 12), beat / 2, 0.12, decay=6)
        bar += 1
    impulse_length = int(0.6 * RATE)
    impulse = rng.standard_normal(impulse_length) * np.exp(-np.arange(impulse_length) / RATE / 0.12)
    impulse[0] = 4.0
    wet = np.convolve(music, impulse)[:count]
    muffled = lowpass(wet.astype(np.float32), 900 if variant == 0 else 1200)
    floor = shaped_noise(rng, count, 1.0, low=30)
    return (scale_to(muffled, -40 if variant == 0 else -36) + scale_to(floor, -62)).astype(np.float32)


def mic_hiss(rng, seconds, level, mains):
    count = round(seconds * RATE)
    hiss = shaped_noise(rng, count, 0.0, low=200)  # self-noise tilted towards high frequencies
    signal = scale_to(hiss, level) + scale_to(hum(count, mains), level - 10) + np.float32(4e-4)  # small DC offset
    return signal.astype(np.float32)


GENERATED = [  # (stratum, name, seconds, factory)
    ("room-tone", "fan", 8.0, lambda rng: room_tone(rng, 8.0, "fan")),
    ("room-tone", "hvac", 10.0, lambda rng: room_tone(rng, 10.0, "hvac")),
    ("distant-music", "through-wall-a", 6.0, lambda rng: distant_music(rng, 6.0, 0)),
    ("distant-music", "through-wall-b", 10.0, lambda rng: distant_music(rng, 10.0, 1)),
    ("low-noise", "white-50dbfs", 3.0, lambda rng: scale_to(shaped_noise(rng, 3 * RATE, 0.0), -50)),
    ("low-noise", "pink-45dbfs", 8.0, lambda rng: scale_to(shaped_noise(rng, 8 * RATE, 1.0, low=20), -45)),
    ("mic-hiss", "hiss-68dbfs", 4.0, lambda rng: mic_hiss(rng, 4.0, -68, 50)),
    ("mic-hiss", "hiss-62dbfs", 10.0, lambda rng: mic_hiss(rng, 10.0, -62, 60)),
    ("short", "hiss", 0.3, lambda rng: mic_hiss(rng, 0.3, -66, 50)),
    ("short", "fan", 1.0, lambda rng: room_tone(rng, 1.0, "fan")),
]


def crop(samples, mode):
    if mode == "full":
        return samples
    kind, seconds = mode
    length = round(seconds * RATE)
    if kind == "tap":
        start = max(0, min(int(np.argmax(np.abs(samples))) - round(0.05 * RATE), len(samples) - length))
    else:
        energy = np.convolve(np.square(samples, dtype=np.float64), np.ones(length), mode="valid")
        start = int(np.argmax(energy[::160])) * 160
    return samples[start:start + length]


VAD_SCRIPT = r"""
import json, sys
import numpy as np, soundfile as sf, mlx.core as mx
from importlib.metadata import version
from mlx_audio.vad.utils import load
model = load(sys.argv[1])
report = {"mlxAudioVersion": version("mlx-audio"), "files": {}}
for path in json.loads(open(sys.argv[2]).read()):
    audio, rate = sf.read(path, dtype="float32")
    assert rate == 16000
    if len(audio) < 512:
        audio = np.pad(audio, (0, 512 - len(audio)))
    probabilities = np.array(model.predict_proba(audio, 16000)).reshape(-1)
    segments = model.get_speech_timestamps(audio, 16000, return_seconds=True)
    report["files"][path] = {"maxSpeechProbability": round(float(probabilities.max()), 4),
                             "framesAbove0.5": int((probabilities > 0.5).sum()),
                             "speechSegments": [[round(float(s["start"]), 3), round(float(s["end"]), 3)] for s in segments]}
print(json.dumps(report))
"""


def has_speech(result):
    # 512-sample frames are 32 ms; 8 frames is 256 ms of speech-like audio even when no segment forms.
    return bool(result["speechSegments"]) or result["framesAbove0.5"] >= 8


def vad_screen(paths, vad_python, vad_model, lock_file, scratch):
    listing = scratch / "vad-inputs.json"
    listing.write_text(json.dumps([str(p) for p in paths]))
    with lock_file.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        completed = subprocess.run([str(vad_python), "-I", "-c", VAD_SCRIPT, str(vad_model), str(listing)],
                                   check=True, capture_output=True, text=True, cwd=scratch)
    return json.loads(completed.stdout.strip().splitlines()[-1])


def load_esc50(source_dir):
    rows = []
    for shard in ESC50_SHARDS:
        path = source_dir / Path(shard["path"]).name
        if path.stat().st_size != shard["bytes"] or sha256_file(path) != shard["lfsSHA256"]:
            raise SystemExit(f"{path} does not match the pinned shard {shard['path']}@{ESC50_REVISION}")
        table = pq.read_table(path).to_pylist()
        rows.extend({**row, "shard": shard["path"]} for row in table)
    if len({r["filename"] for r in rows}) != len(rows) or len(rows) != 2000:
        raise SystemExit("Unexpected ESC-50 contents")
    return rows


def esc_audio(row):
    encoded = row["audio"]["bytes"]
    samples, rate = sf.read(io.BytesIO(encoded), dtype="float32", always_2d=True)
    mono = samples.mean(axis=1)
    resampled = soxr.resample(mono, rate, RATE, quality="VHQ").astype(np.float32)
    return resampled, rate, samples.shape[1], hashlib.sha256(encoded).hexdigest()


def main(output, source_dir, vad_python, vad_model, lock_file):
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        raise SystemExit(f"Refusing to replace {manifest_path}")
    audio_dir, staging = output / "audio", output / "staging"
    audio_dir.mkdir(exist_ok=True)
    staging.mkdir(exist_ok=True)

    rows = load_esc50(source_dir)
    by_category = {}
    for row in rows:
        by_category.setdefault(row["category"], []).append(row)
    for category in by_category:
        by_category[category].sort(key=lambda r: hashlib.sha256(f"{SEED}:{r['filename']}".encode()).hexdigest())

    # Stage a ranked list of candidates for every ESC-50 clip, then screen them all with one VAD run.
    # Each clip ranks the same hash-ordered list; clips taken earlier are skipped at selection time.
    staged = []
    for stratum, category, mode in ESC_CLIPS:
        clips_in_category = sum(c == category for _, c, _ in ESC_CLIPS)
        candidates = []
        for row in by_category[category][:CANDIDATES_PER_CLIP + clips_in_category]:
            seconds = 5.0 if mode == "full" else mode[1]
            label = f"{seconds:g}s"
            item_id = f"{stratum}-esc50-{Path(row['filename']).stem}-{label}"
            samples, rate, channels, encoded_hash = esc_audio(row)
            clip = crop(samples, mode)
            clip = (clip + seeded(item_id).normal(0, ESC_FLOOR_RMS, len(clip))).astype(np.float32)
            path = staging / f"{item_id}.wav"
            sf.write(path, np.clip(clip, -1, 32767 / 32768), RATE, subtype="PCM_16")
            candidates.append({"id": item_id, "row": row, "mode": mode, "path": path, "sourceRate": rate,
                               "sourceChannels": channels, "encodedAudioSHA256": encoded_hash})
        staged.append((stratum, category, candidates))

    generated = []
    for stratum, name, seconds, factory in GENERATED:
        item_id = f"{stratum}-gen-{name}-{seconds:g}s"
        samples = factory(seeded(item_id))
        if len(samples) != round(seconds * RATE):
            raise RuntimeError(f"{item_id}: wrong length")
        path = staging / f"{item_id}.wav"
        sf.write(path, np.clip(samples, -1, 32767 / 32768), RATE, subtype="PCM_16")
        generated.append({"id": item_id, "stratum": stratum, "name": name, "path": path})

    report = vad_screen([c["path"] for _, _, cs in staged for c in cs] + [g["path"] for g in generated],
                        vad_python, vad_model, lock_file, staging)
    screen = report["files"]

    items, item_sources, rejected, used_sources = [], {}, [], set()
    for stratum, category, candidates in staged:
        chosen = None
        for candidate in candidates:
            row, result = candidate["row"], screen[str(candidate["path"])]
            if row["src_file"] in used_sources:
                continue
            if has_speech(result):
                rejected.append({"id": candidate["id"], "reason": "Silero VAD detected speech", **result})
                continue
            chosen = candidate
            break
        if chosen is None:
            raise SystemExit(f"No {category} candidate passed the speech screen")
        used_sources.add(chosen["row"]["src_file"])
        row = chosen["row"]
        final = audio_dir / f"{chosen['id']}.wav"
        shutil.copyfile(chosen["path"], final)
        info = sf.info(final)
        samples, _ = sf.read(final, dtype="float32")
        items.append({"id": chosen["id"], "stratum": stratum, "speaker": f"freesound-{row['src_file']}",
                      "referenceText": "", "audioPath": str(final.resolve()),
                      "durationSeconds": info.frames / RATE, "sha256": sha256_file(final)})
        item_sources[chosen["id"]] = {
            "source": "esc50", "category": category, "filename": row["filename"], "fold": row["fold"],
            "freesoundClipID": row["src_file"], "take": row["take"], "shard": row["shard"],
            "encodedAudioSHA256": chosen["encodedAudioSHA256"], "sourceSampleRate": chosen["sourceRate"],
            "sourceChannels": chosen["sourceChannels"],
            "crop": chosen["mode"] if chosen["mode"] == "full" else {"kind": chosen["mode"][0], "seconds": chosen["mode"][1]},
            "addedFloorRMS": ESC_FLOOR_RMS, "rmsDBFS": dbfs(samples),
            "peakDBFS": round(20 * np.log10(max(float(np.abs(samples).max()), 1e-9)), 1),
            "vad": screen[str(chosen["path"])]}
    for entry in generated:
        final = audio_dir / f"{entry['id']}.wav"
        shutil.copyfile(entry["path"], final)
        info = sf.info(final)
        samples, _ = sf.read(final, dtype="float32")
        items.append({"id": entry["id"], "stratum": entry["stratum"], "speaker": None, "referenceText": "",
                      "audioPath": str(final.resolve()), "durationSeconds": info.frames / RATE,
                      "sha256": sha256_file(final)})
        item_sources[entry["id"]] = {"source": "generated", "generator": entry["name"],
                                     "seed": f"sha256('{SEED}:{entry['id']}')", "rmsDBFS": dbfs(samples),
                                     "peakDBFS": round(20 * np.log10(max(float(np.abs(samples).max()), 1e-9)), 1),
                                     "vad": screen[str(entry["path"])]}
        if has_speech(screen[str(entry["path"])]):
            raise SystemExit(f"Silero VAD detected speech in generated clip {entry['id']}")
    shutil.rmtree(staging)
    random.Random(SEED).shuffle(items)

    manifest = {
        "version": 1,
        "kind": "non-speech",
        "seed": SEED,
        "dataset": f"{ESC50} (ESC-50) plus generated signals",
        "sources": [{
            "dataset": ESC50, "revision": ESC50_REVISION, "upstream": "https://github.com/karolpiczak/ESC-50",
            "license": "CC BY-NC 3.0 (ESC-50 as a whole; clips come from freesound.org, see the upstream LICENSE "
                       "and meta/esc50.csv). Used for local evaluation only; not redistributed or shipped.",
            "citation": "K. J. Piczak. ESC: Dataset for Environmental Sound Classification. ACM Multimedia 2015.",
            "shards": ESC50_SHARDS,
        }, {"dataset": "generated", "license": "generated by scripts/prepare_nonspeech.py; no third-party content"}],
        "selection": (f"{len(ESC_CLIPS)} ESC-50 clips from the categories keyboard_typing, mouse_click, breathing, "
                      "coughing, footsteps, door_wood_knock, door_wood_creaks, taken in SHA-256 hash order with the "
                      "seed; at most one clip per freesound source recording; decoded, averaged to mono, resampled "
                      f"to 16 kHz with soxr VHQ, cropped as itemSources records, plus a seeded Gaussian floor at RMS "
                      f"{ESC_FLOOR_RMS} (about -70 dBFS). {len(GENERATED)} generated clips: fan and HVAC room tone, "
                      "instrumental music heard through a wall, white and pink noise at -50/-45 dBFS, microphone "
                      "hiss with mains hum and DC offset at -68/-62 dBFS, and two short (0.3 s, 1 s) clips. Short "
                      "ESC-50 'tap' crops start 50 ms before the loudest sample to mimic an accidental hotkey tap. "
                      "No candidate was chosen or rejected using any ASR model's output."),
        "speechScreen": {"model": VAD_REPO, "revision": VAD_REVISION,
                         "modelSHA256": sha256_file(Path(vad_model) / "model.safetensors"),
                         "runtime": f"mlx-audio {report.get('mlxAudioVersion')}",
                         "rule": "reject an ESC-50 candidate (after cropping and the added floor) if Silero VAD "
                                 "finds any speech segment at its default settings (threshold 0.5, minimum speech "
                                 "250 ms) or at least 8 frames (256 ms) above 0.5 in total; generated clips must "
                                 "pass the same rule",
                         "rejected": rejected},
        "referenceProvenance": "No reference words: every item should produce an empty transcript.",
        "limitations": ("Public sound-event clips and synthetic signals, not the user's microphone or room. ESC-50 "
                        "clips are short curated 5 s excerpts, often louder and cleaner than real background sound. "
                        "ESC-50 has no throat-clearing, fan, or TV class, so room tone and music are synthetic and "
                        "there is no TV sound, because real TV audio would contain speech. The speech screen is "
                        "automatic, not a listening check; any clip where several models agree on fluent text "
                        "should be listened to before counting it as a hallucination. Latency on this manifest is "
                        "not meaningful for the speech gate."),
        "gate": {"noAdditionalNoSpeechHallucinations": True},
        "itemSources": item_sources,
        "items": items,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"manifest": str(manifest_path.resolve()), "items": len(items), "rejected": len(rejected),
                      "clips": [(i["id"], i["stratum"], i["durationSeconds"]) for i in items]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True, help="Directory holding the two pinned ESC-50 shards")
    parser.add_argument("--vad-python", type=Path, required=True, help="Python of an environment with mlx-audio")
    parser.add_argument("--vad-model", type=Path, required=True, help=f"Local {VAD_REPO}@{VAD_REVISION} directory")
    parser.add_argument("--lock-file", type=Path, required=True, help="GPU lock held while the VAD runs")
    arguments = parser.parse_args()
    main(arguments.output.resolve(), arguments.source_dir.resolve(), arguments.vad_python.absolute(), arguments.vad_model.resolve(),
         arguments.lock_file.resolve())
