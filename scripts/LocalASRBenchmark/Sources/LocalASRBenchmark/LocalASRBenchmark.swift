import Foundation
import AudioCommon
import CryptoKit
import NemotronStreamingASR

struct Manifest: Decodable {
    struct Item: Decodable {
        let id: String
        let audioPath: String
        let sha256: String
        let durationSeconds: Double
    }
    let items: [Item]
}

@main
struct LocalASRBenchmark {
    static func main() async throws {
        let arguments = Array(CommandLine.arguments.dropFirst())
        guard arguments.count == 3 else {
            throw BenchmarkError.invalid("Usage: LocalASRBenchmark MANIFEST MODEL_DIRECTORY OUTPUT_JSONL")
        }
        let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: URL(fileURLWithPath: arguments[0])))
        guard !manifest.items.isEmpty else { throw BenchmarkError.invalid("Empty manifest") }
        guard !FileManager.default.fileExists(atPath: arguments[2]) else {
            throw BenchmarkError.invalid("Refusing to overwrite results")
        }
        let audio: [[Float]] = try manifest.items.map { item in
            let url = URL(fileURLWithPath: item.audioPath)
            let digest = SHA256.hash(data: try Data(contentsOf: url)).map { String(format: "%02x", $0) }.joined()
            guard digest == item.sha256 else { throw BenchmarkError.invalid("Audio hash mismatch: \(item.id)") }
            let samples = try AudioFileLoader.load(url: url, targetSampleRate: 16000)
            guard abs(Double(samples.count) / 16000 - item.durationSeconds) < 0.0001 else {
                throw BenchmarkError.invalid("Duration mismatch: \(item.id)")
            }
            return samples
        }
        let clock = ContinuousClock()
        let warmStart = clock.now
        let model = try await NemotronStreamingASRModel.fromLocal(bundleDir: URL(fileURLWithPath: arguments[1]))
        _ = try model.transcribeAudio(audio[0], sampleRate: 16000, language: "en-US")
        let warmup = seconds(warmStart.duration(to: clock.now))
        print("Loaded and warmed Nemotron English in \(warmup)s")
        FileManager.default.createFile(atPath: arguments[2], contents: nil)
        let output = try FileHandle(forWritingTo: URL(fileURLWithPath: arguments[2]))
        defer { try? output.close() }
        for (index, item) in manifest.items.enumerated() {
            try autoreleasepool {
                let started = clock.now
                let transcript = try model.transcribeAudio(audio[index], sampleRate: 16000, language: "en-US")
                let elapsed = seconds(started.duration(to: clock.now))
                let row: [String: Any] = [
                    "id": item.id, "model": "nemotron-english-coreml-int8",
                    "modelReference": arguments[1],
                    "modelRevision": "98641ed95601f5ff6d9ee9d1ec5467877664d0fb",
                    "runtimeRevision": "ca382eec35c3675be9670081612e19ad9496f4c7",
                    "transcript": transcript, "elapsedSeconds": elapsed,
                    "audioSeconds": Double(audio[index].count) / 16000,
                    "warmupSeconds": warmup, "audioWasTruncated": false,
                    "computeUnits": "all", "padSilence": true
                ]
                try output.write(contentsOf: JSONSerialization.data(withJSONObject: row, options: [.sortedKeys]))
                try output.write(contentsOf: Data([10]))
                try output.synchronize()
                print("\(index + 1)/\(manifest.items.count) \(item.id) \(elapsed)s")
                fflush(stdout)
            }
        }
    }

    static func seconds(_ duration: Duration) -> Double {
        Double(duration.components.seconds) + Double(duration.components.attoseconds) / 1e18
    }
}

enum BenchmarkError: Error { case invalid(String) }
