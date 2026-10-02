import AVFoundation
import CoreML
import CryptoKit
import FluidAudio
import Foundation

private struct Manifest: Decodable {
    struct Item: Decodable {
        let id: String
        let audioPath: String
        let sha256: String
        let durationSeconds: Double
    }
    let items: [Item]
}

@main
struct FluidASRBenchmark {
    static func main() async throws {
        let arguments = Array(CommandLine.arguments.dropFirst())
        guard arguments.count == 3 else {
            throw BenchmarkError.invalid("Usage: FluidASRBenchmark MANIFEST MODEL_DIRECTORY OUTPUT_JSONL")
        }
        let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: URL(fileURLWithPath: arguments[0])))
        guard !manifest.items.isEmpty else { throw BenchmarkError.invalid("Empty manifest") }
        guard !FileManager.default.fileExists(atPath: arguments[2]) else {
            throw BenchmarkError.invalid("Refusing to overwrite results")
        }
        let buffers: [AVAudioPCMBuffer] = try manifest.items.map { item in
            let url = URL(fileURLWithPath: item.audioPath)
            let digest = SHA256.hash(data: try Data(contentsOf: url)).map { String(format: "%02x", $0) }.joined()
            guard digest == item.sha256 else { throw BenchmarkError.invalid("Audio hash mismatch: \(item.id)") }
            let file = try AVAudioFile(forReading: url)
            guard file.processingFormat.sampleRate == 16000, file.processingFormat.channelCount == 1,
                  abs(Double(file.length) / 16000 - item.durationSeconds) < 0.0001,
                  let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)) else {
                throw BenchmarkError.invalid("Invalid audio: \(item.id)")
            }
            try file.read(into: buffer)
            return buffer
        }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuAndNeuralEngine
        let manager = StreamingNemotronAsrManager(configuration: configuration, requestedChunkSize: .ms1120)
        let clock = ContinuousClock()
        let warmStart = clock.now
        try await manager.loadModels(from: URL(fileURLWithPath: arguments[1]))
        guard await manager.config.chunkMs == 1120 else { throw BenchmarkError.invalid("Expected 1120 ms model") }
        _ = try await manager.process(audioBuffer: buffers[0])
        _ = try await manager.finish()
        let warmup = seconds(warmStart.duration(to: clock.now))
        print("Loaded and warmed Nemotron FluidAudio in \(warmup)s")
        FileManager.default.createFile(atPath: arguments[2], contents: nil)
        let output = try FileHandle(forWritingTo: URL(fileURLWithPath: arguments[2]))
        defer { try? output.close() }
        for (index, item) in manifest.items.enumerated() {
            let started = clock.now
            await manager.reset()
            _ = try await manager.process(audioBuffer: buffers[index])
            let transcript = try await manager.finish()
            let elapsed = seconds(started.duration(to: clock.now))
            let row: [String: Any] = [
                "id": item.id, "model": "nemotron-english-fluid-coreml-int8-1120ms",
                "modelReference": arguments[1],
                "modelRevision": "e673531caa6d25ab7baf5a8c14c9b99ba1551838",
                "runtimeRevision": "0b1f46289fe27d95b5e66ad8be46e64f5ee02ae7",
                "transcript": transcript, "elapsedSeconds": elapsed,
                "audioSeconds": Double(buffers[index].frameLength) / 16000,
                "warmupSeconds": warmup, "audioWasTruncated": false,
                "computeUnits": "cpuAndNeuralEngine", "chunkMilliseconds": 1120,
                "fusedDecoderJoint": true
            ]
            try output.write(contentsOf: JSONSerialization.data(withJSONObject: row, options: [.sortedKeys]))
            try output.write(contentsOf: Data([10]))
            try output.synchronize()
            print("\(index + 1)/\(manifest.items.count) \(item.id) \(elapsed)s")
            fflush(stdout)
        }
        await manager.cleanup()
    }

    static func seconds(_ duration: Duration) -> Double {
        Double(duration.components.seconds) + Double(duration.components.attoseconds) / 1e18
    }
}

private enum BenchmarkError: Error { case invalid(String) }
