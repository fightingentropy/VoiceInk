import AVFoundation
import Foundation
import Testing
@testable import VoiceInk

/// Opt-in check of the Claude Code and Codex providers against the real
/// services, using this Mac's real sign-ins. Runs only when
/// `VOICEINK_HARNESS_LIVE_AUDIO` names a 16 kHz mono WAV file (pass it to
/// xcodebuild as `TEST_RUNNER_VOICEINK_HARNESS_LIVE_AUDIO`).
@MainActor
@Suite(.serialized, .timeLimit(.minutes(2)))
struct HarnessLiveTranscriptionTests {
    private var audioPath: String? {
        ProcessInfo.processInfo.environment["VOICEINK_HARNESS_LIVE_AUDIO"]
    }

    @Test
    func claudeCodeVoiceStreamsRecordedSpeech() async throws {
        guard let audioPath else { return }
        let model = try #require(PredefinedModels.models.first { $0.provider == .claudeCode })
        let pcm = try Self.pcm16(fromWAV: URL(fileURLWithPath: audioPath))
        let partials = PartialLog()
        let service = StreamingTranscriptionService(onPartialTranscript: { partials.append($0) })

        let start = ContinuousClock.now
        try await service.startStreaming(model: model)
        let connected = ContinuousClock.now

        // Feed audio at roughly real time, in the recorder's 100 ms chunks.
        let chunkSize = 3_200
        var offset = 0
        while offset < pcm.count {
            service.sendAudioChunk(pcm.subdata(in: offset..<min(offset + chunkSize, pcm.count)))
            offset += chunkSize
            try await Task.sleep(nanoseconds: 100_000_000)
        }

        let stopped = ContinuousClock.now
        let text = try await service.stopAndGetFinalText()
        let finished = ContinuousClock.now

        Self.record("CLAUDE_CODE_LIVE connect=\(connected - start) finalize=\(finished - stopped) partials=\(partials.count) text=\(text)", nextTo: audioPath)
        #expect(!text.isEmpty)
        #expect(partials.count > 0)
    }

    @Test
    func codexDictationTranscribesRecordedSpeech() async throws {
        guard let audioPath else { return }
        let model = try #require(PredefinedModels.models.first { $0.provider == .codex })

        let start = ContinuousClock.now
        let text = try await CloudTranscriptionService().transcribe(
            audioURL: URL(fileURLWithPath: audioPath),
            model: model
        )

        Self.record("CODEX_LIVE elapsed=\(ContinuousClock.now - start) text=\(text)", nextTo: audioPath)
        #expect(!text.isEmpty)
    }

    /// xcodebuild drops test stdout, so results go to `<audio>.results.txt`.
    private static func record(_ line: String, nextTo audioPath: String) {
        let url = URL(fileURLWithPath: audioPath + ".results.txt")
        let data = Data((line + "\n").utf8)
        if let handle = try? FileHandle(forWritingTo: url) {
            handle.seekToEndOfFile()
            handle.write(data)
            try? handle.close()
        } else {
            try? data.write(to: url)
        }
    }

    private static func pcm16(fromWAV url: URL) throws -> Data {
        let file = try AVAudioFile(forReading: url, commonFormat: .pcmFormatInt16, interleaved: true)
        let format = file.processingFormat
        #expect(format.sampleRate == 16_000)
        #expect(format.channelCount == 1)
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(file.length)))
        try file.read(into: buffer)
        let samples = try #require(buffer.int16ChannelData)
        return Data(bytes: samples[0], count: Int(buffer.frameLength) * MemoryLayout<Int16>.size)
    }
}

private final class PartialLog: @unchecked Sendable {
    private let lock = NSLock()
    private var entries: [String] = []

    func append(_ partial: String) {
        lock.lock()
        entries.append(partial)
        lock.unlock()
    }

    var count: Int {
        lock.lock()
        defer { lock.unlock() }
        return entries.count
    }
}
