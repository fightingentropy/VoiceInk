import Foundation
import Testing
@testable import VoiceInk

struct LocalTranscriptionHotPathTests {
    @Test
    func boundedPCMChunkBufferTrimsOldestAudioAndPreservesOrder() {
        let buffer = BoundedPCMChunkBuffer(capacityBytes: 10, sampleAlignmentBytes: 2)

        buffer.append(Data([0, 1, 2, 3]))
        buffer.append(Data([4, 5, 6, 7]))
        buffer.append(Data([8, 9, 10, 11]))

        #expect(buffer.bufferedByteCount == 10)
        #expect(buffer.hasTrimmedAudio)

        let drainedBytes = buffer.drain().flatMap { Array($0) }
        #expect(drainedBytes == [2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
    }

    @Test
    func boundedPCMChunkBufferNeverExceedsCapacityForLargeSingleChunk() {
        let buffer = BoundedPCMChunkBuffer(capacityBytes: 8, sampleAlignmentBytes: 2)

        buffer.append(Data(Array<UInt8>(0 ..< 20)))

        #expect(buffer.bufferedByteCount == 8)
        #expect(buffer.hasTrimmedAudio)

        let drainedBytes = buffer.drain().flatMap { Array($0) }
        #expect(drainedBytes == [12, 13, 14, 15, 16, 17, 18, 19])
    }

    @Test
    func bufferedForwarderReplaysBoundedStartupAudioBeforeGoingLive() async throws {
        let forwarder = BufferedPCMChunkForwarder(capacityBytes: 8)
        let collector = ByteCollector()

        forwarder.send(Data([0, 1, 2, 3]))
        forwarder.send(Data([4, 5, 6, 7]))
        forwarder.send(Data([8, 9, 10, 11]))

        let installTask = Task {
            try await Task.sleep(for: .milliseconds(50))
            forwarder.installConsumer { data in
                collector.append(data)
            }
        }

        try await installTask.value
        forwarder.send(Data([12, 13]))

        #expect(forwarder.hasTrimmedAudio)
        #expect(collector.snapshot() == [4, 5, 6, 7, 8, 9, 10, 11, 12, 13])
    }

    @Test
    func startupBufferHoldsAudioForLongerThanTheHandshakeTimeout() {
        // The handshake can take up to 10 seconds; nothing checks the startup
        // buffer for trimmed audio, so it must not trim within that window.
        let handshakeSeconds = 12
        let forwarder = BufferedPCMChunkForwarder(capacityBytes: BoundedPCMChunkBuffer.startupCapacityBytes)

        for _ in 0 ..< handshakeSeconds * 10 {
            forwarder.send(Data(repeating: 1, count: BoundedPCMChunkBuffer.bytesPerSecond / 10))
        }

        #expect(!forwarder.hasTrimmedAudio)
    }

    @Test
    func coherePCMDecoderNormalizesRecorderBytes() throws {
        let pcm = Data([
            0x00, 0x00,
            0xFF, 0x7F,
            0x00, 0x80,
        ])

        let decoded = try CohereTranscribeAudio.decodePCM16Mono(pcm)

        #expect(decoded.count == 3)
        #expect(decoded[0] == 0)
        #expect(decoded[1] == 1)
        #expect(decoded[2] == -1)
    }

    @Test
    @MainActor
    func fileTranscriptionSessionUsesPCMFastPathWhenServiceSupportsIt() async throws {
        let service = MockPCMBufferTranscriptionService()
        let session = FileTranscriptionSession(service: service)
        let model = LocalCohereTranscribeModel(
            name: "cohere-transcribe-test",
            displayName: "Cohere Test",
            repositoryID: "test/cohere",
            size: "0 GB",
            description: "Test model",
            speed: 1,
            accuracy: 1,
            workload: .heavy,
            isMultilingualModel: true,
            supportedLanguages: ["en": "English"]
        )

        let callback = try await session.prepare(model: model)
        #expect(callback != nil)

        let pcm = Data([0x34, 0x12, 0x78, 0x56])
        callback?(pcm)

        let result = try await session.transcribe(audioURL: URL(fileURLWithPath: "/tmp/unused.wav"))

        #expect(result == "pcm-fast-path")
        #expect(service.pcmTranscribeCallCount == 1)
        #expect(service.lastPCMBuffer == pcm)
        #expect(service.lastSampleRate == 16_000)
    }

    @Test
    @MainActor
    func registryRejectsRecorderOnlyModelsForAudioFileTranscription() async throws {
        let registry = TranscriptionServiceRegistry()
        let model = LocalCohereTranscribeModel(
            name: "cohere-transcribe-test",
            displayName: "Cohere Test",
            repositoryID: "test/cohere",
            size: "0 GB",
            description: "Test model",
            speed: 1,
            accuracy: 1,
            workload: .heavy,
            isMultilingualModel: true,
            supportedLanguages: ["en": "English"]
        )

        do {
            _ = try await registry.transcribe(audioURL: URL(fileURLWithPath: "/tmp/unused.wav"), model: model)
            Issue.record("Recorder-only model unexpectedly accepted file-based transcription.")
        } catch let error as TranscriptionCapabilityError {
            guard case let .audioFileInputUnsupported(modelName) = error else {
                Issue.record("Unexpected capability error: \(error.localizedDescription)")
                return
            }
            #expect(modelName == model.displayName)
        }
    }
    @Test
    @MainActor
    func retainedModelsCreateTheExpectedRecorderSessions() throws {
        let registry = TranscriptionServiceRegistry()
        for model in PredefinedModels.models {
            let session = try registry.createSession(for: model)
            // Cohere transcribes locally and Codex uploads after the recording;
            // every other retained model streams.
            if model.provider == .cohereTranscribe || model.provider == .codex {
                #expect(session is FileTranscriptionSession)
            } else {
                #expect(session is StreamingTranscriptionSession)
            }
        }
    }
}

private final class ByteCollector: @unchecked Sendable {
    private let lock = NSLock()
    private var bytes: [UInt8] = []

    func append(_ data: Data) {
        lock.lock()
        bytes.append(contentsOf: data)
        lock.unlock()
    }

    func snapshot() -> [UInt8] {
        lock.lock()
        defer { lock.unlock() }
        return bytes
    }
}

private final class MockPCMBufferTranscriptionService: PCMBufferTranscriptionService, @unchecked Sendable {
    private(set) var pcmTranscribeCallCount = 0
    private(set) var lastPCMBuffer = Data()
    private(set) var lastSampleRate: Int?

    func transcribe(recordedPCMBuffer: Data, sampleRate: Int, model: any TranscriptionModel) async throws -> String {
        _ = model
        pcmTranscribeCallCount += 1
        lastPCMBuffer = recordedPCMBuffer
        lastSampleRate = sampleRate
        return "pcm-fast-path"
    }
}
