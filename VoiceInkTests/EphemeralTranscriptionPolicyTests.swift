import Foundation
import Testing
@testable import VoiceInk

struct EphemeralTranscriptionPolicyTests {
    @Test
    func policyDoesNotTouchSelectedModel() {
        let defaults = makeDefaults()
        defaults.set("whisper-large-v3-turbo", forKey: "CurrentTranscriptionModel")

        let missingRecording = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
        _ = EphemeralTranscriptionPolicy.discardRecording(at: missingRecording)

        #expect(defaults.string(forKey: "CurrentTranscriptionModel") == "whisper-large-v3-turbo")
    }

    @Test
    func temporaryRecordingIsAlwaysDiscarded() throws {
        let fileManager = FileManager.default
        let directory = fileManager.temporaryDirectory
            .appendingPathComponent("VoiceInkEphemeralTests-\(UUID().uuidString)", isDirectory: true)
        try fileManager.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? fileManager.removeItem(at: directory) }

        let recordingURL = directory.appendingPathComponent("recording.wav")
        try Data("audio".utf8).write(to: recordingURL)

        #expect(
            EphemeralTranscriptionPolicy.discardRecording(
                at: recordingURL,
                fileManager: fileManager
            )
        )
        #expect(!fileManager.fileExists(atPath: recordingURL.path))
    }

    @Test
    func strayRecordingsFromPreviousSessionAreDiscarded() throws {
        let fileManager = FileManager.default
        let directory = fileManager.temporaryDirectory
            .appendingPathComponent("VoiceInkStrayRecordingTests-\(UUID().uuidString)", isDirectory: true)
        try fileManager.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? fileManager.removeItem(at: directory) }

        let strayURLs = ["crashed.wav", "transcribed_import.wav"].map(directory.appendingPathComponent)
        let staleDate = Date().addingTimeInterval(-3_600)
        for strayURL in strayURLs {
            try Data("audio".utf8).write(to: strayURL)
            try fileManager.setAttributes([.modificationDate: staleDate], ofItemAtPath: strayURL.path)
        }
        let liveRecordingURL = directory.appendingPathComponent("in-progress.wav")
        try Data("audio".utf8).write(to: liveRecordingURL)

        #expect(EphemeralTranscriptionPolicy.discardStrayRecordings(in: directory, fileManager: fileManager) == 2)
        #expect(try fileManager.contentsOfDirectory(atPath: directory.path) == ["in-progress.wav"])
    }

    @Test
    func strayRecordingCleanupToleratesMissingDirectory() {
        let missingDirectory = FileManager.default.temporaryDirectory
            .appendingPathComponent("VoiceInkMissingRecordings-\(UUID().uuidString)", isDirectory: true)

        #expect(EphemeralTranscriptionPolicy.discardStrayRecordings(in: missingDirectory) == 0)
    }

    @Test
    func discardedRecordingReferenceIsCleared() throws {
        let fileManager = FileManager.default
        let directory = fileManager.temporaryDirectory
            .appendingPathComponent("VoiceInkCancellationTests-\(UUID().uuidString)", isDirectory: true)
        try fileManager.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? fileManager.removeItem(at: directory) }

        let recordingURL = directory.appendingPathComponent("cancelled.wav")
        try Data("audio".utf8).write(to: recordingURL)
        var referencedRecording: URL? = recordingURL

        #expect(
            EphemeralTranscriptionPolicy.discardRecording(
                referencedBy: &referencedRecording,
                fileManager: fileManager
            )
        )
        #expect(referencedRecording == nil)
        #expect(!fileManager.fileExists(atPath: recordingURL.path))
    }

    @Test
    func activePipelineRecordingsAreDiscardedTogether() throws {
        let fileManager = FileManager.default
        let directory = fileManager.temporaryDirectory
            .appendingPathComponent("VoiceInkTerminationTests-\(UUID().uuidString)", isDirectory: true)
        try fileManager.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? fileManager.removeItem(at: directory) }

        let firstRecording = directory.appendingPathComponent("recording-one.wav")
        let secondRecording = directory.appendingPathComponent("recording-two.wav")
        try Data("audio-one".utf8).write(to: firstRecording)
        try Data("audio-two".utf8).write(to: secondRecording)
        var activeRecordings: Set<URL> = [firstRecording, secondRecording]

        #expect(
            EphemeralTranscriptionPolicy.discardRecordings(
                referencedBy: &activeRecordings,
                fileManager: fileManager
            )
        )
        #expect(activeRecordings.isEmpty)
        #expect(!fileManager.fileExists(atPath: firstRecording.path))
        #expect(!fileManager.fileExists(atPath: secondRecording.path))
    }

    private func makeDefaults() -> UserDefaults {
        let suiteName = "VoiceInk.EphemeralTranscriptionPolicyTests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defaults.removePersistentDomain(forName: suiteName)
        return defaults
    }
}
