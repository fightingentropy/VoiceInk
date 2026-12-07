import Foundation
import os

enum AppStoragePaths {
    private static let appSupportFolderName = "com.fightingentropy.VoiceInk"
    private static let logger = Logger(subsystem: "com.fightingentropy.voiceink", category: "AppStoragePaths")

    static var applicationSupportDirectory: URL {
        let baseDirectory = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        return baseDirectory.appendingPathComponent(appSupportFolderName, isDirectory: true)
    }

    static var cachesDirectory: URL {
        let baseDirectory = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
        return baseDirectory.appendingPathComponent(appSupportFolderName, isDirectory: true)
    }

    static var recordingsDirectory: URL {
        applicationSupportDirectory.appendingPathComponent("Recordings", isDirectory: true)
    }

    static var modelsDirectory: URL {
        applicationSupportDirectory.appendingPathComponent("Models", isDirectory: true)
    }

    /// Model folders left by engines and model versions that were removed
    /// from the app, to delete at launch. The Cohere Transcribe 03-2026
    /// (v1) weights are deleted only by an installed build: a development or
    /// benchmark build shares this Application Support folder with the
    /// installed app, which may still be the v1 release that needs them.
    static func retiredModelDirectories(includingCohereV1Weights: Bool) -> [URL] {
        let retiredEngines = ["WhisperKit", "Voxtral"].map {
            modelsDirectory.appendingPathComponent($0, isDirectory: true)
        }
        // Folders of runtimes that even the v1 release no longer used.
        let retiredCohereRuntimes = [
            cohereTranscribeDirectory.appendingPathComponent("HuggingFace", isDirectory: true),
            cohereTranscribeDirectory.appendingPathComponent("Runtime", isDirectory: true),
            cachesDirectory.appendingPathComponent("CohereTranscribe", isDirectory: true)
        ]
        guard includingCohereV1Weights else {
            return retiredEngines + retiredCohereRuntimes
        }
        // v1 builds the app downloaded, and the partial downloads it may have left.
        let retiredCohereBuilds = ["mlx-8bit", "mlx-4bit", "mlx-fp16"].flatMap { variant in
            let name = "beshkenadze--cohere-transcribe-03-2026-\(variant)"
            return [
                cohereTranscribeNativeDirectory.appendingPathComponent(name, isDirectory: true),
                cohereTranscribeNativeDirectory.appendingPathComponent(name + ".download", isDirectory: true)
            ]
        }
        return retiredEngines + retiredCohereRuntimes + retiredCohereBuilds
    }

    /// True for an app bundle in /Applications or ~/Applications, as opposed
    /// to one run from a build folder.
    static func isInstalledApp(
        bundleURL: URL = Bundle.main.bundleURL,
        homeDirectory: URL = FileManager.default.homeDirectoryForCurrentUser
    ) -> Bool {
        let parent = bundleURL.standardizedFileURL.deletingLastPathComponent().path
        let applicationFolders = [
            "/Applications",
            homeDirectory.appendingPathComponent("Applications", isDirectory: true).standardizedFileURL.path
        ]
        return applicationFolders.contains(parent)
    }

    /// Deletes whichever of `directories` exist. Blocking file I/O: call it
    /// off the main thread.
    static func removeDirectories(_ directories: [URL], fileManager: FileManager = .default) {
        for directory in directories where fileManager.fileExists(atPath: directory.path) {
            do {
                try fileManager.removeItem(at: directory)
                logger.notice("Removed retired model folder \(directory.path, privacy: .public)")
            } catch {
                logger.error("Failed to remove retired model folder \(directory.path, privacy: .public): \(error.localizedDescription, privacy: .public)")
            }
        }
    }

    static var cohereTranscribeDirectory: URL {
        modelsDirectory.appendingPathComponent("CohereTranscribe", isDirectory: true)
    }

    /// App-managed Cohere Transcribe downloads, one folder per repository.
    static var cohereTranscribeNativeDirectory: URL {
        cohereTranscribeDirectory.appendingPathComponent("NativeMLX", isDirectory: true)
    }

    static var customSoundsDirectory: URL {
        applicationSupportDirectory.appendingPathComponent("CustomSounds", isDirectory: true)
    }

    static var dictionaryStoreURL: URL {
        applicationSupportDirectory.appendingPathComponent("dictionary.store")
    }

    static func createDirectoryIfNeeded(at directory: URL) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    }
}
