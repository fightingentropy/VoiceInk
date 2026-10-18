import Foundation

enum AppStoragePaths {
    private static let appSupportFolderName = "com.fightingentropy.VoiceInk"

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

    /// Model folders left by engines that were removed from the app.
    static var retiredModelDirectories: [URL] {
        ["WhisperKit", "Voxtral"].map { modelsDirectory.appendingPathComponent($0, isDirectory: true) }
    }

    static var cohereTranscribeDirectory: URL {
        modelsDirectory.appendingPathComponent("CohereTranscribe", isDirectory: true)
    }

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
