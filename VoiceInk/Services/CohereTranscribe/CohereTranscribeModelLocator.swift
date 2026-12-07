import Foundation

/// Finds Cohere Transcribe 2 model files: app-managed downloads of the pinned
/// repositories, or a model directory given by absolute path.
enum CohereTranscribeModelLocator {
    enum Availability: Equatable {
        case appManaged(URL)
        case externalLocalPath(URL)
        case missing
    }

    /// Files a model directory needs before it can be loaded. They are also
    /// the files a download fetches, so their presence marks a finished one.
    static let requiredFiles = [
        "config.json",
        "processor_config.json",
        "generation_config.json",
        "tokenizer.json",
        "model.safetensors"
    ]

    /// `modelReference` is a pinned Hugging Face repository ID or an absolute
    /// path to a model directory.
    static func availability(for modelReference: String) -> Availability {
        let trimmed = modelReference.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return .missing }

        if trimmed.hasPrefix("/") {
            let localURL = URL(fileURLWithPath: trimmed, isDirectory: true)
            return isModelDirectoryComplete(localURL) ? .externalLocalPath(localURL) : .missing
        }

        guard let repositoryID = repositoryID(from: trimmed) else {
            return .missing
        }

        let managedDirectory = appManagedModelDirectory(for: repositoryID)
        return isModelDirectoryComplete(managedDirectory) ? .appManaged(managedDirectory) : .missing
    }

    static func repositoryID(from modelReference: String) -> String? {
        let trimmed = modelReference.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.contains("/"), !trimmed.contains("://"), !trimmed.hasPrefix("/") else {
            return nil
        }
        return trimmed
    }

    static func appManagedModelDirectory(for repositoryID: String) -> URL {
        AppStoragePaths.cohereTranscribeNativeDirectory
            .appendingPathComponent(repositoryID.replacingOccurrences(of: "/", with: "--"), isDirectory: true)
    }

    static func isModelDirectoryComplete(_ directory: URL) -> Bool {
        requiredFiles.allSatisfy { filename in
            FileManager.default.fileExists(atPath: directory.appendingPathComponent(filename).path)
        }
    }
}
