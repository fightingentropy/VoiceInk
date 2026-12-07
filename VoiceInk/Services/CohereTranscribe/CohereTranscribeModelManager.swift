import Foundation
import os

/// Downloads, locates and deletes the app-managed Cohere Transcribe 2 models.
/// Download state is keyed by model reference (a pinned repository ID).
@MainActor
final class CohereTranscribeModelManager: ObservableObject {
    static let shared = CohereTranscribeModelManager()

    enum DownloadState: Equatable {
        case idle
        case downloading
        case completed
        case failed(String)

        var errorMessage: String? {
            if case .failed(let message) = self {
                return message
            }
            return nil
        }
    }

    @Published private(set) var downloadStates: [String: DownloadState] = [:]
    /// Fractional progress (0.0-1.0) of the single file currently being
    /// fetched. Reset to 0 at the start of each file so large shards don't
    /// appear to jump backwards when smaller siblings finish.
    @Published private(set) var downloadProgress: [String: Double] = [:]

    private let logger = Logger(subsystem: "com.fightingentropy.voiceink", category: "CohereTranscribeModelManager")
    private let urlSession = URLSession(configuration: .default)

    private init() {}

    func availability(for modelReference: String) -> CohereTranscribeModelLocator.Availability {
        CohereTranscribeModelLocator.availability(for: modelReference)
    }

    func isModelDownloaded(for modelReference: String) -> Bool {
        switch availability(for: modelReference) {
        case .appManaged, .externalLocalPath:
            return true
        case .missing:
            return false
        }
    }

    func downloadState(for modelReference: String) -> DownloadState {
        if isModelDownloaded(for: modelReference) {
            return .completed
        }

        return downloadStates[modelReference] ?? .idle
    }

    var hasActiveDownloads: Bool {
        downloadStates.values.contains(.downloading)
    }

    func downloadModelIfNeeded(_ modelReference: String) async {
        guard downloadState(for: modelReference) != .downloading else { return }

        switch availability(for: modelReference) {
        case .appManaged, .externalLocalPath:
            downloadStates[modelReference] = .completed
            postAvailabilityDidChange()
            return
        case .missing:
            break
        }

        guard let repositoryID = CohereTranscribeModelLocator.repositoryID(from: modelReference) else {
            downloadStates[modelReference] = .failed("Only Hugging Face repository IDs can be downloaded automatically.")
            return
        }

        let terminationReason = "Downloading Cohere Transcribe model \(modelReference)"
        ProcessInfo.processInfo.disableAutomaticTermination(terminationReason)
        ProcessInfo.processInfo.disableSuddenTermination()
        defer {
            ProcessInfo.processInfo.enableSuddenTermination()
            ProcessInfo.processInfo.enableAutomaticTermination(terminationReason)
        }

        downloadStates[modelReference] = .downloading
        downloadProgress[modelReference] = 0

        do {
            _ = try await materializeRepository(repositoryID, progressKey: modelReference)
            downloadStates[modelReference] = .completed
            downloadProgress[modelReference] = 1
            postAvailabilityDidChange()
        } catch {
            let message = error.localizedDescription
            logger.error("Cohere Transcribe download of \(modelReference, privacy: .public) failed: \(message, privacy: .public)")
            downloadStates[modelReference] = .failed(message)
            downloadProgress[modelReference] = nil
        }
    }

    /// The folder of an already downloaded model. Downloads go through
    /// ``downloadModelIfNeeded(_:)``.
    func preparedModelDirectory(for modelReference: String) async throws -> URL {
        switch availability(for: modelReference) {
        case .appManaged(let url), .externalLocalPath(let url):
            return url
        case .missing:
            throw CohereTranscribeModelError.missingModelAssets
        }
    }

    func deleteManagedAssets(for modelReference: String) async {
        await CohereTranscribe2Runtime.shared.releaseModel(modelReference)

        do {
            if case .appManaged(let directoryURL) = availability(for: modelReference),
               FileManager.default.fileExists(atPath: directoryURL.path) {
                try FileManager.default.removeItem(at: directoryURL)
            }

            downloadStates[modelReference] = .idle
            postAvailabilityDidChange()
        } catch {
            logger.error("Failed to delete Cohere Transcribe model \(modelReference, privacy: .public): \(error.localizedDescription, privacy: .public)")
        }
    }

    private func materializeRepository(_ repositoryID: String, progressKey: String? = nil) async throws -> URL {
        let destinationDirectory = CohereTranscribeModelLocator.appManagedModelDirectory(for: repositoryID)
        if CohereTranscribeModelLocator.isModelDirectoryComplete(destinationDirectory) {
            return destinationDirectory
        }

        return try await downloadRepository(repositoryID, progressKey: progressKey)
    }

    private func downloadRepository(_ repositoryID: String, progressKey: String? = nil) async throws -> URL {
        let fileManager = FileManager.default
        let destinationDirectory = CohereTranscribeModelLocator.appManagedModelDirectory(for: repositoryID)
        let temporaryDirectory = destinationDirectory.appendingPathExtension("download")

        try AppStoragePaths.createDirectoryIfNeeded(at: AppStoragePaths.cohereTranscribeNativeDirectory)
        if fileManager.fileExists(atPath: temporaryDirectory.path) {
            try fileManager.removeItem(at: temporaryDirectory)
        }
        try fileManager.createDirectory(at: temporaryDirectory, withIntermediateDirectories: true)

        do {
            try await downloadRequiredFiles(for: repositoryID, into: temporaryDirectory, progressKey: progressKey)
            if fileManager.fileExists(atPath: destinationDirectory.path) {
                try fileManager.removeItem(at: destinationDirectory)
            }
            try fileManager.moveItem(at: temporaryDirectory, to: destinationDirectory)
            return destinationDirectory
        } catch {
            try? fileManager.removeItem(at: temporaryDirectory)
            throw error
        }
    }

    /// Downloads always use a pinned commit, so a repository update can never
    /// change the weights a user runs without an app release.
    private func downloadRequiredFiles(for repositoryID: String, into directory: URL, progressKey: String? = nil) async throws {
        guard let revision = LocalCohereTranscribe2Configuration.revision(for: repositoryID) else {
            throw CohereTranscribeModelError.invalidRepository
        }

        for filename in CohereTranscribeModelLocator.requiredFiles {
            try await downloadFile(
                named: filename, from: repositoryID, revision: revision, into: directory, progressKey: progressKey
            )
        }
    }

    @discardableResult
    private func downloadFile(
        named filename: String,
        from repositoryID: String,
        revision: String,
        into directory: URL,
        progressKey: String? = nil
    ) async throws -> URL {
        let destinationURL = directory.appendingPathComponent(filename)
        if FileManager.default.fileExists(atPath: destinationURL.path) {
            return destinationURL
        }

        guard let remoteURL = URL(string: "https://huggingface.co/\(repositoryID)/resolve/\(revision)/\(filename)") else {
            throw CohereTranscribeModelError.invalidRepository
        }

        var request = URLRequest(url: remoteURL)
        request.timeoutInterval = 600
        request.cachePolicy = .reloadIgnoringLocalAndRemoteCacheData

        // Reset per-file progress so large files don't inherit a completed
        // fraction from a smaller sibling that just finished.
        if let progressKey {
            await MainActor.run { self.downloadProgress[progressKey] = 0 }
        }

        let (temporaryURL, response) = try await downloadWithProgress(
            request: request,
            progressKey: progressKey
        )
        try Self.finalizeDownload(
            temporaryURL: temporaryURL,
            response: response,
            filename: filename,
            destinationURL: destinationURL
        )
        return destinationURL
    }

    /// Moves a finished download into place if the server answered 2xx. The
    /// temporary file is removed on every other path so error bodies and
    /// failed moves don't pile up in the temporary directory.
    nonisolated static func finalizeDownload(
        temporaryURL: URL,
        response: URLResponse,
        filename: String,
        destinationURL: URL
    ) throws {
        do {
            guard let httpResponse = response as? HTTPURLResponse else {
                throw CohereTranscribeModelError.invalidResponse
            }

            guard (200...299).contains(httpResponse.statusCode) else {
                if httpResponse.statusCode == 404 {
                    throw CohereTranscribeModelError.fileNotFound(filename)
                }
                throw CohereTranscribeModelError.httpError(httpResponse.statusCode)
            }

            try FileManager.default.moveItem(at: temporaryURL, to: destinationURL)
        } catch {
            try? FileManager.default.removeItem(at: temporaryURL)
            throw error
        }
    }

    /// `URLSession.download(for:delegate:)` doesn't reliably deliver
    /// URLSessionDownloadDelegate.didWriteData on a per-task delegate, so we
    /// drive progress through Progress KVO on the task itself instead.
    private func downloadWithProgress(
        request: URLRequest,
        progressKey: String?
    ) async throws -> (URL, URLResponse) {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<(URL, URLResponse), Error>) in
            let progressObservation = CohereDownloadProgressObservation()
            let task = urlSession.downloadTask(with: request) { tempURL, response, error in
                progressObservation.invalidate()
                if let error {
                    continuation.resume(throwing: error)
                    return
                }
                guard let tempURL, let response else {
                    continuation.resume(throwing: CohereTranscribeModelError.invalidResponse)
                    return
                }
                // The completion handler deletes tempURL on return, so move
                // it somewhere stable before the caller gets a chance to act.
                let stableURL = URL(fileURLWithPath: NSTemporaryDirectory())
                    .appendingPathComponent("voiceink-cohere-" + UUID().uuidString)
                do {
                    try FileManager.default.moveItem(at: tempURL, to: stableURL)
                    continuation.resume(returning: (stableURL, response))
                } catch {
                    continuation.resume(throwing: error)
                }
            }

            if let progressKey {
                progressObservation.store(
                    task.progress.observe(\.fractionCompleted, options: [.new]) { progress, _ in
                        let fraction = progress.fractionCompleted
                        Task { @MainActor in
                            CohereTranscribeModelManager.shared.downloadProgress[progressKey] = max(0, min(1, fraction))
                        }
                    }
                )
            }

            task.resume()
        }
    }

    private func postAvailabilityDidChange() {
        NotificationCenter.default.post(name: .cohereTranscribeAvailabilityDidChange, object: nil)
        NotificationCenter.default.post(name: .AppSettingsDidChange, object: nil)
    }
}

private final class CohereDownloadProgressObservation: @unchecked Sendable {
    private let lock = NSLock()
    private var observation: NSKeyValueObservation?

    func store(_ observation: NSKeyValueObservation) {
        lock.withLock {
            self.observation = observation
        }
    }

    func invalidate() {
        let observation = lock.withLock {
            let observation = self.observation
            self.observation = nil
            return observation
        }
        observation?.invalidate()
    }

    deinit {
        invalidate()
    }
}

enum CohereTranscribeModelError: LocalizedError, Equatable {
    case invalidRepository
    case invalidResponse
    case httpError(Int)
    case fileNotFound(String)
    case missingModelAssets

    var errorDescription: String? {
        switch self {
        case .invalidRepository:
            return "This Cohere Transcribe repository is not one the app can download."
        case .invalidResponse:
            return "The Cohere Transcribe download server returned an invalid response."
        case .httpError(let statusCode):
            return "The Cohere Transcribe download failed with HTTP \(statusCode)."
        case .fileNotFound(let filename):
            return "The Cohere Transcribe file \(filename) was not found."
        case .missingModelAssets:
            return "This Cohere Transcribe model has not been downloaded yet."
        }
    }
}
