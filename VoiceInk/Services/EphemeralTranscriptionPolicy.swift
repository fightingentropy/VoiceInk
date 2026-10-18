import Foundation

enum EphemeralTranscriptionPolicy {
    @discardableResult
    static func discardRecordings(
        referencedBy urls: inout Set<URL>,
        fileManager: FileManager = .default
    ) -> Bool {
        guard !urls.isEmpty else {
            return false
        }

        var discardedEveryRecording = true
        for recordingURL in Array(urls) {
            let discarded = discardRecording(at: recordingURL, fileManager: fileManager)
            if discarded || !fileManager.fileExists(atPath: recordingURL.path) {
                urls.remove(recordingURL)
            } else {
                discardedEveryRecording = false
            }
        }
        return discardedEveryRecording
    }

    @discardableResult
    static func discardRecording(
        referencedBy url: inout URL?,
        fileManager: FileManager = .default
    ) -> Bool {
        guard let recordingURL = url else {
            return false
        }

        let discarded = discardRecording(at: recordingURL, fileManager: fileManager)
        if discarded || !fileManager.fileExists(atPath: recordingURL.path) {
            url = nil
        }
        return discarded
    }

    /// Deletes recordings left behind by a crash or force-quit. Files modified
    /// after `cutoff` are kept, because another running copy of the app (such
    /// as the test host) shares this directory and may be recording into it.
    @discardableResult
    static func discardStrayRecordings(
        in directory: URL,
        modifiedBefore cutoff: Date = Date().addingTimeInterval(-60),
        fileManager: FileManager = .default
    ) -> Int {
        let recordingURLs = (try? fileManager.contentsOfDirectory(
            at: directory,
            includingPropertiesForKeys: [.contentModificationDateKey]
        )) ?? []
        return recordingURLs.filter { recordingURL in
            let modificationDate = try? recordingURL.resourceValues(forKeys: [.contentModificationDateKey])
                .contentModificationDate
            guard let modificationDate, modificationDate < cutoff else {
                return false
            }
            return discardRecording(at: recordingURL, fileManager: fileManager)
        }.count
    }

    @discardableResult
    static func discardRecording(
        at url: URL,
        fileManager: FileManager = .default
    ) -> Bool {
        guard fileManager.fileExists(atPath: url.path) else {
            return false
        }

        do {
            try fileManager.removeItem(at: url)
            return true
        } catch {
            return false
        }
    }
}
