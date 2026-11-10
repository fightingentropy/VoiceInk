import Foundation
import AppKit
import UniformTypeIdentifiers
import SwiftData

struct DictionaryExportData: Codable {
    let version: String
    let wordReplacements: [String: String]
    let exportDate: Date
}

@MainActor
final class DictionaryImportExportService {
    static let shared = DictionaryImportExportService()

    private init() {}

    func exportDictionary(from context: ModelContext) {
        // Fetch word replacements from SwiftData
        var wordReplacements: [String: String] = [:]
        let replacementsDescriptor = FetchDescriptor<WordReplacement>()
        if let replacements = try? context.fetch(replacementsDescriptor) {
            // Use uniquingKeysWith to handle potential duplicates gracefully (keep first occurrence)
            wordReplacements = Dictionary(replacements.map { ($0.originalText, $0.replacementText) }, uniquingKeysWith: { first, _ in first })
        }

        let version = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "1.0.0"

        let exportData = DictionaryExportData(
            version: version,
            wordReplacements: wordReplacements,
            exportDate: Date()
        )

        let encoder = JSONEncoder()
        encoder.outputFormatting = .prettyPrinted
        encoder.dateEncodingStrategy = .iso8601

        do {
            let jsonData = try encoder.encode(exportData)

            let savePanel = NSSavePanel()
            savePanel.allowedContentTypes = [UTType.json]
            savePanel.nameFieldStringValue = "VoiceInk_Dictionary.json"
            savePanel.title = "Export Dictionary Data"
            savePanel.message = "Choose a location to save your word replacements."

            if savePanel.runModal() == .OK {
                if let url = savePanel.url {
                    do {
                        try jsonData.write(to: url)
                        self.showAlert(title: "Export Successful", message: "Dictionary data exported successfully to \(url.lastPathComponent).")
                    } catch {
                        self.showAlert(title: "Export Error", message: "Could not save dictionary data: \(error.localizedDescription)")
                    }
                }
            } else {
                self.showAlert(title: "Export Canceled", message: "Export operation was canceled.")
            }
        } catch {
            self.showAlert(title: "Export Error", message: "Could not encode dictionary data: \(error.localizedDescription)")
        }
    }

    func importDictionary(into context: ModelContext) {
        let openPanel = NSOpenPanel()
        openPanel.allowedContentTypes = [UTType.json]
        openPanel.canChooseFiles = true
        openPanel.canChooseDirectories = false
        openPanel.allowsMultipleSelection = false
        openPanel.title = "Import Dictionary Data"
        openPanel.message = "Choose a dictionary file to import. New items will be added, existing items will be kept."

        if openPanel.runModal() == .OK {
            guard let url = openPanel.url else {
                self.showAlert(title: "Import Error", message: "Could not get the file URL.")
                return
            }

            do {
                let jsonData = try Data(contentsOf: url)
                let decoder = JSONDecoder()
                decoder.dateDecodingStrategy = .iso8601
                let importedData = try decoder.decode(DictionaryExportData.self, from: jsonData)

                // Fetch existing word replacements from SwiftData
                let replacementsDescriptor = FetchDescriptor<WordReplacement>()
                let existingReplacements = (try? context.fetch(replacementsDescriptor)) ?? []
                let plan = Self.importPlan(
                    existingKeys: existingReplacements.map(\.originalText),
                    imported: importedData.wordReplacements
                )
                for entry in plan.entries {
                    context.insert(WordReplacement(originalText: entry.originalText, replacementText: entry.replacementText))
                }
                let addedCount = plan.entries.count
                let skippedCount = plan.skippedCount

                // Save all changes
                try context.save()

                var message = "Dictionary data imported successfully from \(url.lastPathComponent).\n\n"
                message += "Word Replacements: \(addedCount) added, \(skippedCount) skipped because they already exist"

                self.showAlert(title: "Import Successful", message: message)

            } catch {
                // Rollback any unsaved changes to maintain consistency
                context.rollback()
                self.showAlert(title: "Import Error", message: "Error importing dictionary data: \(error.localizedDescription). The file might be corrupted or not in the correct format.")
            }
        } else {
            self.showAlert(title: "Import Canceled", message: "Import operation was canceled.")
        }
    }

    /// Existing items win: imported tokens that already exist (case-insensitively), in the
    /// current dictionary or an earlier imported entry, are dropped; an entry left with no
    /// tokens is skipped. Nothing existing is edited or deleted.
    nonisolated static func importPlan(
        existingKeys: [String],
        imported: [String: String]
    ) -> (entries: [(originalText: String, replacementText: String)], skippedCount: Int) {
        var taken = Set(existingKeys.flatMap(extractWords(from:)).map { $0.lowercased() })
        var entries: [(originalText: String, replacementText: String)] = []
        var skipped = 0

        for (importedKey, replacement) in imported.sorted(by: { $0.key < $1.key }) {
            var kept: [String] = []
            for word in extractWords(from: importedKey) where !taken.contains(word.lowercased()) {
                taken.insert(word.lowercased())
                kept.append(word)
            }
            if kept.isEmpty {
                skipped += 1
            } else {
                entries.append((kept.joined(separator: ", "), replacement))
            }
        }
        return (entries, skipped)
    }

    nonisolated static func extractWords(from key: String) -> [String] {
        return key
            .split(separator: ",")
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
    }

    private func showAlert(title: String, message: String) {
        let alert = NSAlert()
        alert.messageText = title
        alert.informativeText = message
        alert.alertStyle = .informational
        alert.addButton(withTitle: "OK")
        alert.runModal()
    }
}
