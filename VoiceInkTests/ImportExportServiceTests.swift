import Foundation
import Testing
@testable import VoiceInk

struct ImportExportServiceTests {
    @Test
    func duplicateWordReplacementOriginalsDoNotTrapAndKeepTheFirst() {
        let result = ImportExportService.wordReplacementDictionary(from: [
            ("teh", "the"),
            ("btw", "by the way"),
            ("teh", "tea"),
        ])
        #expect(result == ["teh": "the", "btw": "by the way"])
    }
}

struct DictionaryImportPlanTests {
    @Test
    func importKeepsExistingEntriesAndDropsConflictingTokens() {
        let plan = DictionaryImportExportService.importPlan(
            existingKeys: ["teh, hte", "btw"],
            imported: ["TEH": "thee", "foo, btw": "bar", "new": "fresh"]
        )
        let entries = Dictionary(uniqueKeysWithValues: plan.entries.map { ($0.originalText, $0.replacementText) })
        #expect(entries == ["foo": "bar", "new": "fresh"])
        #expect(plan.skippedCount == 1)
    }
}

struct WordReplacementSortingTests {
    private let items = [
        WordReplacement(originalText: "banana", replacementText: "Zed"),
        WordReplacement(originalText: "Apple", replacementText: "yak"),
        WordReplacement(originalText: "cherry", replacementText: "Xray"),
    ]

    @Test
    func sortsEachModeCaseInsensitively() {
        func originals(_ mode: SortMode) -> [String] {
            WordReplacementSorting.sorted(items, by: mode).map(\.originalText)
        }
        #expect(originals(.originalAsc) == ["Apple", "banana", "cherry"])
        #expect(originals(.originalDesc) == ["cherry", "banana", "Apple"])
        #expect(originals(.replacementAsc) == ["cherry", "Apple", "banana"])
        #expect(originals(.replacementDesc) == ["banana", "Apple", "cherry"])
    }
}

struct AccessibilityTrustWatcherTests {
    @Test
    func givesUpAfterTheTimeoutWhenAccessIsNeverGranted() async {
        let granted = await AccessibilityTrustWatcher.waitUntilTrusted(
            isTrusted: { false }, interval: .milliseconds(5), timeout: .milliseconds(50))
        #expect(!granted)
    }

    @Test
    func stopsWhenCancelledEvenIfAccessIsLaterGranted() async {
        let task = Task {
            await AccessibilityTrustWatcher.waitUntilTrusted(
                isTrusted: { false }, interval: .milliseconds(5), timeout: .seconds(60))
        }
        task.cancel()
        #expect(await task.value == false)
    }

    @Test
    func reportsGrantOnceTrusted() async {
        let granted = await AccessibilityTrustWatcher.waitUntilTrusted(
            isTrusted: { true }, interval: .milliseconds(5), timeout: .seconds(1))
        #expect(granted)
    }
}

struct LocalCodesigningScriptTests {
    private func script() throws -> String {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        return try String(contentsOf: root.appendingPathComponent("scripts/create_local_codesigning_identity.sh"), encoding: .utf8)
    }

    @Test
    func signingKeyIsLimitedToCodesignAndTrustToCodeSigning() throws {
        let text = try script()
        let lines = text.split(separator: "\n").map { $0.trimmingCharacters(in: .whitespaces) }
        #expect(!lines.contains("-A \\"))
        #expect(lines.contains("-T /usr/bin/codesign \\"))
        #expect(!lines.contains("-d \\"))
        #expect(lines.contains("-p codeSign \\"))
        #expect(!text.contains("voiceink-local"))
    }
}
