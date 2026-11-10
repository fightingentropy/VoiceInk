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
