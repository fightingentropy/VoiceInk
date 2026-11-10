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
