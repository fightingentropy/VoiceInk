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
