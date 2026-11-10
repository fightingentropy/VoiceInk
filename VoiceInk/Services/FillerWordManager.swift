import Foundation

final class FillerWordManager: ObservableObject, @unchecked Sendable {
    static let shared = FillerWordManager()

    static let defaultFillerWords = [
        // "mm" (millimetres), "ha" (hectares, laughter) and "ah" are real words and units
        // in ordinary dictation, so they are not removed by default.
        "uh", "um", "uhm", "umm", "uhh", "uhhh", "eh",
        "hmm", "hm", "mmm", "mh", "ehh"
    ]

    private let fillerWordsKey = "FillerWords"
    private let removeFillerWordsKey = "RemoveFillerWords"

    @Published var fillerWords: [String] {
        didSet {
            UserDefaults.standard.set(fillerWords, forKey: fillerWordsKey)
            fillerWordsRegex = Self.makeFillerWordsRegex(for: fillerWords)
        }
    }

    /// Matches every filler word in one case-insensitive pass. Rebuilt only
    /// when the list changes, rather than compiling a regex per word per dictation.
    private(set) var fillerWordsRegex: NSRegularExpression?

    var isEnabled: Bool {
        UserDefaults.standard.bool(forKey: removeFillerWordsKey)
    }

    private init() {
        if let saved = UserDefaults.standard.stringArray(forKey: fillerWordsKey) {
            self.fillerWords = saved
        } else {
            self.fillerWords = Self.defaultFillerWords
        }
        fillerWordsRegex = Self.makeFillerWordsRegex(for: fillerWords)
    }

    static func makeFillerWordsRegex(for words: [String]) -> NSRegularExpression? {
        // Longest first so multi-word entries win over their prefixes.
        let alternatives = words
            .filter { !$0.isEmpty }
            .sorted { $0.count > $1.count }
            .map(NSRegularExpression.escapedPattern(for:))
        guard !alternatives.isEmpty else { return nil }

        return try? NSRegularExpression(
            pattern: "\\b(?:\(alternatives.joined(separator: "|")))\\b[,.]?",
            options: .caseInsensitive
        )
    }

    func addWord(_ word: String) -> Bool {
        let normalized = word.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !normalized.isEmpty else { return false }
        guard !fillerWords.contains(where: { $0.lowercased() == normalized }) else { return false }
        fillerWords.append(normalized)
        return true
    }

    func removeWord(_ word: String) {
        fillerWords.removeAll { $0.lowercased() == word.lowercased() }
    }

}
