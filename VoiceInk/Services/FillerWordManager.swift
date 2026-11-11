import Foundation

final class FillerWordManager: ObservableObject, @unchecked Sendable {
    static let shared = FillerWordManager()

    static let defaultFillerWords = [
        // "mm" (millimetres), "ha" (hectares, laughter) and "ah" are real words and units
        // in ordinary dictation, so they are not removed by default.
        "uh", "um", "uhm", "umm", "uhh", "uhhh", "eh",
        "hmm", "hm", "mmm", "mh", "ehh"
    ]

    private static let legacyCleanupKey = "FillerWordsLegacyDefaultsRemoved"
    private static let legacyDefaultWords: Set<String> = ["mm", "ha", "ah"]

    private let defaults: UserDefaults
    private let fillerWordsKey = "FillerWords"
    private let removeFillerWordsKey = "RemoveFillerWords"

    @Published var fillerWords: [String] {
        didSet {
            defaults.set(fillerWords, forKey: fillerWordsKey)
            fillerWordsRegex = Self.makeFillerWordsRegex(for: fillerWords)
        }
    }

    /// Matches every filler word in one case-insensitive pass. Rebuilt only
    /// when the list changes, rather than compiling a regex per word per dictation.
    private(set) var fillerWordsRegex: NSRegularExpression?

    var isEnabled: Bool {
        defaults.bool(forKey: removeFillerWordsKey)
    }

    init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
        if let saved = Self.savedWordsAfterLegacyCleanup(in: defaults, key: fillerWordsKey) {
            self.fillerWords = saved
        } else {
            self.fillerWords = Self.defaultFillerWords
        }
        fillerWordsRegex = Self.makeFillerWordsRegex(for: fillerWords)
    }

    /// One-time cleanup: lists saved before "mm", "ha" and "ah" left the defaults still contain them.
    /// Drops them once, then records that so a later deliberate re-add is kept.
    static func savedWordsAfterLegacyCleanup(in defaults: UserDefaults, key: String) -> [String]? {
        guard !defaults.bool(forKey: legacyCleanupKey) else { return defaults.stringArray(forKey: key) }
        // Record the check even when no list is saved yet, so words added later are never mistaken for legacy defaults.
        defaults.set(true, forKey: legacyCleanupKey)
        guard let saved = defaults.stringArray(forKey: key) else { return nil }
        let cleaned = saved.filter { !legacyDefaultWords.contains($0.lowercased()) }
        defaults.set(cleaned, forKey: key)
        return cleaned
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
