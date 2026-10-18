import Foundation
import os

struct TranscriptionOutputFilter {
    private static let logger = Logger(subsystem: "com.fightingentropy.voiceink", category: "TranscriptionOutputFilter")

    // Compiled once: this runs on every dictation before paste.
    private static let tagBlockRegex = try? NSRegularExpression(
        pattern: #"<([A-Za-z][A-Za-z0-9:_-]*)[^>]*>[\s\S]*?</\1>"#
    )

    private static let hallucinationRegexes = [
        #"\[.*?\]"#,     // []
        #"\(.*?\)"#,     // ()
        #"\{.*?\}"#      // {}
    ].compactMap { try? NSRegularExpression(pattern: $0) }

    private static let repeatedWhitespaceRegex = try? NSRegularExpression(pattern: #"\s{2,}"#)

    static func filter(_ text: String) -> String {
        var filteredText = text

        // Remove <TAG>...</TAG> blocks
        filteredText = replacingMatches(of: tagBlockRegex, in: filteredText, with: "")

        // Remove bracketed hallucinations
        for regex in hallucinationRegexes {
            filteredText = replacingMatches(of: regex, in: filteredText, with: "")
        }

        // Remove filler words (if enabled)
        if FillerWordManager.shared.isEnabled {
            filteredText = replacingMatches(of: FillerWordManager.shared.fillerWordsRegex, in: filteredText, with: "")
        }

        // Clean whitespace
        filteredText = replacingMatches(of: repeatedWhitespaceRegex, in: filteredText, with: " ")
        filteredText = filteredText.trimmingCharacters(in: .whitespacesAndNewlines)

        // Log results
        if filteredText != text {
            logger.notice("📝 Output filter modified the transcript")
        } else {
            logger.notice("📝 Output filter left the transcript unchanged")
        }

        return filteredText
    }

    private static func replacingMatches(of regex: NSRegularExpression?, in text: String, with template: String) -> String {
        guard let regex else { return text }
        let range = NSRange(text.startIndex..., in: text)
        return regex.stringByReplacingMatches(in: text, options: [], range: range, withTemplate: template)
    }
}
