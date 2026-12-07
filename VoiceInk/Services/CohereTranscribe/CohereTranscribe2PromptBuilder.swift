import Foundation

/// Decoder prompt for Cohere Transcribe 2:
/// `▁<|startofcontext|><|startoftranscript|><|pnc|><|{mode}|><|{language}|>`.
enum CohereTranscribe2PromptBuilder {
    static let startOfContextToken = "<|startofcontext|>"
    static let startOfTranscriptToken = "<|startoftranscript|>"
    static let punctuationToken = "<|pnc|>"
    static let noSpeechToken = "<|nospeech|>"
    static let unknownLanguageToken = "<|unklang|>"
    /// Requests automatic language detection.
    static let automaticLanguage = "auto"

    static let defaultSupportedLanguages = [
        "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"
    ]

    private static let noSpaceLanguages: Set<String> = ["ja", "zh"]

    /// The language slot to use: a supported language code, or
    /// ``automaticLanguage`` for `auto` and anything the model doesn't support.
    static func resolvedLanguage(_ language: String, supportedLanguages: [String]) -> String {
        let normalized = language.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return supportedLanguages.contains(normalized) ? normalized : automaticLanguage
    }

    static func languageToken(for resolvedLanguage: String) -> String {
        resolvedLanguage == automaticLanguage ? unknownLanguageToken : "<|\(resolvedLanguage)|>"
    }

    /// The prompt's special tokens, in order, after the decoder start token.
    static func promptTokens(resolvedLanguage: String, transcriptMode: CohereTranscribe2TranscriptMode) -> [String] {
        [
            startOfContextToken,
            startOfTranscriptToken,
            punctuationToken,
            "<|\(transcriptMode.rawValue)|>",
            languageToken(for: resolvedLanguage)
        ]
    }

    /// The decoder start token followed by the prompt's special tokens.
    static func promptTokenIDs(
        resolvedLanguage: String,
        transcriptMode: CohereTranscribe2TranscriptMode,
        decoderStartTokenID: Int,
        tokenizer: CohereTranscribe2Tokenizer
    ) throws -> [Int] {
        let tokens = promptTokens(resolvedLanguage: resolvedLanguage, transcriptMode: transcriptMode)
        return try [decoderStartTokenID] + tokens.map { try tokenizer.requiredTokenID(for: $0) }
    }

    /// Chinese and Japanese chunk transcripts are joined without a space.
    /// Under automatic detection the model doesn't report the language, so
    /// the script of the text decides.
    static func chunkSeparator(resolvedLanguage: String, transcripts: [String]) -> String {
        if noSpaceLanguages.contains(resolvedLanguage) {
            return ""
        }
        if resolvedLanguage == automaticLanguage, isMostlyChineseOrJapanese(transcripts.joined()) {
            return ""
        }
        return " "
    }

    /// True when most letters are CJK ideographs or kana.
    static func isMostlyChineseOrJapanese(_ text: String) -> Bool {
        var letterCount = 0
        var chineseOrJapaneseCount = 0
        for scalar in text.unicodeScalars where scalar.properties.generalCategory.isLetter {
            letterCount += 1
            if isChineseOrJapanese(scalar.value) {
                chineseOrJapaneseCount += 1
            }
        }
        return 2 * chineseOrJapaneseCount > letterCount
    }

    private static func isChineseOrJapanese(_ codePoint: UInt32) -> Bool {
        switch codePoint {
        case 0x4E00 ... 0x9FFF, 0x3400 ... 0x4DBF, 0x20000 ... 0x2A6DF, 0x2A700 ... 0x2B73F,
             0x2B740 ... 0x2B81F, 0x2B820 ... 0x2CEAF, 0xF900 ... 0xFAFF, 0x2F800 ... 0x2FA1F,
             0x3040 ... 0x30FF, 0x31F0 ... 0x31FF, 0xFF66 ... 0xFF9F:
            return true
        default:
            return false
        }
    }
}

private extension Unicode.GeneralCategory {
    var isLetter: Bool {
        switch self {
        case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter:
            return true
        default:
            return false
        }
    }
}
