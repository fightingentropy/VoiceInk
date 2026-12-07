import Foundation
 
 enum PredefinedModels {
    static func getLanguageDictionary(isMultilingual: Bool, provider: ModelProvider) -> [String: String] {
        if !isMultilingual {
            return ["en": "English"]
        } else {
            if provider == .cohereTranscribe {
                return cohereTranscribeLanguages
            }
            if provider == .xAI {
                return xAILanguages
            }
            if provider == .claudeCode {
                return claudeCodeLanguages
            }
            return allLanguages
        }
    }
    
    /// The 14 languages Cohere Transcribe 2 transcribes, plus detection.
    static let cohereTranscribeLanguages = [
        "auto": "Auto-detect",
        "ar": "Arabic",
        "de": "German",
        "el": "Greek",
        "en": "English",
        "es": "Spanish",
        "fr": "French",
        "it": "Italian",
        "ja": "Japanese",
        "ko": "Korean",
        "nl": "Dutch",
        "pl": "Polish",
        "pt": "Portuguese",
        "vi": "Vietnamese",
        "zh": "Chinese"
    ]

    static let claudeCodeLanguages = [
        "cs": "Czech",
        "da": "Danish",
        "de": "German",
        "el": "Greek",
        "en": "English",
        "es": "Spanish",
        "fr": "French",
        "hi": "Hindi",
        "id": "Indonesian",
        "it": "Italian",
        "ja": "Japanese",
        "ko": "Korean",
        "nl": "Dutch",
        "no": "Norwegian",
        "pl": "Polish",
        "pt": "Portuguese",
        "ru": "Russian",
        "sv": "Swedish",
        "tr": "Turkish",
        "uk": "Ukrainian"
    ]

    static let xAILanguages = [
        "ar": "Arabic",
        "cs": "Czech",
        "da": "Danish",
        "de": "German",
        "en": "English",
        "es": "Spanish",
        "fa": "Persian",
        "fil": "Filipino",
        "fr": "French",
        "hi": "Hindi",
        "id": "Indonesian",
        "it": "Italian",
        "ja": "Japanese",
        "ko": "Korean",
        "mk": "Macedonian",
        "ms": "Malay",
        "nl": "Dutch",
        "pl": "Polish",
        "pt": "Portuguese",
        "ro": "Romanian",
        "ru": "Russian",
        "sv": "Swedish",
        "th": "Thai",
        "tr": "Turkish",
        "vi": "Vietnamese"
    ]
    
    static let cohereTranscribe2ModelName = "cohere-transcribe-2-local"
    static let cohereTranscribe2NanoModelName = "cohere-transcribe-2-nano-local"
    /// The local model new installs and migrated selections use.
    static let defaultLocalModelName = cohereTranscribe2ModelName

    static let models: [any TranscriptionModel] = [
        LocalCohereTranscribeModel(
            name: cohereTranscribe2ModelName,
            displayName: "Cohere Transcribe 2",
            repositoryID: LocalCohereTranscribe2Configuration.standardRepository,
            size: "2.6 GB",
            description: "The most accurate local model, running privately on Apple Silicon with MLX. Rarely inserts text when nothing was said.",
            speed: 0.94,
            accuracy: 0.99,
            workload: .heavy,
            isMultilingualModel: true,
            supportedLanguages: getLanguageDictionary(isMultilingual: true, provider: .cohereTranscribe)
        ),
        LocalCohereTranscribeModel(
            name: cohereTranscribe2NanoModelName,
            displayName: "Cohere Transcribe 2 Nano",
            repositoryID: LocalCohereTranscribe2Configuration.nanoRepository,
            size: "0.6 GB",
            description: "About three times faster than Cohere Transcribe 2 with under a third of the memory, for slightly lower accuracy. Runs privately on Apple Silicon.",
            speed: 0.99,
            accuracy: 0.96,
            workload: .moderate,
            isMultilingualModel: true,
            supportedLanguages: getLanguageDictionary(isMultilingual: true, provider: .cohereTranscribe)
        ),
        // Cloud Models
       CloudModel(
           name: "gpt-live-transcribe",
           displayName: "GPT Live Transcribe (OpenAI)",
           description: "OpenAI's fastest current speech-to-text model, streamed live with minimal transcription delay.",
           provider: .openAI,
           speed: 1.0,
           accuracy: 0.98,
           isMultilingual: true,
           supportedLanguages: getLanguageDictionary(isMultilingual: true, provider: .openAI)
       ),
       CloudModel(
           name: "xai-stt",
           displayName: "xAI Speech-to-Text",
           description: "xAI's cloud speech-to-text provider with realtime streaming and file transcription fallback.",
           provider: .xAI,
           speed: 0.98,
           accuracy: 0.98,
           isMultilingual: true,
           supportedLanguages: getLanguageDictionary(isMultilingual: true, provider: .xAI)
       ),
       // Coding-harness models: reuse the sign-in of Claude Code or Codex.
       CloudModel(
           name: "claude-code-voice",
           displayName: "Claude Code Voice",
           description: "The speech-to-text behind Claude Code's /voice, streamed live with your Claude Code sign-in. No API key needed.",
           provider: .claudeCode,
           speed: 0.98,
           accuracy: 0.96,
           isMultilingual: true,
           supportedLanguages: getLanguageDictionary(isMultilingual: true, provider: .claudeCode)
       ),
       CloudModel(
           name: "codex-dictation",
           displayName: "Codex Dictation",
           description: "The ChatGPT dictation the Codex app uses, with your Codex sign-in. Text arrives when you stop. No API key needed.",
           provider: .codex,
           speed: 0.95,
           accuracy: 0.97,
           isMultilingual: true,
           supportedLanguages: getLanguageDictionary(isMultilingual: true, provider: .codex)
       ),
     ]
 
     static let allLanguages = [
         "auto": "Auto-detect",
         "af": "Afrikaans",
         "am": "Amharic",
         "ar": "Arabic",
         "as": "Assamese",
         "az": "Azerbaijani",
         "ba": "Bashkir",
         "be": "Belarusian",
         "bg": "Bulgarian",
         "bn": "Bengali",
         "bo": "Tibetan",
         "br": "Breton",
         "bs": "Bosnian",
         "ca": "Catalan",
         "cs": "Czech",
         "cy": "Welsh",
         "da": "Danish",
         "de": "German",
         "el": "Greek",
         "en": "English",
         "es": "Spanish",
         "et": "Estonian",
         "eu": "Basque",
         "fa": "Persian",
         "fi": "Finnish",
         "fo": "Faroese",
         "fr": "French",
         "gl": "Galician",
         "gu": "Gujarati",
         "ha": "Hausa",
         "haw": "Hawaiian",
         "he": "Hebrew",
         "hi": "Hindi",
         "hr": "Croatian",
         "ht": "Haitian Creole",
         "hu": "Hungarian",
         "hy": "Armenian",
         "id": "Indonesian",
         "is": "Icelandic",
         "it": "Italian",
         "ja": "Japanese",
         "jw": "Javanese",
         "ka": "Georgian",
         "kk": "Kazakh",
         "km": "Khmer",
         "kn": "Kannada",
         "ko": "Korean",
         "la": "Latin",
         "lb": "Luxembourgish",
         "ln": "Lingala",
         "lo": "Lao",
         "lt": "Lithuanian",
         "lv": "Latvian",
         "mg": "Malagasy",
         "mi": "Maori",
         "mk": "Macedonian",
         "ml": "Malayalam",
         "mn": "Mongolian",
         "mr": "Marathi",
         "ms": "Malay",
         "mt": "Maltese",
         "my": "Myanmar",
         "ne": "Nepali",
         "nl": "Dutch",
         "nn": "Norwegian Nynorsk",
         "no": "Norwegian",
         "oc": "Occitan",
         "pa": "Punjabi",
         "pl": "Polish",
         "ps": "Pashto",
         "pt": "Portuguese",
         "ro": "Romanian",
         "ru": "Russian",
         "sa": "Sanskrit",
         "sd": "Sindhi",
         "si": "Sinhala",
         "sk": "Slovak",
         "sl": "Slovenian",
         "sn": "Shona",
         "so": "Somali",
         "sq": "Albanian",
         "sr": "Serbian",
         "su": "Sundanese",
         "sv": "Swedish",
         "sw": "Swahili",
         "ta": "Tamil",
         "te": "Telugu",
         "tg": "Tajik",
         "th": "Thai",
         "tk": "Turkmen",
         "tl": "Tagalog",
         "tr": "Turkish",
         "tt": "Tatar",
         "uk": "Ukrainian",
         "ur": "Urdu",
         "uz": "Uzbek",
         "vi": "Vietnamese",
         "yi": "Yiddish",
         "yo": "Yoruba",
         "yue": "Cantonese",
         "zh": "Chinese",
     ]
 }
