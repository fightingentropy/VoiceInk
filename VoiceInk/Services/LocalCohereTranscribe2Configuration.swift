import Foundation

/// The Cohere Transcribe 2 (`cohere_asr_v2`) builds the app ships, and how
/// dictation settings map onto the model's prompt.
///
/// The standard and Nano checkpoints share one runtime; everything that
/// differs between them comes from their `config.json`.
enum LocalCohereTranscribe2Configuration {
    /// 2.15B parameters, 8-bit affine (group 64) MLX conversion.
    static let standardRepository = "mlx-community/cohere-transcribe-2.0-8bit"
    static let standardRevision = "062c60e1cbad7fdb2591235b569fb8ba6b709f8b"

    /// 450M parameters, 8-bit affine (group 64) MLX conversion.
    static let nanoRepository = "mlx-community/cohere-transcribe-2.0-nano-8bit"
    static let nanoRevision = "a672c2ff33b580749bd81473b4526a1a0b021e9f"

    /// Downloads always use a pinned commit so a repository update can never
    /// change the weights a user is running without an app release.
    static let pinnedRevisions: [String: String] = [
        standardRepository: standardRevision,
        nanoRepository: nanoRevision
    ]

    static func revision(for repositoryID: String) -> String? {
        pinnedRevisions[repositoryID]
    }

    /// `clean` drops fillers and false starts, which suits dictation, so it
    /// is used unless the user turned filler-word removal off.
    static func transcriptMode(removesFillerWords: Bool) -> CohereTranscribe2TranscriptMode {
        removesFillerWords ? .clean : .verbatim
    }
}
