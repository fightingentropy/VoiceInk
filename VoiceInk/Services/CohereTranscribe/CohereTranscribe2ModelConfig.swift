import Foundation

enum CohereTranscribe2TranscriptMode: String, Sendable, CaseIterable {
    /// Keeps disfluencies and repetitions as spoken.
    case verbatim
    /// Drops disfluencies for readable text.
    case clean
}

enum CohereTranscribe2ConfigError: LocalizedError, Equatable {
    case unsupportedModelType(String)
    case unsupportedActivation(String)

    var errorDescription: String? {
        switch self {
        case .unsupportedModelType(let modelType):
            return "Expected a Cohere Transcribe 2 (cohere_asr_v2) checkpoint, found \(modelType)."
        case .unsupportedActivation(let activation):
            return "Unsupported Cohere Transcribe 2 activation \(activation)."
        }
    }
}

/// `config.json` of a `cohere_asr_v2` checkpoint. The standard and Nano
/// models differ only in these values.
struct CohereTranscribe2ModelConfig: Decodable, Sendable {
    struct Quantization: Decodable, Sendable, Equatable {
        let bits: Int
        let groupSize: Int

        private enum CodingKeys: String, CodingKey {
            case bits
            case groupSize = "group_size"
        }
    }

    struct EncoderConfig: Decodable, Sendable {
        let hiddenSize: Int
        let layerCount: Int
        let headCount: Int
        let intermediateSize: Int
        let hiddenActivation: String
        let attentionBias: Bool
        let attentionOutputBias: Bool
        let mlpBias: Bool
        let convolutionBias: Bool
        let rmsNormEpsilon: Float
        let ropeTheta: Float
        let convKernelSize: Int
        let subsamplingFactor: Int
        let subsamplingConvChannels: Int
        let subsamplingConvKernelSize: Int
        let subsamplingConvStride: Int
        let melBinCount: Int
        let feedForwardResidualScale: Float
        let usesQKNorm: Bool

        var headDimension: Int { hiddenSize / headCount }

        private enum CodingKeys: String, CodingKey {
            case hiddenSize = "hidden_size"
            case layerCount = "num_hidden_layers"
            case headCount = "num_attention_heads"
            case intermediateSize = "intermediate_size"
            case hiddenActivation = "hidden_act"
            case attentionBias = "attention_bias"
            case attentionOutputBias = "attention_output_bias"
            case mlpBias = "mlp_bias"
            case convolutionBias = "convolution_bias"
            case rmsNormEpsilon = "rms_norm_eps"
            case ropeParameters = "rope_parameters"
            case ropeTheta = "rope_theta"
            case convKernelSize = "conv_kernel_size"
            case subsamplingFactor = "subsampling_factor"
            case subsamplingConvChannels = "subsampling_conv_channels"
            case subsamplingConvKernelSize = "subsampling_conv_kernel_size"
            case subsamplingConvStride = "subsampling_conv_stride"
            case melBinCount = "num_mel_bins"
            case feedForwardResidualScale = "feed_forward_residual_scale"
            case usesQKNorm = "qk_norm"
        }

        init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            hiddenSize = try container.decode(Int.self, forKey: .hiddenSize)
            layerCount = try container.decode(Int.self, forKey: .layerCount)
            headCount = try container.decode(Int.self, forKey: .headCount)
            intermediateSize = try container.decode(Int.self, forKey: .intermediateSize)
            hiddenActivation = try container.decodeIfPresent(String.self, forKey: .hiddenActivation) ?? "silu"
            attentionBias = try container.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
            // The reference always gives the encoder's output projection a bias.
            attentionOutputBias = try container.decodeIfPresent(Bool.self, forKey: .attentionOutputBias) ?? true
            mlpBias = try container.decodeIfPresent(Bool.self, forKey: .mlpBias) ?? true
            convolutionBias = try container.decodeIfPresent(Bool.self, forKey: .convolutionBias) ?? true
            rmsNormEpsilon = try container.decodeIfPresent(Float.self, forKey: .rmsNormEpsilon) ?? 1e-6
            ropeTheta = try Self.decodeRopeTheta(from: container)
            convKernelSize = try container.decode(Int.self, forKey: .convKernelSize)
            subsamplingFactor = try container.decode(Int.self, forKey: .subsamplingFactor)
            subsamplingConvChannels = try container.decode(Int.self, forKey: .subsamplingConvChannels)
            subsamplingConvKernelSize = try container.decodeIfPresent(Int.self, forKey: .subsamplingConvKernelSize) ?? 3
            subsamplingConvStride = try container.decodeIfPresent(Int.self, forKey: .subsamplingConvStride) ?? 2
            melBinCount = try container.decode(Int.self, forKey: .melBinCount)
            feedForwardResidualScale = try container.decodeIfPresent(Float.self, forKey: .feedForwardResidualScale) ?? 0.5
            usesQKNorm = try container.decodeIfPresent(Bool.self, forKey: .usesQKNorm) ?? true
        }

        private static func decodeRopeTheta(from container: KeyedDecodingContainer<CodingKeys>) throws -> Float {
            if let parameters = try container.decodeIfPresent(CohereTranscribe2RopeParameters.self, forKey: .ropeParameters) {
                return parameters.ropeTheta
            }
            return try container.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 10_000
        }
    }

    struct DecoderConfig: Decodable, Sendable {
        let vocabularySize: Int
        let hiddenSize: Int
        let layerCount: Int
        let headCount: Int
        let keyValueHeadCount: Int
        let headDimension: Int
        let intermediateSize: Int
        let hiddenActivation: String
        let attentionBias: Bool
        let mlpBias: Bool
        let rmsNormEpsilon: Float
        let ropeTheta: Float
        let maxPositionEmbeddings: Int
        let encoderHiddenSize: Int

        private enum CodingKeys: String, CodingKey {
            case vocabularySize = "vocab_size"
            case hiddenSize = "hidden_size"
            case layerCount = "num_hidden_layers"
            case headCount = "num_attention_heads"
            case keyValueHeadCount = "num_key_value_heads"
            case headDimension = "head_dim"
            case intermediateSize = "intermediate_size"
            case hiddenActivation = "hidden_act"
            case attentionBias = "attention_bias"
            case mlpBias = "mlp_bias"
            case rmsNormEpsilon = "rms_norm_eps"
            case ropeParameters = "rope_parameters"
            case ropeTheta = "rope_theta"
            case maxPositionEmbeddings = "max_position_embeddings"
            case encoderHiddenSize = "encoder_hidden_size"
        }

        init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            vocabularySize = try container.decode(Int.self, forKey: .vocabularySize)
            hiddenSize = try container.decode(Int.self, forKey: .hiddenSize)
            layerCount = try container.decode(Int.self, forKey: .layerCount)
            headCount = try container.decode(Int.self, forKey: .headCount)
            keyValueHeadCount = try container.decodeIfPresent(Int.self, forKey: .keyValueHeadCount) ?? headCount
            headDimension = try container.decodeIfPresent(Int.self, forKey: .headDimension) ?? (hiddenSize / headCount)
            intermediateSize = try container.decode(Int.self, forKey: .intermediateSize)
            hiddenActivation = try container.decodeIfPresent(String.self, forKey: .hiddenActivation) ?? "silu"
            attentionBias = try container.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
            mlpBias = try container.decodeIfPresent(Bool.self, forKey: .mlpBias) ?? false
            rmsNormEpsilon = try container.decodeIfPresent(Float.self, forKey: .rmsNormEpsilon) ?? 1e-6
            if let parameters = try container.decodeIfPresent(CohereTranscribe2RopeParameters.self, forKey: .ropeParameters) {
                ropeTheta = parameters.ropeTheta
            } else {
                ropeTheta = try container.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 10_000
            }
            maxPositionEmbeddings = try container.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 4096
            encoderHiddenSize = try container.decode(Int.self, forKey: .encoderHiddenSize)
        }
    }

    let modelType: String
    let encoder: EncoderConfig
    let decoder: DecoderConfig
    let vocabularySize: Int
    let tieWordEmbeddings: Bool
    let endOfTextTokenID: Int
    let decoderStartTokenID: Int
    /// nil for full-precision checkpoints.
    let quantization: Quantization?

    private enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case encoder = "encoder_config"
        case decoder = "decoder_config"
        case vocabularySize = "vocab_size"
        case tieWordEmbeddings = "tie_word_embeddings"
        case endOfTextTokenID = "eos_token_id"
        case decoderStartTokenID = "decoder_start_token_id"
        case quantization
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try container.decode(String.self, forKey: .modelType)
        encoder = try container.decode(EncoderConfig.self, forKey: .encoder)
        self.decoder = try container.decode(DecoderConfig.self, forKey: .decoder)
        vocabularySize = try container.decodeIfPresent(Int.self, forKey: .vocabularySize) ?? self.decoder.vocabularySize
        tieWordEmbeddings = try container.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? true
        endOfTextTokenID = try container.decodeIfPresent(Int.self, forKey: .endOfTextTokenID) ?? 3
        decoderStartTokenID = try container.decodeIfPresent(Int.self, forKey: .decoderStartTokenID) ?? 13_764
        quantization = try container.decodeIfPresent(Quantization.self, forKey: .quantization)
    }

    static let modelTypeIdentifier = "cohere_asr_v2"

    func validate() throws {
        guard modelType == Self.modelTypeIdentifier else {
            throw CohereTranscribe2ConfigError.unsupportedModelType(modelType)
        }
        for activation in [encoder.hiddenActivation, decoder.hiddenActivation] where activation != "silu" {
            throw CohereTranscribe2ConfigError.unsupportedActivation(activation)
        }
    }
}

private struct CohereTranscribe2RopeParameters: Decodable {
    let ropeTheta: Float

    private enum CodingKeys: String, CodingKey {
        case ropeTheta = "rope_theta"
    }
}

struct CohereTranscribe2AudioConfiguration: Sendable, Equatable {
    let sampleRate: Int
    let fftSize: Int
    let windowLength: Int
    let hopLength: Int
    let melBinCount: Int
    let preemphasis: Float
    let dither: Float
    /// Longest clip the encoder takes; longer audio is split.
    let maxClipDuration: Double
    /// How far before each clip limit to look for a quiet split point.
    let boundarySearchDuration: Double
    /// Window, in samples, over which split-point energy is measured.
    let energyWindowSampleCount: Int

    static let standard = CohereTranscribe2AudioConfiguration(
        sampleRate: 16_000,
        fftSize: 512,
        windowLength: 400,
        hopLength: 160,
        melBinCount: 128,
        preemphasis: 0.97,
        dither: 1e-5,
        maxClipDuration: 35,
        boundarySearchDuration: 5,
        energyWindowSampleCount: 1_600
    )
}

/// `processor_config.json`: feature extraction and the prompt slots.
struct CohereTranscribe2ProcessorConfig: Decodable, Sendable {
    struct FeatureExtractor: Decodable, Sendable {
        let featureSize: Int?
        let samplingRate: Int?
        let fftSize: Int?
        let windowLength: Int?
        let hopLength: Int?
        let preemphasis: Float?
        let dither: Float?
        let maxAudioClipSeconds: Double?
        let overlapChunkSeconds: Double?

        private enum CodingKeys: String, CodingKey {
            case featureSize = "feature_size"
            case samplingRate = "sampling_rate"
            case fftSize = "n_fft"
            case windowLength = "win_length"
            case hopLength = "hop_length"
            case preemphasis
            case dither
            case maxAudioClipSeconds = "max_audio_clip_s"
            case overlapChunkSeconds = "overlap_chunk_second"
        }
    }

    struct PromptSlots: Decodable, Sendable {
        struct Slot: Decodable, Sendable {
            let values: [String]
        }

        let language: Slot?
    }

    let featureExtractor: FeatureExtractor?
    let promptSlots: PromptSlots?

    private enum CodingKeys: String, CodingKey {
        case featureExtractor = "feature_extractor"
        case promptSlots = "prompt_slots"
    }

    var audioConfiguration: CohereTranscribe2AudioConfiguration {
        let standard = CohereTranscribe2AudioConfiguration.standard
        return CohereTranscribe2AudioConfiguration(
            sampleRate: featureExtractor?.samplingRate ?? standard.sampleRate,
            fftSize: featureExtractor?.fftSize ?? standard.fftSize,
            windowLength: featureExtractor?.windowLength ?? standard.windowLength,
            hopLength: featureExtractor?.hopLength ?? standard.hopLength,
            melBinCount: featureExtractor?.featureSize ?? standard.melBinCount,
            preemphasis: featureExtractor?.preemphasis ?? standard.preemphasis,
            dither: featureExtractor?.dither ?? standard.dither,
            maxClipDuration: featureExtractor?.maxAudioClipSeconds ?? standard.maxClipDuration,
            boundarySearchDuration: featureExtractor?.overlapChunkSeconds ?? standard.boundarySearchDuration,
            energyWindowSampleCount: standard.energyWindowSampleCount
        )
    }

    var supportedLanguages: [String] {
        promptSlots?.language?.values ?? CohereTranscribe2PromptBuilder.defaultSupportedLanguages
    }
}

/// `generation_config.json`; only the length cap is used.
struct CohereTranscribe2GenerationConfig: Decodable, Sendable {
    /// Total decoder length (prompt plus generated tokens).
    let maxLength: Int?

    private enum CodingKeys: String, CodingKey {
        case maxLength = "max_length"
    }
}
