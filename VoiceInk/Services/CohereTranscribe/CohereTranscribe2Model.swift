import Foundation
import MLX
import MLXNN
import os

// Cohere Transcribe 2 (`cohere_asr_v2`): a FastConformer encoder with RoPE,
// QK-norm, SwiGLU and RMSNorm, and a GQA transformer decoder with tied
// embeddings. Ported from mlx-audio 0.6.10 `cohere_asr_v2`; parameter names
// follow the MLX checkpoints so weights load without renaming.

enum CohereTranscribe2LoaderError: LocalizedError {
    case missingWeights(URL)
    case quantizationWithoutConfiguration

    var errorDescription: String? {
        switch self {
        case .missingWeights(let directory):
            return "No Cohere Transcribe 2 weight file was found in \(directory.path)."
        case .quantizationWithoutConfiguration:
            return "The Cohere Transcribe 2 checkpoint is quantized but its config.json has no quantization settings."
        }
    }
}

// MARK: - Shared blocks

final class CohereTranscribe2FeedForward: Module {
    @ModuleInfo var gate_proj: Linear
    @ModuleInfo var up_proj: Linear
    @ModuleInfo var down_proj: Linear

    init(hiddenSize: Int, intermediateSize: Int, bias: Bool) {
        self.gate_proj = Linear(hiddenSize, intermediateSize, bias: bias)
        self.up_proj = Linear(hiddenSize, intermediateSize, bias: bias)
        self.down_proj = Linear(intermediateSize, hiddenSize, bias: bias)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        down_proj(silu(gate_proj(x)) * up_proj(x))
    }
}

/// Multi-head attention with per-head RMSNorm on queries and keys. Self
/// attention applies RoPE; cross attention takes precomputed keys/values.
final class CohereTranscribe2Attention: Module {
    @ModuleInfo var q_proj: Linear
    @ModuleInfo var k_proj: Linear
    @ModuleInfo var v_proj: Linear
    @ModuleInfo var o_proj: Linear
    let q_norm: RMSNorm?
    let k_norm: RMSNorm?

    let headCount: Int
    let keyValueHeadCount: Int
    let headDimension: Int
    let scale: Float
    private let rope: RoPE?

    init(
        hiddenSize: Int,
        headCount: Int,
        keyValueHeadCount: Int,
        headDimension: Int,
        projectionBias: Bool,
        outputBias: Bool,
        usesQKNorm: Bool,
        rmsNormEpsilon: Float,
        ropeTheta: Float?
    ) {
        self.q_proj = Linear(hiddenSize, headCount * headDimension, bias: projectionBias)
        self.k_proj = Linear(hiddenSize, keyValueHeadCount * headDimension, bias: projectionBias)
        self.v_proj = Linear(hiddenSize, keyValueHeadCount * headDimension, bias: projectionBias)
        self.o_proj = Linear(headCount * headDimension, hiddenSize, bias: outputBias)
        self.q_norm = usesQKNorm ? RMSNorm(dimensions: headDimension, eps: rmsNormEpsilon) : nil
        self.k_norm = usesQKNorm ? RMSNorm(dimensions: headDimension, eps: rmsNormEpsilon) : nil
        self.headCount = headCount
        self.keyValueHeadCount = keyValueHeadCount
        self.headDimension = headDimension
        self.scale = Foundation.pow(Float(headDimension), -0.5)
        self.rope = ropeTheta.map { RoPE(dimensions: headDimension, traditional: false, base: $0) }
    }

    /// Self attention. With a cache, `x` is appended after the cached positions.
    func selfAttention(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: CohereTranscribe2KVCache? = nil
    ) -> MLXArray {
        let batch = x.dim(0)
        let length = x.dim(1)
        var queries = projectQueries(x)
        var (keys, values) = projectKeysAndValues(x)

        let offset = cache?.offset ?? 0
        if let rope {
            queries = rope(queries, offset: offset)
            keys = rope(keys, offset: offset)
        }
        if let cache {
            (keys, values) = cache.update(keys: keys, values: values)
        }

        let attended = MLXFast.scaledDotProductAttention(
            queries: queries, keys: keys, values: values, scale: scale, mask: mask
        )
        return o_proj(attended.transposed(0, 2, 1, 3).reshaped([batch, length, -1]))
    }

    /// Cross attention over keys/values from ``projectKeysAndValues(_:)``.
    func crossAttention(
        _ x: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        let batch = x.dim(0)
        let length = x.dim(1)
        let attended = MLXFast.scaledDotProductAttention(
            queries: projectQueries(x), keys: keys, values: values, scale: scale, mask: mask
        )
        return o_proj(attended.transposed(0, 2, 1, 3).reshaped([batch, length, -1]))
    }

    /// `[batch, heads, length, headDimension]` keys (normalized) and values.
    func projectKeysAndValues(_ source: MLXArray) -> (MLXArray, MLXArray) {
        let batch = source.dim(0)
        let length = source.dim(1)
        var keys = k_proj(source).reshaped([batch, length, keyValueHeadCount, headDimension])
        if let k_norm {
            keys = k_norm(keys)
        }
        let values = v_proj(source).reshaped([batch, length, keyValueHeadCount, headDimension])
        return (keys.transposed(0, 2, 1, 3), values.transposed(0, 2, 1, 3))
    }

    private func projectQueries(_ x: MLXArray) -> MLXArray {
        var queries = q_proj(x).reshaped([x.dim(0), x.dim(1), headCount, headDimension])
        if let q_norm {
            queries = q_norm(queries)
        }
        return queries.transposed(0, 2, 1, 3)
    }
}

// MARK: - Encoder

final class CohereTranscribe2Convolution: Module {
    let pointwise_conv1: Conv1d
    let depthwise_conv: Conv1d
    let norm: BatchNorm
    let pointwise_conv2: Conv1d

    init(hiddenSize: Int, kernelSize: Int, bias: Bool) {
        self.pointwise_conv1 = Conv1d(
            inputChannels: hiddenSize, outputChannels: hiddenSize * 2, kernelSize: 1, bias: bias
        )
        self.depthwise_conv = Conv1d(
            inputChannels: hiddenSize,
            outputChannels: hiddenSize,
            kernelSize: kernelSize,
            padding: kernelSize / 2,
            groups: hiddenSize,
            bias: bias
        )
        self.norm = BatchNorm(featureCount: hiddenSize, eps: 1e-5)
        self.pointwise_conv2 = Conv1d(
            inputChannels: hiddenSize, outputChannels: hiddenSize, kernelSize: 1, bias: bias
        )
    }

    /// `validMask` is `[batch, time, 1]` in the activation dtype.
    func callAsFunction(_ x: MLXArray, validMask: MLXArray) -> MLXArray {
        let halves = split(pointwise_conv1(x), parts: 2, axis: -1)
        let gated = (halves[0] * sigmoid(halves[1])) * validMask
        return pointwise_conv2(silu(norm(depthwise_conv(gated))))
    }
}

/// Strided 2D convolutions that downsample time and frequency, then a
/// projection to the model width. Layer indices match the checkpoint, with
/// parameter-free activations in between.
final class CohereTranscribe2Subsampler: Module {
    @ModuleInfo var layers: [UnaryLayer]
    @ModuleInfo var linear: Linear

    init(config: CohereTranscribe2ModelConfig.EncoderConfig) {
        let channels = config.subsamplingConvChannels
        let kernelSize = config.subsamplingConvKernelSize
        let stride = config.subsamplingConvStride
        let padding = kernelSize / 2
        let stageCount = max(1, Int(Foundation.log2(Double(config.subsamplingFactor)).rounded()))

        var layers: [UnaryLayer] = [
            Conv2d(
                inputChannels: 1, outputChannels: channels,
                kernelSize: .init(kernelSize), stride: .init(stride), padding: .init(padding)
            ),
            SiLU()
        ]
        for _ in 1 ..< stageCount {
            layers.append(Conv2d(
                inputChannels: channels, outputChannels: channels,
                kernelSize: .init(kernelSize), stride: .init(stride), padding: .init(padding),
                groups: channels
            ))
            layers.append(Conv2d(inputChannels: channels, outputChannels: channels, kernelSize: 1))
            layers.append(SiLU())
        }
        self.layers = layers

        var reducedFrequencyBins = config.melBinCount
        for _ in 0 ..< stageCount {
            reducedFrequencyBins /= stride
        }
        self.linear = Linear(channels * reducedFrequencyBins, config.hiddenSize)
    }

    var computeDType: DType {
        (layers.first as? Conv2d)?.weight.dtype ?? .float32
    }

    /// `features` is `[batch, frames, melBins]`. Returns the projected states
    /// and the number of valid output frames.
    func callAsFunction(_ features: MLXArray, validFrameCount: Int) -> (MLXArray, Int) {
        var validFrames = validFrameCount
        var x = features * Self.timeMask(length: validFrames, time: features.dim(1), dtype: features.dtype)
            .expandedDimensions(axis: -1)
        x = x.expandedDimensions(axis: -1)

        for layer in layers {
            x = layer(x)
            if let convolution = layer as? Conv2d {
                let stride = convolution.stride.0
                if stride != 1 {
                    validFrames = (validFrames - 1) / stride + 1
                }
                x = x * Self.timeMask(length: validFrames, time: x.dim(1), dtype: x.dtype)
                    .expandedDimensions(axes: [-1, -2])
            }
        }

        // Channel-major flattening within each time step, as in PyTorch.
        let batch = x.dim(0)
        let time = x.dim(1)
        x = x.transposed(0, 1, 3, 2).reshaped([batch, time, -1])
        return (linear(x), validFrames)
    }

    /// `[1, time]` with ones for the first `length` steps.
    static func timeMask(length: Int, time: Int, dtype: DType) -> MLXArray {
        (MLXArray.arange(time) .< length).expandedDimensions(axis: 0).asType(dtype)
    }
}

final class CohereTranscribe2EncoderLayer: Module {
    let feed_forward1: CohereTranscribe2FeedForward
    let feed_forward2: CohereTranscribe2FeedForward
    let self_attn: CohereTranscribe2Attention
    let conv: CohereTranscribe2Convolution
    let norm_feed_forward1: RMSNorm
    let norm_feed_forward2: RMSNorm
    let norm_self_att: RMSNorm
    let norm_conv: RMSNorm

    private let feedForwardScale: Float

    init(config: CohereTranscribe2ModelConfig.EncoderConfig) {
        let hiddenSize = config.hiddenSize
        self.feed_forward1 = CohereTranscribe2FeedForward(
            hiddenSize: hiddenSize, intermediateSize: config.intermediateSize, bias: config.mlpBias
        )
        self.feed_forward2 = CohereTranscribe2FeedForward(
            hiddenSize: hiddenSize, intermediateSize: config.intermediateSize, bias: config.mlpBias
        )
        self.self_attn = CohereTranscribe2Attention(
            hiddenSize: hiddenSize,
            headCount: config.headCount,
            keyValueHeadCount: config.headCount,
            headDimension: config.headDimension,
            projectionBias: config.attentionBias,
            outputBias: config.attentionOutputBias,
            usesQKNorm: config.usesQKNorm,
            rmsNormEpsilon: config.rmsNormEpsilon,
            ropeTheta: config.ropeTheta
        )
        self.conv = CohereTranscribe2Convolution(
            hiddenSize: hiddenSize, kernelSize: config.convKernelSize, bias: config.convolutionBias
        )
        self.norm_feed_forward1 = RMSNorm(dimensions: hiddenSize, eps: config.rmsNormEpsilon)
        self.norm_feed_forward2 = RMSNorm(dimensions: hiddenSize, eps: config.rmsNormEpsilon)
        self.norm_self_att = RMSNorm(dimensions: hiddenSize, eps: config.rmsNormEpsilon)
        self.norm_conv = RMSNorm(dimensions: hiddenSize, eps: config.rmsNormEpsilon)
        self.feedForwardScale = config.feedForwardResidualScale
    }

    func callAsFunction(_ x: MLXArray, attentionMask: MLXArray, convolutionMask: MLXArray) -> MLXArray {
        var x = x + feedForwardScale * feed_forward1(norm_feed_forward1(x))
        x = x + self_attn.selfAttention(norm_self_att(x), mask: .array(attentionMask))
        x = x + conv(norm_conv(x), validMask: convolutionMask)
        return x + feedForwardScale * feed_forward2(norm_feed_forward2(x))
    }
}

final class CohereTranscribe2Encoder: Module {
    let subsampler: CohereTranscribe2Subsampler
    let layers: [CohereTranscribe2EncoderLayer]
    let out_norm: RMSNorm

    init(config: CohereTranscribe2ModelConfig.EncoderConfig) {
        self.subsampler = CohereTranscribe2Subsampler(config: config)
        self.layers = (0 ..< config.layerCount).map { _ in CohereTranscribe2EncoderLayer(config: config) }
        self.out_norm = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEpsilon)
    }

    /// Returns `[batch, time, hidden]` states and the number of valid steps.
    func callAsFunction(_ features: MLXArray, validFrameCount: Int) -> (MLXArray, Int) {
        var (x, validLength) = subsampler(features, validFrameCount: validFrameCount)
        let valid = MLXArray.arange(x.dim(1)) .< validLength
        let attentionMask = valid.reshaped([1, 1, 1, -1])
        let convolutionMask = valid.reshaped([1, -1, 1]).asType(x.dtype)
        for layer in layers {
            x = layer(x, attentionMask: attentionMask, convolutionMask: convolutionMask)
        }
        return (out_norm(x), validLength)
    }
}

// MARK: - Decoder

/// Self-attention keys and values, grown in fixed steps and reused across
/// transcriptions.
final class CohereTranscribe2KVCache: @unchecked Sendable {
    static let step = 256

    private(set) var offset = 0
    private var keys: MLXArray?
    private var values: MLXArray?

    func update(keys newKeys: MLXArray, values newValues: MLXArray) -> (MLXArray, MLXArray) {
        let previous = offset
        let next = previous + newKeys.dim(2)

        if keys == nil || values == nil || next > keys!.dim(2) {
            let stepCount = (Self.step + newKeys.dim(2) - 1) / Self.step
            let capacity = stepCount * Self.step
            let grownKeys = MLXArray.zeros(
                [newKeys.dim(0), newKeys.dim(1), capacity, newKeys.dim(3)], dtype: newKeys.dtype
            )
            let grownValues = MLXArray.zeros(
                [newValues.dim(0), newValues.dim(1), capacity, newValues.dim(3)], dtype: newValues.dtype
            )
            if let keys, let values, previous > 0 {
                self.keys = concatenated([keys[0..., 0..., ..<previous, 0...], grownKeys], axis: 2)
                self.values = concatenated([values[0..., 0..., ..<previous, 0...], grownValues], axis: 2)
            } else {
                self.keys = grownKeys
                self.values = grownValues
            }
        }

        offset = next
        keys![0..., 0..., previous ..< next, 0...] = newKeys
        values![0..., 0..., previous ..< next, 0...] = newValues
        return (keys![0..., 0..., ..<next, 0...], values![0..., 0..., ..<next, 0...])
    }

    /// Forgets the cached positions but keeps the allocation.
    func reset() {
        offset = 0
    }

    var capacity: Int {
        keys?.dim(2) ?? 0
    }

    func arraysForEval() -> [MLXArray] {
        [keys, values].compactMap { $0 }
    }
}

/// Per-clip decoder state: the encoder output projected into every layer's
/// cross-attention keys and values, plus the self-attention caches.
final class CohereTranscribe2DecoderState: @unchecked Sendable {
    let crossAttentionKeysAndValues: [(MLXArray, MLXArray)]
    let crossAttentionMask: MLXArray
    let selfAttentionCaches: [CohereTranscribe2KVCache]

    init(
        crossAttentionKeysAndValues: [(MLXArray, MLXArray)],
        crossAttentionMask: MLXArray,
        selfAttentionCaches: [CohereTranscribe2KVCache]
    ) {
        self.crossAttentionKeysAndValues = crossAttentionKeysAndValues
        self.crossAttentionMask = crossAttentionMask
        self.selfAttentionCaches = selfAttentionCaches
    }

    func arraysForEval() -> [MLXArray] {
        selfAttentionCaches.flatMap { $0.arraysForEval() }
    }
}

final class CohereTranscribe2DecoderLayer: Module {
    let self_attn: CohereTranscribe2Attention
    let encoder_attn: CohereTranscribe2Attention
    let mlp: CohereTranscribe2FeedForward
    let input_layernorm: RMSNorm
    let post_attention_layernorm: RMSNorm
    let final_layernorm: RMSNorm

    init(config: CohereTranscribe2ModelConfig.DecoderConfig) {
        self.self_attn = CohereTranscribe2Attention(
            hiddenSize: config.hiddenSize,
            headCount: config.headCount,
            keyValueHeadCount: config.keyValueHeadCount,
            headDimension: config.headDimension,
            projectionBias: config.attentionBias,
            outputBias: config.attentionBias,
            usesQKNorm: true,
            rmsNormEpsilon: config.rmsNormEpsilon,
            ropeTheta: config.ropeTheta
        )
        // Cross attention uses full multi-head keys/values and no RoPE.
        self.encoder_attn = CohereTranscribe2Attention(
            hiddenSize: config.hiddenSize,
            headCount: config.headCount,
            keyValueHeadCount: config.headCount,
            headDimension: config.headDimension,
            projectionBias: config.attentionBias,
            outputBias: config.attentionBias,
            usesQKNorm: true,
            rmsNormEpsilon: config.rmsNormEpsilon,
            ropeTheta: nil
        )
        self.mlp = CohereTranscribe2FeedForward(
            hiddenSize: config.hiddenSize, intermediateSize: config.intermediateSize, bias: config.mlpBias
        )
        self.input_layernorm = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEpsilon)
        self.post_attention_layernorm = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEpsilon)
        self.final_layernorm = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEpsilon)
    }

    func callAsFunction(
        _ x: MLXArray,
        crossAttentionKeys: MLXArray,
        crossAttentionValues: MLXArray,
        crossAttentionMask: MLXArray,
        cache: CohereTranscribe2KVCache
    ) -> MLXArray {
        let selfAttentionMask: MLXFast.ScaledDotProductAttentionMaskMode = x.dim(1) > 1 ? .causal : .none
        var x = x + self_attn.selfAttention(input_layernorm(x), mask: selfAttentionMask, cache: cache)
        x = x + encoder_attn.crossAttention(
            post_attention_layernorm(x),
            keys: crossAttentionKeys,
            values: crossAttentionValues,
            mask: .array(crossAttentionMask)
        )
        return x + mlp(final_layernorm(x))
    }
}

final class CohereTranscribe2Decoder: Module {
    @ModuleInfo var embed_tokens: Embedding
    let layers: [CohereTranscribe2DecoderLayer]
    let norm: RMSNorm
    /// Projects encoder states to the decoder width.
    @ModuleInfo var proj: Linear

    init(config: CohereTranscribe2ModelConfig.DecoderConfig) {
        self.embed_tokens = Embedding(embeddingCount: config.vocabularySize, dimensions: config.hiddenSize)
        self.layers = (0 ..< config.layerCount).map { _ in CohereTranscribe2DecoderLayer(config: config) }
        self.norm = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEpsilon)
        self.proj = Linear(config.encoderHiddenSize, config.hiddenSize, bias: false)
    }

    func callAsFunction(_ inputIDs: MLXArray, state: CohereTranscribe2DecoderState) -> MLXArray {
        var x = embed_tokens(inputIDs)
        for (index, layer) in layers.enumerated() {
            let (keys, values) = state.crossAttentionKeysAndValues[index]
            x = layer(
                x,
                crossAttentionKeys: keys,
                crossAttentionValues: values,
                crossAttentionMask: state.crossAttentionMask,
                cache: state.selfAttentionCaches[index]
            )
        }
        return norm(x)
    }
}

// MARK: - Model

final class CohereTranscribe2ConditionalGenerationModel: Module {
    let encoder: CohereTranscribe2Encoder
    let decoder: CohereTranscribe2Decoder
    /// Only present when the output projection is not tied to the embeddings.
    @ModuleInfo var proj_out: Linear?

    init(config: CohereTranscribe2ModelConfig) {
        self.encoder = CohereTranscribe2Encoder(config: config.encoder)
        self.decoder = CohereTranscribe2Decoder(config: config.decoder)
        self.proj_out = config.tieWordEmbeddings
            ? nil
            : Linear(config.decoder.hiddenSize, config.vocabularySize, bias: false)
    }

    /// The dtype input features are cast to before encoding.
    var computeDType: DType {
        encoder.subsampler.computeDType
    }

    /// Encodes one clip and prepares everything the decoder reuses per token.
    /// `selfAttentionCaches` are reset and reused.
    func prepareDecoderState(
        features: MLXArray,
        validFrameCount: Int,
        selfAttentionCaches: [CohereTranscribe2KVCache]
    ) -> CohereTranscribe2DecoderState {
        let (encoded, validLength) = encoder(features.asType(computeDType), validFrameCount: validFrameCount)
        let memory = decoder.proj(encoded)
        let crossAttentionMask = (MLXArray.arange(memory.dim(1)) .< validLength).reshaped([1, 1, 1, -1])
        let crossAttentionKeysAndValues = decoder.layers.map { $0.encoder_attn.projectKeysAndValues(memory) }
        selfAttentionCaches.forEach { $0.reset() }
        return CohereTranscribe2DecoderState(
            crossAttentionKeysAndValues: crossAttentionKeysAndValues,
            crossAttentionMask: crossAttentionMask,
            selfAttentionCaches: selfAttentionCaches
        )
    }

    /// Logits `[batch, length, vocabulary]` for `inputIDs` appended after the
    /// positions already in `state`.
    func decode(_ inputIDs: MLXArray, state: CohereTranscribe2DecoderState) -> MLXArray {
        let hiddenStates = decoder(inputIDs, state: state)
        if let proj_out {
            return proj_out(hiddenStates)
        }
        return decoder.embed_tokens.asLinear(hiddenStates)
    }

    func makeSelfAttentionCaches() -> [CohereTranscribe2KVCache] {
        decoder.layers.map { _ in CohereTranscribe2KVCache() }
    }
}

// MARK: - Loading

enum CohereTranscribe2ModelLoader {
    private static let logger = Logger(subsystem: "com.fightingentropy.voiceink", category: "CohereTranscribe2Loader")

    static func loadModel(
        config: CohereTranscribe2ModelConfig,
        from directory: URL
    ) throws -> CohereTranscribe2ConditionalGenerationModel {
        let model = CohereTranscribe2ConditionalGenerationModel(config: config)
        var weights = sanitizedWeights(
            try loadCheckpointWeights(from: directory),
            tieWordEmbeddings: config.tieWordEmbeddings
        )

        let quantizedPaths = Set(weights.keys.compactMap { key -> String? in
            key.hasSuffix(".scales") ? String(key.dropLast(".scales".count)) : nil
        })
        if !quantizedPaths.isEmpty {
            guard let quantization = config.quantization else {
                throw CohereTranscribe2LoaderError.quantizationWithoutConfiguration
            }
            // Swap exactly the layers the checkpoint ships packed weights for.
            quantize(
                model: model,
                groupSize: quantization.groupSize,
                bits: quantization.bits,
                filter: { path, module in
                    quantizedPaths.contains(path) && (module is Linear || module is Embedding)
                }
            )
        }

        let expectedShapes = Dictionary(
            uniqueKeysWithValues: model.parameters().flattened().map { ($0.0, $0.1.shape) }
        )
        weights = convertConvolutionLayouts(weights, expectedShapes: expectedShapes)

        let unusedKeys = weights.keys.filter { expectedShapes[$0] == nil }
        if !unusedKeys.isEmpty {
            logger.notice("Ignoring \(unusedKeys.count, privacy: .public) unused Cohere Transcribe 2 checkpoint tensors")
            unusedKeys.forEach { weights.removeValue(forKey: $0) }
        }

        try model.update(
            parameters: ModuleParameters.unflattened(weights),
            verify: [.allModelKeysSet, .shapeMismatch]
        )
        model.train(false)
        eval(model)
        return model
    }

    /// Maps checkpoint names to this module tree. MLX conversions are already
    /// named `model.encoder.*` / `model.decoder.*`; original Hugging Face
    /// checkpoints use NeMo-style names, which are renamed as in the reference
    /// `sanitize`. Word-timestamp heads are not used for transcription and
    /// are dropped.
    static func sanitizedWeights(_ weights: [String: MLXArray], tieWordEmbeddings: Bool) -> [String: MLXArray] {
        var result: [String: MLXArray] = [:]
        result.reserveCapacity(weights.count)
        for (key, value) in weights {
            guard let name = sanitizedName(key, tieWordEmbeddings: tieWordEmbeddings) else { continue }
            result[name] = value
        }
        return result
    }

    static func sanitizedName(_ key: String, tieWordEmbeddings: Bool) -> String? {
        if key.hasPrefix("preprocessor.")
            || key.hasSuffix("num_batches_tracked")
            || key.hasPrefix("aux_ctc.")
            || key.hasPrefix("word_boundary_head.")
            || key.hasPrefix("word_timestamp_head.")
            || (key == "proj_out.weight" && tieWordEmbeddings) {
            return nil
        }

        var name = key
        if name.hasPrefix("encoder.") {
            name = name
                .replacingOccurrences(of: "encoder.pre_encode.conv.", with: "encoder.subsampler.layers.")
                .replacingOccurrences(of: "encoder.pre_encode.out.", with: "encoder.subsampler.linear.")
                .replacingOccurrences(of: "encoder.final_norm.", with: "encoder.out_norm.")
            for (source, destination) in [
                ("linear_q", "q_proj"), ("linear_k", "k_proj"), ("linear_v", "v_proj"), ("linear_out", "o_proj")
            ] {
                name = name.replacingOccurrences(of: ".self_attn.\(source).", with: ".self_attn.\(destination).")
            }
            name = name.replacingOccurrences(of: ".conv.batch_norm.", with: ".conv.norm.")
        } else if name.hasPrefix("transf_decoder._decoder.") {
            name = "decoder." + name.dropFirst("transf_decoder._decoder.".count)
            for (source, destination) in [
                ("embedding.token_embedding", "embed_tokens"),
                ("encoder_bridge", "proj"),
                ("final_norm", "norm"),
                ("self_norm", "input_layernorm"),
                ("self_attention", "self_attn"),
                ("cross_norm", "post_attention_layernorm"),
                ("cross_attention", "encoder_attn"),
                ("ffn_norm", "final_layernorm"),
                ("ffn", "mlp")
            ] {
                name = name.replacingOccurrences(of: ".\(source).", with: ".\(destination).")
            }
        } else if name.hasPrefix("model.") {
            name = String(name.dropFirst("model.".count))
        }
        return name
    }

    /// PyTorch stores convolution weights channels-first; MLX expects them
    /// channels-last. Only tensors whose shape disagrees are converted.
    static func convertConvolutionLayouts(
        _ weights: [String: MLXArray],
        expectedShapes: [String: [Int]]
    ) -> [String: MLXArray] {
        weights.reduce(into: [:]) { result, entry in
            let (key, value) = entry
            guard let expected = expectedShapes[key], expected != value.shape else {
                result[key] = value
                return
            }
            switch value.ndim {
            case 3:
                result[key] = value.transposed(0, 2, 1)
            case 4:
                result[key] = value.transposed(0, 2, 3, 1)
            default:
                result[key] = value
            }
        }
    }

    private static func loadCheckpointWeights(from directory: URL) throws -> [String: MLXArray] {
        let fileManager = FileManager.default
        let singleFileURL = directory.appendingPathComponent("model.safetensors")
        if fileManager.fileExists(atPath: singleFileURL.path) {
            return try loadArrays(url: singleFileURL)
        }

        // Sharded checkpoints list their files in the index.
        let indexURL = directory.appendingPathComponent("model.safetensors.index.json")
        guard fileManager.fileExists(atPath: indexURL.path) else {
            throw CohereTranscribe2LoaderError.missingWeights(directory)
        }
        let index = try JSONDecoder().decode(SafetensorsIndex.self, from: Data(contentsOf: indexURL))
        var weights: [String: MLXArray] = [:]
        for shard in Set(index.weightMap.values).sorted() {
            // Shard names come from the index; never follow paths out of the model directory.
            guard !shard.contains("/") else { throw CohereTranscribe2LoaderError.missingWeights(directory) }
            weights.merge(try loadArrays(url: directory.appendingPathComponent(shard))) { _, new in new }
        }
        guard !weights.isEmpty else {
            throw CohereTranscribe2LoaderError.missingWeights(directory)
        }
        return weights
    }
}

private struct SafetensorsIndex: Decodable {
    let weightMap: [String: String]

    private enum CodingKeys: String, CodingKey {
        case weightMap = "weight_map"
    }
}
