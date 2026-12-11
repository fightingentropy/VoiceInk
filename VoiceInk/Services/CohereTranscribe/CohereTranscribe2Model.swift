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
    /// Tensors of the named module are missing or don't fit together.
    case mismatchedTensors(String)

    var errorDescription: String? {
        switch self {
        case .missingWeights(let directory):
            return "No Cohere Transcribe 2 weight file was found in \(directory.path)."
        case .quantizationWithoutConfiguration:
            return "The Cohere Transcribe 2 checkpoint is quantized but its config.json has no quantization settings."
        case .mismatchedTensors(let module):
            return "The Cohere Transcribe 2 checkpoint's \(module) tensors are missing or do not match its config.json."
        }
    }
}

// MARK: - Shared blocks

/// A `Linear` layer for `[batch, length, features]` inputs that the
/// encoder's shapeless compiled blocks can replay at any length. Those
/// blocks hold these layers where the checkpoint's weights are unquantized
/// (bfloat16 conversions, original Hugging Face weights, and the pointwise
/// convolutions of quantized checkpoints that are not 8-bit); the loader
/// swaps the quantized ones for `QuantizedLinear`. MLX's `Linear` cannot be
/// replayed: with a bias it uses `addMM`, which cannot infer its output
/// shape (a fatal error), and without one `matmul` of a 3D input restores
/// the leading dimensions at their traced sizes. Here the length is
/// inferred.
final class CohereTranscribe2Linear: Linear {
    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        var y = matmul(x.reshaped([-1, x.dim(-1)]), weight.T)
        if let bias {
            y = y + bias
        }
        return y.reshaped([x.dim(0), -1, y.dim(-1)])
    }
}

final class CohereTranscribe2FeedForward: Module {
    @ModuleInfo var gate_proj: Linear
    @ModuleInfo var up_proj: Linear
    @ModuleInfo var down_proj: Linear
    /// Whether `silu(gate) * up` runs as one compiled kernel instead of two.
    /// That pays off in the decoder, which runs one token at a time and is
    /// bound by kernel count. The encoder's feed-forward blocks gain nothing
    /// from it on their own and are fused within its compiled segments or
    /// the encoder GEMM's kernels.
    private let fusesGating: Bool

    init(hiddenSize: Int, intermediateSize: Int, bias: Bool, fusesGating: Bool = false) {
        self.gate_proj = CohereTranscribe2Linear(hiddenSize, intermediateSize, bias: bias)
        self.up_proj = CohereTranscribe2Linear(hiddenSize, intermediateSize, bias: bias)
        self.down_proj = CohereTranscribe2Linear(intermediateSize, hiddenSize, bias: bias)
        self.fusesGating = fusesGating
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let gate = gate_proj(x)
        let up = up_proj(x)
        return down_proj(fusesGating ? swiGLU(gate, up) : silu(gate) * up)
    }

    /// `residual + scale * self(x)`: two kernels when the projections run on
    /// the encoder GEMM (``CohereTranscribe2EncoderProjection``).
    func callAsFunction(_ x: MLXArray, scale: Float, residual: MLXArray) -> MLXArray {
        guard let gate = gate_proj as? CohereTranscribe2EncoderProjection,
              let up = up_proj as? CohereTranscribe2EncoderProjection,
              let down = down_proj as? CohereTranscribe2EncoderProjection
        else { return residual + scale * self(x) }
        let gated = CohereTranscribe2EncoderProjectionKernels.gatedProjection(x, gate: gate, up: up)
        return CohereTranscribe2EncoderProjectionKernels.residualProjection(gated, down, scale: scale, residual: residual)
    }

    var projections: [Linear] {
        [gate_proj, up_proj, down_proj]
    }
}

/// `silu(gate) * up` in one fused kernel instead of two.
private let swiGLU: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(shapeless: true) { gate, up in
    silu(gate) * up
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
    let ropeBase: Float?
    private let rope: RoPE?
    /// Fused encoder kernels; set by ``prepareFusedEncoderAttention(includesNormsAndRoPE:includesAttentionKernel:)``.
    private var fusedEncoderAttention: CohereTranscribe2FusedEncoderAttention?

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
        self.q_proj = CohereTranscribe2Linear(hiddenSize, headCount * headDimension, bias: projectionBias)
        self.k_proj = CohereTranscribe2Linear(hiddenSize, keyValueHeadCount * headDimension, bias: projectionBias)
        self.v_proj = CohereTranscribe2Linear(hiddenSize, keyValueHeadCount * headDimension, bias: projectionBias)
        self.o_proj = CohereTranscribe2Linear(headCount * headDimension, hiddenSize, bias: outputBias)
        self.q_norm = usesQKNorm ? RMSNorm(dimensions: headDimension, eps: rmsNormEpsilon) : nil
        self.k_norm = usesQKNorm ? RMSNorm(dimensions: headDimension, eps: rmsNormEpsilon) : nil
        self.headCount = headCount
        self.keyValueHeadCount = keyValueHeadCount
        self.headDimension = headDimension
        self.scale = Foundation.pow(Float(headDimension), -0.5)
        self.ropeBase = ropeTheta
        self.rope = ropeTheta.map { RoPE(dimensions: headDimension, traditional: false, base: $0) }
    }

    /// Self attention. With a cache, `x` is appended after the cached positions.
    func selfAttention(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: CohereTranscribe2KVCache? = nil
    ) -> MLXArray {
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
        return o_proj(mergeHeads(attended))
    }

    /// The query, key and value projections of `x`, `[batch, length, heads *
    /// headDimension]` each: from one kernel when they run on the encoder
    /// GEMM (``CohereTranscribe2EncoderProjection``).
    func queryKeyValueProjections(_ x: MLXArray) -> [MLXArray] {
        if let queries = q_proj as? CohereTranscribe2EncoderProjection,
           let keys = k_proj as? CohereTranscribe2EncoderProjection,
           let values = v_proj as? CohereTranscribe2EncoderProjection {
            return CohereTranscribe2EncoderProjectionKernels.project(x, [queries, keys, values])
        }
        return [q_proj(x), k_proj(x), v_proj(x)]
    }

    /// Encoder self-attention, without a mask or cache, of projected
    /// `queries`, `keys` and `values` (`[batch, length, heads *
    /// headDimension]`). Returns the attended values in the same layout,
    /// before the output projection. The fused kernels
    /// (``prepareFusedEncoderAttention(includesNormsAndRoPE:includesAttentionKernel:)``)
    /// replace MLX's norms and RoPE, its attention, or both.
    func encoderSelfAttention(queries: MLXArray, keys: MLXArray, values: MLXArray) -> MLXArray {
        let fused = fusedEncoderAttention?.dtype == queries.dtype ? fusedEncoderAttention : nil
        let (rotatedQueries, rotatedKeys) = fused?.normalizedRotated(queries: queries, keys: keys)
            ?? normalizedRotated(queries: queries, keys: keys)
        if let attended = fused?.attention(queries: rotatedQueries, keys: rotatedKeys, values: values) {
            return attended
        }
        let attended = MLXFast.scaledDotProductAttention(
            queries: rotatedQueries, keys: rotatedKeys, values: splitValues(values), scale: scale, mask: .none
        )
        return mergeHeads(attended)
    }

    /// MLX's per-head norms, then RoPE from position 0, of projected queries
    /// and keys, as `[batch, heads, length, headDimension]`.
    private func normalizedRotated(queries: MLXArray, keys: MLXArray) -> (MLXArray, MLXArray) {
        var queries = splitQueries(queries)
        var keys = splitKeys(keys)
        if let rope {
            queries = rope(queries, offset: 0)
            keys = rope(keys, offset: 0)
        }
        return (queries, keys)
    }

    /// Builds the fused encoder kernels for the loaded norm weights when
    /// those support them; otherwise ``encoderSelfAttention(queries:keys:values:)``
    /// uses MLX's operations. `includesNormsAndRoPE` false leaves the query
    /// and key norms and RoPE to MLX, `includesAttentionKernel` false
    /// attention itself (see ``CohereTranscribe2KernelPolicy``). Returns
    /// whether any kernel is used.
    @discardableResult
    func prepareFusedEncoderAttention(includesNormsAndRoPE: Bool = true, includesAttentionKernel: Bool = true) -> Bool {
        fusedEncoderAttention = CohereTranscribe2FusedEncoderAttention.make(
            attention: self, includesNormsAndRoPE: includesNormsAndRoPE, includesAttentionKernel: includesAttentionKernel
        )
        return usesFusedEncoderAttention
    }

    /// Goes back to MLX's operations.
    func removeFusedEncoderAttention() {
        fusedEncoderAttention = nil
    }

    var usesFusedEncoderAttention: Bool {
        fusedEncoderAttention != nil
    }

    var fusesEncoderNormsAndRoPE: Bool {
        fusedEncoderAttention?.fusesNormsAndRoPE ?? false
    }

    var fusesEncoderAttention: Bool {
        fusedEncoderAttention?.fusesAttention ?? false
    }

    /// The fused encoder kernels on `steps` zero steps, for the loader's
    /// kernel check; none without them.
    func fusedEncoderAttentionCheck(steps: Int) -> [MLXArray] {
        guard let fusedEncoderAttention else { return [] }
        let projected = MLXArray.zeros([1, steps, headCount * headDimension], dtype: fusedEncoderAttention.dtype)
        let (queries, keys) = fusedEncoderAttention.normalizedRotated(queries: projected, keys: projected)
            ?? (splitQueries(projected), splitKeys(projected))
        let attended = fusedEncoderAttention.attention(queries: queries, keys: keys, values: projected)
        return [queries, keys] + (attended.map { [$0] } ?? [])
    }

    /// Cross attention over keys/values from ``projectKeysAndValues(_:)``,
    /// which cover only valid encoder steps and so need no mask.
    func crossAttention(_ x: MLXArray, keys: MLXArray, values: MLXArray) -> MLXArray {
        let attended = MLXFast.scaledDotProductAttention(
            queries: projectQueries(x), keys: keys, values: values, scale: scale, mask: .none
        )
        return o_proj(mergeHeads(attended))
    }

    /// `[batch, heads, length, headDimension]` keys (normalized) and values.
    func projectKeysAndValues(_ source: MLXArray) -> (MLXArray, MLXArray) {
        (splitKeys(k_proj(source)), splitValues(v_proj(source)))
    }

    private func projectQueries(_ x: MLXArray) -> MLXArray {
        splitQueries(q_proj(x))
    }

    /// Projected `[batch, length, heads * headDimension]` keys to normalized
    /// `[batch, heads, length, headDimension]`.
    private func splitKeys(_ keys: MLXArray) -> MLXArray {
        var keys = keys.reshaped([keys.dim(0), -1, keyValueHeadCount, headDimension])
        if let k_norm {
            keys = k_norm(keys)
        }
        return keys.transposed(0, 2, 1, 3)
    }

    /// Projected `[batch, length, heads * headDimension]` values to
    /// `[batch, heads, length, headDimension]`.
    private func splitValues(_ values: MLXArray) -> MLXArray {
        values.reshaped([values.dim(0), -1, keyValueHeadCount, headDimension]).transposed(0, 2, 1, 3)
    }

    /// Projected `[batch, length, heads * headDimension]` queries to
    /// normalized `[batch, heads, length, headDimension]`.
    private func splitQueries(_ queries: MLXArray) -> MLXArray {
        var queries = queries.reshaped([queries.dim(0), -1, headCount, headDimension])
        if let q_norm {
            queries = q_norm(queries)
        }
        return queries.transposed(0, 2, 1, 3)
    }

    /// `[batch, heads, length, headDimension]` to `[batch, length, hidden]`.
    private func mergeHeads(_ attended: MLXArray) -> MLXArray {
        attended.transposed(0, 2, 1, 3).reshaped([attended.dim(0), -1, headCount * headDimension])
    }

    var projections: [Linear] {
        [q_proj, k_proj, v_proj, o_proj]
    }
}

// MARK: - Encoder

/// Depthwise convolution parameters in the checkpoint layout, with the
/// convolution module's BatchNorm folded in (float32). Applied by
/// ``CohereTranscribe2Convolution``'s fused kernel.
final class CohereTranscribe2DepthwiseConvolution: Module {
    /// `[channels, kernelSize, 1]`
    let weight: MLXArray
    /// `[channels]`
    let bias: MLXArray

    init(channels: Int, kernelSize: Int) {
        self.weight = MLXArray.zeros([channels, kernelSize, 1])
        self.bias = MLXArray.zeros([channels])
    }
}

/// The conformer convolution module: pointwise projection with GLU,
/// depthwise convolution, BatchNorm and SiLU, and a pointwise projection.
///
/// The checkpoint's BatchNorm is folded into the depthwise weights at load
/// time (``CohereTranscribe2ModelLoader/foldingBatchNorms(_:)``), so GLU,
/// depthwise convolution, bias and SiLU run as one Metal kernel
/// (``gatedDepthwise(_:)``). Both pointwise projections run as `Linear`
/// layers (the loader drops their kernel axis), so 8-bit checkpoints get
/// them quantized like their other matrices
/// (``CohereTranscribe2ModelLoader/quantizePointwiseConvolutions(_:quantization:dtype:)``);
/// other checkpoints keep them unquantized.
/// The encoder layer applies the three steps itself: the projections join
/// its compiled graphs, or run on the encoder GEMM (which adds the residual
/// in the output projection's kernel), and the depthwise kernel runs between
/// them.
final class CohereTranscribe2Convolution: Module {
    @ModuleInfo var pointwise_conv1: Linear
    let depthwise_conv: CohereTranscribe2DepthwiseConvolution
    @ModuleInfo var pointwise_conv2: Linear
    /// False once the loader found that the fused kernel does not build or
    /// run here: MLX's operations then do its work.
    var fusesDepthwise = true

    init(hiddenSize: Int, kernelSize: Int, bias: Bool) {
        self.pointwise_conv1 = CohereTranscribe2Linear(hiddenSize, hiddenSize * 2, bias: bias)
        self.depthwise_conv = CohereTranscribe2DepthwiseConvolution(channels: hiddenSize, kernelSize: kernelSize)
        self.pointwise_conv2 = CohereTranscribe2Linear(hiddenSize, hiddenSize, bias: bias)
    }

    var projections: [Linear] {
        [pointwise_conv1, pointwise_conv2]
    }

    /// GLU, depthwise convolution, bias and SiLU of `pointwise_conv1`'s
    /// output, over valid time steps only: the depthwise convolution
    /// zero-pads at both ends, exactly as masked padding frames would
    /// contribute.
    func gatedDepthwise(_ projected: MLXArray) -> MLXArray {
        let (weight, bias) = (depthwise_conv.weight, depthwise_conv.bias)
        guard fusesDepthwise else {
            return Self.unfusedGatedDepthwiseConvolution(projected, weight: weight, bias: bias)
        }
        return Self.gatedDepthwiseConvolution(projected, weight: weight, bias: bias)
    }

    /// ``gatedDepthwiseConvolution(_:weight:bias:)`` with MLX's operations,
    /// computed in float32 like the kernel.
    static func unfusedGatedDepthwiseConvolution(_ projected: MLXArray, weight: MLXArray, bias: MLXArray) -> MLXArray {
        let halves = split(projected.asType(.float32), parts: 2, axis: -1)
        let convolved = conv1d(
            halves[0] * sigmoid(halves[1]), weight.asType(.float32), padding: weight.dim(1) / 2, groups: weight.dim(0)
        ) + bias.asType(.float32)
        return (convolved * sigmoid(convolved)).asType(projected.dtype)
    }

    /// `silu(bias + depthwise(GLU(projected)))` in one kernel, accumulated in
    /// float32. `projected` is `[batch, length, 2 * channels]`, `weight`
    /// `[channels, kernelSize, 1]` and `bias` `[channels]`; returns `[batch,
    /// length, channels]` in `projected`'s dtype.
    static func gatedDepthwiseConvolution(_ projected: MLXArray, weight: MLXArray, bias: MLXArray) -> MLXArray {
        let batch = projected.dim(0)
        let length = projected.dim(1)
        let channels = weight.dim(0)
        return gatedDepthwiseKernel(
            [projected, weight, bias],
            template: [("T", projected.dtype)],
            grid: (channels, length, batch),
            threadGroup: (min(channels, 256), 1, 1),
            outputShapes: [[batch, length, channels]],
            outputDTypes: [projected.dtype]
        )[0]
    }

    /// One thread per output element.
    private static let gatedDepthwiseKernel = MLXFast.metalKernel(
        name: "cohere_transcribe2_glu_depthwise_silu",
        inputNames: ["projected", "weight", "bias"],
        outputNames: ["out"],
        source: """
            const int channels = weight_shape[0];
            const int kernel_size = weight_shape[1];
            const int length = projected_shape[1];
            const int c = thread_position_in_grid.x;
            const int t = thread_position_in_grid.y;
            const int b = thread_position_in_grid.z;
            const device T* rows = projected + size_t(b) * length * 2 * channels;
            float acc = float(bias[c]);
            for (int k = 0; k < kernel_size; ++k) {
                const int s = t + k - kernel_size / 2;
                if (s < 0 || s >= length) {
                    continue;
                }
                const float value = float(rows[size_t(s) * 2 * channels + c]);
                const float gate = float(rows[size_t(s) * 2 * channels + channels + c]);
                acc += value / (1.0f + metal::exp(-gate)) * float(weight[c * kernel_size + k]);
            }
            out[(size_t(b) * length + t) * channels + c] = static_cast<T>(acc / (1.0f + metal::exp(-acc)));
            """
    )
}

/// Strided 2D convolutions that downsample time and frequency, then a
/// projection to the model width. Layer indices match the checkpoint, with
/// parameter-free activations in between.
final class CohereTranscribe2Subsampler: Module {
    @ModuleInfo var layers: [UnaryLayer]
    @ModuleInfo var linear: Linear
    /// Input frame multiple that makes every stage's output time a multiple of 8.
    private let frameAlignment: Int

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
        self.frameAlignment = 8 * Int(Foundation.pow(Double(stride), Double(stageCount)))
    }

    var computeDType: DType {
        (layers.first as? Conv2d)?.weight.dtype ?? .float32
    }

    /// `features` is `[batch, frames, melBins]`. Returns the projected
    /// states of the valid output frames only.
    func callAsFunction(_ features: MLXArray, validFrameCount: Int) -> MLXArray {
        // MLX only has a fast depthwise convolution kernel when the output
        // time and frequency sizes are multiples of 8. Zero frames appended
        // here (masked like any padding, and indistinguishable from the
        // convolutions' own zero padding) round every stage's output time up
        // to one; the valid frames come out the same.
        let alignedFrames = (features.dim(1) + frameAlignment - 1) / frameAlignment * frameAlignment
        var x = MLX.padded(features, widths: [0, IntOrPair((0, alignedFrames - features.dim(1))), 0])
        var validFrames = validFrameCount
        x = x * Self.timeMask(length: validFrames, time: x.dim(1), dtype: x.dtype).expandedDimensions(axis: -1)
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
        x = x[0..., ..<validFrames].transposed(0, 1, 3, 2).reshaped([batch, validFrames, -1])
        return linear(x)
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

    /// `x` holds only valid time steps, so attention needs no mask.
    ///
    /// Attention and the convolution module's depthwise kernel run between
    /// three segments, which run as compiled graphs when the layer
    /// ``compilesSegments``. Layers whose projections run on the encoder GEMM
    /// (``CohereTranscribe2EncoderProjection``) need none: its kernels apply
    /// SwiGLU, biases, scaling and residuals themselves. With `compiled`
    /// false (tests compare against it), the segments run op by op.
    func callAsFunction(_ x: MLXArray, compiled: Bool = true) -> MLXArray {
        let compiled = compiled && compilesSegments
        let projected = compiled ? compiledBeforeAttention([x]) : beforeAttention([x])
        let attended = self_attn.encoderSelfAttention(
            queries: projected[1], keys: projected[2], values: projected[3]
        )
        let attentionOutput = [projected[0], attended]
        let convolutionInput = compiled
            ? compiledBeforeDepthwise(attentionOutput) : beforeDepthwise(attentionOutput)
        let convolutionOutput = [convolutionInput[0], conv.gatedDepthwise(convolutionInput[1])]
        return (compiled ? compiledAfterDepthwise(convolutionOutput) : afterDepthwise(convolutionOutput))[0]
    }

    /// Whether the segments may run as compiled graphs: only if every
    /// projection in them can be replayed at a new length, where a shapeless
    /// graph infers every output shape again. MLX's quantized projections and
    /// ``CohereTranscribe2Linear`` can; MLX's `Linear` cannot (see
    /// ``CohereTranscribe2Linear``), and neither can the encoder GEMM, a
    /// custom kernel whose output shape is fixed when it is called.
    var compilesSegments: Bool {
        projections.allSatisfy {
            ($0 is QuantizedLinear && !($0 is CohereTranscribe2EncoderProjection)) || $0 is CohereTranscribe2Linear
        }
    }

    /// Every projection in the layer.
    var projections: [Linear] {
        feed_forward1.projections + self_attn.projections + conv.projections + feed_forward2.projections
    }

    /// Every projection of the layer on `steps` zero steps in `dtype`, op
    /// by op and without attention or the depthwise convolution: the encoder
    /// GEMM's kernels for the layer's projections on it, for the loader's
    /// kernel check.
    func projectionCheck(steps: Int, dtype: DType) -> [MLXArray] {
        let x = MLXArray.zeros([1, steps, norm_self_att.weight.dim(0)], dtype: dtype)
        let attended = MLXArray.zeros([1, steps, self_attn.headCount * self_attn.headDimension], dtype: dtype)
        return beforeAttention([x]) + beforeDepthwise([x, attended]) + afterDepthwise([x, x])
    }

    /// The first feed-forward block, then the attention projections:
    /// `[residual stream, queries, keys, values]`.
    private func beforeAttention(_ inputs: [MLXArray]) -> [MLXArray] {
        let x = feed_forward1(norm_feed_forward1(inputs[0]), scale: feedForwardScale, residual: inputs[0])
        return [x] + self_attn.queryKeyValueProjections(norm_self_att(x))
    }

    /// Attention's output projection and residual, then the convolution
    /// module's input projection, from `[residual stream, attended]`:
    /// `[residual stream, projected]`.
    private func beforeDepthwise(_ inputs: [MLXArray]) -> [MLXArray] {
        let x = Self.adding(self_attn.o_proj, of: inputs[1], to: inputs[0])
        return [x, conv.pointwise_conv1(norm_conv(x))]
    }

    /// The convolution module's output projection and residual, then the
    /// second feed-forward block, from `[residual stream, gated]`.
    private func afterDepthwise(_ inputs: [MLXArray]) -> [MLXArray] {
        let x = Self.adding(conv.pointwise_conv2, of: inputs[1], to: inputs[0])
        return [feed_forward2(norm_feed_forward2(x), scale: feedForwardScale, residual: x)]
    }

    /// `residual + projection(x)`, in one kernel when `projection` runs on
    /// the encoder GEMM.
    private static func adding(_ projection: Linear, of x: MLXArray, to residual: MLXArray) -> MLXArray {
        guard let projection = projection as? CohereTranscribe2EncoderProjection else {
            return residual + projection(x)
        }
        return CohereTranscribe2EncoderProjectionKernels.residualProjection(x, projection, scale: nil, residual: residual)
    }

    // Compiling fuses the elementwise chains (SwiGLU, bias and residual
    // additions) and replays each graph without rebuilding it op by op.
    // Shapeless, so one trace serves every clip length. The weights are
    // captured as constants; they never change after loading. Attention and
    // the depthwise kernel stay outside: a custom kernel's output shape is
    // fixed when it is built, and MLX picks attention's fused kernel or its
    // unfused fallback by the length when the graph is built, which a replay
    // would not redo. Layers on the encoder GEMM are never compiled.

    private lazy var compiledBeforeAttention: ([MLXArray]) -> [MLXArray] = compile(shapeless: true) {
        [unowned self] inputs in beforeAttention(inputs)
    }

    private lazy var compiledBeforeDepthwise: ([MLXArray]) -> [MLXArray] = compile(shapeless: true) {
        [unowned self] inputs in beforeDepthwise(inputs)
    }

    private lazy var compiledAfterDepthwise: ([MLXArray]) -> [MLXArray] = compile(shapeless: true) {
        [unowned self] inputs in afterDepthwise(inputs)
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

    /// Returns `[batch, validSteps, hidden]` states.
    ///
    /// The layers only see valid steps: padding steps would only ever reach
    /// them through attention keys and the depthwise convolution, where they
    /// were masked out or zeroed, so dropping them changes nothing and lets
    /// attention and the convolution module run without masks.
    func callAsFunction(_ features: MLXArray, validFrameCount: Int) -> MLXArray {
        var x = subsampler(features, validFrameCount: validFrameCount)
        for layer in layers {
            x = layer(x)
        }
        return out_norm(x)
    }
}

// MARK: - Decoder

/// Self-attention keys and values, grown by concatenation.
///
/// The pipelined decoder queues step n + 1 while step n still reads the
/// cache, so an in-place write into a preallocated buffer could never take
/// over that buffer and would copy all of it every token. Concatenating
/// copies only the positions so far, which stay short for one clip.
final class CohereTranscribe2KVCache: @unchecked Sendable {
    private(set) var offset = 0
    /// `[batch, keyValueHeads, offset, headDimension]`, nil while empty.
    private(set) var keys: MLXArray?
    /// Like ``keys``.
    private(set) var values: MLXArray?

    func update(keys newKeys: MLXArray, values newValues: MLXArray) -> (MLXArray, MLXArray) {
        if let keys, let values {
            self.keys = concatenated([keys, newKeys], axis: 2)
            self.values = concatenated([values, newValues], axis: 2)
        } else {
            keys = newKeys
            values = newValues
        }
        offset += newKeys.dim(2)
        return (keys!, values!)
    }

    /// Forgets the cached positions.
    func reset() {
        offset = 0
        keys = nil
        values = nil
    }
}

/// Per-clip decoder state: the encoder output projected into every layer's
/// cross-attention keys and values, plus the self-attention caches.
final class CohereTranscribe2DecoderState: @unchecked Sendable {
    let crossAttentionKeysAndValues: [(MLXArray, MLXArray)]
    let selfAttentionCaches: [CohereTranscribe2KVCache]
    /// A boolean scalar, true when every encoder output value is finite.
    /// Lazy: evaluate it together with the first token.
    let encoderOutputIsFinite: MLXArray

    init(
        crossAttentionKeysAndValues: [(MLXArray, MLXArray)],
        selfAttentionCaches: [CohereTranscribe2KVCache],
        encoderOutputIsFinite: MLXArray
    ) {
        self.crossAttentionKeysAndValues = crossAttentionKeysAndValues
        self.selfAttentionCaches = selfAttentionCaches
        self.encoderOutputIsFinite = encoderOutputIsFinite
    }
}

final class CohereTranscribe2DecoderLayer: Module {
    let self_attn: CohereTranscribe2Attention
    let encoder_attn: CohereTranscribe2Attention
    let mlp: CohereTranscribe2FeedForward
    let input_layernorm: RMSNorm
    let post_attention_layernorm: RMSNorm
    let final_layernorm: RMSNorm

    private let ropeTheta: Float
    /// Fused kernels for single-token steps; set by ``prepareFusedStep()``.
    private var fusedStep: CohereTranscribe2FusedDecoderStep?

    init(config: CohereTranscribe2ModelConfig.DecoderConfig) {
        self.ropeTheta = config.ropeTheta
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
            hiddenSize: config.hiddenSize,
            intermediateSize: config.intermediateSize,
            bias: config.mlpBias,
            fusesGating: true
        )
        self.input_layernorm = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEpsilon)
        self.post_attention_layernorm = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEpsilon)
        self.final_layernorm = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEpsilon)
    }

    func callAsFunction(
        _ x: MLXArray,
        crossAttentionKeys: MLXArray,
        crossAttentionValues: MLXArray,
        cache: CohereTranscribe2KVCache
    ) -> MLXArray {
        if let fusedStep, fusedStep.supports(x) {
            return fusedStep(
                x, crossAttentionKeys: crossAttentionKeys, crossAttentionValues: crossAttentionValues, cache: cache
            )
        }
        let selfAttentionMask: MLXFast.ScaledDotProductAttentionMaskMode = x.dim(1) > 1 ? .causal : .none
        var x = x + self_attn.selfAttention(input_layernorm(x), mask: selfAttentionMask, cache: cache)
        x = x + encoder_attn.crossAttention(
            post_attention_layernorm(x), keys: crossAttentionKeys, values: crossAttentionValues
        )
        return x + mlp(final_layernorm(x))
    }

    /// Captures this layer's loaded weights for the fused single-token
    /// kernels when those support them (4- or 8-bit affine projections);
    /// otherwise the layer keeps the regular path. Returns whether the
    /// kernels are used.
    @discardableResult
    func prepareFusedStep() -> Bool {
        fusedStep = CohereTranscribe2FusedDecoderStep.make(layer: self, ropeBase: ropeTheta)
        return usesFusedStep
    }

    /// Goes back to the regular path.
    func removeFusedStep() {
        fusedStep = nil
    }

    var usesFusedStep: Bool {
        fusedStep != nil
    }

    /// One fused step of a zero token from an empty cache, for the loader's
    /// kernel check; none without the fused kernels.
    func fusedStepCheck() -> [MLXArray] {
        guard let fusedStep else { return [] }
        let dtype = input_layernorm.weight.dtype
        let token = MLXArray.zeros([1, 1, input_layernorm.weight.dim(0)], dtype: dtype)
        let encoderStep = MLXArray.zeros([1, encoder_attn.headCount, 1, encoder_attn.headDimension], dtype: dtype)
        return [fusedStep(
            token, crossAttentionKeys: encoderStep, crossAttentionValues: encoderStep, cache: CohereTranscribe2KVCache()
        )]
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
    /// `features` is `[1, frames, melBins]`: the encoder keeps only the first
    /// `validFrameCount` frames, so clips of different lengths can't share a
    /// batch. `selfAttentionCaches` are reset and reused. The encoder computes
    /// in `encoderDType` when given (its weights are promoted to it), else in
    /// the dtype its weights are stored in.
    func prepareDecoderState(
        features: MLXArray,
        validFrameCount: Int,
        selfAttentionCaches: [CohereTranscribe2KVCache],
        encoderDType: DType? = nil
    ) -> CohereTranscribe2DecoderState {
        let encoded = encoder(features.asType(encoderDType ?? computeDType), validFrameCount: validFrameCount)
        // The decoder keeps the checkpoint dtype.
        let memory = decoder.proj(encoded.asType(decoder.norm.weight.dtype))
        let crossAttentionKeysAndValues = decoder.layers.map { $0.encoder_attn.projectKeysAndValues(memory) }
        selfAttentionCaches.forEach { $0.reset() }
        return CohereTranscribe2DecoderState(
            crossAttentionKeysAndValues: crossAttentionKeysAndValues,
            selfAttentionCaches: selfAttentionCaches,
            encoderOutputIsFinite: isFinite(encoded).all()
        )
    }

    /// Logits `[batch, 1, vocabulary]` for the last of `inputIDs`, which are
    /// appended after the positions already in `state`. Greedy decoding only
    /// reads the last position, so the output projection skips the others.
    func decode(_ inputIDs: MLXArray, state: CohereTranscribe2DecoderState) -> MLXArray {
        var hiddenStates = decoder(inputIDs, state: state)
        if hiddenStates.dim(1) > 1 {
            hiddenStates = hiddenStates[0..., (hiddenStates.dim(1) - 1)...]
        }
        if let proj_out {
            return proj_out(hiddenStates)
        }
        return decoder.embed_tokens.asLinear(hiddenStates)
    }

    func makeSelfAttentionCaches() -> [CohereTranscribe2KVCache] {
        decoder.layers.map { _ in CohereTranscribe2KVCache() }
    }

    /// Kernel families the loader replaced with MLX's operations because
    /// they failed to build or run (``CohereTranscribe2ModelLoader/checkKernels(of:evaluate:)``).
    var failedKernels: [CohereTranscribe2KernelFamily] = []

    /// The kernel policy the model was loaded with.
    var kernelPolicy = CohereTranscribe2KernelPolicy.detected

    /// The fast paths this model runs with, read from its loaded modules.
    var fastPaths: CohereTranscribe2FastPaths {
        let pointwiseConvolutions = encoder.layers.flatMap(\.conv.projections)
        let encoderProjections = encoder.layers.flatMap(\.projections)
        return CohereTranscribe2FastPaths(
            fusedDecoderLayers: decoder.layers.filter(\.usesFusedStep).count,
            decoderLayers: decoder.layers.count,
            encoderDType: computeDType,
            keepsFloat16Subnormals: CohereTranscribe2ModelLoader.gpuKeepsFloat16Subnormals,
            neuralAccelerators: kernelPolicy.neuralAccelerators,
            gemmEncoderProjections: encoderProjections.filter { $0 is CohereTranscribe2EncoderProjection }.count,
            encoderProjections: encoderProjections.count,
            fusedNormRoPEEncoderLayers: encoder.layers.filter(\.self_attn.fusesEncoderNormsAndRoPE).count,
            fusedAttentionEncoderLayers: encoder.layers.filter(\.self_attn.fusesEncoderAttention).count,
            fusedDepthwiseEncoderLayers: encoder.layers.filter(\.conv.fusesDepthwise).count,
            quantizedPointwiseConvolutions: pointwiseConvolutions.filter { $0 is QuantizedLinear }.count,
            pointwiseConvolutions: pointwiseConvolutions.count,
            compiledEncoderLayers: encoder.layers.filter(\.compilesSegments).count,
            encoderLayers: encoder.layers.count,
            failedKernels: failedKernels,
            commandBufferLimitMB: getenv("MLX_MAX_MB_PER_BUFFER").flatMap { Int(String(cString: $0)) }
        )
    }

    /// Arrays whose evaluation runs every kernel of `family` that the model
    /// uses, on a few zero steps, in each dtype the runtime may run it in
    /// (the encoder's, and float32 for a clip encoded again); empty when the
    /// model uses none. Layers of the same sizes and types share their
    /// kernels, so only the first of each kind runs.
    func kernelCheck(_ family: CohereTranscribe2KernelFamily) -> [MLXArray] {
        let steps = 2
        let encoderDTypes = computeDType == .float32 ? [DType.float32] : [computeDType, .float32]
        switch family {
        case .encoderProjections:
            var kinds = Set<String>()
            return encoder.layers.filter { layer in
                layer.projections.contains { $0 is CohereTranscribe2EncoderProjection }
                    && kinds.insert(layer.projections.map { Self.kind($0) }.joined(separator: ", ")).inserted
            }.flatMap { layer in
                encoderDTypes.flatMap { layer.projectionCheck(steps: steps, dtype: $0) }
            }
        case .depthwiseConvolution:
            guard let convolution = encoder.layers.map(\.conv).first(where: \.fusesDepthwise) else { return [] }
            let channels = convolution.depthwise_conv.weight.dim(0)
            return encoderDTypes.map { convolution.gatedDepthwise(MLXArray.zeros([1, steps, 2 * channels], dtype: $0)) }
        case .encoderAttention:
            var kinds = Set<String>()
            return encoder.layers.map(\.self_attn).filter { attention in
                attention.usesFusedEncoderAttention && kinds.insert(Self.kind(of: attention)).inserted
            }.flatMap { $0.fusedEncoderAttentionCheck(steps: steps) }
        case .decoderSteps:
            return decoder.layers.flatMap { $0.fusedStepCheck() }
        }
    }

    /// Replaces `family`'s kernels with MLX's operations.
    func removeKernels(_ family: CohereTranscribe2KernelFamily) {
        failedKernels.append(family)
        switch family {
        case .encoderProjections:
            CohereTranscribe2ModelLoader.useMLXProjections(in: self)
        case .depthwiseConvolution:
            encoder.layers.forEach { $0.conv.fusesDepthwise = false }
        case .encoderAttention:
            encoder.layers.forEach { $0.self_attn.removeFusedEncoderAttention() }
        case .decoderSteps:
            decoder.layers.forEach { $0.removeFusedStep() }
        }
    }

    /// What decides a projection's kernels: its type, sizes and quantization.
    private static func kind(_ projection: Linear) -> String {
        let quantization = (projection as? QuantizedLinear).map {
            "\($0.bits) bits, groups of \($0.groupSize), \($0.mode), scales \($0.scales.dtype)"
        }
        return "\(type(of: projection)) \(projection.shape) bias \(projection.bias != nil) \(quantization ?? "")"
    }

    /// What decides an attention module's fused kernels.
    private static func kind(of attention: CohereTranscribe2Attention) -> String {
        "\(attention.q_norm.map { "\($0.weight.dtype)" } ?? "") \(attention.headCount)x\(attention.headDimension) "
            + "\(attention.fusesEncoderNormsAndRoPE) \(attention.fusesEncoderAttention)"
    }
}

/// Groups of custom Metal kernels, each replaced by MLX's operations on its
/// own when it fails at load.
enum CohereTranscribe2KernelFamily: String, CaseIterable, Sendable, CustomStringConvertible {
    case encoderProjections = "encoder GEMM"
    case depthwiseConvolution = "GLU and depthwise convolution"
    case encoderAttention = "encoder attention"
    case decoderSteps = "decoder steps"

    var description: String { rawValue }
}

/// The optional fast paths a loaded model runs with. Each one falls back to
/// the regular path, without an error, when the checkpoint or GPU doesn't
/// suit it, or its kernels fail at load, so the loader logs them once per
/// load.
struct CohereTranscribe2FastPaths: Equatable, CustomStringConvertible {
    /// Decoder layers whose single-token steps run as fused kernels (4- or
    /// 8-bit affine projections in bfloat16 or float16), of `decoderLayers`.
    let fusedDecoderLayers: Int
    let decoderLayers: Int
    /// The dtype the encoder computes in: float16 only if
    /// `keepsFloat16Subnormals`.
    let encoderDType: DType
    /// ``CohereTranscribe2ModelLoader/gpuKeepsFloat16Subnormals``.
    let keepsFloat16Subnormals: Bool
    /// Whether the model was loaded for a GPU where MLX multiplies on neural
    /// accelerators (``CohereTranscribe2KernelPolicy/neuralAccelerators``:
    /// ``CohereTranscribe2ModelLoader/gpuHasNeuralAccelerators`` unless a
    /// test chose otherwise): the encoder's projections and attention then
    /// stay on MLX's kernels.
    let neuralAccelerators: Bool
    /// Encoder projections on the encoder GEMM
    /// (``CohereTranscribe2EncoderProjection``: those 8-bit affine), of
    /// `encoderProjections`.
    let gemmEncoderProjections: Int
    let encoderProjections: Int
    /// Encoder layers whose query and key norms and RoPE run as one kernel
    /// (half-precision weights, macOS 15 or later), of `encoderLayers`.
    let fusedNormRoPEEncoderLayers: Int
    /// Encoder layers whose attention runs on the fused attention kernel
    /// (half-precision weights), of `encoderLayers`.
    let fusedAttentionEncoderLayers: Int
    /// Encoder layers whose GLU, depthwise convolution and SiLU run as one
    /// kernel, of `encoderLayers`.
    let fusedDepthwiseEncoderLayers: Int
    /// Encoder pointwise convolutions that run quantized, of
    /// `pointwiseConvolutions`: those of 8-bit checkpoints (see
    /// ``CohereTranscribe2ModelLoader/quantizePointwiseConvolutions(_:quantization:dtype:)``).
    let quantizedPointwiseConvolutions: Int
    let pointwiseConvolutions: Int
    /// Encoder layers whose segments run compiled (see
    /// ``CohereTranscribe2EncoderLayer/compilesSegments``), of `encoderLayers`.
    let compiledEncoderLayers: Int
    let encoderLayers: Int
    /// Kernel families that failed to build or run at load and were
    /// replaced by MLX's operations.
    let failedKernels: [CohereTranscribe2KernelFamily]
    /// The limit on the inputs of one command buffer, in MB, requested from
    /// MLX through `MLX_MAX_MB_PER_BUFFER` (set by `CohereTranscribe2Runtime`;
    /// MLX reads it once, when it first uses the GPU); nil for MLX's default.
    let commandBufferLimitMB: Int?

    var description: String {
        let subnormals = keepsFloat16Subnormals ? "keeps" : "flushes"
        let accelerators = neuralAccelerators ? ", has neural accelerators" : ""
        let failures = failedKernels.isEmpty
            ? "" : "kernels replaced after failing: \(failedKernels.map(\.rawValue).joined(separator: ", ")); "
        let commandBuffers = commandBufferLimitMB.map { "up to \($0) MB of inputs" } ?? "MLX's default size"
        return "fused decoder steps in \(fusedDecoderLayers)/\(decoderLayers) layers; "
            + "encoder in \(encoderDType) (GPU \(subnormals) float16 subnormals\(accelerators)); "
            + "\(gemmEncoderProjections)/\(encoderProjections) encoder projections on the quantized GEMM; "
            + "fused query/key norms and RoPE in \(fusedNormRoPEEncoderLayers)/\(encoderLayers), "
            + "attention in \(fusedAttentionEncoderLayers)/\(encoderLayers), "
            + "GLU and depthwise convolution in \(fusedDepthwiseEncoderLayers)/\(encoderLayers) encoder layers; "
            + "\(quantizedPointwiseConvolutions)/\(pointwiseConvolutions) pointwise convolutions quantized; "
            + "\(compiledEncoderLayers)/\(encoderLayers) encoder layers compiled; "
            + failures
            + "command buffers of \(commandBuffers)"
    }
}

/// The encoder kernels the loader may use. The app always loads with
/// ``detected``, what this Mac supports; tests and the profiler load with
/// other values to run the configurations of Macs they don't run on.
struct CohereTranscribe2KernelPolicy: Equatable, Sendable {
    /// Whether the encoder's query and key norms and RoPE may run as one
    /// kernel. It is only built where it rounds like MLX's operations
    /// (``CohereTranscribe2FusedEncoderAttention/normalizesWithMLXRounding``,
    /// checked at runtime on macOS 15 or later). Otherwise MLX handles
    /// the norms and RoPE. Bfloat16 always uses MLX for both operations.
    var fusesEncoderNormsAndRoPE: Bool
    /// Whether to load as for a GPU where MLX multiplies on neural
    /// accelerators (``CohereTranscribe2ModelLoader/gpuHasNeuralAccelerators``):
    /// the encoder then keeps MLX's quantized projections, in its compiled
    /// segments, and MLX's attention.
    var neuralAccelerators: Bool

    static let detected = Self(
        fusesEncoderNormsAndRoPE: CohereTranscribe2FusedEncoderAttention.normalizesWithMLXRounding,
        neuralAccelerators: CohereTranscribe2ModelLoader.gpuHasNeuralAccelerators
    )
}

// MARK: - Loading

enum CohereTranscribe2ModelLoader {
    private static let logger = Logger(subsystem: "com.fightingentropy.voiceink", category: "CohereTranscribe2Loader")

    /// The encoder's floating-point tensors (unquantized weights, quantization
    /// scales and biases, norms) are cast to float16 at load when the GPU
    /// keeps float16 subnormals, so the encoder runs in it; otherwise they
    /// keep the checkpoint dtype. Its quantized matmuls are about 7% faster in
    /// float16 than in bfloat16 and more precise. Its largest activations
    /// stay inside float16's 65,504 range: the largest measured over 406
    /// clips (speech, non-speech and silence) was 29,440, in the first
    /// feed-forward block's hidden states of layer 45, about 2.2x below it
    /// (independent of loudness, because features are normalized). A clip
    /// whose encoder output is not finite anyway is encoded again in
    /// float32 (`CohereTranscribe2Runtime`). Norm statistics, softmax and
    /// matmul accumulation stay float32 inside the kernels. The decoder
    /// keeps the checkpoint dtype: float16 made its single-token steps
    /// slightly slower.
    static var encoderDType: DType? {
        gpuKeepsFloat16Subnormals ? .float16 : nil
    }

    /// About 40% of the 8-bit checkpoint's encoder quantization scales are
    /// float16 subnormals, and the Metal Shading Language specification
    /// (section 8.1) lets GPUs flush those to zero, which would zero whole
    /// weight groups. Checked once per process.
    static var gpuKeepsFloat16Subnormals: Bool {
        float16ScaleCheck.keepsScales
    }

    /// Whether the loader puts the encoder's 8-bit projections on the encoder
    /// GEMM: not where MLX multiplies on the GPU's neural accelerators
    /// (``gpuHasNeuralAccelerators``, or a ``CohereTranscribe2KernelPolicy``
    /// that loads as for such a GPU), nor where the GEMM's kernel failed to
    /// build or run in the float16 check.
    static var usesEncoderGEMM: Bool {
        float16ScaleCheck.gemmRuns
    }

    private static let float16ScaleCheck = checkSubnormalScales(
        dtype: .float16, includesEncoderGEMM: !gpuHasNeuralAccelerators
    )

    /// Whether quantized products keep `dtype` scales of 2^-16, the encoder
    /// GEMM's included: see ``checkSubnormalScales(dtype:includesEncoderGEMM:)``.
    static func quantizedProductsKeepSubnormalScales(dtype: DType) -> Bool {
        checkSubnormalScales(dtype: dtype, includesEncoderGEMM: true).keepsScales
    }

    /// Multiplies ones by an 8-bit matrix whose codes are all 255 and whose
    /// scales are 2^-16 (a float16 subnormal, converted from bfloat16 like
    /// checkpoint scales), with MLX's matrix-vector and matrix-matrix kernels
    /// and, if `includesEncoderGEMM`, with the encoder GEMM. Flushed scales
    /// zero the result; kept ones give it to within the output dtype's
    /// rounding. Kernels that fail to build or run are caught (see
    /// ``evaluateCatchingErrors(_:)``): MLX's then count as flushing the
    /// scales, and the GEMM, `gemmRuns` false, is left out.
    ///
    /// The matrix has the sizes, group size and bias of the standard model's
    /// first pointwise convolution, so the encoder GEMM kernel built here is
    /// one that model's encoder uses anyway (MLX builds its own quantized
    /// kernels per type, group size and bits).
    static func checkSubnormalScales(
        dtype: DType, includesEncoderGEMM: Bool
    ) -> (keepsScales: Bool, gemmRuns: Bool) {
        let groupSize = 64
        let bits = 8
        let inputSize = 1280
        let outputSize = 2560
        let scale: Float = 0x1p-16
        let weight = MLXArray.full([outputSize, inputSize * bits / 32], values: MLXArray(UInt32.max))
        let groupShape = [outputSize, inputSize / groupSize]
        let scales = MLXArray.full(groupShape, values: MLXArray(scale)).asType(.bfloat16).asType(dtype)
        let biases = MLXArray.zeros(groupShape, dtype: dtype)
        let expected = Float(inputSize * 255) * scale
        // One row runs MLX's matrix-vector kernel; 64 rows are more than any
        // GPU's matrix-vector limit. Nil if the product fails.
        func keepsScales(_ product: (MLXArray) -> MLXArray) -> Bool? {
            let errors = [1, 64].map { rows in
                abs(product(MLXArray.ones([rows, inputSize], dtype: dtype)).asType(.float32) - expected).max()
            }
            guard (try? evaluateCatchingErrors(errors)) != nil else { return nil }
            return errors.allSatisfy { $0.item(Float.self) <= expected * 1e-2 }
        }
        let mlxKeepsScales = keepsScales {
            quantizedMM($0, weight, scales: scales, biases: biases, transpose: true, groupSize: groupSize, bits: bits)
        } ?? false
        guard includesEncoderGEMM else { return (mlxKeepsScales, false) }
        let projection = CohereTranscribe2EncoderProjection(
            weight: CohereTranscribe2EncoderProjectionKernels.kernelLayout(weight),
            bias: MLXArray.zeros([outputSize], dtype: dtype),
            scales: scales, biases: biases, groupSize: groupSize, bits: bits, mode: .affine
        )
        guard let gemmKeepsScales = keepsScales({ projection($0) }) else {
            logger.error("The Cohere Transcribe 2 encoder GEMM failed to run; the encoder keeps MLX's quantized projections")
            return (mlxKeepsScales, false)
        }
        return (mlxKeepsScales && gemmKeepsScales, true)
    }

    /// Whether MLX multiplies matrices on the GPU's neural accelerators (M5
    /// and later, from macOS 26.2): MLX's `is_nax_available()`
    /// (mlx/backend/metal/device.h), with the architecture MLX reads, its
    /// `MLX_METAL_GPU_ARCH` override included. There the encoder keeps MLX's
    /// quantized projections and attention: the encoder GEMM and attention
    /// kernel were only measured faster than MLX's kernels for GPUs without
    /// them.
    static let gpuHasNeuralAccelerators: Bool = {
        guard #available(macOS 26.2, *) else { return false }
        let override = ProcessInfo.processInfo.environment["MLX_METAL_GPU_ARCH"] ?? ""
        return architectureHasNeuralAccelerators(override.isEmpty ? GPU.deviceInfo().architecture : override)
    }()

    /// MLX's test for a Metal architecture name such as `applegpu_g17s`: the
    /// generation, from the two digits before the last character, is 17 or
    /// later (18 or later for phone GPUs, ending in `p`).
    static func architectureHasNeuralAccelerators(_ name: String) -> Bool {
        let characters = Array(name.utf8)
        guard characters.count >= 3 else { return false }
        func digit(_ character: UInt8) -> Int {
            (UInt8(ascii: "0") ... UInt8(ascii: "9")).contains(character) ? Int(character - UInt8(ascii: "0")) : 0
        }
        let generation = 10 * digit(characters[characters.count - 3]) + digit(characters[characters.count - 2])
        return generation >= (characters.last == UInt8(ascii: "p") ? 18 : 17)
    }

    /// Loads a checkpoint (MLX conversions, quantized or not, and the
    /// original Hugging Face weights). The encoder computes in
    /// `encoderDType` when given, else in the checkpoint dtype; the default
    /// is ``encoderDType`` (tests load the other choice too). Its kernels
    /// follow `kernelPolicy`. Throws when the checkpoint's tensors don't
    /// match its config.
    static func loadModel(
        config: CohereTranscribe2ModelConfig,
        from directory: URL,
        encoderDType: DType? = CohereTranscribe2ModelLoader.encoderDType,
        kernelPolicy: CohereTranscribe2KernelPolicy = .detected
    ) throws -> CohereTranscribe2ConditionalGenerationModel {
        let model = CohereTranscribe2ConditionalGenerationModel(config: config)
        model.kernelPolicy = kernelPolicy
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
            let packedPaths = quantizedPaths.union(
                quantizePointwiseConvolutions(&weights, quantization: quantization, dtype: encoderDType)
            )
            // Swap exactly the layers that now have packed weights.
            quantize(
                model: model,
                groupSize: quantization.groupSize,
                bits: quantization.bits,
                filter: { path, module in
                    packedPaths.contains(path) && (module is Linear || module is Embedding)
                }
            )
            if usesEncoderGEMM && !kernelPolicy.neuralAccelerators {
                useEncoderKernels(in: model, weights: &weights)
            }
        }

        let expectedShapes = Dictionary(
            uniqueKeysWithValues: model.parameters().flattened().map { ($0.0, $0.1.shape) }
        )
        weights = convertConvolutionLayouts(weights, expectedShapes: expectedShapes)
        weights = try foldingBatchNorms(weights)
        if let encoderDType {
            weights = castingEncoderTensors(weights, to: encoderDType)
        } else {
            logger.notice("The Cohere Transcribe 2 encoder keeps the checkpoint dtype (GPU \(gpuKeepsFloat16Subnormals ? "keeps" : "flushes", privacy: .public) float16 subnormals)")
        }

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
        // Every weight computed at load (quantized, rearranged, folded or
        // cast) is built here, in one evaluation.
        eval(model)
        model.encoder.layers.forEach {
            $0.self_attn.prepareFusedEncoderAttention(
                includesNormsAndRoPE: kernelPolicy.fusesEncoderNormsAndRoPE,
                includesAttentionKernel: !kernelPolicy.neuralAccelerators
            )
        }
        model.decoder.layers.forEach { $0.prepareFusedStep() }
        checkKernels(of: model)
        logger.notice("Cohere Transcribe 2 fast paths: \(model.fastPaths.description, privacy: .public)")
        return model
    }

    /// Runs each custom kernel family the model uses once, on zeros, and
    /// replaces any that fails to build or run with MLX's operations (see
    /// ``CohereTranscribe2ConditionalGenerationModel/kernelCheck(_:)``). MLX
    /// builds a kernel when it is first evaluated, and an error there would
    /// otherwise end the process at the first transcription. `evaluate` is
    /// ``evaluateCatchingErrors(_:)`` (tests stand in for it).
    static func checkKernels(
        of model: CohereTranscribe2ConditionalGenerationModel,
        evaluate: (CohereTranscribe2KernelFamily, [MLXArray]) throws -> Void = {
            try CohereTranscribe2ModelLoader.evaluateCatchingErrors($1)
        }
    ) {
        for family in CohereTranscribe2KernelFamily.allCases {
            let arrays = model.kernelCheck(family)
            guard !arrays.isEmpty else { continue }
            do {
                try evaluate(family, arrays)
            } catch {
                logger.error("Cohere Transcribe 2 \(family.rawValue, privacy: .public) kernels failed; using MLX's operations instead: \(String(describing: error), privacy: .public)")
                model.removeKernels(family)
            }
        }
    }

    /// Evaluates `arrays` and throws MLX's first error, instead of MLX's
    /// default handler ending the process. Synchronously: after an error in
    /// `asyncEval`, arrays computed before it can stay unfinished forever.
    static func evaluateCatchingErrors(_ arrays: [MLXArray]) throws {
        try withError {
            eval(arrays)
        }
    }

    /// Swaps the encoder layers' quantized projections that
    /// ``CohereTranscribe2EncoderProjectionKernels`` supports (8-bit affine,
    /// like the 2B checkpoint's and the pointwise convolutions quantized to
    /// match) for ``CohereTranscribe2EncoderProjection``s and rearranges
    /// their checkpoint weights into the kernels' layout, unevaluated: the
    /// loader builds them with the rest of the model.
    ///
    /// Only when every one of those weights has the packed shape and type
    /// the config implies: rearranging another shape can end the process,
    /// so a checkpoint that doesn't match its config keeps MLX's projections
    /// for `update(parameters:verify:)` to reject.
    static func useEncoderKernels(
        in model: CohereTranscribe2ConditionalGenerationModel, weights: inout [String: MLXArray]
    ) {
        // Per layer, by their paths in it: `update(modules:)` can't leave out
        // a layer of the encoder's array of layers.
        let projectionsByLayer = model.encoder.layers.map { layer in
            layer.leafModules().flattened().compactMap { path, module -> (String, QuantizedLinear)? in
                guard let linear = module as? QuantizedLinear,
                      !(linear is CohereTranscribe2EncoderProjection),
                      CohereTranscribe2EncoderProjectionKernels.supports(linear)
                else { return nil }
                return (path, linear)
            }
        }
        func weightKey(_ layer: Int, _ path: String) -> String {
            "encoder.layers.\(layer).\(path).weight"
        }
        for (layer, projections) in projectionsByLayer.enumerated() {
            for (path, linear) in projections {
                guard let weight = weights[weightKey(layer, path)],
                      weight.dtype == .uint32, weight.shape == linear.weight.shape
                else { return }
            }
        }
        for (layer, projections) in projectionsByLayer.enumerated() {
            model.encoder.layers[layer].update(modules: ModuleChildren.unflattened(projections.map { path, linear in
                (path, CohereTranscribe2EncoderProjection(shapedLike: linear) as Module)
            }))
            for (path, _) in projections {
                let key = weightKey(layer, path)
                weights[key] = CohereTranscribe2EncoderProjectionKernels.kernelLayout(weights[key]!)
            }
        }
    }

    /// Swaps the model's ``CohereTranscribe2EncoderProjection``s back to MLX's
    /// `QuantizedLinear`, with their weights back in the checkpoint's layout
    /// (``CohereTranscribe2EncoderProjectionKernels/kernelLayout(_:)`` is its
    /// own inverse). A layer at a time, like ``useEncoderKernels(in:weights:)``.
    static func useMLXProjections(in model: CohereTranscribe2ConditionalGenerationModel) {
        for layer in model.encoder.layers {
            let restored = layer.leafModules().flattened().compactMap { path, module -> (String, Module)? in
                guard let projection = module as? CohereTranscribe2EncoderProjection else { return nil }
                return (path, QuantizedLinear(
                    weight: CohereTranscribe2EncoderProjectionKernels.kernelLayout(projection.weight),
                    bias: projection.bias, scales: projection.scales, biases: projection.biases,
                    groupSize: projection.groupSize, bits: projection.bits, mode: projection.mode
                ))
            }
            guard !restored.isEmpty else { continue }
            eval(restored.compactMap { ($0.1 as? QuantizedLinear)?.weight })
            layer.update(modules: ModuleChildren.unflattened(restored))
        }
    }

    /// Quantizes the encoder's pointwise convolutions like the checkpoint's
    /// other matrices (8 bits, its group size) when the checkpoint is 8-bit
    /// and they come unquantized (MLX's converter only quantizes `Linear`
    /// layers, and these are convolutions there). Quantized from float32
    /// and packed as `Linear` weights; for the standard model this saves
    /// about 230 MB and puts them on the encoder GEMM with its other
    /// projections (``useEncoderKernels(in:weights:)``). Checkpoints of other
    /// bit widths keep them unquantized, as their converter left them: 4 bits
    /// would add a weight error of about 9% RMS (8 bits: 0.55%) to matrices
    /// the checkpoint ships in full precision. Scales and biases are rounded
    /// once, to the dtype the encoder runs in (`dtype`, else the weights'
    /// own), so they don't promote the encoder's other operations. The
    /// arrays are left unevaluated: the loader builds them with the rest of
    /// the model. Returns the quantized paths.
    static func quantizePointwiseConvolutions(
        _ weights: inout [String: MLXArray],
        quantization: CohereTranscribe2ModelConfig.Quantization,
        dtype: DType?
    ) -> Set<String> {
        guard quantization.bits == 8 else { return [] }
        let pointwiseWeightKeys = weights.keys.filter {
            $0.hasPrefix("encoder.layers.")
                && ($0.hasSuffix(".conv.pointwise_conv1.weight") || $0.hasSuffix(".conv.pointwise_conv2.weight"))
        }
        var quantizedPaths: Set<String> = []
        for key in pointwiseWeightKeys {
            let path = String(key.dropLast(".weight".count))
            // Already quantized, or not a matrix (left for `update(parameters:verify:)` to reject).
            guard weights["\(path).scales"] == nil, let weight = weights[key], weight.ndim >= 2, weight.size > 0
            else { continue }
            // Kernel size 1: the MLX `[out, 1, in]` and PyTorch `[out, in, 1]`
            // layouts both flatten to the `Linear` layout `[out, in]`.
            let matrix = weight.reshaped([weight.dim(0), -1]).asType(.float32)
            guard matrix.dim(-1) % quantization.groupSize == 0 else { continue }
            let (packed, floatScales, floatBiases) = quantized(
                matrix, groupSize: quantization.groupSize, bits: quantization.bits
            )
            let scales = floatScales.asType(dtype ?? weight.dtype)
            let biases = floatBiases?.asType(dtype ?? weight.dtype)
            weights[key] = packed
            weights["\(path).scales"] = scales
            weights["\(path).biases"] = biases
            quantizedPaths.insert(path)
        }
        return quantizedPaths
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
            case 3 where expected.count == 2 && value.size == expected.reduce(1, *):
                // A kernel-size-1 convolution that runs as a `Linear` layer.
                result[key] = value.reshaped(expected)
            case 3:
                result[key] = value.transposed(0, 2, 1)
            case 4:
                result[key] = value.transposed(0, 2, 3, 1)
            default:
                result[key] = value
            }
        }
    }

    /// Folds each convolution module's inference-mode BatchNorm into the
    /// depthwise convolution before it: `w * s` and `(b - mean) * s + beta`
    /// with `s = gamma / sqrt(variance + eps)`, computed and kept in float32.
    /// Expects the depthwise weights already in the MLX layout, `[channels,
    /// kernelSize, 1]`. Throws for a module whose four BatchNorm tensors
    /// are not all there with one value per channel (as MLX's `BatchNorm`
    /// needed them), or whose depthwise bias has another size: folding those
    /// could end the process, and skipping them would load a model without
    /// its BatchNorm.
    static func foldingBatchNorms(_ weights: [String: MLXArray]) throws -> [String: MLXArray] {
        let depthwiseSuffix = ".depthwise_conv.weight"
        var result = weights
        for (key, weight) in weights where key.hasSuffix(".conv" + depthwiseSuffix) {
            let module = String(key.dropLast(depthwiseSuffix.count))
            let norm = module + ".norm."
            let depthwise = module + ".depthwise_conv."
            guard weight.ndim == 3,
                  let gamma = weights[norm + "weight"], let beta = weights[norm + "bias"],
                  let mean = weights[norm + "running_mean"], let variance = weights[norm + "running_var"],
                  ([gamma, beta, mean, variance] + [weights[depthwise + "bias"]].compactMap { $0 })
                      .allSatisfy({ $0.shape == [weight.dim(0)] })
            else { throw CohereTranscribe2LoaderError.mismatchedTensors(module) }
            let bias = weights[depthwise + "bias"]?.asType(.float32) ?? MLXArray(Float(0))

            let scale = gamma.asType(.float32) * rsqrt(variance.asType(.float32) + batchNormEpsilon)
            result[depthwise + "weight"] = weight.asType(.float32) * scale.reshaped([-1, 1, 1])
            result[depthwise + "bias"] = (bias - mean.asType(.float32)) * scale + beta.asType(.float32)
            for name in ["weight", "bias", "running_mean", "running_var"] {
                result.removeValue(forKey: norm + name)
            }
        }
        return result
    }

    /// The convolution modules' BatchNorm epsilon (PyTorch's default).
    private static let batchNormEpsilon: Float = 1e-5

    /// Casts the encoder's floating-point tensors to `dtype`, except the
    /// depthwise convolution parameters: ``foldingBatchNorms(_:)`` computes
    /// them in float32 and the fused convolution kernel reads them as they are.
    static func castingEncoderTensors(_ weights: [String: MLXArray], to dtype: DType) -> [String: MLXArray] {
        weights.reduce(into: [:]) { result, entry in
            let (key, value) = entry
            let casts = key.hasPrefix("encoder.")
                && !key.contains(".conv.depthwise_conv.")
                && value.dtype.isFloatingPoint
            result[key] = casts ? value.asType(dtype) : value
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
