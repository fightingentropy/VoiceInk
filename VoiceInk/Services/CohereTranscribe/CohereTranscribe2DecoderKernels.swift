import Foundation
import MLX
import MLXNN

// Fused Metal kernels for one decoder step (a single new token).
//
// For one token the regular graph dispatches 27 kernels per decoder layer;
// with these it dispatches 14. Each RMSNorm is folded into the projections
// that read it (every SIMD group recomputes the norm of the 1-token input),
// the per-head query/key norms and RoPE run in one small kernel, SiLU gating
// happens inside the gate/up projection, and each output projection adds the
// residual itself. Attention and the KV-cache update (4 copies) stay on MLX.
//
// The arithmetic mirrors MLX's own kernels (`rms_single_row`,
// `affine_qmv_fast`, `rope_single`, compiled `silu`): the same per-lane input
// slices, accumulation order, SIMD reductions, rounding points and math mode,
// so results are bit-identical to the regular graph's at the sizes handled.
// A foundation test checks that, and fails if an MLX update changes those
// kernels. Only 4- and 8-bit affine projections without bias, of sizes MLX
// routes to `qmv_fast`, in layers whose hidden and head sizes are powers of
// two, are handled (the kernels divide by those sizes as constants, which
// round like MLX's divisions only for powers of two); anything else uses
// the regular path.
//
// The fusions follow nanoattention's decoder kernels (`co_gemv_q8_norm_*`,
// `co_gemv_q8_swiglu_norm_*`, `co_dec_qkv_norm_q8`; src/cohere/kernels.metal,
// MIT License, Copyright (c) 2026 justrach). The mirrored MLX kernels are in
// mlx/backend/metal/kernels (rms_norm.metal, quantized.h, rope.metal; MLX:
// MIT License, Copyright © 2023 Apple Inc.).
// The licenses' full texts are in VoiceInk/Resources/ThirdPartyNotices.txt,
// which ships in the app.

/// The packed weights of one 4- or 8-bit affine `QuantizedLinear` without bias.
struct CohereTranscribe2PackedProjection {
    let weight: MLXArray
    let scales: MLXArray
    let biases: MLXArray
    let bits: Int
    let groupSize: Int
    let inputSize: Int
    let outputSize: Int

    init?(_ linear: Linear) {
        guard let quantized = linear as? QuantizedLinear,
              quantized.bits == 4 || quantized.bits == 8,
              quantized.mode == .affine,
              quantized.bias == nil,
              let biases = quantized.biases
        else { return nil }
        // Each SIMD lane reads `64 / bits` consecutive inputs (two packed
        // words): they must lie in one quantization group, and a block of 32
        // lanes must hold whole groups.
        let lanesPerGroup = quantized.groupSize * quantized.bits / 64
        guard lanesPerGroup > 0, quantized.groupSize * quantized.bits % 64 == 0, 32 % lanesPerGroup == 0
        else { return nil }
        let outputSize = quantized.weight.dim(0)
        let inputSize = quantized.weight.dim(1) * 32 / quantized.bits
        // MLX's matching kernel (`qmv_fast`) requires these.
        guard inputSize % 512 == 0, outputSize % 8 == 0 else { return nil }
        self.weight = quantized.weight
        self.scales = quantized.scales
        self.biases = biases
        self.bits = quantized.bits
        self.groupSize = quantized.groupSize
        self.inputSize = inputSize
        self.outputSize = outputSize
    }

    var arrays: [MLXArray] { [weight, scales, biases] }
}

/// Fused single-token step of one decoder layer, built by ``make(layer:ropeBase:)``
/// only when every projection is supported.
struct CohereTranscribe2FusedDecoderStep {
    private let dtype: DType
    private let headCount: Int
    private let keyValueHeadCount: Int
    private let headDimension: Int
    private let attentionScale: Float
    private let epsilon: MLXArray
    private let ropeLog2Base: MLXArray

    private let selfProjection: CohereTranscribe2DecoderKernels.NormalizedProjection
    private let selfHeadNorm: MLXFast.MLXFastKernel
    private let selfHeadNormWeights: [MLXArray]
    private let selfOutput: CohereTranscribe2DecoderKernels.ResidualProjection
    private let crossProjection: CohereTranscribe2DecoderKernels.NormalizedProjection
    private let crossHeadNorm: MLXFast.MLXFastKernel
    private let crossHeadNormWeight: MLXArray
    private let crossOutput: CohereTranscribe2DecoderKernels.ResidualProjection
    private let gatedFeedForward: CohereTranscribe2DecoderKernels.NormalizedProjection
    private let down: CohereTranscribe2DecoderKernels.ResidualProjection

    static func make(layer: CohereTranscribe2DecoderLayer, ropeBase: Float) -> Self? {
        typealias Kernels = CohereTranscribe2DecoderKernels
        let selfAttention = layer.self_attn
        let crossAttention = layer.encoder_attn
        guard let selfQueryNorm = selfAttention.q_norm,
              let selfKeyNorm = selfAttention.k_norm,
              let crossQueryNorm = crossAttention.q_norm,
              let selfQuery = CohereTranscribe2PackedProjection(selfAttention.q_proj),
              let selfKey = CohereTranscribe2PackedProjection(selfAttention.k_proj),
              let selfValue = CohereTranscribe2PackedProjection(selfAttention.v_proj),
              let selfOutput = CohereTranscribe2PackedProjection(selfAttention.o_proj),
              let crossQuery = CohereTranscribe2PackedProjection(crossAttention.q_proj),
              let crossOutput = CohereTranscribe2PackedProjection(crossAttention.o_proj),
              let gate = CohereTranscribe2PackedProjection(layer.mlp.gate_proj),
              let up = CohereTranscribe2PackedProjection(layer.mlp.up_proj),
              let down = CohereTranscribe2PackedProjection(layer.mlp.down_proj)
        else { return nil }

        let dtype = selfQuery.scales.dtype
        let epsilon = layer.input_layernorm.eps
        let headDimension = selfAttention.headDimension
        let norms = [
            layer.input_layernorm, layer.post_attention_layernorm, layer.final_layernorm,
            selfQueryNorm, selfKeyNorm, crossQueryNorm
        ]
        let projections = [selfQuery, selfKey, selfValue, selfOutput, crossQuery, crossOutput, gate, up, down]
        guard Kernels.supports(dtype),
              norms.allSatisfy({ $0.weight.dtype == dtype && $0.eps == epsilon }),
              projections.allSatisfy({ $0.scales.dtype == dtype }),
              crossAttention.headCount == selfAttention.headCount,
              crossAttention.headDimension == headDimension,
              // Head norms run in one SIMD group, like MLX's RMSNorm for rows of up to 128.
              headDimension <= 128,
              // The norms divide by the row size and RoPE by half the head
              // size, compile-time constants here and run-time values in
              // MLX's kernels: they round alike only for powers of two.
              isPowerOfTwo(headDimension),
              isPowerOfTwo(layer.input_layernorm.weight.dim(0)),
              let selfProjection = Kernels.NormalizedProjection(
                  dtype: dtype, normWeight: layer.input_layernorm.weight,
                  projections: [selfQuery, selfKey, selfValue], gated: false
              ),
              let crossProjection = Kernels.NormalizedProjection(
                  dtype: dtype, normWeight: layer.post_attention_layernorm.weight,
                  projections: [crossQuery], gated: false
              ),
              let gatedFeedForward = Kernels.NormalizedProjection(
                  dtype: dtype, normWeight: layer.final_layernorm.weight, projections: [gate, up], gated: true
              )
        else { return nil }

        return Self(
            dtype: dtype,
            headCount: selfAttention.headCount,
            keyValueHeadCount: selfAttention.keyValueHeadCount,
            headDimension: headDimension,
            attentionScale: selfAttention.scale,
            epsilon: MLXArray(epsilon),
            ropeLog2Base: MLXArray(Foundation.log2(ropeBase)),
            selfProjection: selfProjection,
            selfHeadNorm: Kernels.headNorm(
                dtype: dtype, headDimension: headDimension, headCount: selfAttention.headCount,
                keyValueHeadCount: selfAttention.keyValueHeadCount
            ),
            selfHeadNormWeights: [selfQueryNorm.weight, selfKeyNorm.weight],
            selfOutput: Kernels.ResidualProjection(dtype: dtype, projection: selfOutput),
            crossProjection: crossProjection,
            crossHeadNorm: Kernels.headNorm(
                dtype: dtype, headDimension: headDimension, headCount: crossAttention.headCount, keyValueHeadCount: nil
            ),
            crossHeadNormWeight: crossQueryNorm.weight,
            crossOutput: Kernels.ResidualProjection(dtype: dtype, projection: crossOutput),
            gatedFeedForward: gatedFeedForward,
            down: Kernels.ResidualProjection(dtype: dtype, projection: down)
        )
    }

    private static func isPowerOfTwo(_ value: Int) -> Bool {
        value > 0 && value & (value - 1) == 0
    }

    /// Whether `x` is a single token in the dtype the kernels were built for.
    func supports(_ x: MLXArray) -> Bool {
        x.dim(0) == 1 && x.dim(1) == 1 && x.dtype == dtype
    }

    /// `x` is `[1, 1, hidden]`. Bit-identical to the layer's regular path
    /// (``make(layer:ropeBase:)`` only builds steps for power-of-two sizes).
    func callAsFunction(
        _ x: MLXArray,
        crossAttentionKeys: MLXArray,
        crossAttentionValues: MLXArray,
        cache: CohereTranscribe2KVCache
    ) -> MLXArray {
        typealias Kernels = CohereTranscribe2DecoderKernels
        let headShape = [1, headCount, 1, headDimension]
        let keyValueShape = [1, keyValueHeadCount, 1, headDimension]
        let selfHeads = selfHeadNorm(
            [selfProjection(x, epsilon: epsilon)] + selfHeadNormWeights
                + [epsilon, MLXArray(Int32(cache.offset)), ropeLog2Base],
            grid: ((headCount + 2 * keyValueHeadCount) * Kernels.headThreadgroupSize, 1, 1),
            threadGroup: (Kernels.headThreadgroupSize, 1, 1),
            outputShapes: [headShape, keyValueShape, keyValueShape],
            outputDTypes: [dtype, dtype, dtype]
        )
        let (keys, values) = cache.update(keys: selfHeads[1], values: selfHeads[2])
        let selfAttended = MLXFast.scaledDotProductAttention(
            queries: selfHeads[0], keys: keys, values: values, scale: attentionScale, mask: .none
        )
        var x = selfOutput(selfAttended, residual: x)

        let crossQueries = crossHeadNorm(
            [crossProjection(x, epsilon: epsilon), crossHeadNormWeight, epsilon],
            grid: (headCount * Kernels.headThreadgroupSize, 1, 1),
            threadGroup: (Kernels.headThreadgroupSize, 1, 1),
            outputShapes: [headShape],
            outputDTypes: [dtype]
        )[0]
        let crossAttended = MLXFast.scaledDotProductAttention(
            queries: crossQueries, keys: crossAttentionKeys, values: crossAttentionValues,
            scale: attentionScale, mask: .none
        )
        x = crossOutput(crossAttended, residual: x)

        return down(gatedFeedForward(x, epsilon: epsilon), residual: x)
    }
}

/// Kernel factories. Sizes and the element type are compiled in, and the
/// kernel name lists all of them because MLX caches one pipeline per name.
/// (Runtime template arguments would cost a regex per call.)
enum CohereTranscribe2DecoderKernels {
    // Projections use MLX's `qmv_fast` layout: two SIMD groups of four rows
    // per threadgroup. Larger threadgroups measured no faster.
    private static let simdGroupsPerThreadgroup = 2
    private static let rowsPerSimdGroup = 4
    private static let rowsPerThreadgroup = simdGroupsPerThreadgroup * rowsPerSimdGroup
    private static let projectionThreadgroupSize = 32 * simdGroupsPerThreadgroup
    /// Head norms use one SIMD group per head.
    static let headThreadgroupSize = 32

    /// Half-precision activations only. In float32, MLX's RMSNorm (built with
    /// fast math) rounds differently from these kernels, so float32 decoders
    /// keep the regular path.
    static func supports(_ dtype: DType) -> Bool {
        typeName(dtype) != nil
    }

    /// RMSNorm followed by one or more projections of the normalized token,
    /// written one after another. With `gated`, the two projections are gate
    /// and up and the output is `silu(gate) * up`, rounded like MLX's compiled
    /// `silu` followed by a multiply.
    struct NormalizedProjection {
        private let normWeight: MLXArray
        private let arrays: [MLXArray]
        private let outputSize: Int
        private let dtype: DType
        private let kernel: MLXFast.MLXFastKernel

        init?(dtype: DType, normWeight: MLXArray, projections: [CohereTranscribe2PackedProjection], gated: Bool) {
            let first = projections[0]
            guard normWeight.dim(0) == first.inputSize,
                  // At most 32 partial sums, as in MLX's single-row RMSNorm.
                  first.inputSize <= 4096,
                  projections.allSatisfy({
                      $0.inputSize == first.inputSize && $0.groupSize == first.groupSize && $0.bits == first.bits
                          && $0.outputSize % rowsPerThreadgroup == 0
                  }),
                  !gated || (projections.count == 2 && projections[0].outputSize == projections[1].outputSize)
            else { return nil }

            self.normWeight = normWeight
            self.arrays = projections.flatMap(\.arrays)
            self.outputSize = gated ? first.outputSize : projections.map(\.outputSize).reduce(0, +)
            self.dtype = dtype
            self.kernel = gated
                ? CohereTranscribe2DecoderKernels.gatedProjection(dtype: dtype, projection: first)
                : CohereTranscribe2DecoderKernels.normalizedProjection(
                    dtype: dtype, projection: first, outputSizes: projections.map(\.outputSize)
                )
        }

        /// `[1, 1, outputSize]` for a `[1, 1, inputSize]` token.
        func callAsFunction(_ x: MLXArray, epsilon: MLXArray) -> MLXArray {
            kernel(
                [x, normWeight] + arrays + [epsilon],
                grid: (outputSize / rowsPerThreadgroup * projectionThreadgroupSize, 1, 1),
                threadGroup: (projectionThreadgroupSize, 1, 1),
                outputShapes: [[1, 1, outputSize]],
                outputDTypes: [dtype]
            )[0]
        }
    }

    /// `residual + projection(input)` for one token.
    struct ResidualProjection {
        private let arrays: [MLXArray]
        private let outputSize: Int
        private let dtype: DType
        private let kernel: MLXFast.MLXFastKernel

        init(dtype: DType, projection: CohereTranscribe2PackedProjection) {
            self.arrays = projection.arrays
            self.outputSize = projection.outputSize
            self.dtype = dtype
            self.kernel = CohereTranscribe2DecoderKernels.kernel(
                name: "ct2_project_add",
                dtype: dtype,
                constants: projectionConstants(projection),
                inputNames: ["x", "w", "s", "b", "residual"],
                outputNames: ["out"],
                body: """
                    uint lane = thread_index_in_simdgroup;
                    int row = (threadgroup_position_in_grid.x * SIMDS + simdgroup_index_in_threadgroup) * ROWS;
                    float result[ROWS];
                    ct2_qgemv<T, K, GS, BITS, ROWS>(ct2_input<T>{x}, (const device uint8_t*)w, s, b, row, lane, result);
                    if (lane == 0) {
                      for (int r = 0; r < ROWS; r++) {
                        out[row + r] = residual[row + r] + static_cast<T>(result[r]);
                      }
                    }
                    """
            )
        }

        func callAsFunction(_ input: MLXArray, residual: MLXArray) -> MLXArray {
            kernel(
                [input] + arrays + [residual],
                grid: (outputSize / rowsPerThreadgroup * projectionThreadgroupSize, 1, 1),
                threadGroup: (projectionThreadgroupSize, 1, 1),
                outputShapes: [[1, 1, outputSize]],
                outputDTypes: [dtype]
            )[0]
        }
    }

    /// Input width, group size, bits and the threadgroup layout of one projection.
    private static func projectionConstants(_ projection: CohereTranscribe2PackedProjection) -> [(String, Int)] {
        [
            ("K", projection.inputSize), ("GS", projection.groupSize), ("BITS", projection.bits),
            ("SIMDS", simdGroupsPerThreadgroup), ("ROWS", rowsPerSimdGroup)
        ]
    }

    private static func normalizedProjection(
        dtype: DType, projection: CohereTranscribe2PackedProjection, outputSizes: [Int]
    ) -> MLXFast.MLXFastKernel {
        // Rows are split across the matrices in order; a SIMD group's rows
        // never straddle two of them.
        var branches: [String] = []
        var firstRow = 0
        for index in outputSizes.indices {
            let rowEnd = firstRow + outputSizes[index]
            let condition = index == outputSizes.count - 1 ? "" : "if (row < \(rowEnd)) "
            branches.append("""
                \(condition){
                  ct2_qgemv<T, K, GS, BITS, ROWS>(
                      input, (const device uint8_t*)w\(index), s\(index), b\(index), row - \(firstRow), lane, result);
                }
                """)
            firstRow = rowEnd
        }
        return kernel(
            name: "ct2_norm_qmv",
            dtype: dtype,
            constants: projectionConstants(projection) + outputSizes.enumerated().map { ("N\($0.offset)", $0.element) },
            inputNames: ["x", "norm_w"] + outputSizes.indices.flatMap { ["w\($0)", "s\($0)", "b\($0)"] } + ["eps"],
            outputNames: ["out"],
            body: normalizedInputPrologue + """
                float result[ROWS];
                \(branches.joined(separator: " else "))
                if (lane == 0) {
                  for (int r = 0; r < ROWS; r++) {
                    out[row + r] = static_cast<T>(result[r]);
                  }
                }
                """
        )
    }

    private static func gatedProjection(
        dtype: DType, projection: CohereTranscribe2PackedProjection
    ) -> MLXFast.MLXFastKernel {
        kernel(
            name: "ct2_norm_gated_qmv",
            dtype: dtype,
            constants: projectionConstants(projection),
            inputNames: ["x", "norm_w", "w0", "s0", "b0", "w1", "s1", "b1", "eps"],
            outputNames: ["out"],
            body: normalizedInputPrologue + """
                float gate[ROWS];
                float up[ROWS];
                ct2_qgemv<T, K, GS, BITS, ROWS>(input, (const device uint8_t*)w0, s0, b0, row, lane, gate);
                ct2_qgemv<T, K, GS, BITS, ROWS>(input, (const device uint8_t*)w1, s1, b1, row, lane, up);
                if (lane == 0) {
                  for (int r = 0; r < ROWS; r++) {
                    T g = static_cast<T>(gate[r]);
                    T u = static_cast<T>(up[r]);
                    auto y = 1 / (1 + metal::exp(metal::abs(g)));
                    T sigmoid = (g < 0) ? y : 1 - y;
                    T activated = g * sigmoid;
                    out[row + r] = activated * u;
                  }
                }
                """
        )
    }

    /// The normalized token and this SIMD group's first row. Each SIMD group
    /// computes the norm itself, so there is no threadgroup synchronization.
    private static let normalizedInputPrologue = """
        uint lane = thread_index_in_simdgroup;
        ct2_normalized_input<T> input = {x, norm_w, ct2_inverse_rms<T, K>(x, eps, lane)};
        int row = (threadgroup_position_in_grid.x * SIMDS + simdgroup_index_in_threadgroup) * ROWS;

        """

    /// Per-head RMSNorm of projected queries (and keys, with RoPE, when
    /// `keyValueHeadCount` is set; values pass through). One SIMD group per
    /// head; the input is the queries, then keys, then values, back to back.
    static func headNorm(
        dtype: DType, headDimension: Int, headCount: Int, keyValueHeadCount: Int?
    ) -> MLXFast.MLXFastKernel {
        if let keyValueHeadCount {
            return kernel(
                name: "ct2_self_heads",
                dtype: dtype,
                constants: [("D", headDimension), ("H", headCount), ("KVH", keyValueHeadCount)],
                inputNames: ["projected", "q_norm_w", "k_norm_w", "eps", "offset", "log2_base"],
                outputNames: ["q", "k", "v"],
                body: """
                    uint head = threadgroup_position_in_grid.x;
                    uint lane = thread_index_in_simdgroup;
                    const device T* in = projected + head * D;
                    if (head < uint(H)) {
                      ct2_head_norm<T, D>(in, q_norm_w, eps, true, offset, log2_base, q + head * D, lane);
                    } else if (head < uint(H + KVH)) {
                      ct2_head_norm<T, D>(in, k_norm_w, eps, true, offset, log2_base, k + (head - H) * D, lane);
                    } else {
                      device T* out = v + (head - H - KVH) * D;
                      for (int i = lane; i < D; i += 32) {
                        out[i] = in[i];
                      }
                    }
                    """
            )
        }
        return kernel(
            name: "ct2_cross_heads",
            dtype: dtype,
            constants: [("D", headDimension)],
            inputNames: ["projected", "q_norm_w", "eps"],
            outputNames: ["q"],
            body: """
                uint head = threadgroup_position_in_grid.x;
                ct2_head_norm<T, D>(
                    projected + head * D, q_norm_w, eps, false, 0, 0.0f, q + head * D, thread_index_in_simdgroup);
                """
        )
    }

    /// MLX's Metal name for `dtype`, for the types the kernels support.
    private static func typeName(_ dtype: DType) -> String? {
        switch dtype {
        case .bfloat16: "bfloat16_t"
        case .float16: "float16_t"
        default: nil
        }
    }

    private static func kernel(
        name: String,
        dtype: DType,
        constants: [(String, Int)],
        inputNames: [String],
        outputNames: [String],
        body: String
    ) -> MLXFast.MLXFastKernel {
        let typeName = typeName(dtype)!
        let declarations = ["typedef \(typeName) T;"] + constants.map { "constexpr int \($0.0) = \($0.1);" }
        let suffix = ([typeName] + constants.map { String($0.1) }).joined(separator: "_")
        return MLXFast.metalKernel(
            name: "\(name)_\(suffix)",
            inputNames: inputNames,
            outputNames: outputNames,
            source: (declarations + [body]).joined(separator: "\n"),
            header: header
        )
    }

    // Shared helpers. Each mirrors the MLX kernel named in its comment.
    private static let header = """
    // rms_single_row, computed by one SIMD group on its own: sums of squares
    // in 4-element slices, one SIMD sum per 32 slices, then one SIMD sum over
    // those partial sums (held in the first lanes, the rest zero).
    template <typename T, int K>
    METAL_FUNC float ct2_inverse_rms(const device T* x, float eps, uint lane) {
      constexpr int P = (K + 127) / 128;
      float partial = 0;
      for (int p = 0; p < P; p++) {
        float acc = 0;
        int base = (p * 32 + int(lane)) * 4;
        if (base + 4 <= K) {
          for (int i = 0; i < 4; i++) {
            float xi = x[base + i];
            acc += xi * xi;
          }
        } else {
          for (int i = 0; i < 4; i++) {
            if (base + i < K) {
              float xi = x[base + i];
              acc += xi * xi;
            }
          }
        }
        acc = simd_sum(acc);
        if (int(lane) == p) {
          partial = acc;
        }
      }
      return metal::precise::rsqrt(simd_sum(partial) / K + eps);
    }

    // Projection inputs: the token as is, or its RMSNorm (rms_single_row output).
    template <typename T>
    struct ct2_input {
      const device T* x;
      T operator()(int i) const {
        return x[i];
      }
    };

    template <typename T>
    struct ct2_normalized_input {
      const device T* x;
      const device T* w;
      float inv;
      T operator()(int i) const {
        return w[i] * static_cast<T>(x[i] * inv);
      }
    };

    // affine_qmv_fast (load_vector + qdot) for 4 and 8 bits: each lane owns
    // VALUES consecutive inputs (two packed words) of every 32 * VALUES block;
    // per-row partial dot products are SIMD-summed at the end. 4-bit inputs
    // are pre-divided so masked nibbles need no shift, and their sum is
    // accumulated four T values at a time, as MLX does.
    template <typename T, int K, int GS, int BITS, int ROWS, typename Input>
    METAL_FUNC void ct2_qgemv(
        Input x, const device uint8_t* w, const device T* scales, const device T* biases,
        int row0, uint lane, thread float* result) {
      constexpr int VALUES = 64 / BITS;
      constexpr int BLOCK = 32 * VALUES;
      constexpr int ROW_BYTES = K * BITS / 8;
      constexpr int GROUPS = K / GS;
      for (int r = 0; r < ROWS; r++) {
        result[r] = 0;
      }
      w += row0 * ROW_BYTES + lane * (VALUES * BITS / 8);
      scales += row0 * GROUPS + lane / (GS / VALUES);
      biases += row0 * GROUPS + lane / (GS / VALUES);
      for (int k = int(lane) * VALUES; k < K; k += BLOCK) {
        float xt[VALUES];
        float sum = 0;
        if (BITS == 4) {
          for (int i = 0; i < VALUES; i += 4) {
            T x0 = x(k + i);
            T x1 = x(k + i + 1);
            T x2 = x(k + i + 2);
            T x3 = x(k + i + 3);
            sum += x0 + x1 + x2 + x3;
            xt[i] = x0;
            xt[i + 1] = x1 / 16.0f;
            xt[i + 2] = x2 / 256.0f;
            xt[i + 3] = x3 / 4096.0f;
          }
        } else {
          for (int i = 0; i < VALUES; i++) {
            T xi = x(k + i);
            sum += xi;
            xt[i] = xi;
          }
        }
        for (int r = 0; r < ROWS; r++) {
          const device uint8_t* wl = w + r * ROW_BYTES;
          float s = scales[r * GROUPS];
          float b = biases[r * GROUPS];
          float accum = 0;
          if (BITS == 4) {
            const device uint16_t* ws = (const device uint16_t*)wl;
            for (int i = 0; i < VALUES / 4; i++) {
              accum +=
                  (xt[4 * i] * (ws[i] & 0x000f) + xt[4 * i + 1] * (ws[i] & 0x00f0) +
                   xt[4 * i + 2] * (ws[i] & 0x0f00) + xt[4 * i + 3] * (ws[i] & 0xf000));
            }
          } else {
            for (int i = 0; i < VALUES; i++) {
              accum += xt[i] * wl[i];
            }
          }
          result[r] += s * accum + sum * b;
        }
        w += BLOCK * BITS / 8;
        scales += BLOCK / GS;
        biases += BLOCK / GS;
      }
      for (int r = 0; r < ROWS; r++) {
        result[r] = simd_sum(result[r]);
      }
    }

    // rope_single for one pair (i, i + HALF) of a head (non-traditional).
    // MLX ships that kernel precompiled with fast math, whose contractions
    // round differently from this file's default mode; match them. The
    // pragma exists from Metal 3.2 (macOS 15), so older compilers skip it.
    template <typename T, int HALF>
    METAL_FUNC void ct2_rotate(T first, T second, int i, int offset, float log2_base, device T* out) {
    #if __METAL_VERSION__ >= 320
      #pragma METAL fp math_mode(fast)
    #endif
      float position = 1.0f * static_cast<float>(offset);
      float d = static_cast<float>(i) / static_cast<float>(HALF);
      float theta = position * metal::fast::exp2(-d * log2_base);
      float costheta = metal::fast::cos(theta);
      float sintheta = metal::fast::sin(theta);
      float x1 = static_cast<float>(first);
      float x2 = static_cast<float>(second);
      out[i] = static_cast<T>(x1 * costheta - x2 * sintheta);
      out[i + HALF] = static_cast<T>(x1 * sintheta + x2 * costheta);
    }

    // One head of D values in one SIMD group: rms_single_row over the head
    // (a 4-element slice per lane), then optionally RoPE at one position.
    template <typename T, int D>
    METAL_FUNC void ct2_head_norm(
        const device T* in, const device T* w, float eps, bool rope, int offset, float log2_base,
        device T* out, uint lane) {
      float acc = 0;
      int base = int(lane) * 4;
      if (base + 4 <= D) {
        for (int i = 0; i < 4; i++) {
          float xi = in[base + i];
          acc += xi * xi;
        }
      } else {
        for (int i = 0; i < 4; i++) {
          if (base + i < D) {
            float xi = in[base + i];
            acc += xi * xi;
          }
        }
      }
      acc = simd_sum(acc);
      float inv = metal::precise::rsqrt(acc / D + eps);
      if (!rope) {
        for (int i = lane; i < D; i += 32) {
          out[i] = w[i] * static_cast<T>(in[i] * inv);
        }
        return;
      }
      constexpr int HALF = D / 2;
      for (int i = lane; i < HALF; i += 32) {
        T first = w[i] * static_cast<T>(in[i] * inv);
        T second = w[i + HALF] * static_cast<T>(in[i + HALF] * inv);
        ct2_rotate<T, HALF>(first, second, i, offset, log2_base, out);
      }
    }
    """
}
