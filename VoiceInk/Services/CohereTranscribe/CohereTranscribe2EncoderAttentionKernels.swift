import Foundation
import MLX
import MLXNN

// Fused Metal kernels for the encoder's self-attention.
//
// MLX has no fused attention kernel for the standard model's 160-wide heads
// (nor, past 8 queries, for Nano's 96-wide ones), so its attention runs as
// per-head query and key norms, RoPE, a scaling, two matrix products, a
// softmax and a copy back to the token-major layout. Here the norms and RoPE
// of queries and keys run as one kernel, and attention as another that
// writes the token-major layout the output projection reads.
//
// The norm and RoPE kernel mirrors MLX's `rms_single_row` and `rope`
// kernels (mlx/backend/metal/kernels/rms_norm.metal and rope.metal; MLX: MIT
// License, Copyright © 2023 Apple Inc.). The attention kernel follows
// nanoattention (MIT License, Copyright (c) 2026 justrach); see
// ``CohereTranscribe2EncoderAttentionKernels/attention(headDimension:)``.
// The licenses' full texts are in VoiceInk/Resources/ThirdPartyNotices.txt,
// which ships in the app.

/// One encoder layer's fused self-attention, built by
/// ``make(attention:includesNormsAndRoPE:includesAttentionKernel:)`` once the
/// weights are loaded, when the layer has per-head norms and RoPE and its
/// weights are float16. It holds the norm and RoPE kernel, the
/// attention kernel or both; the attention module runs MLX's operations for
/// a missing one.
struct CohereTranscribe2FusedEncoderAttention {
    let dtype: DType
    private let headCount: Int
    private let headDimension: Int
    /// Only where ``normalizesWithMLXRounding``.
    private let normalizeAndRotate: MLXFast.MLXFastKernel?
    private let attend: MLXFast.MLXFastKernel?
    /// Query and key norm weights, epsilon, head dimension and log2 of the RoPE base.
    private let normalizeAndRotateInputs: [MLXArray]
    /// The attention scale times log2(e): the softmax runs in base 2.
    private let scaleLog2: MLXArray

    /// `includesNormsAndRoPE` false leaves the query and key norms and RoPE
    /// to MLX (as below macOS 15, where the kernel is never built), and
    /// `includesAttentionKernel` false attention itself (the loader does that
    /// where MLX multiplies on the GPU's neural accelerators); see
    /// ``CohereTranscribe2KernelPolicy``. Returns nil when neither kernel
    /// applies.
    static func make(
        attention: CohereTranscribe2Attention, includesNormsAndRoPE: Bool = true, includesAttentionKernel: Bool = true
    ) -> Self? {
        guard let queryNorm = attention.q_norm,
              let keyNorm = attention.k_norm,
              let ropeBase = attention.ropeBase
        else { return nil }
        let dtype = queryNorm.weight.dtype
        let headDimension = attention.headDimension
        // The bfloat16 variant produced intermittent infinities on macOS 26
        // even for finite, seven-token inputs. Keep the checkpoint-precision
        // fallback entirely on MLX, including its norms and rotations.
        guard dtype == .float16,
              keyNorm.weight.dtype == dtype,
              queryNorm.eps == keyNorm.eps,
              attention.keyValueHeadCount == attention.headCount,
              // Whole 8x8 matrices per head; up to 20 of them per SIMD group.
              headDimension % 8 == 0,
              headDimension <= 160
        else { return nil }
        let normalizes = includesNormsAndRoPE && normalizesWithMLXRounding
        guard normalizes || includesAttentionKernel else { return nil }
        return Self(
            dtype: dtype,
            headCount: attention.headCount,
            headDimension: headDimension,
            normalizeAndRotate: normalizes
                ? Kernels.normalizeAndRotate(headDimension: headDimension, headCount: attention.headCount)
                : nil,
            attend: includesAttentionKernel ? Kernels.attention(headDimension: headDimension) : nil,
            normalizeAndRotateInputs: [
                queryNorm.weight, keyNorm.weight, MLXArray(queryNorm.eps),
                MLXArray(UInt32(headDimension)), MLXArray(Foundation.log2(ropeBase))
            ],
            scaleLog2: MLXArray(attention.scale * Float(M_LOG2E))
        )
    }

    /// Metal 3.2 can select fast math, but its JIT and MLX's precompiled
    /// kernels can still contract operations differently. Check one standard
    /// projection once per process. Nonzero positions exercise the rotation,
    /// which a compile check with zero inputs cannot distinguish.
    static let normalizesWithMLXRounding: Bool = {
        guard #available(macOS 15, *) else { return false }
        let heads = 8, dimension = 160, length = 64
        let eps: Float = 1e-6
        let base: Float = 10_000
        let weight = (1 + 0.2 * MLXRandom.normal([dimension], key: MLXRandom.key(7))).asType(.float16)
        let input = (3 * MLXRandom.normal([1, length, heads * dimension], key: MLXRandom.key(1))).asType(.float16)
        let kernel = Kernels.normalizeAndRotate(headDimension: dimension, headCount: heads)
        let normalized = MLXFast.rmsNorm(
            input.reshaped([1, length, heads, dimension]), weight: weight, eps: eps
        )
        let reference = RoPE(dimensions: dimension, traditional: false, base: base)(
            normalized.transposed(0, 2, 1, 3), offset: 0
        )
        let outputs = kernel(
            [input, input, weight, weight, MLXArray(eps), MLXArray(UInt32(dimension)), MLXArray(Foundation.log2(base))],
            grid: (length * 2 * heads * 32, 1, 1),
            threadGroup: (32 * Kernels.rowsPerNormGroup, 1, 1),
            outputShapes: [reference.shape, reference.shape], outputDTypes: [.float16, .float16]
        )
        let matches = outputs.map { arrayEqual($0, reference) }
        guard (try? CohereTranscribe2ModelLoader.evaluateCatchingErrors(matches)) != nil else { return false }
        return matches.allSatisfy { $0.item(Bool.self) }
    }()

    private typealias Kernels = CohereTranscribe2EncoderAttentionKernels

    /// Whether queries and keys are normalized and rotated by the kernel.
    var fusesNormsAndRoPE: Bool {
        normalizeAndRotate != nil
    }

    /// Whether attention runs on the kernel.
    var fusesAttention: Bool {
        attend != nil
    }

    /// Per-head RMSNorm then RoPE of `queries` and `keys` (`[batch, length,
    /// heads * headDimension]`, positions from 0), as `[batch, heads, length,
    /// headDimension]`; bit-identical to MLX's `RMSNorm` and `RoPE` (the
    /// kernel is only built from macOS 15, see
    /// ``normalizesWithMLXRounding``). Nil without the kernel.
    func normalizedRotated(queries: MLXArray, keys: MLXArray) -> (MLXArray, MLXArray)? {
        guard let normalizeAndRotate else { return nil }
        let batch = queries.dim(0)
        let length = queries.dim(1)
        let rows = batch * length * 2 * headCount
        let groups = (rows + Kernels.rowsPerNormGroup - 1) / Kernels.rowsPerNormGroup
        let shape = [batch, headCount, length, headDimension]
        let outputs = normalizeAndRotate(
            [queries, keys] + normalizeAndRotateInputs,
            grid: (groups * 32 * Kernels.rowsPerNormGroup, 1, 1),
            threadGroup: (32 * Kernels.rowsPerNormGroup, 1, 1),
            outputShapes: [shape, shape],
            outputDTypes: [dtype, dtype]
        )
        return (outputs[0], outputs[1])
    }

    /// `softmax(scale * q kᵀ) v` per head, without a mask, for `queries` and
    /// `keys` `[batch, heads, length, headDimension]` and `values` `[batch,
    /// length, heads * headDimension]`; returns the layout of `values`. Nil
    /// without the kernel.
    func attention(queries: MLXArray, keys: MLXArray, values: MLXArray) -> MLXArray? {
        guard let attend else { return nil }
        let batch = queries.dim(0)
        let length = queries.dim(2)
        let rowBlocks = (length + Kernels.attentionRows - 1) / Kernels.attentionRows
        let threads = 32 * Kernels.attentionSimdGroups
        return attend(
            [queries, keys, values, scaleLog2],
            grid: (batch * headCount * rowBlocks * threads, 1, 1),
            threadGroup: (threads, 1, 1),
            outputShapes: [[batch, length, headCount * headDimension]],
            outputDTypes: [dtype]
        )[0]
    }
}

enum CohereTranscribe2EncoderAttentionKernels {
    /// Norm-and-RoPE rows (one head of one token) per threadgroup, one per SIMD group.
    static let rowsPerNormGroup = 4

    /// Normalizes and rotates one head of one token's query or key per SIMD
    /// group. Mirrors MLX's `rms_single_row` and `rope` kernels: the same
    /// partial sums, rounding points, fast-math arithmetic (from Metal 3.2;
    /// see ``CohereTranscribe2FusedEncoderAttention/normalizesWithMLXRounding``)
    /// and runtime divisors, so the compiler emits the same arithmetic.
    static func normalizeAndRotate(headDimension: Int, headCount: Int) -> MLXFast.MLXFastKernel {
        kernel(
            name: "ct2_encoder_qk_norm_rope",
            constants: [("D", headDimension), ("H", headCount), ("ROWS", rowsPerNormGroup)],
            inputNames: ["queries", "keys", "q_norm_w", "k_norm_w", "eps", "head_dim", "log2_base"],
            outputNames: ["q", "k"],
            body: """
                const uint lane = thread_index_in_simdgroup;
                const int length = queries_shape[1];
                const int row = threadgroup_position_in_grid.x * ROWS + simdgroup_index_in_threadgroup;
                if (row >= queries_shape[0] * length * 2 * H) {
                  return;
                }
                // Rows run over heads, then queries and keys, then tokens.
                const int token = row / (2 * H);
                const bool is_key = row % (2 * H) >= H;
                const int head = row % H;
                const int position = token % length;
                const device T* in = (is_key ? keys : queries) + (size_t(token) * H + head) * D;
                const device T* w = is_key ? k_norm_w : q_norm_w;
                device T* out = (is_key ? k : q) + ((size_t(token / length) * H + head) * length + position) * D;
                const float inv = ct2_row_inverse_rms(in, head_dim, eps, lane);
                for (uint i = lane; i < D / 2; i += 32) {
                  const T first = ct2_rms_output(in[i], w[i], inv);
                  const T second = ct2_rms_output(in[i + D / 2], w[i + D / 2], inv);
                  ct2_rope_pair(first, second, i, head_dim / 2, position, log2_base, out + i, out + i + D / 2);
                }
                """
        )
    }

    /// Each SIMD group attends for 8 query rows.
    static let attentionSimdGroups = 4
    static let attentionRows = 8 * attentionSimdGroups

    // After nanoattention's `co_flash_attn160_half_8k` (src/cohere/kernels.metal,
    // v0.3.78+, MIT License, Copyright (c) 2026 justrach): queries held in
    // SIMD-group matrices, keys and values staged in threadgroup memory 16 rows
    // at a time, `S = Q Kᵀ` and `O += P V` on 8x8 SIMD-group matrices with
    // float accumulators, and an online base-2 softmax with four lanes per
    // row. Here the query block is staged through threadgroup memory (zero past
    // the end) and the head dimension is any multiple of 8 up to 160.
    static func attention(headDimension: Int) -> MLXFast.MLXFastKernel {
        kernel(
            name: "ct2_encoder_attention",
            constants: [("D", headDimension), ("SIMDS", attentionSimdGroups)],
            inputNames: ["q", "k", "v", "scale_log2"],
            outputNames: ["out"],
            body: """
                constexpr int BR = 8 * SIMDS;
                constexpr int BK = 16;
                constexpr int DT = D / 8;
                constexpr int THREADS = 32 * SIMDS;
                // 4-element vectors per row.
                constexpr int VECS = D / 4;
                static_assert(BR <= 2 * BK, "the query block is staged in the key and value tiles");
                const int heads = q_shape[1];
                const int length = q_shape[2];
                const int row_blocks = (length + BR - 1) / BR;
                const int bh = threadgroup_position_in_grid.x / row_blocks;
                const int r0 = (threadgroup_position_in_grid.x % row_blocks) * BR;
                const int b = bh / heads;
                const int h = bh % heads;
                const int tid = thread_index_in_threadgroup;
                const int sg = simdgroup_index_in_threadgroup;
                const uint lane = thread_index_in_simdgroup;

                threadgroup F kv[2 * BK * D];
                threadgroup float scores[SIMDS * 8 * BK];
                threadgroup F probabilities[SIMDS * 8 * BK];

                const device T* qh = q + size_t(bh) * length * D;
                const device T* kh = k + size_t(bh) * length * D;
                const int v_stride = heads * D;
                const device T* vh = v + size_t(b) * length * v_stride + h * D;

                for (int i = tid; i < BR * VECS; i += THREADS) {
                  const int row = i / VECS;
                  const int column = (i % VECS) * 4;
                  vec<F, 4> x = 0;
                  if (r0 + row < length) {
                    x = vec<F, 4>(*(const device vec<T, 4>*)(qh + size_t(r0 + row) * D + column));
                  }
                  *(threadgroup vec<F, 4>*)(kv + row * D + column) = x;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_matrix<F, 8, 8> Q[DT];
                simdgroup_matrix<float, 8, 8> O[DT];
                #pragma clang loop unroll(full)
                for (int d = 0; d < DT; d++) {
                  simdgroup_load(Q[d], kv + sg * 8 * D + d * 8, D);
                  O[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }

                threadgroup F* ks = kv;
                threadgroup F* vs = kv + BK * D;
                threadgroup float* s = scores + sg * 8 * BK;
                threadgroup F* p = probabilities + sg * 8 * BK;
                // Softmax: lanes 4r ..< 4r + 4 own row r, four columns each.
                const int row = lane / 4;
                const int column = (lane % 4) * 4;
                // Row of the two elements this lane holds in an 8x8 matrix.
                const uint matrix_row = ((lane & 16) >> 2) | ((lane >> 1) & 3);
                // Finite, so no step computes inf - inf.
                float row_max = -1e30f;
                float row_sum = 0;
                for (int k0 = 0; k0 < length; k0 += BK) {
                  const int valid = min(BK, length - k0);
                  threadgroup_barrier(mem_flags::mem_threadgroup);
                  for (int i = tid; i < BK * VECS; i += THREADS) {
                    const int key = i / VECS;
                    const int c = (i % VECS) * 4;
                    vec<F, 4> kx = 0;
                    vec<F, 4> vx = 0;
                    if (key < valid) {
                      kx = vec<F, 4>(*(const device vec<T, 4>*)(kh + size_t(k0 + key) * D + c));
                      vx = vec<F, 4>(*(const device vec<T, 4>*)(vh + size_t(k0 + key) * v_stride + c));
                    }
                    *(threadgroup vec<F, 4>*)(ks + key * D + c) = kx;
                    *(threadgroup vec<F, 4>*)(vs + key * D + c) = vx;
                  }
                  threadgroup_barrier(mem_flags::mem_threadgroup);

                  #pragma clang loop unroll(full)
                  for (int j = 0; j < 2; j++) {
                    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    #pragma clang loop unroll(full)
                    for (int d = 0; d < DT; d++) {
                      simdgroup_matrix<F, 8, 8> kt;
                      simdgroup_load(kt, ks + j * 8 * D + d * 8, D, ulong2(0, 0), true);
                      simdgroup_multiply_accumulate(acc, Q[d], kt, acc);
                    }
                    simdgroup_store(acc, s + j * 8, BK);
                  }
                  simdgroup_barrier(mem_flags::mem_threadgroup);

                  float4 x = *(const threadgroup float4*)(s + row * BK + column) * scale_log2;
                  x = select(float4(-1e30f), x, int4(column) + int4(0, 1, 2, 3) < valid);
                  float block_max = max(max(x.x, x.y), max(x.z, x.w));
                  block_max = max(block_max, simd_shuffle_xor(block_max, 1));
                  block_max = max(block_max, simd_shuffle_xor(block_max, 2));
                  const float new_max = max(row_max, block_max);
                  const float correction = metal::fast::exp2(row_max - new_max);
                  const float4 e = metal::fast::exp2(x - new_max);
                  *(threadgroup vec<F, 4>*)(p + row * BK + column) = vec<F, 4>(e);
                  float block_sum = e.x + e.y + e.z + e.w;
                  block_sum += simd_shuffle_xor(block_sum, 1);
                  block_sum += simd_shuffle_xor(block_sum, 2);
                  row_sum = row_sum * correction + block_sum;
                  row_max = new_max;
                  const float matrix_correction = simd_shuffle(correction, matrix_row * 4);
                  simdgroup_barrier(mem_flags::mem_threadgroup);

                  simdgroup_matrix<F, 8, 8> p0;
                  simdgroup_matrix<F, 8, 8> p1;
                  simdgroup_load(p0, p, BK);
                  simdgroup_load(p1, p + 8, BK);
                  #pragma clang loop unroll(full)
                  for (int d = 0; d < DT; d++) {
                    O[d].thread_elements()[0] *= matrix_correction;
                    O[d].thread_elements()[1] *= matrix_correction;
                    simdgroup_matrix<F, 8, 8> v0;
                    simdgroup_matrix<F, 8, 8> v1;
                    simdgroup_load(v0, vs + d * 8, D);
                    simdgroup_load(v1, vs + 8 * D + d * 8, D);
                    simdgroup_multiply_accumulate(O[d], p0, v0, O[d]);
                    simdgroup_multiply_accumulate(O[d], p1, v1, O[d]);
                  }
                }

                const float inverse_sum = simd_shuffle(1.0f / row_sum, matrix_row * 4);
                const int out_row = r0 + sg * 8 + int(matrix_row);
                if (out_row < length) {
                  const uint out_column = (((lane / 4) & 2) + lane % 2) * 2;
                  device T* o = out + (size_t(b) * length + out_row) * v_stride + h * D + out_column;
                  #pragma clang loop unroll(full)
                  for (int d = 0; d < DT; d++) {
                    *(device vec<T, 2>*)(o + d * 8) = vec<T, 2>(
                        float2(O[d].thread_elements()[0], O[d].thread_elements()[1]) * inverse_sum);
                  }
                }
                """
        )
    }

    /// Sizes and types are compiled in; the name lists them because MLX
    /// caches one pipeline per name.
    private static func kernel(
        name: String,
        constants: [(String, Int)],
        inputNames: [String],
        outputNames: [String],
        body: String
    ) -> MLXFast.MLXFastKernel {
        let declarations = ["typedef float16_t T;", "typedef half F;"]
            + constants.map { "constexpr int \($0.0) = \($0.1);" }
        let suffix = (["float16_t"] + constants.map { String($0.1) }).joined(separator: "_")
        return MLXFast.metalKernel(
            name: "\(name)_\(suffix)",
            inputNames: inputNames,
            outputNames: outputNames,
            source: (declarations + [body]).joined(separator: "\n"),
            header: header
        )
    }

    // Each helper mirrors the MLX kernel named in its comment, in the
    // fast-math mode MLX's precompiled kernels are built with. The pragma
    // that selects it is left out below Metal 3.2 (see
    // `CohereTranscribe2FusedEncoderAttention.normalizesWithMLXRounding`).
    private static let header = """
    // rms_single_row (threadgroup rounded up to whole SIMD groups), computed
    // by one SIMD group: sums of squares in 4-element slices, one SIMD sum per
    // 32 slices, then one SIMD sum over those partial sums.
    template <typename T>
    METAL_FUNC float ct2_row_inverse_rms(const device T* x, uint axis_size, float eps, uint lane) {
    #if __METAL_VERSION__ >= 320
      #pragma METAL fp math_mode(fast)
    #endif
      float partial = 0;
      for (uint p = 0; p * 128 < axis_size; p++) {
        float acc = 0;
        uint base = (p * 32 + lane) * 4;
        if (base + 4 <= axis_size) {
          for (int i = 0; i < 4; i++) {
            float xi = x[base + i];
            acc += xi * xi;
          }
        } else {
          for (int i = 0; i < 4; i++) {
            if (base + i < axis_size) {
              float xi = x[base + i];
              acc += xi * xi;
            }
          }
        }
        acc = simd_sum(acc);
        if (lane == p) {
          partial = acc;
        }
      }
      return metal::precise::rsqrt(simd_sum(partial) / axis_size + eps);
    }

    // rms_single_row's output: the normalized value rounded to T, times the weight.
    template <typename T>
    METAL_FUNC T ct2_rms_output(T x, T w, float inv) {
    #if __METAL_VERSION__ >= 320
      #pragma METAL fp math_mode(fast)
    #endif
      return w * static_cast<T>(x * inv);
    }

    // rope (not traditional, scale 1) of the pair (i, i + half_dims) at
    // `position`, with `base` the log2 of the RoPE base. The rotation spells
    // out the multiply-adds MLX's compiled kernel contracts it to; left to
    // the compiler, the contraction would depend on the surrounding code.
    template <typename T>
    METAL_FUNC void ct2_rope_pair(
        T first, T second, uint i, uint half_dims, int position, float base, device T* out1, device T* out2) {
    #if __METAL_VERSION__ >= 320
      #pragma METAL fp math_mode(fast)
    #endif
      float d = static_cast<float>(i) / static_cast<float>(half_dims);
      float inv_freq = metal::fast::exp2(-d * base);
      float theta = static_cast<float>(position) * inv_freq;
      float costheta = metal::fast::cos(theta);
      float sintheta = metal::fast::sin(theta);
      float x1 = static_cast<float>(first);
      float x2 = static_cast<float>(second);
      *out1 = static_cast<T>(metal::fma(x1, costheta, -(x2 * sintheta)));
      *out2 = static_cast<T>(metal::fma(x2, costheta, x1 * sintheta));
    }
    """
}
