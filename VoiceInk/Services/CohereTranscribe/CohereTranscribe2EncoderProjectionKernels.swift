import Foundation
import MLX
import MLXNN
import os

// Row-exact quantized matrix products for the encoder's 8-bit projections,
// with the elementwise ops around them fused in.
//
// MLX multiplies by quantized weights (`qmm_t`) in tiles of 32 rows, so a
// clip of T encoder steps pays for 32 * ceil(T / 32) rows: 33 steps cost as
// much as 64. These kernels tile by 16 rows, and each SIMD group keeps its
// 16 x 8 tile in registers, loading 8x8 matrix fragments straight from device
// memory (no threadgroup memory or barriers). Each kernel also finishes its
// projection: q, k and v come out of one dispatch, gate and up are multiplied
// together with SwiGLU applied, and the down and output projections add
// their bias, residual scale and residual. A layer dispatches 8 projection
// kernels instead of 12 matrix products and the elementwise ops around them.
//
// The arithmetic is MLX's: weights are dequantized as `scale * w + bias` in
// the activation type, products accumulate in float32 eight inputs at a
// time in input order, and each epilogue step rounds where the regular
// graph's ops do. Outputs are bit-identical to `QuantizedLinear` followed by
// those ops on GPUs without neural accelerators, the only ones the loader
// uses these kernels on (MLX multiplies on the accelerators in another
// order); a foundation test checks that.
//
// To read weights in that input order with wide loads, each 64-byte block
// of a weight row is stored transposed as an 8x8 byte matrix
// (``CohereTranscribe2EncoderProjectionKernels/kernelLayout(_:)``): the 8
// weights a lane needs for 8 consecutive steps are then adjacent. The loader
// rearranges the supported projections once and gives them the
// ``CohereTranscribe2EncoderProjection`` type, which always multiplies with
// these kernels. Encoder layers on them are not compiled: a shapeless
// compiled graph cannot hold a custom kernel, and the kernels' epilogues
// already apply the elementwise ops a compiled graph would fuse.
//
// The register tiling and fused epilogues follow nanoattention's
// `co_linear_q8_hx_*` kernels (kernels.metal; MIT License, Copyright (c)
// 2026 justrach). The dequantization, fragment layout and accumulation order
// mirror MLX's `qmm_t` and `BaseMMAFrag` (mlx/backend/metal/kernels/
// quantized.h and steel/gemm/mma.h), and the sigmoid mirrors MLX's `Sigmoid`
// (unary_ops.h); MLX: MIT License, Copyright © 2023 Apple Inc.
// The licenses' full texts are in VoiceInk/Resources/ThirdPartyNotices.txt,
// which ships in the app.

/// An 8-bit affine encoder projection whose weight rows are stored in the
/// kernels' layout
/// (``CohereTranscribe2EncoderProjectionKernels/kernelLayout(_:)``), so it
/// always multiplies with ``CohereTranscribe2EncoderProjectionKernels``.
final class CohereTranscribe2EncoderProjection: QuantizedLinear {
    /// A projection with `linear`'s sizes and quantization, holding its
    /// arrays until the loader sets the rearranged weights.
    convenience init(shapedLike linear: QuantizedLinear) {
        self.init(
            weight: linear.weight, bias: linear.bias, scales: linear.scales, biases: linear.biases,
            groupSize: linear.groupSize, bits: linear.bits, mode: linear.mode
        )
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        CohereTranscribe2EncoderProjectionKernels.project(x, [self])[0]
    }
}

enum CohereTranscribe2EncoderProjectionKernels {
    /// Rows per tile: two 8-row fragments per SIMD group. 8-row tiles waste
    /// fewer rows on some lengths but use each weight fragment half as often;
    /// over LibriSpeech lengths, 16 rows came out ahead.
    private static let rowsPerTile = 16
    private static let rowFragments = rowsPerTile / 8
    /// SIMD groups per threadgroup, each on its own 8 output columns.
    private static let simdGroups = 4
    private static let threadsPerThreadgroup = 32 * simdGroups
    private static let columnsPerThreadgroup = 8 * simdGroups
    /// Inputs per transposed weight block: eight MMA steps of 8.
    private static let blockSize = 64
    private static let supportedGroupSizes: Set<Int> = [32, 64, 128]

    /// Whether `linear` can become a ``CohereTranscribe2EncoderProjection``.
    static func supports(_ linear: QuantizedLinear) -> Bool {
        let (outputSize, inputSize) = linear.shape
        return linear.bits == 8 && linear.mode == .affine && linear.biases != nil
            && supportedGroupSizes.contains(linear.groupSize)
            && inputSize % blockSize == 0 && outputSize % columnsPerThreadgroup == 0
    }

    /// `weight`, a packed 8-bit `[outputs, inputs / 4]` matrix, with each
    /// 64-byte block of a row transposed as an 8x8 byte matrix: byte `8j + i`
    /// moves to `8i + j`. Step `j` of a block multiplies inputs `8j ..< 8j + 8`,
    /// and the lane that multiplies input `8j + i` finds its eight steps'
    /// weights in one 8-byte word. Same shape and type as `weight`.
    static func kernelLayout(_ weight: MLXArray) -> MLXArray {
        let rows = weight.dim(0)
        let bytes = weight.view(dtype: .uint8)
        let blocks = bytes.reshaped([rows, bytes.dim(1) / blockSize, 8, 8]).transposed(0, 1, 3, 2)
        return contiguous(blocks).reshaped([rows, bytes.dim(1)]).view(dtype: weight.dtype)
    }

    /// `x` times each projection's weights, plus its bias: one output per
    /// projection, from a single dispatch when they share sizes and types.
    static func project(_ x: MLXArray, _ projections: [CohereTranscribe2EncoderProjection]) -> [MLXArray] {
        let first = projections[0]
        guard projections.allSatisfy({ sharesLayout($0, first) }) else {
            return projections.map { run(.outputs(1), x, [$0], residual: nil)[0] }
        }
        return run(.outputs(projections.count), x, projections, residual: nil)
    }

    /// `silu(gate(x)) * up(x)`, rounded like the regular graph's ops.
    static func gatedProjection(
        _ x: MLXArray, gate: CohereTranscribe2EncoderProjection, up: CohereTranscribe2EncoderProjection
    ) -> MLXArray {
        guard sharesLayout(gate, up) else {
            return silu(gate(x)) * up(x)
        }
        return run(.gated, x, [gate, up], residual: nil)[0]
    }

    /// `residual + scale * projection(x)`, or `residual + projection(x)`
    /// without a scale, rounded like the regular graph's ops.
    static func residualProjection(
        _ x: MLXArray, _ projection: CohereTranscribe2EncoderProjection, scale: Float?, residual: MLXArray
    ) -> MLXArray {
        run(.residual(scale: scale), x, [projection], residual: residual)[0]
    }

    /// What a kernel does with its products.
    private enum Epilogue: Hashable {
        /// Each projection's output plus its bias; the projections' column
        /// blocks follow one another in the grid.
        case outputs(Int)
        /// `silu(gate) * up` of a gate/up pair, each plus its bias, both
        /// multiplied by the same SIMD group.
        case gated
        /// `residual + scale * (output + bias)`.
        case residual(scale: Float?)
    }

    private static func sharesLayout(
        _ a: CohereTranscribe2EncoderProjection, _ b: CohereTranscribe2EncoderProjection
    ) -> Bool {
        a.shape == b.shape && a.groupSize == b.groupSize && a.scales.dtype == b.scales.dtype
            && (a.bias == nil) == (b.bias == nil)
    }

    /// Runs `epilogue`'s kernel on `x` (`[..., inputSize]`, any number of
    /// rows) in the dtype MLX's quantized matrix product would compute in.
    private static func run(
        _ epilogue: Epilogue,
        _ x: MLXArray,
        _ projections: [CohereTranscribe2EncoderProjection],
        residual: MLXArray?
    ) -> [MLXArray] {
        let first = projections[0]
        let (outputSize, inputSize) = first.shape
        // MLX promotes the input and the scales to a common type: theirs
        // when they agree, float32 otherwise (a float32 re-encode of a clip
        // with float16 weights). The casts are no-ops when they agree.
        let dtype = x.dtype == first.scales.dtype ? x.dtype : DType.float32
        let rows = x.size / inputSize
        let outputShape = Array(x.shape.dropLast()) + [outputSize]
        let outputCount = if case .outputs(let count) = epilogue { count } else { 1 }
        guard rows > 0 else {
            return (0 ..< outputCount).map { _ in MLXArray.zeros(outputShape, dtype: dtype) }
        }

        var inputs = [x.asType(dtype)]
        for projection in projections {
            inputs += [projection.weight, projection.scales.asType(dtype), projection.biases!.asType(dtype)]
            if let bias = projection.bias {
                inputs.append(bias.asType(dtype))
            }
        }
        if let residual {
            inputs.append(residual.asType(dtype))
        }
        inputs.append(MLXArray(Int32(rows)))

        let key = KernelKey(
            epilogue: epilogue, dtype: dtype, inputSize: inputSize, outputSize: outputSize,
            groupSize: first.groupSize, hasBias: first.bias != nil
        )
        let columnBlocks = (epilogue == .gated ? 1 : projections.count) * outputSize / columnsPerThreadgroup
        return kernel(key)(
            inputs,
            grid: (columnBlocks * threadsPerThreadgroup, (rows + rowsPerTile - 1) / rowsPerTile, 1),
            threadGroup: (threadsPerThreadgroup, 1, 1),
            outputShapes: Array(repeating: outputShape, count: outputCount),
            outputDTypes: Array(repeating: dtype, count: outputCount)
        )
    }

    // MARK: - Kernels

    private struct KernelKey: Hashable {
        let epilogue: Epilogue
        let dtype: DType
        let inputSize: Int
        let outputSize: Int
        let groupSize: Int
        let hasBias: Bool
    }

    /// One kernel object per configuration, shared by every layer and model.
    private static let kernels = OSAllocatedUnfairLock(initialState: [KernelKey: MLXFast.MLXFastKernel]())

    private static func kernel(_ key: KernelKey) -> MLXFast.MLXFastKernel {
        kernels.withLock { kernels in
            if let kernel = kernels[key] {
                return kernel
            }
            let kernel = makeKernel(key)
            kernels[key] = kernel
            return kernel
        }
    }

    /// Sizes, types and the epilogue are compiled in, and the name lists all
    /// of them because MLX caches one pipeline per name. (Runtime template
    /// arguments would cost a regex per call.)
    private static func makeKernel(_ key: KernelKey) -> MLXFast.MLXFastKernel {
        let typeName = switch key.dtype {
        case .bfloat16: "bfloat16_t"
        case .float16: "float16_t"
        default: "float"
        }
        let projectionCount: Int
        let epilogueName: String
        var outputNames = ["y"]
        switch key.epilogue {
        case .outputs(let count):
            projectionCount = count
            epilogueName = "outputs\(count)"
            outputNames = (0 ..< count).map { "y\($0)" }
        case .gated:
            projectionCount = 2
            epilogueName = "gated"
        case .residual(let scale):
            projectionCount = 1
            epilogueName = scale.map { "residual\(String($0.bitPattern, radix: 16))" } ?? "residual"
        }
        let projectionInputs = (0 ..< projectionCount).flatMap { index in
            ["w\(index)", "s\(index)", "b\(index)"] + (key.hasBias ? ["bias\(index)"] : [])
        }
        let residualInputs = if case .residual = key.epilogue { ["residual"] } else { [String]() }

        let constants = [
            ("K", key.inputSize), ("N", key.outputSize), ("GS", key.groupSize),
            ("ROW_FRAGMENTS", rowFragments), ("SIMD_GROUPS", simdGroups)
        ]
        let declarations = ["typedef \(typeName) T;"] + constants.map { "constexpr int \($0.0) = \($0.1);" }
        let name = (["ct2_encoder_qmm", epilogueName, typeName] + constants.map { String($0.1) }
            + [key.hasBias ? "bias" : "nobias"]).joined(separator: "_")
        return MLXFast.metalKernel(
            name: name,
            inputNames: ["x"] + projectionInputs + residualInputs + ["rows"],
            outputNames: outputNames,
            source: (declarations + [source(key.epilogue, projectionCount: projectionCount, hasBias: key.hasBias)])
                .joined(separator: "\n")
        )
    }

    /// The kernel body. `A` weight matrices are multiplied per SIMD group:
    /// both of a gate/up pair, otherwise the one projection that its
    /// threadgroup's columns belong to.
    private static func source(_ epilogue: Epilogue, projectionCount: Int, hasBias: Bool) -> String {
        let multiplied = epilogue == .gated ? 2 : 1
        // The input or output named `prefix` of projection `p`, whose column
        // blocks the threadgroup is in.
        func selected(_ prefix: String) -> String {
            (0 ..< projectionCount - 1).reversed().reduce("\(prefix)\(projectionCount - 1)") {
                "p == \($1) ? \(prefix)\($1) : (\($0))"
            }
        }
        // An array of the `multiplied` pointers named `prefix`.
        func pointers(_ prefix: String) -> String {
            multiplied == 1
                ? "{\(selected(prefix))}"
                : "{" + (0 ..< multiplied).map { "\(prefix)\($0)" }.joined(separator: ", ") + "}"
        }
        let output = if case .outputs = epilogue { selected("y") } else { "y" }

        let finish: String = switch epilogue {
        case .outputs:
            """
            T value = static_cast<T>(acc[0][r].thread_elements()[e]);
            \(hasBias ? "value = value + bias[0][col + e];" : "")
            out[e] = value;
            """
        case .gated:
            // silu(g) * u as MLX's compiled `x * sigmoid(x)` and multiply round it.
            """
            T g = static_cast<T>(acc[0][r].thread_elements()[e]);
            T u = static_cast<T>(acc[1][r].thread_elements()[e]);
            \(hasBias ? "g = g + bias[0][col + e];" : "")
            \(hasBias ? "u = u + bias[1][col + e];" : "")
            auto s = 1 / (1 + metal::exp(metal::abs(g)));
            T sigmoid = (g < 0) ? s : 1 - s;
            T activated = g * sigmoid;
            out[e] = activated * u;
            """
        case .residual(let scale):
            """
            T value = static_cast<T>(acc[0][r].thread_elements()[e]);
            \(hasBias ? "value = value + bias[0][col + e];" : "")
            \(scale.map { "value = static_cast<T>(\($0)f) * value;" } ?? "")
            out[e] = residual[size_t(row) * N + col + e] + value;
            """
        }

        let unroll = "#pragma clang loop unroll(full)"
        return """
            constexpr int A = \(multiplied);
            // Weight groups per 64-input block (1 when groups span blocks).
            constexpr int BLOCK_GROUPS = GS < 64 ? 64 / GS : 1;
            // This lane holds elements (fm, fn) and (fm, fn + 1) of every 8x8
            // fragment (MLX's BaseMMAFrag layout).
            const uint lane = thread_index_in_simdgroup;
            const int fm = int(((lane >> 2) & 4u) | ((lane >> 1) & 3u));
            const int fn = int((((lane >> 2) & 2u) << 1) | ((lane & 1u) << 1));
            const int count = rows;
            const int row0 = int(threadgroup_position_in_grid.y) * (8 * ROW_FRAGMENTS);
            // Threadgroups take each projection's column blocks in turn.
            const int p = int(threadgroup_position_in_grid.x) / (N / (8 * SIMD_GROUPS));
            const int block = int(threadgroup_position_in_grid.x) - p * (N / (8 * SIMD_GROUPS));
            const int col = (block * SIMD_GROUPS + int(simdgroup_index_in_threadgroup)) * 8 + fn;
            const device uint32_t* w[A] = \(pointers("w"));
            const device T* scales[A] = \(pointers("s"));
            const device T* shifts[A] = \(pointers("b"));
            \(hasBias ? "const device T* bias[A] = \(pointers("bias"));" : "")
            device T* y_out = \(output);

            // Rows past the last valid one read that row; their results are
            // never stored.
            const device T* xr[ROW_FRAGMENTS];
            \(unroll)
            for (int r = 0; r < ROW_FRAGMENTS; r++) {
              xr[r] = x + size_t(min(row0 + 8 * r + fm, count - 1)) * K + fn;
            }
            // Columns col and col + 1: this lane's 8 bytes of each 64-byte
            // block, and the columns' scales and biases.
            const device uint8_t* wl[A];
            const device T* sl[A];
            const device T* bl[A];
            simdgroup_matrix<float, 8, 8> acc[A][ROW_FRAGMENTS];
            \(unroll)
            for (int i = 0; i < A; i++) {
              wl[i] = (const device uint8_t*)w[i] + size_t(col) * K + 8 * fm;
              sl[i] = scales[i] + size_t(col) * (K / GS);
              bl[i] = shifts[i] + size_t(col) * (K / GS);
              \(unroll)
              for (int r = 0; r < ROW_FRAGMENTS; r++) {
                acc[i][r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
              }
            }

            for (int k0 = 0; k0 < K; k0 += 64) {
              uchar4 q[A][2][2];
              T scale[A][2][BLOCK_GROUPS];
              T shift[A][2][BLOCK_GROUPS];
              \(unroll)
              for (int i = 0; i < A; i++) {
                \(unroll)
                for (int h = 0; h < 2; h++) {
                  const uint2 word = *(const device uint2*)(wl[i] + h * K + k0);
                  q[i][h][0] = as_type<uchar4>(word.x);
                  q[i][h][1] = as_type<uchar4>(word.y);
                  \(unroll)
                  for (int g = 0; g < BLOCK_GROUPS; g++) {
                    scale[i][h][g] = sl[i][h * (K / GS) + k0 / GS + g];
                    shift[i][h][g] = bl[i][h * (K / GS) + k0 / GS + g];
                  }
                }
              }
              // Step j multiplies inputs k0 + 8j ..< k0 + 8j + 8, in order.
              \(unroll)
              for (int j = 0; j < 8; j++) {
                simdgroup_matrix<float, 8, 8> a[ROW_FRAGMENTS];
                \(unroll)
                for (int r = 0; r < ROW_FRAGMENTS; r++) {
                  const vec<T, 2> v = *(const device vec<T, 2>*)(xr[r] + k0 + 8 * j);
                  a[r].thread_elements()[0] = static_cast<float>(v.x);
                  a[r].thread_elements()[1] = static_cast<float>(v.y);
                }
                const int g = (8 * j) / GS;
                \(unroll)
                for (int i = 0; i < A; i++) {
                  simdgroup_matrix<float, 8, 8> b;
                  \(unroll)
                  for (int h = 0; h < 2; h++) {
                    const uint8_t code = q[i][h][j / 4][j % 4];
                    const T weight = scale[i][h][g] * code + shift[i][h][g];
                    b.thread_elements()[h] = static_cast<float>(weight);
                  }
                  \(unroll)
                  for (int r = 0; r < ROW_FRAGMENTS; r++) {
                    simdgroup_multiply_accumulate(acc[i][r], a[r], b, acc[i][r]);
                  }
                }
              }
            }

            \(unroll)
            for (int r = 0; r < ROW_FRAGMENTS; r++) {
              const int row = row0 + 8 * r + fm;
              if (row < count) {
                T out[2];
                \(unroll)
                for (int e = 0; e < 2; e++) {
            \(finish)
                }
                *(device vec<T, 2>*)(y_out + size_t(row) * N + col) = vec<T, 2>(out[0], out[1]);
              }
            }
            """
    }
}
