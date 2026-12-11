import Foundation
import MLX
import MLXNN
import Testing
@testable import VoiceInk

extension CohereTranscribe2FoundationTests {
    /// Runtime behaviour without the real weights: the pipelined greedy loop on
    /// every stop path against the plain synchronous loop it replaced (with a
    /// scripted decoder), the decoder caches across clips, and the fast paths the
    /// loader reports and its kernel fallbacks (with tiny randomly initialized
    /// models).
    ///
    /// Nested in the foundation suite, whose `.serialized` trait then covers
    /// both: MLX driven from two suites at once can abort the test process or
    /// fail bit-exact checks, and the foundation suite's identifier (which
    /// `make test` lists) runs both.
    @Suite(.serialized)
    struct CohereTranscribe2RuntimeTests {
        private static let endOfText = 3
        private static let noSpeech = 1
        private static let prompt = [4, 7, 5, 9, 8]

        // MARK: Stop paths

        struct StopCase: Sendable, CustomTestStringConvertible {
            let name: String
            let seconds: Double
            var fixedMaxNewTokens: Int?
            var maxDecoderLength = 512
            /// The scripted tokens; the last one repeats forever.
            let script: [Int]
            let expectedStop: CohereTranscribe2StopReason
            let expectedTokenCount: Int

            var testDescription: String { name }

            func token(at step: Int) -> Int {
                script[min(step, script.count - 1)]
            }
        }

        /// `count` text tokens, then `last`.
        private static func words(_ count: Int, then last: Int) -> [Int] {
            (0 ..< count).map { 10 + $0 % 40 } + [last]
        }

        // A 1 s clip starts with a 48-token budget, a 35 s clip with 191. The
        // prompt has 5 tokens, so `maxDecoderLength` 30 leaves 25 new tokens.
        static let stopCases: [StopCase] = [
            StopCase(name: "end of text first", seconds: 1, script: [endOfText], expectedStop: .endOfText, expectedTokenCount: 0),
            StopCase(name: "end of text after one token", seconds: 1, script: words(1, then: endOfText),
                     expectedStop: .endOfText, expectedTokenCount: 1),
            StopCase(name: "end of text after seven tokens", seconds: 1, script: words(7, then: endOfText),
                     expectedStop: .endOfText, expectedTokenCount: 7),
            StopCase(name: "end of text just inside the budget", seconds: 1, script: words(47, then: endOfText),
                     expectedStop: .endOfText, expectedTokenCount: 47),
            StopCase(name: "end of text right after the budget", seconds: 1, script: words(48, then: endOfText),
                     expectedStop: .endOfText, expectedTokenCount: 48),
            StopCase(name: "no speech first", seconds: 1, script: [noSpeech], expectedStop: .noSpeech, expectedTokenCount: 0),
            StopCase(name: "no speech later is text", seconds: 1, script: [10, noSpeech, endOfText],
                     expectedStop: .endOfText, expectedTokenCount: 2),
            StopCase(name: "budget extension", seconds: 1, script: words(100, then: endOfText),
                     expectedStop: .endOfText, expectedTokenCount: 100),
            StopCase(name: "budget extension on a full clip", seconds: 35, script: words(250, then: endOfText),
                     expectedStop: .endOfText, expectedTokenCount: 250),
            StopCase(name: "fixed budget", seconds: 1, fixedMaxNewTokens: 4, script: words(10, then: 60),
                     expectedStop: .maxNewTokens, expectedTokenCount: 4),
            StopCase(name: "fixed budget, end of text first", seconds: 1, fixedMaxNewTokens: 4, script: words(2, then: endOfText),
                     expectedStop: .endOfText, expectedTokenCount: 2),
            StopCase(name: "fixed budget, no speech", seconds: 1, fixedMaxNewTokens: 4, script: [noSpeech],
                     expectedStop: .noSpeech, expectedTokenCount: 0),
            StopCase(name: "decoder length below the budget", seconds: 1, maxDecoderLength: 30, script: words(10, then: 60),
                     expectedStop: .maxNewTokens, expectedTokenCount: 25),
            StopCase(name: "decoder length cuts off end of text", seconds: 1, maxDecoderLength: 30,
                     script: words(25, then: endOfText), expectedStop: .maxNewTokens, expectedTokenCount: 25),
            StopCase(name: "decoder length after extension", seconds: 1, maxDecoderLength: 80, script: words(10, then: 60),
                     expectedStop: .maxNewTokens, expectedTokenCount: 75)
        ]

        @Test(arguments: stopCases)
        func pipelinedLoopStopsLikeTheSynchronousLoop(_ stopCase: StopCase) throws {
            let bootstrap = try Self.makeBootstrap(maxDecoderLength: stopCase.maxDecoderLength)
            let sampleCount = Int(stopCase.seconds * Double(bootstrap.audioConfiguration.sampleRate))
            let decoder = ScriptedDecoder(script: stopCase.token(at:))
            let result = CohereTranscribe2Runtime.decodeClip(
                sampleCount: sampleCount,
                bootstrap: bootstrap,
                promptTokenIDs: Self.prompt,
                fixedMaxNewTokens: stopCase.fixedMaxNewTokens,
                startDecoding: decoder.start
            )

            let availableNewTokens = bootstrap.maxDecoderLength - Self.prompt.count
            let estimatedNewTokens = CohereTranscribe2Runtime.recommendedMaxNewTokens(
                audioSampleCount: sampleCount,
                sampleRate: bootstrap.audioConfiguration.sampleRate,
                promptTokenCount: Self.prompt.count,
                maxSequenceLength: bootstrap.maxDecoderLength
            )
            let reference = Self.synchronousDecode(
                script: stopCase.token(at:),
                budget: min(stopCase.fixedMaxNewTokens ?? estimatedNewTokens, availableNewTokens),
                availableNewTokens: availableNewTokens,
                extendsBudget: stopCase.fixedMaxNewTokens == nil
            )
            #expect(result.generatedTokenIDs == reference.tokenIDs)
            #expect(result.stopReason == reference.stopReason)
            #expect(result.text == bootstrap.tokenizer.decode(reference.tokenIDs).trimmingCharacters(in: .whitespacesAndNewlines))
            #expect(result.stopReason == stopCase.expectedStop)
            #expect(result.generatedTokenIDs.count == stopCase.expectedTokenCount)

            // The clip was encoded once, its output being finite. The decoder was
            // fed the prompt and then every token the loop read, the last one by
            // the discarded step: one step more than the synchronous loop, still
            // within the decoder length.
            #expect(decoder.encoderDTypes == [nil])
            #expect(decoder.fedTokenIDs == [Self.prompt] + (0 ... reference.fedTokenCount).map { [stopCase.token(at: $0)] })
            #expect(Self.prompt.count + reference.fedTokenCount + 1 <= bootstrap.maxDecoderLength)
        }

        @Test(arguments: [0, 1, 159])
        func clipsShorterThanOneHopNeverStartTheDecoder(sampleCount: Int) throws {
            let bootstrap = try Self.makeBootstrap(maxDecoderLength: 512)
            let decoder = ScriptedDecoder { _ in 10 }
            let result = CohereTranscribe2Runtime.decodeClip(
                sampleCount: sampleCount,
                bootstrap: bootstrap,
                promptTokenIDs: Self.prompt,
                fixedMaxNewTokens: nil,
                startDecoding: decoder.start
            )
            #expect(result.text.isEmpty && result.generatedTokenIDs.isEmpty)
            #expect(result.stopReason == .noSpeech)
            #expect(decoder.encoderDTypes.isEmpty)
        }

        /// The synchronous loop the pipelined one replaced: decode a step, read its
        /// token, check for a stop, then decode that token. `fedTokenCount` counts
        /// the tokens it decoded after the prompt.
        private static func synchronousDecode(
            script: (Int) -> Int,
            budget initialBudget: Int,
            availableNewTokens: Int,
            extendsBudget: Bool
        ) -> (tokenIDs: [Int], stopReason: CohereTranscribe2StopReason, fedTokenCount: Int) {
            var budget = initialBudget
            var fedTokenCount = 0
            var tokenIDs: [Int] = []
            var tokenID = script(0)
            while true {
                if tokenID == endOfText {
                    return (tokenIDs, .endOfText, fedTokenCount)
                }
                if tokenIDs.isEmpty, tokenID == noSpeech {
                    return (tokenIDs, .noSpeech, fedTokenCount)
                }
                tokenIDs.append(tokenID)
                if tokenIDs.count >= budget {
                    guard extendsBudget, tokenIDs.count < availableNewTokens else {
                        return (tokenIDs, .maxNewTokens, fedTokenCount)
                    }
                    budget = availableNewTokens
                }
                fedTokenCount += 1
                tokenID = script(fedTokenCount)
            }
        }

        // MARK: Float32 retry

        struct RetryCase: Sendable, CustomTestStringConvertible {
            let name: String
            /// Every token of the first encoding, which no stop check may see.
            let firstEncodingToken: Int
            let float32EncodingIsFinite: Bool

            var testDescription: String { name }
        }

        static let retryCases: [RetryCase] = [
            RetryCase(name: "end of text first", firstEncodingToken: endOfText, float32EncodingIsFinite: true),
            RetryCase(name: "no speech first", firstEncodingToken: noSpeech, float32EncodingIsFinite: true),
            RetryCase(name: "text first", firstEncodingToken: 10, float32EncodingIsFinite: true),
            RetryCase(name: "float32 encoding not finite either", firstEncodingToken: endOfText, float32EncodingIsFinite: false)
        ]

        /// A clip whose encoder output is not finite (a float16 overflow) is
        /// encoded once more, in float32, before any of its tokens is checked for
        /// a stop, and that encoding is decoded even if its output is not finite
        /// either: there is no second retry.
        @Test(arguments: retryCases)
        func nonFiniteEncoderOutputIsEncodedAgainInFloat32Once(_ retryCase: RetryCase) throws {
            let bootstrap = try Self.makeBootstrap(maxDecoderLength: 512)
            let float32Script = Self.words(3, then: Self.endOfText)
            let decoder = ScriptedDecoder(starts: [
                .init(script: { _ in retryCase.firstEncodingToken }, encoderOutputIsFinite: false),
                .init(
                    script: { float32Script[min($0, float32Script.count - 1)] },
                    encoderOutputIsFinite: retryCase.float32EncodingIsFinite
                )
            ])
            let result = CohereTranscribe2Runtime.decodeClip(
                sampleCount: bootstrap.audioConfiguration.sampleRate,
                bootstrap: bootstrap,
                promptTokenIDs: Self.prompt,
                fixedMaxNewTokens: nil,
                startDecoding: decoder.start
            )

            #expect(decoder.encoderDTypes == [nil, DType.float32])
            #expect(result.generatedTokenIDs == Array(float32Script.dropLast()))
            #expect(result.stopReason == .endOfText)
            // The first encoding decoded the prompt and the one step queued before
            // its check; the float32 one decoded the whole clip.
            #expect(decoder.fedTokenIDs == [Self.prompt, [retryCase.firstEncodingToken], Self.prompt] + float32Script.map { [$0] })
        }

        // MARK: Caches across clips

        /// The discarded pipelined step leaves one more position in the caches
        /// than the clip kept. The next clip (the next dictation, or the next
        /// chunk of long audio) must see neither it nor any earlier position.
        @Test
        func everyClipDecodesFromResetCaches() throws {
            let model = try CohereTranscribe2ConditionalGenerationModel(config: Self.tinyConfig())
            eval(model)
            let bootstrap = try Self.makeBootstrap(maxDecoderLength: 24)
            let preparedState = CohereTranscribe2PreparedState(model: model)

            func transcribe(_ samples: [Float], with state: CohereTranscribe2PreparedState) -> CohereTranscribe2GenerationResult {
                CohereTranscribe2Runtime.transcribeClip(
                    samples, bootstrap: bootstrap, preparedState: state, promptTokenIDs: Self.prompt, fixedMaxNewTokens: nil
                )
            }
            func expectCachesHoldOnly(_ result: CohereTranscribe2GenerationResult, of state: CohereTranscribe2PreparedState) {
                // Every token read was decoded, the last one by the discarded step;
                // a budget stop reads no token past the last one kept.
                let readTokens = result.generatedTokenIDs.count + (result.stopReason == .maxNewTokens ? 0 : 1)
                for cache in state.selfAttentionCaches {
                    #expect(cache.offset == Self.prompt.count + readTokens)
                    #expect(cache.keys?.dim(2) == cache.offset)
                }
            }

            let first = transcribe(Self.tone(seconds: 1.2, frequency: 220), with: preparedState)
            expectCachesHoldOnly(first, of: preparedState)

            let secondClip = Self.tone(seconds: 1.6, frequency: 330)
            let second = transcribe(secondClip, with: preparedState)
            expectCachesHoldOnly(second, of: preparedState)
            let fresh = transcribe(secondClip, with: CohereTranscribe2PreparedState(model: model))
            #expect(second.generatedTokenIDs == fresh.generatedTokenIDs)
            #expect(second.stopReason == fresh.stopReason)
        }

        // MARK: Loading

        /// The kernel configurations of other Macs a load can be asked for
        /// (``CohereTranscribe2KernelPolicy``), besides this Mac's.
        enum KernelConfiguration: String, Sendable {
            case detected = "this Mac's kernels"
            /// Below macOS 15: MLX's query and key norms and RoPE before the
            /// attention kernel.
            case macOS14 = "macOS 14 kernels"
            /// A GPU with neural accelerators: MLX's quantized projections,
            /// compiled, and MLX's attention.
            case neuralAccelerators = "neural-accelerator kernels"

            var policy: CohereTranscribe2KernelPolicy {
                let detected = CohereTranscribe2KernelPolicy.detected
                switch self {
                case .detected:
                    return detected
                case .macOS14:
                    return .init(fusesEncoderNormsAndRoPE: false, neuralAccelerators: detected.neuralAccelerators)
                case .neuralAccelerators:
                    return .init(fusesEncoderNormsAndRoPE: detected.fusesEncoderNormsAndRoPE, neuralAccelerators: true)
                }
            }
        }

        struct LoadCase: Sendable, CustomTestStringConvertible {
            /// The checkpoint's quantization; nil for a bfloat16 checkpoint.
            let bits: Int?
            /// Loads the encoder in the checkpoint's bfloat16, as on GPUs that
            /// flush float16 subnormals.
            var bfloat16Encoder = false
            var kernels = KernelConfiguration.detected

            var testDescription: String {
                (bits.map { "\($0)-bit" } ?? "bfloat16") + (bfloat16Encoder ? ", bfloat16 encoder" : "")
                    + (kernels == .detected ? "" : ", \(kernels.rawValue)")
            }
        }

        static let loadCases: [LoadCase] = [
            LoadCase(bits: nil), LoadCase(bits: 8), LoadCase(bits: 4),
            LoadCase(bits: nil, bfloat16Encoder: true), LoadCase(bits: 8, bfloat16Encoder: true),
            LoadCase(bits: 8, kernels: .macOS14), LoadCase(bits: 8, kernels: .neuralAccelerators)
        ]

        /// Full-precision (bfloat16), 8-bit and 4-bit MLX checkpoints through
        /// the real loader, with the encoder in the dtype the GPU check picks
        /// and in bfloat16 (the choice on GPUs that flush float16 subnormals),
        /// and the 8-bit one with the kernels of macOS 14 and of GPUs with
        /// neural accelerators: the fast paths it reports (the tiny layers are
        /// too narrow for the fused decoder kernels), and the encoder layers
        /// asked to run compiled, which must match the uncompiled ones when a
        /// graph traced at one length replays at another. Full-precision layers
        /// compile too: MLX's own `Linear` would stop or go wrong on replay.
        /// The quantized checkpoints' pointwise convolutions come unquantized,
        /// as from MLX's converter; the 8-bit checkpoint gets them quantized at
        /// load, the 4-bit one keeps them, in compiled layers. All of the 8-bit
        /// checkpoint's encoder projections then run on the encoder GEMM
        /// (except with neural accelerators), in layers that need no compiling.
        /// With macOS 14's kernels the model computes exactly what it does with
        /// this Mac's (the norm and RoPE kernel is bit-identical to MLX's
        /// operations where it is built); with those of neural-accelerator GPUs,
        /// the same to within rounding (MLX's attention instead of the kernel's).
        @Test(arguments: loadCases)
        func loadedCheckpointsReportTheirFastPathsAndCompileTheEncoder(_ loadCase: LoadCase) throws {
            typealias Loader = CohereTranscribe2ModelLoader
            // As in the app, the runtime exists before a model loads; it asks
            // MLX for 20 MB command buffers (the test runner sets no limit).
            _ = CohereTranscribe2Runtime()
            let directory = try Self.writeTinyCheckpoint(bits: loadCase.bits)
            defer { try? FileManager.default.removeItem(at: directory) }
            let config = try JSONDecoder().decode(
                CohereTranscribe2ModelConfig.self, from: Data(contentsOf: directory.appendingPathComponent("config.json"))
            )
            let encoderDType = loadCase.bfloat16Encoder ? nil : Loader.encoderDType
            let policy = loadCase.kernels.policy
            let model = try Loader.loadModel(config: config, from: directory, encoderDType: encoderDType, kernelPolicy: policy)

            let gemm = loadCase.bits == 8 && Loader.usesEncoderGEMM && !policy.neuralAccelerators
            let usesHalf = encoderDType == .float16
            let fusesNormsAndRoPE = usesHalf && policy.fusesEncoderNormsAndRoPE
                && CohereTranscribe2FusedEncoderAttention.normalizesWithMLXRounding
            #expect(model.fastPaths == CohereTranscribe2FastPaths(
                fusedDecoderLayers: 0,
                decoderLayers: 2,
                encoderDType: loadCase.bfloat16Encoder ? .bfloat16 : Loader.encoderDType ?? .bfloat16,
                keepsFloat16Subnormals: Loader.gpuKeepsFloat16Subnormals,
                neuralAccelerators: policy.neuralAccelerators,
                gemmEncoderProjections: gemm ? 24 : 0,
                encoderProjections: 24,
                fusedNormRoPEEncoderLayers: fusesNormsAndRoPE ? 2 : 0,
                fusedAttentionEncoderLayers: usesHalf && !policy.neuralAccelerators ? 2 : 0,
                fusedDepthwiseEncoderLayers: 2,
                quantizedPointwiseConvolutions: loadCase.bits == 8 ? 4 : 0,
                pointwiseConvolutions: 4,
                compiledEncoderLayers: gemm ? 0 : 2,
                encoderLayers: 2,
                failedKernels: [],
                commandBufferLimitMB: 20
            ))
            for layer in model.encoder.layers {
                #expect(layer.conv.projections.allSatisfy {
                    loadCase.bits == 8 ? ($0 as? QuantizedLinear)?.bits == 8 : $0 is CohereTranscribe2Linear
                })
                // The folded depthwise convolutions stay float32 by design.
                #expect(layer.conv.depthwise_conv.weight.dtype == .float32)
            }

            // Two lengths: the first call traces each compiled graph, the second
            // replays it at a new shape.
            for steps in [12, 20] {
                let states = MLXRandom.normal([1, steps, 64]).asType(model.computeDType)
                for layer in model.encoder.layers where layer.compilesSegments {
                    let compiled = layer(states, compiled: true).asType(.float32)
                    let uncompiled = layer(states, compiled: false).asType(.float32)
                    #expect(allClose(compiled, uncompiled, rtol: 0.02, atol: 0.02).item(Bool.self))
                }
            }

            guard loadCase.kernels != .detected else { return }
            let reference = try Loader.loadModel(config: config, from: directory, encoderDType: encoderDType)
            for (index, (expected, actual)) in zip(Self.outputs(of: reference), Self.outputs(of: model)).enumerated() {
                if loadCase.kernels == .macOS14 {
                    #expect(arrayEqual(actual, expected).item(Bool.self), "output \(index)")
                } else {
                    let scale = abs(expected.asType(.float32)).max().item(Float.self)
                    let error = abs(actual.asType(.float32) - expected.asType(.float32)).max().item(Float.self)
                    #expect(error <= 0.05 * scale, "output \(index): error \(error) at scale \(scale)")
                }
            }
        }

        /// What a damaged checkpoint gets wrong, in its second encoder layer.
        enum Mismatch: String, CaseIterable, Sendable {
            /// An 8-bit projection packed for fewer inputs than the config's:
            /// rows of 40 bytes, not whole blocks of the encoder GEMM's layout.
            case projection
            /// A pointwise convolution with twice the config's inputs.
            case pointwiseConvolution = "pointwise convolution"
            /// A BatchNorm statistic for half the channels.
            case batchNorm = "BatchNorm statistic"
        }

        /// A model folder whose tensors don't match its config fails to load
        /// with an error the app reports, never by ending the process (the
        /// loader rearranges, quantizes and folds weights before
        /// `update(parameters:verify:)` checks their shapes), and MLX keeps
        /// working: the intact checkpoint loads and runs afterwards.
        @Test(arguments: Mismatch.allCases)
        func checkpointsThatDoNotMatchTheirConfigFailToLoad(_ mismatch: Mismatch) throws {
            typealias Loader = CohereTranscribe2ModelLoader
            let directory = try Self.writeTinyCheckpoint(bits: 8)
            defer { try? FileManager.default.removeItem(at: directory) }
            let config = try JSONDecoder().decode(
                CohereTranscribe2ModelConfig.self, from: Data(contentsOf: directory.appendingPathComponent("config.json"))
            )
            var damaged = try loadArrays(url: directory.appendingPathComponent("model.safetensors"))
            let key = switch mismatch {
            case .projection: "encoder.layers.1.feed_forward1.up_proj.weight"
            case .pointwiseConvolution: "encoder.layers.1.conv.pointwise_conv1.weight"
            case .batchNorm: "encoder.layers.1.conv.norm.running_var"
            }
            let tensor = try #require(damaged[key])
            damaged[key] = switch mismatch {
            case .projection: tensor[0..., ..<10]
            case .pointwiseConvolution: concatenated([tensor, tensor], axis: -1)
            case .batchNorm: tensor[..<32]
            }
            let damagedDirectory = directory.appendingPathComponent("damaged", isDirectory: true)
            try FileManager.default.createDirectory(at: damagedDirectory, withIntermediateDirectories: true)
            try save(arrays: damaged, url: damagedDirectory.appendingPathComponent("model.safetensors"))
            #expect(throws: (any Error).self) {
                try Loader.loadModel(config: config, from: damagedDirectory)
            }

            let model = try Loader.loadModel(config: config, from: directory)
            #expect(model.failedKernels.isEmpty)
            let outputs = Self.outputs(of: model)
            #expect(outputs.allSatisfy { isFinite($0).all().item(Bool.self) })
        }

        /// MLX reads `MLX_MAX_MB_PER_BUFFER` once, when it first uses the GPU,
        /// so creating the runtime (before any model loads) asks for 20 MB
        /// command buffers; a limit set in the environment beforehand wins.
        @Test
        func creatingTheRuntimeRequestsSmallCommandBuffers() {
            func limit() -> String? {
                getenv("MLX_MAX_MB_PER_BUFFER").map { String(cString: $0) }
            }
            let preset = limit()
            _ = CohereTranscribe2Runtime()
            #expect(limit() == (preset ?? "20"))
        }

        // MARK: Kernel fallbacks

        /// A kernel family that fails the loader's check (an injected error here)
        /// gives way to MLX's operations on its own, and the model computes what
        /// it did with the kernels: the decoder exactly, the encoder to within
        /// rounding. The 8-bit checkpoint with a 512-wide decoder (the narrowest
        /// the fused decoder steps take) uses every family the GPU allows.
        @Test(arguments: CohereTranscribe2KernelFamily.allCases)
        func aFailingKernelFamilyGivesWayToMLXAlone(_ family: CohereTranscribe2KernelFamily) throws {
            typealias Loader = CohereTranscribe2ModelLoader
            let directory = try Self.writeTinyCheckpoint(bits: 8, wideDecoder: true)
            defer { try? FileManager.default.removeItem(at: directory) }
            let config = try JSONDecoder().decode(
                CohereTranscribe2ModelConfig.self, from: Data(contentsOf: directory.appendingPathComponent("config.json"))
            )
            let model = try Loader.loadModel(config: config, from: directory)
            #expect(model.failedKernels.isEmpty)
            #expect(model.fastPaths.fusedDecoderLayers == 2)
            let usedFamilies = CohereTranscribe2KernelFamily.allCases.filter { !model.kernelCheck($0).isEmpty }
            let policy = CohereTranscribe2KernelPolicy.detected
            #expect(usedFamilies == CohereTranscribe2KernelFamily.allCases.filter {
                switch $0 {
                case .encoderProjections: Loader.usesEncoderGEMM
                case .encoderAttention:
                    Loader.encoderDType == .float16 && (!policy.neuralAccelerators || policy.fusesEncoderNormsAndRoPE)
                default: true
                }
            })
            guard usedFamilies.contains(family) else { return }

            let before = Self.outputs(of: model)
            struct InjectedFailure: Error {}
            Loader.checkKernels(of: model) { checked, arrays in
                if checked == family {
                    throw InjectedFailure()
                }
                try Loader.evaluateCatchingErrors(arrays)
            }

            #expect(model.failedKernels == [family])
            for other in usedFamilies {
                #expect(model.kernelCheck(other).isEmpty == (other == family), "\(other)")
            }
            let fastPaths = model.fastPaths
            #expect(fastPaths.failedKernels == [family])
            switch family {
            case .encoderProjections:
                #expect(fastPaths.gemmEncoderProjections == 0 && fastPaths.compiledEncoderLayers == 2)
                // MLX's quantized projections again, with the checkpoint's weights.
                let checkpoint = try loadArrays(url: directory.appendingPathComponent("model.safetensors"))
                for (path, module) in model.encoder.leafModules().flattened() {
                    guard let projection = module as? QuantizedLinear else { continue }
                    #expect(!(projection is CohereTranscribe2EncoderProjection), "\(path)")
                    if let stored = checkpoint["encoder.\(path).weight"], stored.dtype == .uint32 {
                        #expect(arrayEqual(projection.weight, stored).item(Bool.self), "\(path)")
                    }
                }
            case .depthwiseConvolution:
                #expect(fastPaths.fusedDepthwiseEncoderLayers == 0)
            case .encoderAttention:
                #expect(fastPaths.fusedNormRoPEEncoderLayers == 0 && fastPaths.fusedAttentionEncoderLayers == 0)
            case .decoderSteps:
                #expect(fastPaths.fusedDecoderLayers == 0)
            }

            let after = Self.outputs(of: model)
            for (index, (expected, actual)) in zip(before, after).enumerated() {
                if family == .decoderSteps {
                    #expect(arrayEqual(actual, expected).item(Bool.self), "output \(index)")
                } else {
                    let scale = abs(expected.asType(.float32)).max().item(Float.self)
                    let error = abs(actual.asType(.float32) - expected.asType(.float32)).max().item(Float.self)
                    #expect(error <= 0.05 * scale, "output \(index): error \(error) at scale \(scale)")
                }
            }
        }

        /// The encoder output for fixed features, then the logits of the prompt
        /// and of three single tokens after it (the fused decoder steps).
        private static func outputs(of model: CohereTranscribe2ConditionalGenerationModel) -> [MLXArray] {
            let frames = 320
            let features = MLXRandom.normal([1, frames, 128], key: MLXRandom.key(5))
            let encoded = model.encoder(features.asType(model.computeDType), validFrameCount: frames)
            let state = model.prepareDecoderState(
                features: features, validFrameCount: frames, selfAttentionCaches: model.makeSelfAttentionCaches()
            )
            var outputs = [encoded, model.decode(MLXArray(prompt.map(Int32.init)).reshaped([1, -1]), state: state)]
            for token in [10, 20, 30] {
                outputs.append(model.decode(MLXArray([Int32(token)]).reshaped([1, 1]), state: state))
            }
            eval(outputs)
            return outputs
        }

        // MARK: Helpers

        /// Answers the n-th input after its k-th start with `starts[k].script(n)`
        /// (the last start repeats), as a lazy array that depends on the input
        /// like a real step's argmax. Records every input and the encoder dtype
        /// of every start.
        private final class ScriptedDecoder {
            struct Start {
                let script: (Int) -> Int
                var encoderOutputIsFinite = true
            }

            private let starts: [Start]
            private var inputs: [MLXArray] = []
            private(set) var encoderDTypes: [DType?] = []

            init(starts: [Start]) {
                self.starts = starts
            }

            convenience init(script: @escaping (Int) -> Int) {
                self.init(starts: [Start(script: script)])
            }

            func start(_ encoderDType: DType?) -> CohereTranscribe2ClipDecoder {
                let start = starts[min(encoderDTypes.count, starts.count - 1)]
                encoderDTypes.append(encoderDType)
                let encoderOutputIsFinite = MLXArray(start.encoderOutputIsFinite)
                var step = 0
                return CohereTranscribe2ClipDecoder(encoderOutputIsFinite: encoderOutputIsFinite) { [self] inputIDs in
                    let tokenID = start.script(step)
                    step += 1
                    inputs.append(inputIDs)
                    // `argMax` returns uint32, which the loop feeds back as is.
                    return MLXArray(UInt32(tokenID)) + 0 * inputIDs.flattened()[-1].asType(.uint32)
                }
            }

            var fedTokenIDs: [[Int]] {
                inputs.map { $0.asType(.int32).asArray(Int32.self).map(Int.init) }
            }
        }

        private static func makeBootstrap(maxDecoderLength: Int) throws -> CohereTranscribe2Bootstrap {
            let special: [(Int, String)] = [
                (0, "<unk>"), (noSpeech, "<|nospeech|>"), (2, "<pad>"), (endOfText, "<|endoftext|>"),
                (4, "<|startoftranscript|>"), (5, "<|pnc|>"), (7, "<|startofcontext|>"), (8, "<|en|>"), (9, "<|clean|>")
            ]
            let tokenizer = try CohereTranscribe2Tokenizer(
                vocabulary: Dictionary(uniqueKeysWithValues: (10 ..< 64).map { ("\u{2581}w\($0)", $0) }),
                addedTokens: special.map { .init(id: $0.0, content: $0.1, isSpecial: true) }
            )
            return CohereTranscribe2Bootstrap(
                modelDirectory: FileManager.default.temporaryDirectory,
                config: try tinyConfig(),
                audioConfiguration: .standard,
                supportedLanguages: ["en"],
                maxDecoderLength: maxDecoderLength,
                tokenizer: tokenizer,
                featureExtractor: CohereTranscribe2FeatureExtractor(configuration: .standard),
                endOfTextTokenID: endOfText,
                noSpeechTokenID: noSpeech
            )
        }

        private static func tone(seconds: Double, frequency: Double) -> [Float] {
            let sampleRate = Double(CohereTranscribe2AudioConfiguration.standard.sampleRate)
            return (0 ..< Int(seconds * sampleRate)).map { Float(0.1 * sin(2 * Double.pi * frequency * Double($0) / sampleRate)) }
        }

        /// A bfloat16 MLX checkpoint of the tiny model, optionally quantized to
        /// `bits` like the shipped one (group size 64), with the BatchNorm
        /// statistics the loader folds. A wide decoder is 512 wide (4 heads of
        /// 128), the narrowest the fused decoder steps take. Returns its
        /// directory.
        private static func writeTinyCheckpoint(bits: Int?, wideDecoder: Bool = false) throws -> URL {
            let configJSON = tinyConfigJSON(wideDecoder: wideDecoder)
            var configObject = try #require(try JSONSerialization.jsonObject(with: Data(configJSON.utf8)) as? [String: Any])
            let model = try CohereTranscribe2ConditionalGenerationModel(
                config: JSONDecoder().decode(CohereTranscribe2ModelConfig.self, from: Data(configJSON.utf8))
            )
            if let bits {
                // MLX's converter quantizes `Linear` and `Embedding` layers; the
                // pointwise convolutions are convolutions there.
                quantize(model: model, filter: { path, module -> (groupSize: Int, bits: Int, mode: QuantizationMode)? in
                    guard !path.contains(".conv."), module is Linear || module is Embedding else { return nil }
                    return (64, bits, .affine)
                })
                configObject["quantization"] = ["group_size": 64, "bits": bits, "mode": "affine"]
            }
            var weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
            for index in model.encoder.layers.indices {
                // Convolution kernels in MLX's `[out, kernel, in]` layout.
                for projection in ["pointwise_conv1", "pointwise_conv2"] {
                    let key = "encoder.layers.\(index).conv.\(projection).weight"
                    weights[key] = try #require(weights[key]).expandedDimensions(axis: 1)
                }
                let norm = "encoder.layers.\(index).conv.norm."
                let channels = model.encoder.layers[index].conv.depthwise_conv.bias.dim(0)
                weights[norm + "weight"] = MLXArray.ones([channels])
                weights[norm + "bias"] = MLXArray.zeros([channels])
                weights[norm + "running_mean"] = MLXArray.zeros([channels])
                weights[norm + "running_var"] = MLXArray.ones([channels])
            }
            weights = weights.mapValues { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 }

            let directory = FileManager.default.temporaryDirectory
                .appendingPathComponent("cohere-tiny-\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            try save(arrays: weights, url: directory.appendingPathComponent("model.safetensors"))
            try JSONSerialization.data(withJSONObject: configObject)
                .write(to: directory.appendingPathComponent("config.json"))
            return directory
        }

        private static func tinyConfig() throws -> CohereTranscribe2ModelConfig {
            try JSONDecoder().decode(CohereTranscribe2ModelConfig.self, from: Data(tinyConfigJSON().utf8))
        }

        /// The standard architecture at toy sizes; every matrix dimension is a
        /// multiple of the 64-wide quantization groups.
        private static func tinyConfigJSON(wideDecoder: Bool = false) -> String {
            let (hiddenSize, headCount, keyValueHeadCount, headDimension, intermediateSize) =
                wideDecoder ? (512, 4, 2, 128, 1024) : (64, 2, 1, 32, 128)
            return """
            {
              "model_type": "cohere_asr_v2",
              "decoder_config": {
                "vocab_size": 64,
                "hidden_size": \(hiddenSize),
                "num_hidden_layers": 2,
                "num_attention_heads": \(headCount),
                "num_key_value_heads": \(keyValueHeadCount),
                "head_dim": \(headDimension),
                "intermediate_size": \(intermediateSize),
                "rms_norm_eps": 1e-6,
                "max_position_embeddings": 4096,
                "encoder_hidden_size": 64
              },
              "encoder_config": {
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "intermediate_size": 128,
                "rms_norm_eps": 1e-6,
                "conv_kernel_size": 9,
                "subsampling_factor": 8,
                "subsampling_conv_channels": 8,
                "num_mel_bins": 128
              },
              "eos_token_id": 3,
              "decoder_start_token_id": 4,
              "tie_word_embeddings": true
            }
            """
        }
    }
}
