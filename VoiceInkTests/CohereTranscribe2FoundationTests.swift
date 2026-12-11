import Foundation
import MLX
import MLXNN
import Testing
@testable import VoiceInk

@Suite(.serialized)
struct CohereTranscribe2FoundationTests {
    // MARK: Config

    @Test
    func standardConfigDecodes() throws {
        let config = try JSONDecoder().decode(CohereTranscribe2ModelConfig.self, from: Data(Self.standardConfigJSON.utf8))
        try config.validate()

        #expect(config.modelType == "cohere_asr_v2")
        #expect(config.encoder.hiddenSize == 1280)
        #expect(config.encoder.layerCount == 48)
        #expect(config.encoder.headDimension == 160)
        #expect(config.encoder.ropeTheta == 10_000)
        #expect(config.encoder.rmsNormEpsilon == Float(2.44140625e-10))
        #expect(config.encoder.feedForwardResidualScale == 0.5)
        #expect(config.encoder.usesQKNorm)
        #expect(config.encoder.attentionOutputBias)
        #expect(config.encoder.mlpBias)
        #expect(!config.encoder.attentionBias)
        #expect(config.encoder.subsamplingFactor == 8)
        #expect(config.decoder.layerCount == 8)
        #expect(config.decoder.headCount == 8)
        #expect(config.decoder.keyValueHeadCount == 4)
        #expect(config.decoder.headDimension == 128)
        #expect(config.decoder.encoderHiddenSize == 1280)
        #expect(config.decoder.maxPositionEmbeddings == 4096)
        #expect(config.tieWordEmbeddings)
        #expect(config.endOfTextTokenID == 3)
        #expect(config.decoderStartTokenID == 13_764)
        #expect(config.quantization == .init(bits: 8, groupSize: 64))
    }

    @Test
    func nanoConfigDecodesWithoutQuantization() throws {
        let json = Self.standardConfigJSON
            .replacingOccurrences(of: "\"hidden_size\": 1280", with: "\"hidden_size\": 768")
            .replacingOccurrences(of: "\"num_hidden_layers\": 48", with: "\"num_hidden_layers\": 24")
            .replacingOccurrences(of: "\"encoder_hidden_size\": 1280", with: "\"encoder_hidden_size\": 768")
            .replacingOccurrences(of: "\"quantization\": {\"group_size\": 64, \"bits\": 8, \"mode\": \"affine\"},", with: "")
        let config = try JSONDecoder().decode(CohereTranscribe2ModelConfig.self, from: Data(json.utf8))

        #expect(config.encoder.hiddenSize == 768)
        #expect(config.encoder.headDimension == 96)
        #expect(config.encoder.layerCount == 24)
        #expect(config.decoder.encoderHiddenSize == 768)
        #expect(config.quantization == nil)
    }

    @Test
    func validationRejectsOtherModelTypes() throws {
        let json = Self.standardConfigJSON.replacingOccurrences(of: "\"cohere_asr_v2\"", with: "\"cohere_asr\"")
        let config = try JSONDecoder().decode(CohereTranscribe2ModelConfig.self, from: Data(json.utf8))
        #expect(throws: CohereTranscribe2ConfigError.unsupportedModelType("cohere_asr")) {
            try config.validate()
        }
    }

    @Test
    func processorConfigProvidesAudioSettingsAndLanguages() throws {
        let processor = try JSONDecoder().decode(
            CohereTranscribe2ProcessorConfig.self, from: Data(Self.processorConfigJSON.utf8)
        )
        let audio = processor.audioConfiguration

        #expect(audio == .standard)
        #expect(audio.maxClipDuration == 35)
        #expect(audio.boundarySearchDuration == 5)
        #expect(processor.supportedLanguages == CohereTranscribe2PromptBuilder.defaultSupportedLanguages)

        let generation = try JSONDecoder().decode(
            CohereTranscribe2GenerationConfig.self, from: Data(#"{"max_length": 512, "eos_token_id": 3}"#.utf8)
        )
        #expect(generation.maxLength == 512)
    }

    // MARK: Tokenizer

    @Test
    func tokenizerDecodesWordBoundariesBytesAndSkipsSpecialTokens() throws {
        let tokenizer = try Self.makeTokenizer()
        let id = { (token: String) in try #require(tokenizer.tokenID(for: token)) }

        let ids = try [id("<|en|>"), id("▁Hello"), id(","), id("▁wor"), id("ld"), id("."), id("<|endoftext|>")]
        #expect(tokenizer.decode(ids) == "Hello, world.")
        #expect(tokenizer.decode(ids, skipSpecialTokens: false) == "<|en|> Hello, world.<|endoftext|>")

        // "▁你" spelled with byte-fallback tokens.
        let bytes = try [id("▁"), id("<0xE4>"), id("<0xBD>"), id("<0xA0>"), id("▁ok")]
        #expect(tokenizer.decode(bytes) == "你 ok")

        // An incomplete UTF-8 sequence becomes one replacement character per byte.
        let invalid = try [id("<0xE4>"), id("<0xBD>"), id("▁ok")]
        #expect(tokenizer.decode(invalid) == "\u{FFFD}\u{FFFD} ok")

        // Only one leading space is removed, and unknown ids are ignored.
        #expect(try tokenizer.decode([id("▁"), id("▁ok"), 99_999]) == " ok")
        #expect(CohereTranscribe2Tokenizer.fallbackByte("<0x0A>") == 0x0A)
        #expect(CohereTranscribe2Tokenizer.fallbackByte("<0xZZ>") == nil)
        #expect(CohereTranscribe2Tokenizer.fallbackByte("<0x0A") == nil)
    }

    @Test
    func tokenizerLoadsTokenizerJSON() throws {
        let json = """
        {
          "added_tokens": [
            {"id": 0, "content": "<unk>", "special": true},
            {"id": 3, "content": "<|endoftext|>", "special": true}
          ],
          "model": {"type": "BPE", "vocab": {"<unk>": 0, "<0x41>": 1, "▁a": 2, "<|endoftext|>": 3}, "merges": []}
        }
        """
        let tokenizer = try CohereTranscribe2Tokenizer(data: Data(json.utf8))

        #expect(tokenizer.vocabularySize == 4)
        #expect(tokenizer.isSpecialToken(3))
        #expect(!tokenizer.isSpecialToken(2))
        #expect(tokenizer.decode([2, 1, 3, 0]) == "aA")

        let unigram = json.replacingOccurrences(of: "\"BPE\"", with: "\"Unigram\"")
        #expect(throws: CohereTranscribe2TokenizerError.self) {
            try CohereTranscribe2Tokenizer(data: Data(unigram.utf8))
        }
    }

    // MARK: Model residency

    @Test
    func switchingModelsKeepsOnlyTheNewOneResident() {
        var residentModels = CohereTranscribe2ResidentModels<Int>()
        residentModels.insert(1, for: "standard")
        residentModels.insert(2, for: "nano")
        #expect(residentModels.references == ["nano"])
        #expect(residentModels["nano"] == 2)

        // Retaining the resident model releases nothing.
        let releasedWhileRetainingNano = residentModels.releaseAll(except: "nano")
        #expect(!releasedWhileRetainingNano)
        #expect(residentModels.references == ["nano"])

        // Retaining another model releases the resident one.
        let releasedWhileRetainingStandard = residentModels.releaseAll(except: "standard")
        #expect(releasedWhileRetainingStandard)
        #expect(residentModels.references.isEmpty)

        residentModels.insert(1, for: "standard")
        let releasedNano = residentModels.release("nano")
        let releasedStandard = residentModels.release("standard")
        #expect(!releasedNano)
        #expect(releasedStandard)

        residentModels.insert(1, for: "standard")
        let releasedFirst = residentModels.releaseAll(except: nil)
        let releasedAgain = residentModels.releaseAll(except: nil)
        #expect(releasedFirst)
        #expect(!releasedAgain)
        #expect(residentModels.references.isEmpty)
    }

    @Test
    func releaseIsSkippedOnlyWhileTheRetainedModelIsTheRequestedOne() async {
        struct LoadFailed: Error {}
        let requestedModel = CohereTranscribeRequestedModel()
        #expect(!requestedModel.makesReleaseUnnecessary(retaining: "standard"))

        try? await requestedModel.whileRequesting("standard") {}
        #expect(requestedModel.makesReleaseUnnecessary(retaining: "standard"))
        #expect(!requestedModel.makesReleaseUnnecessary(retaining: "nano"))
        #expect(!requestedModel.makesReleaseUnnecessary(retaining: nil))

        // A failed load of Nano leaves the standard model resident, so
        // retaining Nano must still ask the runtime to release it.
        await #expect(throws: LoadFailed.self) {
            try await requestedModel.whileRequesting("nano") { throw LoadFailed() }
        }
        #expect(!requestedModel.makesReleaseUnnecessary(retaining: "nano"))

        // A failure of an older request doesn't forget a newer one.
        await #expect(throws: LoadFailed.self) {
            try await requestedModel.whileRequesting("standard") {
                try await requestedModel.whileRequesting("nano") {}
                throw LoadFailed()
            }
        }
        #expect(requestedModel.makesReleaseUnnecessary(retaining: "nano"))
    }

    // MARK: Prompt

    @Test
    func promptTokenIDsMatchTheReferenceProcessor() throws {
        let tokenizer = try Self.makeTokenizer()
        func prompt(_ language: String, _ mode: CohereTranscribe2TranscriptMode) throws -> [Int] {
            try CohereTranscribe2PromptBuilder.promptTokenIDs(
                resolvedLanguage: CohereTranscribe2PromptBuilder.resolvedLanguage(
                    language, supportedLanguages: CohereTranscribe2PromptBuilder.defaultSupportedLanguages
                ),
                transcriptMode: mode,
                decoderStartTokenID: 13_764,
                tokenizer: tokenizer
            )
        }

        // Ids from the model repository's tests/samples.json.
        #expect(try prompt("ar", .verbatim) == [13_764, 7, 4, 5, 221, 28])
        #expect(try prompt("en", .verbatim) == [13_764, 7, 4, 5, 221, 62])
        #expect(try prompt("EN ", .clean) == [13_764, 7, 4, 5, 222, 62])
        #expect(try prompt("auto", .clean) == [13_764, 7, 4, 5, 222, 21])
        // Unsupported languages fall back to detection.
        #expect(try prompt("ru", .verbatim) == [13_764, 7, 4, 5, 221, 21])

        #expect(
            CohereTranscribe2PromptBuilder.promptTokens(resolvedLanguage: "en", transcriptMode: .clean).joined()
                == "<|startofcontext|><|startoftranscript|><|pnc|><|clean|><|en|>"
        )
        #expect(
            CohereTranscribe2PromptBuilder.promptTokens(resolvedLanguage: "auto", transcriptMode: .verbatim).joined()
                == "<|startofcontext|><|startoftranscript|><|pnc|><|verbatim|><|unklang|>"
        )
    }

    @Test
    func chunkSeparatorFollowsLanguageAndScript() {
        #expect(CohereTranscribe2PromptBuilder.chunkSeparator(resolvedLanguage: "en", transcripts: ["a", "b"]) == " ")
        #expect(CohereTranscribe2PromptBuilder.chunkSeparator(resolvedLanguage: "ja", transcripts: ["a", "b"]).isEmpty)
        #expect(CohereTranscribe2PromptBuilder.chunkSeparator(resolvedLanguage: "zh", transcripts: []).isEmpty)
        #expect(CohereTranscribe2PromptBuilder.chunkSeparator(resolvedLanguage: "auto", transcripts: ["今日は", "晴れ。"]).isEmpty)
        #expect(CohereTranscribe2PromptBuilder.chunkSeparator(resolvedLanguage: "auto", transcripts: ["Hello", "world"]) == " ")
        // Mostly Latin text with a few ideographs keeps spaces.
        #expect(!CohereTranscribe2PromptBuilder.isMostlyChineseOrJapanese("Tokyo 東京 is big"))
        #expect(CohereTranscribe2PromptBuilder.isMostlyChineseOrJapanese("東京は大きい city"))
    }

    // MARK: Chunk planning

    @Test
    func shortAudioIsOneChunk() {
        let ranges = Self.chunkRanges(sampleCount: 35 * 16_000) { _ in 1 }
        #expect(ranges == [0 ..< 35 * 16_000])
        #expect(Self.chunkRanges(sampleCount: 0) { _ in 1 } == [0 ..< 0])
    }

    @Test
    func longAudioIsCutAtTheQuietestWindowStart() {
        let sampleRate = 16_000
        let quietWindowStart = 32 * sampleRate + 3 * 1_600
        let ranges = Self.chunkRanges(sampleCount: 50 * sampleRate) { range in
            range.lowerBound == quietWindowStart ? 0.001 : 1
        }

        #expect(ranges == [0 ..< quietWindowStart, quietWindowStart ..< 50 * sampleRate])
    }

    @Test
    func chunkCutsPreferTheEarliestQuietWindowAndCoverAllAudio() {
        let sampleRate = 16_000
        let sampleCount = 100 * sampleRate
        let ranges = Self.chunkRanges(sampleCount: sampleCount) { _ in 0.5 }

        // Equal energy everywhere: each cut lands at the start of its search window.
        #expect(ranges.first == 0 ..< 30 * sampleRate)
        #expect(ranges[1] == 30 * sampleRate ..< 60 * sampleRate)
        #expect(ranges.last?.upperBound == sampleCount)
        #expect(ranges.allSatisfy { $0.count <= 35 * sampleRate && !$0.isEmpty })
        for (previous, next) in zip(ranges, ranges.dropFirst()) {
            #expect(previous.upperBound == next.lowerBound)
        }
    }

    @Test
    func chunkSearchShorterThanAWindowSplitsInTheMiddle() {
        let ranges = CohereTranscribe2Runtime.chunkRanges(
            sampleCount: 25,
            sampleRate: 1,
            maxClipDuration: 10,
            boundarySearchDuration: 1,
            energyWindowSampleCount: 4,
            energy: { _ in 1 }
        )
        #expect(ranges == [0 ..< 9, 9 ..< 18, 18 ..< 25])
    }

    // MARK: Features

    @Test
    func featureExtractorMasksTrailingPaddingFrame() {
        let extractor = CohereTranscribe2FeatureExtractor(configuration: .standard)
        let samples = (0 ..< 16_000).map { index in Float(sin(Double(index) * 0.05)) * 0.1 }
        let features = extractor.extract(from: samples)

        #expect(features.values.shape == [1, 101, 128])
        #expect(features.values.dtype == .float32)
        #expect(features.validFrameCount == 100)
        let trailing = MLX.abs(features.values[0, 100]).max().item(Float.self)
        #expect(trailing == 0)
        // Valid frames are normalized per mel bin.
        let means = features.values[0, ..<100].mean(axis: 0)
        #expect(MLX.abs(means).max().item(Float.self) < 1e-3)
    }

    @Test
    func featureExtractorIsDeterministic() {
        let extractor = CohereTranscribe2FeatureExtractor(configuration: .standard)
        let samples = [Float](repeating: 0, count: 8_000)
        let first = extractor.extract(from: samples).values
        let second = extractor.extract(from: samples).values
        #expect((first .== second).all().item(Bool.self))
    }

    // MARK: Weights and caches

    @Test
    func huggingFaceCheckpointNamesMapToTheModuleTree() {
        func name(_ key: String) -> String? {
            CohereTranscribe2ModelLoader.sanitizedName(key, tieWordEmbeddings: true)
        }

        #expect(name("model.encoder.layers.0.self_attn.q_proj.weight") == "encoder.layers.0.self_attn.q_proj.weight")
        #expect(name("model.decoder.embed_tokens.scales") == "decoder.embed_tokens.scales")
        #expect(name("encoder.pre_encode.conv.3.weight") == "encoder.subsampler.layers.3.weight")
        #expect(name("encoder.pre_encode.out.bias") == "encoder.subsampler.linear.bias")
        #expect(name("encoder.final_norm.weight") == "encoder.out_norm.weight")
        #expect(name("encoder.layers.4.self_attn.linear_out.bias") == "encoder.layers.4.self_attn.o_proj.bias")
        #expect(name("encoder.layers.4.conv.batch_norm.running_var") == "encoder.layers.4.conv.norm.running_var")
        #expect(name("transf_decoder._decoder.embedding.token_embedding.weight") == "decoder.embed_tokens.weight")
        #expect(name("transf_decoder._decoder.encoder_bridge.weight") == "decoder.proj.weight")
        #expect(name("transf_decoder._decoder.layers.1.cross_attention.k_norm.weight") == "decoder.layers.1.encoder_attn.k_norm.weight")
        #expect(name("transf_decoder._decoder.layers.1.ffn.gate_proj.weight") == "decoder.layers.1.mlp.gate_proj.weight")
        #expect(name("transf_decoder._decoder.layers.1.ffn_norm.weight") == "decoder.layers.1.final_layernorm.weight")
        #expect(name("word_boundary_head.classifier.weight") == nil)
        #expect(name("word_timestamp_head.8.weight") == nil)
        #expect(name("aux_ctc.heads.8.net.1.weight") == nil)
        #expect(name("preprocessor.featurizer.fb") == nil)
        #expect(name("encoder.layers.0.conv.batch_norm.num_batches_tracked") == nil)
        #expect(name("proj_out.weight") == nil)
        #expect(CohereTranscribe2ModelLoader.sanitizedName("proj_out.weight", tieWordEmbeddings: false) == "proj_out.weight")
    }

    @Test
    func convolutionWeightsAreConvertedOnlyWhenTheLayoutDiffers() {
        let converted = CohereTranscribe2ModelLoader.convertConvolutionLayouts(
            [
                "depthwise": MLXArray.zeros([1280, 1, 9]),
                "conv2d": MLXArray.zeros([256, 1, 3, 3]),
                "matching": MLXArray.zeros([1280, 9, 1]),
                "linear": MLXArray.zeros([4, 8]),
                "pointwise": MLXArray.zeros([8, 4, 1])
            ],
            expectedShapes: [
                "depthwise": [1280, 9, 1],
                "conv2d": [256, 3, 3, 1],
                "matching": [1280, 9, 1],
                "linear": [4, 8],
                "pointwise": [8, 4]
            ]
        )
        #expect(converted["depthwise"]?.shape == [1280, 9, 1])
        #expect(converted["conv2d"]?.shape == [256, 3, 3, 1])
        #expect(converted["matching"]?.shape == [1280, 9, 1])
        #expect(converted["linear"]?.shape == [4, 8])
        // A kernel-size-1 convolution loaded into a `Linear` layer.
        #expect(converted["pointwise"]?.shape == [8, 4])
    }

    @Test
    func batchNormFoldsInFloat32AndTheRestOfTheEncoderBecomesHalfPrecision() throws {
        let module = "encoder.layers.0.conv."
        func bfloat16(_ values: [Float], _ shape: [Int]) -> MLXArray {
            MLXArray(values, shape).asType(.bfloat16)
        }
        let checkpoint = [
            module + "depthwise_conv.weight": bfloat16([1, 2, 3, 4], [2, 2, 1]),
            module + "depthwise_conv.bias": bfloat16([1, -1], [2]),
            module + "norm.weight": bfloat16([2, 4], [2]),
            module + "norm.bias": bfloat16([0.5, 0], [2]),
            module + "norm.running_mean": bfloat16([1, 1], [2]),
            module + "norm.running_var": bfloat16([1, 4], [2]),
            module + "pointwise_conv1.weight": bfloat16([1, 2], [2, 1, 1]),
            "encoder.layers.0.feed_forward1.up_proj.weight": MLXArray.zeros([2, 2], dtype: .uint32),
            "encoder.layers.0.feed_forward1.up_proj.scales": bfloat16([1, 2], [2, 1]),
            "decoder.norm.weight": bfloat16([1, 1], [2])
        ]
        let weights = CohereTranscribe2ModelLoader.castingEncoderTensors(
            try CohereTranscribe2ModelLoader.foldingBatchNorms(checkpoint),
            to: .float16
        )

        // scale = gamma / sqrt(variance + eps) = 2 for both channels.
        let foldedWeight = weights[module + "depthwise_conv.weight"]!
        let foldedBias = weights[module + "depthwise_conv.bias"]!
        #expect(foldedWeight.dtype == .float32)
        #expect(foldedBias.dtype == .float32)
        #expect(abs(foldedWeight - MLXArray([2, 4, 6, 8] as [Float], [2, 2, 1])).max().item(Float.self) < 1e-4)
        #expect(abs(foldedBias - MLXArray([0.5, -4] as [Float])).max().item(Float.self) < 1e-4)
        #expect(!weights.keys.contains { $0.hasPrefix(module + "norm.") })

        #expect(weights[module + "pointwise_conv1.weight"]?.dtype == .float16)
        #expect(weights["encoder.layers.0.feed_forward1.up_proj.scales"]?.dtype == .float16)
        #expect(weights["encoder.layers.0.feed_forward1.up_proj.weight"]?.dtype == .uint32)
        #expect(weights["decoder.norm.weight"]?.dtype == .bfloat16)

        // A missing statistic, or one that doesn't fit the channels, is an
        // error, not a model without its BatchNorm or a failed broadcast.
        var missing = checkpoint
        missing.removeValue(forKey: module + "norm.running_var")
        var mismatched = checkpoint
        mismatched[module + "norm.running_var"] = bfloat16([1, 4, 1], [3])
        for damaged in [missing, mismatched] {
            #expect(throws: CohereTranscribe2LoaderError.self) {
                try CohereTranscribe2ModelLoader.foldingBatchNorms(damaged)
            }
        }
    }

    @Test
    func subnormalScaleCheckPassesWhenTheScalesAreNormal() {
        // 2^-16 is a normal bfloat16 and float32 number, so every GPU passes
        // these; float16 passes where the GPU keeps subnormals (Apple M4 Pro).
        #expect(CohereTranscribe2ModelLoader.quantizedProductsKeepSubnormalScales(dtype: .bfloat16))
        #expect(CohereTranscribe2ModelLoader.quantizedProductsKeepSubnormalScales(dtype: .float32))
        // The encoder GEMM builds and runs here; the loader leaves it out
        // only where MLX multiplies on neural accelerators.
        #expect(CohereTranscribe2ModelLoader.checkSubnormalScales(dtype: .bfloat16, includesEncoderGEMM: true).gemmRuns)
        #expect(!CohereTranscribe2ModelLoader.checkSubnormalScales(dtype: .bfloat16, includesEncoderGEMM: false).gemmRuns)
        #expect(CohereTranscribe2ModelLoader.usesEncoderGEMM == !CohereTranscribe2ModelLoader.gpuHasNeuralAccelerators)
    }

    /// MLX's `is_nax_available()` test of the Metal architecture name: GPU
    /// generation 17 or later (M5), 18 or later for phone GPUs.
    @Test
    func neuralAcceleratorsFollowMLXsGenerationTest() {
        let expectations: [(String, Bool)] = [
            ("applegpu_g13g", false), ("applegpu_g15s", false), ("applegpu_g16s", false), ("applegpu_g17s", true),
            ("applegpu_g17g", true), ("applegpu_g17p", false), ("applegpu_g18p", true), ("applegpu_g20d", true),
            ("", false), ("g7", false), ("Unknown", false)
        ]
        for (architecture, expected) in expectations {
            #expect(
                CohereTranscribe2ModelLoader.architectureHasNeuralAccelerators(architecture) == expected, "\(architecture)"
            )
        }
        // MLX only routes to them from macOS 26.2.
        if #unavailable(macOS 26.2) {
            #expect(!CohereTranscribe2ModelLoader.gpuHasNeuralAccelerators)
        }
    }

    /// MLX builds custom kernels when they are first evaluated; a kernel that
    /// fails there must throw instead of ending the process, and MLX must
    /// keep working afterwards (the loader then uses MLX's operations).
    @Test
    func kernelFailuresAreCaughtAndMLXKeepsWorking() throws {
        let x = MLXArray.arange(64).asType(.float32)
        let broken = MLXFast.metalKernel(
            name: "cohere_transcribe2_test_broken_\(UUID().uuidString.prefix(8))",
            inputNames: ["x"],
            outputNames: ["y"],
            source: "#error \"deliberately broken\""
        )
        let notBuilt = broken([x], grid: (64, 1, 1), threadGroup: (64, 1, 1), outputShapes: [[64]], outputDTypes: [.float32])
        #expect(throws: (any Error).self) {
            try CohereTranscribe2ModelLoader.evaluateCatchingErrors(notBuilt)
        }

        let doubled = MLXFast.metalKernel(
            name: "cohere_transcribe2_test_doubled",
            inputNames: ["x"],
            outputNames: ["y"],
            source: "y[thread_position_in_grid.x] = 2 * x[thread_position_in_grid.x];"
        )
        // More threads per threadgroup than any Apple GPU runs.
        let oversized = doubled(
            [MLXArray.zeros([2048])], grid: (2048, 1, 1), threadGroup: (2048, 1, 1),
            outputShapes: [[2048]], outputDTypes: [.float32]
        )
        #expect(throws: (any Error).self) {
            try CohereTranscribe2ModelLoader.evaluateCatchingErrors(oversized)
        }

        let fine = doubled([x], grid: (64, 1, 1), threadGroup: (64, 1, 1), outputShapes: [[64]], outputDTypes: [.float32])[0]
        try CohereTranscribe2ModelLoader.evaluateCatchingErrors([fine, matmul(x.reshaped([8, 8]), x.reshaped([8, 8]))])
        #expect(fine.sum().item(Float.self) == 2 * 63 * 64 / 2)
        #expect((x + 1).sum().item(Float.self) == 64 * 65 / 2)
    }

    @Test
    func loadedEncoderRunsInItsDTypeAndReportsNonFiniteOutput() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("cohere2-tiny-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let config = try Self.tinyConfig()
        try Self.writeTinyCheckpoint(config: config, to: directory)
        let model = try CohereTranscribe2ModelLoader.loadModel(config: config, from: directory)

        // No encoder tensor misses the cast; the folded depthwise convolution
        // stays float32 and the decoder keeps the checkpoint's bfloat16.
        let encoderDType = CohereTranscribe2ModelLoader.encoderDType ?? .bfloat16
        for (key, value) in model.encoder.parameters().flattened() where value.dtype != .uint32 {
            #expect(value.dtype == (key.contains(".depthwise_conv.") ? .float32 : encoderDType), "\(key)")
        }
        for (key, value) in model.decoder.parameters().flattened() where value.dtype != .uint32 {
            #expect(value.dtype == .bfloat16, "\(key)")
        }

        // 200 frames encode to 25 steps.
        let frames = 200
        let features = MLXRandom.normal([1, frames, config.encoder.melBinCount], key: MLXRandom.key(1))
        let encoded = model.encoder(features.asType(model.computeDType), validFrameCount: frames)
        let encodedInFloat32 = model.encoder(features, validFrameCount: frames)
        #expect(encoded.dtype == encoderDType)
        #expect(encodedInFloat32.dtype == .float32)
        let difference = abs(encoded.asType(.float32) - encodedInFloat32).max().item(Float.self)
        #expect(difference < 0.05 * abs(encodedInFloat32).max().item(Float.self))

        func encoderOutputIsFinite(_ features: MLXArray, encoderDType: DType? = nil) -> Bool {
            model.prepareDecoderState(
                features: features,
                validFrameCount: frames,
                selfAttentionCaches: model.makeSelfAttentionCaches(),
                encoderDType: encoderDType
            ).encoderOutputIsFinite.item(Bool.self)
        }
        #expect(encoderOutputIsFinite(features))
        // Features beyond float16's range overflow a float16 encoder, not
        // float32 activations.
        let overflowing = features * 1e5
        if encoderDType == .float16 {
            #expect(!encoderOutputIsFinite(overflowing))
        }
        #expect(encoderOutputIsFinite(overflowing, encoderDType: .float32))
    }

    @Test
    func fusedGatedDepthwiseConvolutionMatchesSeparateOps() {
        // 320 channels leave a partial thread group; 5 steps are fewer than
        // the kernel, so both edges' zero padding meet.
        let channels = 320
        let kernelSize = 9
        let weight = MLXRandom.normal([channels, kernelSize, 1], key: MLXRandom.key(1)) * 0.3
        let bias = MLXRandom.normal([channels], key: MLXRandom.key(2)) * 0.1
        let tolerances: [(DType, Float)] = [(.float32, 1e-4), (.float16, 2e-3), (.bfloat16, 1e-2)]
        for length in [5, 23] {
            let source = MLXRandom.normal([2, length, 2 * channels], key: MLXRandom.key(3)) * 2
            for (dtype, tolerance) in tolerances {
                let projected = source.asType(dtype)
                let fused = CohereTranscribe2Convolution.gatedDepthwiseConvolution(
                    projected, weight: weight, bias: bias
                )

                // The fallback where the kernel fails to build or run.
                let unfused = CohereTranscribe2Convolution.unfusedGatedDepthwiseConvolution(
                    projected, weight: weight, bias: bias
                )

                let halves = split(projected.asType(.float32), parts: 2, axis: -1)
                let convolved = conv1d(
                    halves[0] * sigmoid(halves[1]), weight, padding: kernelSize / 2, groups: channels
                ) + bias
                let expected = convolved * sigmoid(convolved)

                for (output, path) in [(fused, "fused"), (unfused, "unfused")] {
                    #expect(output.dtype == dtype)
                    #expect(output.shape == [2, length, channels])
                    let error = (abs(output.asType(.float32) - expected) / (abs(expected) + 1)).max()
                    #expect(error.item(Float.self) < tolerance, "\(path), \(dtype), \(length) steps")
                }
            }
        }
    }

    /// Unquantized checkpoints (bfloat16 conversions, original Hugging Face
    /// weights) keep dense layers in the encoder's shapeless compiled segments.
    /// Replaying those at longer and shorter lengths than traced must match
    /// the uncompiled segments. MLX's `Linear` there stopped the app (`addMM`
    /// cannot infer shapes) or, without a bias, kept the traced length.
    @Test
    func compiledEncoderLayerReplaysUnquantizedWeightsAtNewLengths() throws {
        let config = try JSONDecoder().decode(CohereTranscribe2ModelConfig.self, from: Data(Self.standardConfigJSON.utf8))
        let layer = CohereTranscribe2EncoderLayer(config: config.encoder)
        let shapes = layer.parameters().flattened().sorted { $0.0 < $1.0 }
        var parameters: [String: MLXArray] = [:]
        for (index, (path, value)) in shapes.enumerated() {
            let noise = MLXRandom.normal(value.shape, key: MLXRandom.key(UInt64(index)))
            parameters[path] = path.contains("norm") ? 1 + 0.2 * noise : 0.05 * noise
        }
        try layer.update(parameters: ModuleParameters.unflattened(parameters), verify: [.allModelKeysSet, .shapeMismatch])
        // Compiled graphs capture the weights as they are; the loader evaluates them first too.
        eval(layer)
        #expect(!(layer.feed_forward1.down_proj is QuantizedLinear) && layer.feed_forward1.down_proj.bias != nil)

        let hiddenSize = config.encoder.hiddenSize
        for (index, length) in [12, 29, 10].enumerated() {
            let x = MLXRandom.normal([1, length, hiddenSize], key: MLXRandom.key(UInt64(200 + index)))
            let compiled = layer(x, compiled: true)
            let uncompiled = layer(x, compiled: false)
            #expect(compiled.shape == [1, length, hiddenSize])
            #expect(allClose(compiled, uncompiled, rtol: 1e-4, atol: 1e-4).item(Bool.self), "\(length) steps")
        }
    }

    /// An encoder self-attention module with per-head norm weights in `dtype`.
    private func encoderAttention(headCount: Int, headDimension: Int, dtype: DType) throws
        -> CohereTranscribe2Attention
    {
        let attention = CohereTranscribe2Attention(
            hiddenSize: headCount * headDimension,
            headCount: headCount,
            keyValueHeadCount: headCount,
            headDimension: headDimension,
            projectionBias: false,
            outputBias: true,
            usesQKNorm: true,
            rmsNormEpsilon: 1e-6,
            ropeTheta: 10_000
        )
        try attention.update(
            parameters: ModuleParameters.unflattened([
                "q_norm.weight": (1 + 0.2 * MLXRandom.normal([headDimension], key: MLXRandom.key(7))).asType(dtype),
                "k_norm.weight": (1 + 0.2 * MLXRandom.normal([headDimension], key: MLXRandom.key(8))).asType(dtype)
            ]),
            verify: .none
        )
        return attention
    }

    /// The norm and rotation kernel is enabled only when the device probe
    /// agrees with MLX. Check the other shapes with independent inputs.
    @Test
    func fusedEncoderQueryKeyNormsAndRoPEAreBitIdenticalToMLX() throws {
        let normalizes = CohereTranscribe2FusedEncoderAttention.normalizesWithMLXRounding
        // The standard model's and Nano's head dimensions, and an odd head
        // count that leaves the last threadgroup partly empty.
        for (headCount, headDimension) in [(8, 160), (8, 96), (3, 96)] {
            for dtype in [DType.float16, .bfloat16] {
                let attention = try encoderAttention(headCount: headCount, headDimension: headDimension, dtype: dtype)
                let candidate = CohereTranscribe2FusedEncoderAttention.make(attention: attention)
                if dtype == .bfloat16 {
                    #expect(candidate == nil)
                    continue
                }
                let fused = try #require(candidate)
                #expect(fused.fusesNormsAndRoPE == normalizes && fused.fusesAttention)
                // Without the attention kernel, only the norm and RoPE kernel
                // remains, where it is built; without that, only attention.
                let normsOnly = CohereTranscribe2FusedEncoderAttention.make(
                    attention: attention, includesAttentionKernel: false
                )
                #expect((normsOnly != nil) == normalizes && normsOnly?.fusesAttention != true)
                let attentionOnly = try #require(CohereTranscribe2FusedEncoderAttention.make(
                    attention: attention, includesNormsAndRoPE: false
                ))
                #expect(!attentionOnly.fusesNormsAndRoPE && attentionOnly.fusesAttention)
                #expect(CohereTranscribe2FusedEncoderAttention.make(
                    attention: attention, includesNormsAndRoPE: false, includesAttentionKernel: false
                ) == nil)
                let rope = RoPE(dimensions: headDimension, traditional: false, base: 10_000)
                for (batch, length) in [(1, 1), (1, 3), (2, 33), (1, 300)] {
                    let width = headCount * headDimension
                    let queries = (MLXRandom.normal([batch, length, width], key: MLXRandom.key(1)) * 3).asType(dtype)
                    let keys = (MLXRandom.normal([batch, length, width], key: MLXRandom.key(2)) * 2).asType(dtype)
                    func expected(_ projected: MLXArray, _ norm: RMSNorm) -> MLXArray {
                        let heads = norm(projected.reshaped([batch, length, headCount, headDimension]))
                        return rope(heads.transposed(0, 2, 1, 3), offset: 0)
                    }

                    let rotated = fused.normalizedRotated(queries: queries, keys: keys)

                    let label = "\(headCount)x\(headDimension), \(dtype), \(batch)x\(length)"
                    #expect((rotated != nil) == normalizes, "\(label)")
                    guard case let (fusedQueries, fusedKeys)? = rotated else { continue }
                    #expect(fusedQueries.shape == [batch, headCount, length, headDimension], "\(label)")
                    for (name, output, reference) in [
                        ("queries", fusedQueries, expected(queries, attention.q_norm!)),
                        ("keys", fusedKeys, expected(keys, attention.k_norm!))
                    ] {
                        let error = abs(output.asType(.float32) - reference.asType(.float32)).max().item(Float.self)
                        #expect(error == 0, "\(label), \(name): max error \(error)")
                    }
                }
            }
        }
    }

    @Test
    func fusedEncoderAttentionIsAsAccurateAsMLXAttention() throws {
        for (headCount, headDimension) in [(8, 160), (3, 96)] {
            let dtype = DType.float16
            let attention = try encoderAttention(headCount: headCount, headDimension: headDimension, dtype: dtype)
            let fused = try #require(CohereTranscribe2FusedEncoderAttention.make(attention: attention))
            // Lengths around the 32-query blocks and 16-key tiles.
            for (batch, length) in [(1, 1), (2, 7), (1, 16), (2, 33), (1, 100)] {
                let width = headCount * headDimension
                let queries = (MLXRandom.normal([batch, headCount, length, headDimension], key: MLXRandom.key(3)) * 1.5)
                    .asType(dtype)
                let keys = (MLXRandom.normal([batch, headCount, length, headDimension], key: MLXRandom.key(4)) * 1.5)
                    .asType(dtype)
                let values = (MLXRandom.normal([batch, length, width], key: MLXRandom.key(5)) * 2).asType(dtype)
                let splitValues = values.reshaped([batch, length, headCount, headDimension]).transposed(0, 2, 1, 3)
                func merged(_ heads: MLXArray) -> MLXArray {
                    heads.transposed(0, 2, 1, 3).reshaped([batch, length, width])
                }
                let scores = matmul(queries.asType(.float32), keys.asType(.float32).transposed(0, 1, 3, 2))
                let expected = merged(matmul(softmax(scores * attention.scale, axis: -1), splitValues.asType(.float32)))
                let mlx = merged(MLXFast.scaledDotProductAttention(
                    queries: queries, keys: keys, values: splitValues, scale: attention.scale, mask: .none
                ))

                let attended = try #require(fused.attention(queries: queries, keys: keys, values: values))
                #expect(isFinite(attended).all().item(Bool.self))

                let label = "\(headCount)x\(headDimension), \(dtype), \(batch)x\(length)"
                #expect(attended.dtype == dtype, "\(label)")
                #expect(attended.shape == [batch, length, width], "\(label)")
                let error = abs(attended.asType(.float32) - expected).max().item(Float.self)
                let mlxError = abs(mlx.asType(.float32) - expected).max().item(Float.self)
                // Within MLX's own error, or one rounding step of the largest output.
                let step = abs(expected).max().item(Float.self) * 0x1p-10
                #expect(error <= max(mlxError, step), "\(label): \(error) vs MLX \(mlxError)")
            }
        }
    }

    /// With rotation fusion off, the float16 attention kernel takes MLX's
    /// normalized and rotated queries and keys
    /// (`CohereTranscribe2KernelPolicy.fusesEncoderNormsAndRoPE` false runs
    /// that here). Encoder self-attention then stays as accurate as its
    /// unfused path, MLX's attention after the same norms and RoPE, and where
    /// the norm and RoPE kernel is built (bit-identical to MLX's operations)
    /// it gives exactly what both kernels together give. Bfloat16 stays
    /// on MLX, including the 2x7 input that produced non-finite attention.
    @Test
    func attentionKernelAfterMLXNormsAndRoPEIsAsAccurateAsTheUnfusedPath() throws {
        let normalizes = CohereTranscribe2FusedEncoderAttention.normalizesWithMLXRounding
        for (headCount, headDimension) in [(8, 160), (3, 96)] {
            for dtype in [DType.float16, .bfloat16] {
                let unfused = try encoderAttention(headCount: headCount, headDimension: headDimension, dtype: dtype)
                let fused = try encoderAttention(headCount: headCount, headDimension: headDimension, dtype: dtype)
                let usesKernel = dtype == .float16
                #expect(fused.prepareFusedEncoderAttention(includesNormsAndRoPE: false) == usesKernel)
                #expect(!fused.fusesEncoderNormsAndRoPE && fused.fusesEncoderAttention == usesKernel)
                let bothKernels = try encoderAttention(headCount: headCount, headDimension: headDimension, dtype: dtype)
                #expect(bothKernels.prepareFusedEncoderAttention() == usesKernel)
                #expect(bothKernels.fusesEncoderNormsAndRoPE == (normalizes && usesKernel))
                #expect(bothKernels.fusesEncoderAttention == usesKernel)
                let rope = RoPE(dimensions: headDimension, traditional: false, base: 10_000)
                for (batch, length) in [(1, 1), (2, 7), (1, 16), (2, 33), (1, 100)] {
                    let width = headCount * headDimension
                    let projections = (0 ..< 3).map {
                        (MLXRandom.normal([batch, length, width], key: MLXRandom.key(UInt64(30 + $0))) * 2).asType(dtype)
                    }
                    func heads(_ projected: MLXArray) -> MLXArray {
                        projected.reshaped([batch, length, headCount, headDimension]).transposed(0, 2, 1, 3)
                    }
                    // MLX's norms and RoPE, as the attention module applies them.
                    func rotated(_ projected: MLXArray, _ norm: RMSNorm) -> MLXArray {
                        rope(norm(projected.reshaped([batch, length, headCount, headDimension])).transposed(0, 2, 1, 3), offset: 0)
                    }
                    let queries = rotated(projections[0], unfused.q_norm!).asType(.float32)
                    let keys = rotated(projections[1], unfused.k_norm!).asType(.float32)
                    let scores = matmul(queries, keys.transposed(0, 1, 3, 2))
                    let expected = matmul(softmax(scores * unfused.scale, axis: -1), heads(projections[2]).asType(.float32))
                        .transposed(0, 2, 1, 3).reshaped([batch, length, width])

                    let mlx = unfused.encoderSelfAttention(
                        queries: projections[0], keys: projections[1], values: projections[2]
                    )
                    let attended = fused.encoderSelfAttention(
                        queries: projections[0], keys: projections[1], values: projections[2]
                    )

                    let label = "\(headCount)x\(headDimension), \(dtype), \(batch)x\(length)"
                    #expect(attended.dtype == dtype && attended.shape == [batch, length, width], "\(label)")
                    let error = abs(attended.asType(.float32) - expected).max().item(Float.self)
                    let mlxError = abs(mlx.asType(.float32) - expected).max().item(Float.self)
                    // Within MLX's own error, or one rounding step of the largest output.
                    let step = abs(expected).max().item(Float.self) * (dtype == .float16 ? 0x1p-10 : 0x1p-7)
                    #expect(error <= max(mlxError, step), "\(label): \(error) vs MLX \(mlxError)")
                    let both = bothKernels.encoderSelfAttention(
                        queries: projections[0], keys: projections[1], values: projections[2]
                    )
                    #expect(arrayEqual(attended, both).item(Bool.self), "\(label)")
                    if !usesKernel {
                        #expect(isFinite(both).all().item(Bool.self) && arrayEqual(both, mlx).item(Bool.self), "\(label)")
                    }
                }
            }
        }
    }

    @Test
    func encoderSelfAttentionMatchesItsUnfusedPath() throws {
        let attention = try encoderAttention(headCount: 8, headDimension: 160, dtype: .float16)
        let projections = (0 ..< 3).map {
            (MLXRandom.normal([1, 45, 1280], key: MLXRandom.key(UInt64(20 + $0))) * 2).asType(.float16)
        }
        let unfused = attention.encoderSelfAttention(
            queries: projections[0], keys: projections[1], values: projections[2]
        )

        #expect(attention.prepareFusedEncoderAttention())
        let fused = attention.encoderSelfAttention(
            queries: projections[0], keys: projections[1], values: projections[2]
        )

        #expect(fused.shape == [1, 45, 1280])
        #expect(abs(fused.asType(.float32) - unfused.asType(.float32)).max().item(Float.self) < 0.02)
        // Float32 inputs (a clip encoded again in float32) take MLX's operations.
        let float32Projections = projections.map { $0.asType(.float32) }
        let float32Unfused = try encoderAttention(headCount: 8, headDimension: 160, dtype: .float16)
            .encoderSelfAttention(queries: float32Projections[0], keys: float32Projections[1], values: float32Projections[2])
        let float32Output = attention.encoderSelfAttention(
            queries: float32Projections[0], keys: float32Projections[1], values: float32Projections[2]
        )
        #expect(float32Output.dtype == .float32 && arrayEqual(float32Output, float32Unfused).item(Bool.self))

        // Where MLX multiplies on neural accelerators, the loader keeps
        // only the norm and RoPE kernel (built from macOS 15): bit-identical
        // to MLX's operations.
        let normalizes = CohereTranscribe2FusedEncoderAttention.normalizesWithMLXRounding
        #expect(attention.prepareFusedEncoderAttention(includesAttentionKernel: false) == normalizes)
        #expect(attention.fusesEncoderNormsAndRoPE == normalizes && !attention.fusesEncoderAttention)
        let normsOnly = attention.encoderSelfAttention(
            queries: projections[0], keys: projections[1], values: projections[2]
        )
        #expect(arrayEqual(normsOnly, unfused).item(Bool.self))

        // After a failed kernel check, MLX's operations again.
        attention.removeFusedEncoderAttention()
        #expect(!attention.usesFusedEncoderAttention)
        let removed = attention.encoderSelfAttention(
            queries: projections[0], keys: projections[1], values: projections[2]
        )
        #expect(arrayEqual(removed, unfused).item(Bool.self))

        // Float32 weights keep MLX's operations.
        let float32Attention = try encoderAttention(headCount: 8, headDimension: 160, dtype: .float32)
        #expect(!float32Attention.prepareFusedEncoderAttention())
    }

    /// 8-bit checkpoints get their pointwise convolutions quantized like
    /// their other matrices; checkpoints of other bit widths keep them.
    @Test
    func pointwiseConvolutionsAreQuantizedLikeTheCheckpoint() {
        let quantization = CohereTranscribe2ModelConfig.Quantization(bits: 8, groupSize: 64)
        let original = (MLXRandom.normal([16, 128], key: MLXRandom.key(5)) * 0.05).asType(.bfloat16)
        let layer = "encoder.layers.3.conv."
        let (packed, scales, biases) = quantized(original, groupSize: 64, bits: 8)
        var weights: [String: MLXArray] = [
            // The MLX `[out, 1, in]` and PyTorch `[out, in, 1]` layouts.
            layer + "pointwise_conv1.weight": original.reshaped([16, 1, 128]),
            layer + "pointwise_conv2.weight": original.expandedDimensions(axis: -1),
            layer + "depthwise_conv.weight": MLXArray.zeros([16, 9, 1]),
            // Already quantized, or not a pointwise convolution: left alone.
            "encoder.layers.4.conv.pointwise_conv2.weight": packed,
            "encoder.layers.4.conv.pointwise_conv2.scales": scales,
            "encoder.layers.4.conv.pointwise_conv2.biases": biases!,
            "decoder.layers.0.mlp.up_proj.weight": original
        ]
        let untouched = weights
        var inWeightDType = weights

        let paths = CohereTranscribe2ModelLoader.quantizePointwiseConvolutions(
            &weights, quantization: quantization, dtype: .float16
        )

        #expect(paths == [layer + "pointwise_conv1", layer + "pointwise_conv2"])
        // Both layouts are packed as the `[out, in]` matrix, from float32;
        // scales and biases are rounded once, to the encoder's dtype.
        let (expectedPacked, expectedScales, expectedBiases) = quantized(
            original.asType(.float32), groupSize: quantization.groupSize, bits: quantization.bits
        )
        for path in paths {
            #expect(arrayEqual(weights["\(path).weight"]!, expectedPacked).item(Bool.self), "\(path)")
            #expect(weights["\(path).scales"]!.dtype == .float16 && weights["\(path).biases"]!.dtype == .float16)
            #expect(arrayEqual(weights["\(path).scales"]!, expectedScales.asType(.float16)).item(Bool.self), "\(path)")
            #expect(arrayEqual(weights["\(path).biases"]!, expectedBiases!.asType(.float16)).item(Bool.self), "\(path)")
            // The codes restore the matrix to within one 8-bit step of each
            // group's range (with the float32 scales and biases).
            let restored = dequantized(
                weights["\(path).weight"]!,
                scales: expectedScales,
                biases: expectedBiases,
                groupSize: quantization.groupSize,
                bits: quantization.bits
            )
            let groups = original.asType(.float32).reshaped([16, 2, 64])
            let step = (groups.max(axis: -1) - groups.min(axis: -1)) / 255
            let error = abs(restored.reshaped([16, 2, 64]) - groups).max(axis: -1)
            #expect(all(error .<= step).item(Bool.self), "\(path)")
        }
        for key in untouched.keys where !paths.contains(where: key.hasPrefix) {
            #expect(arrayEqual(weights[key]!, untouched[key]!).item(Bool.self), "\(key)")
        }

        // Without an encoder dtype (a GPU that flushes float16 subnormals),
        // they keep the weights' own.
        _ = CohereTranscribe2ModelLoader.quantizePointwiseConvolutions(
            &inWeightDType, quantization: quantization, dtype: nil
        )
        for path in paths {
            #expect(inWeightDType["\(path).scales"]!.dtype == .bfloat16, "\(path)")
            #expect(inWeightDType["\(path).biases"]!.dtype == .bfloat16, "\(path)")
        }

        // Checkpoints of other bit widths keep them as they come.
        for bits in [4, 6] {
            var otherWidth = untouched
            let otherPaths = CohereTranscribe2ModelLoader.quantizePointwiseConvolutions(
                &otherWidth, quantization: .init(bits: bits, groupSize: 64), dtype: .float16
            )
            #expect(otherPaths.isEmpty, "\(bits) bits")
            #expect(Set(otherWidth.keys) == Set(untouched.keys), "\(bits) bits")
            for (key, value) in untouched {
                #expect(otherWidth[key]!.dtype == value.dtype && arrayEqual(otherWidth[key]!, value).item(Bool.self), "\(key)")
            }
        }
    }

    @Test
    func kvCacheAppendsPositionsAndResets() {
        let cache = CohereTranscribe2KVCache()
        let prompt = MLXArray.ones([1, 2, 6, 4])
        let (keys, values) = cache.update(keys: prompt, values: prompt * 2)
        #expect(keys.shape == [1, 2, 6, 4])
        #expect(values.sum().item(Float.self) == 96)
        #expect(cache.offset == 6)

        var appended = (keys, values)
        for _ in 0 ..< 3 {
            appended = cache.update(keys: MLXArray.ones([1, 2, 1, 4]) * 3, values: MLXArray.ones([1, 2, 1, 4]))
        }
        #expect(cache.offset == 9)
        #expect(appended.0.shape == [1, 2, 9, 4])
        #expect(appended.0.sum().item(Float.self) == 48 + 72)
        #expect(appended.1.sum().item(Float.self) == 96 + 24)

        cache.reset()
        #expect(cache.offset == 0)
        #expect(cache.keys == nil && cache.values == nil)
        let (restarted, _) = cache.update(keys: MLXArray.zeros([1, 2, 3, 4]), values: MLXArray.zeros([1, 2, 3, 4]))
        #expect(restarted.shape == [1, 2, 3, 4])
        #expect(restarted.sum().item(Float.self) == 0)
    }

    /// The encoder kernels mirror MLX's quantized matrix product (`qmm_t`) and
    /// the ops after it, so each must match them bit for bit: every epilogue,
    /// supported group size and dtype, with and without bias, for lengths
    /// that leave the only row tile or the last one partly empty. MLX switches
    /// to a matrix-vector kernel, which sums in another order, below 12 to 32
    /// rows (by size and device), so references run on rows padded to 64.
    /// Float32 inputs to half-precision projections (a float32 re-encode)
    /// compute in float32, as MLX promotes them. Where MLX multiplies on the
    /// GPU's neural accelerators (M5, from macOS 26.2), its references run
    /// `qmm_t_nax` instead, which sums in another order (and in TF32 for
    /// float32), so there the kernels only have to come close (see
    /// ``expectMatchesMLX(_:_:ulps:_:)``); the loader keeps MLX's
    /// projections on those GPUs. Elsewhere, a failure after an MLX update
    /// means its kernels changed and these have to follow.
    @Test
    func encoderKernelsMatchQuantizedMatmulAndTheOpsAfterIt() {
        typealias Kernels = CohereTranscribe2EncoderProjectionKernels
        // Three column blocks per projection; the residual projection's
        // inputs span three 128-input groups.
        let inputSize = 256
        let hiddenSize = 384
        let outputSize = 96
        var seed: UInt64 = 0
        func noise(_ shape: [Int], _ dtype: DType) -> MLXArray {
            seed += 1
            return MLXRandom.normal(shape, key: MLXRandom.key(seed)).asType(dtype)
        }
        func linear(_ dtype: DType, groupSize: Int, bias: Bool, inputs: Int) -> QuantizedLinear {
            QuantizedLinear(
                weight: 0.05 * noise([outputSize, inputs], dtype), bias: bias ? 0.1 * noise([outputSize], dtype) : nil,
                groupSize: groupSize, bits: 8
            )
        }
        func projection(_ linear: QuantizedLinear) -> CohereTranscribe2EncoderProjection {
            CohereTranscribe2EncoderProjection(
                weight: Kernels.kernelLayout(linear.weight), bias: linear.bias, scales: linear.scales,
                biases: linear.biases, groupSize: linear.groupSize, bits: linear.bits, mode: linear.mode
            )
        }
        // `reference` on `x` padded to 64 rows, cut back to `x`'s rows.
        func padded(_ x: MLXArray, _ reference: (MLXArray) -> MLXArray) -> MLXArray {
            let rows = x.dim(1)
            return reference(MLX.padded(x, widths: [0, IntOrPair((0, 64 - rows)), 0]))[0..., ..<rows]
        }
        func expectIdentical(_ actual: MLXArray, _ expected: MLXArray, _ label: String) {
            #expect(actual.dtype == expected.dtype && actual.shape == expected.shape, "\(label)")
            Self.expectMatchesMLX(actual, expected, ulps: 4, label)
        }

        // 8-bit only, whole 64-input blocks and 32-column threadgroups.
        #expect(!Kernels.supports(QuantizedLinear(inputSize, outputSize, groupSize: 64, bits: 4)))
        #expect(!Kernels.supports(QuantizedLinear(32, outputSize, groupSize: 32, bits: 8)))
        #expect(!Kernels.supports(QuantizedLinear(inputSize, 40, groupSize: 64, bits: 8)))
        #expect(Kernels.supports(linear(.float16, groupSize: 64, bias: true, inputs: inputSize)))

        for dtype in [DType.float16, .bfloat16, .float32] {
            for groupSize in [32, 64, 128] {
                for bias in [false, true] {
                    let gate = linear(dtype, groupSize: groupSize, bias: bias, inputs: inputSize)
                    let up = linear(dtype, groupSize: groupSize, bias: bias, inputs: inputSize)
                    let value = linear(dtype, groupSize: groupSize, bias: bias, inputs: inputSize)
                    let down = linear(dtype, groupSize: groupSize, bias: bias, inputs: hiddenSize)
                    for rows in [1, 5, 16, 37] {
                        for inputDType in dtype == .float32 ? [dtype] : [dtype, .float32] {
                            let x = noise([1, rows, inputSize], inputDType)
                            let hidden = noise([1, rows, hiddenSize], inputDType)
                            let residual = noise([1, rows, outputSize], inputDType)
                            let label = "\(inputDType) input, \(dtype) weights, "
                                + "group size \(groupSize), bias \(bias), \(rows) rows"

                            let outputs = Kernels.project(x, [projection(gate), projection(up), projection(value)])
                            for (output, reference) in zip(outputs, [gate, up, value]) {
                                expectIdentical(output, padded(x, reference.callAsFunction), "\(label), projection")
                            }
                            expectIdentical(
                                Kernels.gatedProjection(x, gate: projection(gate), up: projection(up)),
                                padded(x) { silu(gate($0)) * up($0) },
                                "\(label), gated"
                            )
                            expectIdentical(
                                Kernels.residualProjection(hidden, projection(down), scale: 0.5, residual: residual),
                                residual + 0.5 * padded(hidden, down.callAsFunction),
                                "\(label), scaled residual"
                            )
                            expectIdentical(
                                Kernels.residualProjection(hidden, projection(down), scale: nil, residual: residual),
                                residual + padded(hidden, down.callAsFunction),
                                "\(label), residual"
                            )
                        }
                    }
                }
            }
        }
    }

    /// Through the loader's swap, a quantized encoder layer on the kernels
    /// (every projection, the pointwise convolutions included) computes
    /// exactly what the regular layer does, compiled or not, with MLX's
    /// attention or the fused attention kernels, at lengths where MLX
    /// multiplies with `qmm`. Float32 input, as when a clip is encoded again
    /// in float32, gives the regular layer's float32 output too. (Where MLX
    /// multiplies on neural accelerators, only close: see
    /// ``expectMatchesMLX(_:_:ulps:_:)``.) Swapped back to MLX's quantized
    /// projections, as after a failed kernel check, the layer is the regular
    /// one again.
    @Test
    func encoderKernelsLeaveTheEncoderLayerBitIdentical() throws {
        let json = Self.standardConfigJSON
            .replacingOccurrences(of: "\"num_hidden_layers\": 48", with: "\"num_hidden_layers\": 1")
            .replacingOccurrences(of: "\"num_hidden_layers\": 8", with: "\"num_hidden_layers\": 1")
        let config = try JSONDecoder().decode(CohereTranscribe2ModelConfig.self, from: Data(json.utf8))
        let quantization = try #require(config.quantization)
        // The loaded checkpoint's quantized encoder matrices: the feed-forward,
        // attention and (quantized at load) pointwise convolution projections.
        func quantizeEncoderProjections(_ model: Module) {
            quantize(model: model, filter: { path, module -> (groupSize: Int, bits: Int, mode: QuantizationMode)? in
                guard path.hasPrefix("encoder.layers."), module is Linear else { return nil }
                return (quantization.groupSize, quantization.bits, .affine)
            })
        }

        for dtype in [DType.float16, .bfloat16] {
            let regular = CohereTranscribe2ConditionalGenerationModel(config: config)
            let shapes = regular.parameters().flattened().filter { $0.0.hasPrefix("encoder.") }
            var parameters: [String: MLXArray] = [:]
            for (index, (path, value)) in shapes.enumerated() {
                let noise = MLXRandom.normal(value.shape, key: MLXRandom.key(UInt64(index)))
                parameters[path] = (path.hasSuffix("norm.weight") ? 1 + 0.2 * noise : 0.05 * noise).asType(dtype)
            }
            try regular.update(parameters: ModuleParameters.unflattened(parameters), verify: [.shapeMismatch])
            quantizeEncoderProjections(regular)
            // As the loader does: compiled graphs capture the weights as constants.
            eval(regular)

            var weights = Dictionary(uniqueKeysWithValues: regular.parameters().flattened())
            let kernel = CohereTranscribe2ConditionalGenerationModel(config: config)
            quantizeEncoderProjections(kernel)
            CohereTranscribe2ModelLoader.useEncoderKernels(in: kernel, weights: &weights)
            try kernel.update(
                parameters: ModuleParameters.unflattened(weights), verify: [.allModelKeysSet, .shapeMismatch]
            )
            eval(kernel)
            let swapped = kernel.leafModules().flattened().filter { $0.1 is CohereTranscribe2EncoderProjection }
            #expect(swapped.count == 12, "\(dtype)")
            #expect(kernel.encoder.layers[0].conv.projections.allSatisfy { $0 is CohereTranscribe2EncoderProjection })
            #expect(regular.encoder.layers[0].compilesSegments && !kernel.encoder.layers[0].compilesSegments)

            for fusedAttention in [false, true] {
                if fusedAttention {
                    #expect(regular.encoder.layers[0].self_attn.prepareFusedEncoderAttention() == (dtype == .float16))
                    #expect(kernel.encoder.layers[0].self_attn.prepareFusedEncoderAttention() == (dtype == .float16))
                }
                for length in [37, 53] {
                    let x = MLXRandom.normal([1, length, config.encoder.hiddenSize], key: MLXRandom.key(99))
                        .asType(dtype)
                    let expected = regular.encoder.layers[0](x, compiled: false)
                    let compiled = regular.encoder.layers[0](x, compiled: true)
                    let actual = kernel.encoder.layers[0](x)
                    let label = "\(dtype), \(length) steps, fused attention \(fusedAttention)"
                    #expect(arrayEqual(compiled, expected).item(Bool.self), "\(label), compiled")
                    #expect(actual.dtype == dtype && actual.shape == expected.shape)
                    Self.expectMatchesMLX(actual, expected, ulps: 8, label)
                }
            }

            let x = MLXRandom.normal([1, 37, config.encoder.hiddenSize], key: MLXRandom.key(99))
            let expected = regular.encoder.layers[0](x, compiled: false)
            let actual = kernel.encoder.layers[0](x)
            #expect(actual.dtype == .float32 && expected.dtype == .float32)
            Self.expectMatchesMLX(actual, expected, ulps: 8, "\(dtype) weights, float32 input")

            // The loader's fallback restores MLX's quantized projections with
            // the checkpoint's weights, and the compiled segments with them.
            CohereTranscribe2ModelLoader.useMLXProjections(in: kernel)
            let restored = kernel.leafModules().flattened()
            #expect(!restored.contains { $0.1 is CohereTranscribe2EncoderProjection }, "\(dtype)")
            #expect(kernel.encoder.layers[0].compilesSegments)
            let regularWeights = Dictionary(uniqueKeysWithValues: regular.parameters().flattened())
            for (path, value) in kernel.parameters().flattened() where path.hasPrefix("encoder.") {
                let original = try #require(regularWeights[path], "\(path)")
                #expect(value.dtype == original.dtype && arrayEqual(value, original).item(Bool.self), "\(path)")
            }
            let input = MLXRandom.normal([1, 21, config.encoder.hiddenSize], key: MLXRandom.key(98)).asType(dtype)
            #expect(arrayEqual(kernel.encoder.layers[0](input), regular.encoder.layers[0](input)).item(Bool.self))
        }
    }

    /// Exact equality with MLX's result, except where MLX multiplies on the
    /// GPU's neural accelerators (``CohereTranscribe2ModelLoader/gpuHasNeuralAccelerators``):
    /// its kernels there sum in another order (and in TF32 for float32), so
    /// results may differ by a few rounding steps. There, the largest error
    /// must stay within `ulps` rounding steps of the largest expected
    /// magnitude.
    private static func expectMatchesMLX(_ actual: MLXArray, _ expected: MLXArray, ulps: Float, _ label: String) {
        let error = abs(actual.asType(.float32) - expected.asType(.float32)).max().item(Float.self)
        guard CohereTranscribe2ModelLoader.gpuHasNeuralAccelerators else {
            #expect(error == 0, "\(label): max error \(error)")
            return
        }
        // Relative rounding step: float16 and TF32 keep 10 fraction bits, bfloat16 7.
        let step: Float = expected.dtype == .bfloat16 ? 0x1p-7 : 0x1p-10
        let bound = ulps * step * abs(expected.asType(.float32)).max().item(Float.self)
        #expect(error <= bound, "\(label): max error \(error), allowed \(bound) on neural accelerators")
    }

    /// The fused single-token kernels mirror MLX's own, so they must match the
    /// regular layer bit for bit. A failure after an MLX update means MLX's
    /// kernels changed and the fused ones have to follow.
    @Test
    func fusedDecoderStepIsBitIdenticalToTheRegularLayer() throws {
        let config = try JSONDecoder().decode(CohereTranscribe2ModelConfig.self, from: Data(Self.standardConfigJSON.utf8))
        let decoder = config.decoder
        let checkpointQuantization = try #require(config.quantization)
        // Random weights in `dtype`, quantized to `bits` at the checkpoint's
        // group size (`nil` leaves them unquantized).
        func makeLayer(_ dtype: DType, bits: Int?) throws -> CohereTranscribe2DecoderLayer {
            let layer = CohereTranscribe2DecoderLayer(config: decoder)
            let shapes = layer.parameters().flattened().sorted { $0.0 < $1.0 }
            var parameters: [String: MLXArray] = [:]
            for (index, (path, value)) in shapes.enumerated() {
                let noise = MLXRandom.normal(value.shape, key: MLXRandom.key(UInt64(index)))
                parameters[path] = (path.hasSuffix("norm.weight") ? 1 + 0.2 * noise : 0.05 * noise).asType(dtype)
            }
            try layer.update(
                parameters: ModuleParameters.unflattened(parameters), verify: [.allModelKeysSet, .shapeMismatch]
            )
            if let bits {
                quantize(
                    model: layer, groupSize: checkpointQuantization.groupSize, bits: bits,
                    filter: { _, module in module is Linear }
                )
            }
            return layer
        }

        // Unquantized checkpoints and float32 activations keep the regular path.
        let unquantized = try makeLayer(.bfloat16, bits: nil)
        #expect(!unquantized.prepareFusedStep())
        let singlePrecision = try makeLayer(.float32, bits: checkpointQuantization.bits)
        #expect(!singlePrecision.prepareFusedStep())

        let crossShape = [1, decoder.headCount, 37, decoder.headDimension]
        // The checkpoint's precision, and 4 bits as in 4-bit checkpoints.
        let cases: [(DType, Int)] = [
            (.bfloat16, checkpointQuantization.bits), (.float16, checkpointQuantization.bits), (.bfloat16, 4), (.float16, 4)
        ]
        for (dtype, bits) in cases {
            let layer = try makeLayer(dtype, bits: bits)
            let fusedStep = try #require(CohereTranscribe2FusedDecoderStep.make(layer: layer, ropeBase: decoder.ropeTheta))

            let crossKeys = MLXRandom.normal(crossShape, key: MLXRandom.key(100)).asType(dtype)
            let crossValues = MLXRandom.normal(crossShape, key: MLXRandom.key(101)).asType(dtype)
            let prompt = MLXRandom.normal([1, 4, decoder.hiddenSize], key: MLXRandom.key(102)).asType(dtype)
            let tokens = (0 ..< 6).map {
                MLXRandom.normal([1, 1, decoder.hiddenSize], key: MLXRandom.key(UInt64(103 + $0))).asType(dtype)
            }
            #expect(!fusedStep.supports(prompt))
            #expect(tokens.allSatisfy(fusedStep.supports))

            // Prefills the prompt on the regular path, then runs `step` on each
            // token; returns every output and the final cache.
            func decode(_ step: (MLXArray, CohereTranscribe2KVCache) -> MLXArray) -> [MLXArray] {
                let cache = CohereTranscribe2KVCache()
                let prefilled = layer(prompt, crossAttentionKeys: crossKeys, crossAttentionValues: crossValues, cache: cache)
                return [prefilled] + tokens.map { step($0, cache) } + [cache.keys, cache.values].compactMap { $0 }
            }
            let regular = decode { layer($0, crossAttentionKeys: crossKeys, crossAttentionValues: crossValues, cache: $1) }
            let fused = decode { fusedStep($0, crossAttentionKeys: crossKeys, crossAttentionValues: crossValues, cache: $1) }
            for (index, (expected, actual)) in zip(regular, fused).enumerated() {
                #expect(actual.dtype == dtype && actual.shape == expected.shape)
                #expect(arrayEqual(actual, expected).item(Bool.self), "\(bits)-bit \(dtype), output \(index)")
            }
            #expect(layer.prepareFusedStep())
        }
    }

    /// The fused decoder kernels divide by the hidden and head sizes as
    /// compile-time constants, which round like MLX's run-time divisions
    /// only for powers of two. Other sizes keep the regular path even where
    /// every projection suits the kernels.
    @Test
    func fusedDecoderStepNeedsPowerOfTwoSizes() throws {
        for (hiddenSize, headCount, headDimension, fuses) in [
            (1024, 8, 128, true), (512, 8, 64, true), (1024, 16, 96, false), (1536, 12, 128, false)
        ] {
            let json = """
            {"vocab_size": 64, "hidden_size": \(hiddenSize), "num_hidden_layers": 1,
             "num_attention_heads": \(headCount), "num_key_value_heads": \(headCount / 4), "head_dim": \(headDimension),
             "intermediate_size": 2048, "rms_norm_eps": 1e-6, "encoder_hidden_size": 64}
            """
            let config = try JSONDecoder().decode(CohereTranscribe2ModelConfig.DecoderConfig.self, from: Data(json.utf8))
            let layer = CohereTranscribe2DecoderLayer(config: config)
            let parameters = Dictionary(uniqueKeysWithValues: layer.parameters().flattened().map { path, value in
                (path, (path.hasSuffix("norm.weight") ? 1 + 0 * value : 0.05 * value).asType(.bfloat16))
            })
            try layer.update(parameters: ModuleParameters.unflattened(parameters), verify: [.allModelKeysSet])
            quantize(model: layer, groupSize: 64, bits: 8, filter: { _, module in module is Linear })
            let label = "hidden \(hiddenSize), \(headCount) heads of \(headDimension)"
            let projections: [Linear] = [
                layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj, layer.self_attn.o_proj,
                layer.encoder_attn.q_proj, layer.encoder_attn.o_proj,
                layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj
            ]
            #expect(projections.allSatisfy { CohereTranscribe2PackedProjection($0) != nil }, "\(label)")
            #expect(layer.prepareFusedStep() == fuses, "\(label)")
        }
    }

    // MARK: Token budget

    @Test
    func tokenBudgetFollowsAudioDuration() {
        func budget(seconds: Int, promptTokens: Int = 10, maxSequenceLength: Int = 1_024) -> Int {
            CohereTranscribe2Runtime.recommendedMaxNewTokens(
                audioSampleCount: seconds * 16_000,
                sampleRate: 16_000,
                promptTokenCount: promptTokens,
                maxSequenceLength: maxSequenceLength
            )
        }

        #expect(budget(seconds: 2) == 48)
        #expect(budget(seconds: 20) == 116)
        #expect(budget(seconds: 40) == 192)
        // Never more than the decoder can still hold.
        #expect(budget(seconds: 40, promptTokens: 980) == 44)
    }

    // MARK: Model files

    @Test
    func shippedRepositoriesArePinned() {
        #expect(LocalCohereTranscribe2Configuration.revision(for: LocalCohereTranscribe2Configuration.standardRepository)
            == "062c60e1cbad7fdb2591235b569fb8ba6b709f8b")
        #expect(LocalCohereTranscribe2Configuration.revision(for: LocalCohereTranscribe2Configuration.nanoRepository)
            == "a672c2ff33b580749bd81473b4526a1a0b021e9f")
        #expect(LocalCohereTranscribe2Configuration.revision(for: "someone/unpinned") == nil)
        #expect(CohereTranscribeModelLocator.requiredFiles.contains("tokenizer.json"))
        #expect(CohereTranscribeModelLocator.appManagedModelDirectory(
            for: LocalCohereTranscribe2Configuration.standardRepository
        ).lastPathComponent == "mlx-community--cohere-transcribe-2.0-8bit")
    }

    @Test
    func localDirectoriesAreAvailableOnceComplete() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("cohere2-model-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        #expect(CohereTranscribeModelLocator.availability(for: directory.path) == .missing)
        for file in CohereTranscribeModelLocator.requiredFiles.dropLast() {
            FileManager.default.createFile(atPath: directory.appendingPathComponent(file).path, contents: Data())
        }
        #expect(!CohereTranscribeModelLocator.isModelDirectoryComplete(directory))
        FileManager.default.createFile(
            atPath: directory.appendingPathComponent("model.safetensors").path, contents: Data()
        )
        #expect(CohereTranscribeModelLocator.isModelDirectoryComplete(directory))
        guard case .externalLocalPath(let located) = CohereTranscribeModelLocator.availability(for: directory.path) else {
            Issue.record("Expected the directory to be available as an external model")
            return
        }
        #expect(located.standardizedFileURL.path == directory.standardizedFileURL.path)
        #expect(CohereTranscribeModelLocator.repositoryID(from: directory.path) == nil)
        #expect(CohereTranscribeModelLocator.repositoryID(from: "https://huggingface.co/a/b") == nil)
    }

    @Test
    func failedModelDownloadsDoNotLeaveTemporaryFiles() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("cohere-download-test-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let remote = URL(string: "https://example.invalid/file")!

        func makeTemp() throws -> URL {
            let url = directory.appendingPathComponent("tmp-" + UUID().uuidString)
            try Data("error body".utf8).write(to: url)
            return url
        }

        for status in [404, 500] {
            let temp = try makeTemp()
            let destination = directory.appendingPathComponent("dest-\(status)")
            let response = HTTPURLResponse(url: remote, statusCode: status, httpVersion: nil, headerFields: nil)!
            #expect(throws: (any Error).self) {
                try CohereTranscribeModelManager.finalizeDownload(
                    temporaryURL: temp, response: response, filename: "f", destinationURL: destination)
            }
            #expect(!FileManager.default.fileExists(atPath: temp.path))
            #expect(!FileManager.default.fileExists(atPath: destination.path))
        }

        let temp = try makeTemp()
        let destination = directory.appendingPathComponent("dest-ok")
        let ok = HTTPURLResponse(url: remote, statusCode: 200, httpVersion: nil, headerFields: nil)!
        try CohereTranscribeModelManager.finalizeDownload(
            temporaryURL: temp, response: ok, filename: "f", destinationURL: destination)
        #expect(FileManager.default.fileExists(atPath: destination.path))
        #expect(!FileManager.default.fileExists(atPath: temp.path))
    }

    // MARK: App integration

    @Test
    func catalogOffersBothModelsWithTheSupportedLanguages() throws {
        let localModels = PredefinedModels.models.compactMap { $0 as? LocalCohereTranscribeModel }
        #expect(localModels.map(\.name) == [
            PredefinedModels.cohereTranscribe2ModelName, PredefinedModels.cohereTranscribe2NanoModelName
        ])
        #expect(localModels.map(\.repositoryID) == [
            LocalCohereTranscribe2Configuration.standardRepository, LocalCohereTranscribe2Configuration.nanoRepository
        ])
        #expect(PredefinedModels.defaultLocalModelName == PredefinedModels.cohereTranscribe2ModelName)
        for model in localModels {
            #expect(Set(model.supportedLanguages.keys)
                == Set(CohereTranscribe2PromptBuilder.defaultSupportedLanguages + ["auto"]))
        }

        let standard = try #require(localModels.first)
        let nano = try #require(localModels.last)
        #expect(SystemResourceGuard.workload(for: standard) == .heavy)
        #expect(SystemResourceGuard.workload(for: nano) == .moderate)
        #expect(nano.speed > standard.speed)
        #expect(nano.accuracy < standard.accuracy)
    }

    @Test
    func idleUnloadDependsOnTheModelSize() {
        let gibibyte: UInt64 = 1024 * 1024 * 1024
        #expect(SystemResourceGuard.shouldAutoUnloadIdleModels(workload: .heavy, physicalMemoryBytes: 16 * gibibyte))
        #expect(!SystemResourceGuard.shouldAutoUnloadIdleModels(workload: .heavy, physicalMemoryBytes: 24 * gibibyte))
        #expect(SystemResourceGuard.shouldAutoUnloadIdleModels(workload: .moderate, physicalMemoryBytes: 8 * gibibyte))
        #expect(!SystemResourceGuard.shouldAutoUnloadIdleModels(workload: .moderate, physicalMemoryBytes: 16 * gibibyte))
        #expect(!SystemResourceGuard.shouldAutoUnloadIdleModels(workload: .light, physicalMemoryBytes: 8 * gibibyte))
    }

    @Test
    func dictationSettingsMapOntoThePrompt() throws {
        let suiteName = "VoiceInk.CohereTranscribe2FoundationTests.\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suiteName))
        defer { defaults.removePersistentDomain(forName: suiteName) }

        // Registered app defaults are process-wide, so set the values explicitly.
        defaults.set("auto", forKey: "SelectedLanguage")
        #expect(CohereTranscribeTranscriptionService.selectedLanguage(defaults: defaults) == "auto")
        defaults.set("de", forKey: "SelectedLanguage")
        #expect(CohereTranscribeTranscriptionService.selectedLanguage(defaults: defaults) == "de")

        let supported = CohereTranscribe2PromptBuilder.defaultSupportedLanguages
        #expect(CohereTranscribe2PromptBuilder.resolvedLanguage("de", supportedLanguages: supported) == "de")
        #expect(CohereTranscribe2PromptBuilder.resolvedLanguage("auto", supportedLanguages: supported) == "auto")
        #expect(CohereTranscribe2PromptBuilder.resolvedLanguage("sv", supportedLanguages: supported) == "auto")

        #expect(LocalCohereTranscribe2Configuration.transcriptMode(removesFillerWords: true) == .clean)
        #expect(LocalCohereTranscribe2Configuration.transcriptMode(removesFillerWords: false) == .verbatim)
        defaults.set(false, forKey: "RemoveFillerWords")
        #expect(CohereTranscribeTranscriptionService.selectedTranscriptMode(
            fillerWordManager: FillerWordManager(defaults: defaults)
        ) == .verbatim)
        defaults.set(true, forKey: "RemoveFillerWords")
        #expect(CohereTranscribeTranscriptionService.selectedTranscriptMode(
            fillerWordManager: FillerWordManager(defaults: defaults)
        ) == .clean)
    }

    // MARK: Helpers

    private static func chunkRanges(sampleCount: Int, energy: (Range<Int>) -> Double) -> [Range<Int>] {
        let audio = CohereTranscribe2AudioConfiguration.standard
        return CohereTranscribe2Runtime.chunkRanges(
            sampleCount: sampleCount,
            sampleRate: audio.sampleRate,
            maxClipDuration: audio.maxClipDuration,
            boundarySearchDuration: audio.boundarySearchDuration,
            energyWindowSampleCount: audio.energyWindowSampleCount,
            energy: energy
        )
    }

    /// The 2B config shrunk to 64-wide layers, still 8-bit quantized.
    private static func tinyConfig() throws -> CohereTranscribe2ModelConfig {
        var json = standardConfigJSON
        for (original, replacement) in [
            ("\"hidden_size\": 1280", "\"hidden_size\": 64"),
            ("\"hidden_size\": 1024", "\"hidden_size\": 64"),
            ("\"encoder_hidden_size\": 1280", "\"encoder_hidden_size\": 64"),
            ("\"num_hidden_layers\": 48", "\"num_hidden_layers\": 2"),
            ("\"num_hidden_layers\": 8", "\"num_hidden_layers\": 1"),
            ("\"num_attention_heads\": 8", "\"num_attention_heads\": 2"),
            ("\"num_key_value_heads\": 4", "\"num_key_value_heads\": 1"),
            ("\"head_dim\": 128", "\"head_dim\": 32"),
            ("\"intermediate_size\": 3840", "\"intermediate_size\": 128"),
            ("\"intermediate_size\": 3072", "\"intermediate_size\": 128"),
            ("\"subsampling_conv_channels\": 256", "\"subsampling_conv_channels\": 4"),
            ("\"vocab_size\": 16384", "\"vocab_size\": 64")
        ] {
            json = json.replacingOccurrences(of: original, with: replacement)
        }
        return try JSONDecoder().decode(CohereTranscribe2ModelConfig.self, from: Data(json.utf8))
    }

    /// A random checkpoint laid out like the MLX 8-bit conversion: bfloat16
    /// tensors, 8-bit matrices except the pointwise convolutions (in MLX's
    /// `[out, 1, in]` convolution layout), and BatchNorm statistics for
    /// every convolution module.
    private static func writeTinyCheckpoint(config: CohereTranscribe2ModelConfig, to directory: URL) throws {
        let model = CohereTranscribe2ConditionalGenerationModel(config: config)
        var tensors: [String: MLXArray] = [:]
        for (key, value) in model.parameters().flattened() {
            if key.hasSuffix(".weight"), value.ndim == 2, !key.contains(".conv.") {
                let path = "model." + key.dropLast(".weight".count)
                let (packed, scales, biases) = quantized(value, groupSize: 64, bits: 8)
                tensors[path + ".weight"] = packed
                tensors[path + ".scales"] = scales.asType(.bfloat16)
                tensors[path + ".biases"] = biases?.asType(.bfloat16)
            } else if key.contains(".conv.pointwise_conv"), key.hasSuffix(".weight") {
                tensors["model." + key] = value.expandedDimensions(axis: 1).asType(.bfloat16)
            } else {
                tensors["model." + key] = value.asType(.bfloat16)
            }
        }
        let channels = config.encoder.hiddenSize
        for layer in 0 ..< config.encoder.layerCount {
            let norm = "model.encoder.layers.\(layer).conv.norm."
            let keys = (0 ..< 4).map { MLXRandom.key(UInt64(4 * layer + $0)) }
            tensors[norm + "weight"] = MLXRandom.uniform(low: Float(0.5), high: Float(1.5), [channels], key: keys[0])
                .asType(.bfloat16)
            tensors[norm + "bias"] = (MLXRandom.normal([channels], key: keys[1]) * 0.1).asType(.bfloat16)
            tensors[norm + "running_mean"] = (MLXRandom.normal([channels], key: keys[2]) * 0.1).asType(.bfloat16)
            tensors[norm + "running_var"] = MLXRandom.uniform(low: Float(0.5), high: Float(2), [channels], key: keys[3])
                .asType(.bfloat16)
        }
        try MLX.save(arrays: tensors, url: directory.appendingPathComponent("model.safetensors"))
    }

    /// A tokenizer with the real ids of the prompt tokens.
    private static func makeTokenizer() throws -> CohereTranscribe2Tokenizer {
        let special: [(Int, String)] = [
            (0, "<unk>"), (1, "<|nospeech|>"), (2, "<pad>"), (3, "<|endoftext|>"), (4, "<|startoftranscript|>"),
            (5, "<|pnc|>"), (7, "<|startofcontext|>"), (21, "<|unklang|>"), (28, "<|ar|>"), (62, "<|en|>"),
            (221, "<|verbatim|>"), (222, "<|clean|>")
        ]
        let vocabulary: [String: Int] = [
            "<0xE4>": 300, "<0xBD>": 301, "<0xA0>": 302, "▁Hello": 400, ",": 401, "▁wor": 402,
            "ld": 403, ".": 404, "▁ok": 405, "▁": 13_764
        ]
        return try CohereTranscribe2Tokenizer(
            vocabulary: vocabulary,
            addedTokens: special.map { .init(id: $0.0, content: $0.1, isSpecial: true) }
        )
    }

    private static let standardConfigJSON = """
    {
      "architectures": ["CohereAsrV2ForConditionalGeneration"],
      "bos_token_id": 4,
      "decoder_config": {
        "model_type": "cohere_asr_v2_decoder",
        "vocab_size": 16384,
        "hidden_size": 1024,
        "num_hidden_layers": 8,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "intermediate_size": 3072,
        "hidden_act": "silu",
        "rms_norm_eps": 2.44140625e-10,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        "attention_bias": false,
        "mlp_bias": false,
        "max_position_embeddings": 4096,
        "eos_token_id": 3,
        "encoder_hidden_size": 1280
      },
      "decoder_start_token_id": 13764,
      "encoder_config": {
        "model_type": "cohere_asr_v2_encoder",
        "hidden_size": 1280,
        "num_hidden_layers": 48,
        "num_attention_heads": 8,
        "intermediate_size": 3840,
        "hidden_act": "silu",
        "attention_bias": false,
        "mlp_bias": true,
        "rms_norm_eps": 2.44140625e-10,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        "convolution_bias": true,
        "conv_kernel_size": 9,
        "subsampling_factor": 8,
        "subsampling_conv_channels": 256,
        "subsampling_conv_kernel_size": 3,
        "subsampling_conv_stride": 2,
        "num_mel_bins": 128,
        "attention_output_bias": true,
        "feed_forward_residual_scale": 0.5,
        "qk_norm": true,
        "subsampling_act": "silu"
      },
      "eos_token_id": 3,
      "is_encoder_decoder": true,
      "model_type": "cohere_asr_v2",
      "pad_token_id": 2,
      "quantization": {"group_size": 64, "bits": 8, "mode": "affine"},
      "tie_word_embeddings": true,
      "vocab_size": 16384
    }
    """

    private static let processorConfigJSON = """
    {
      "feature_extractor": {
        "feature_extractor_type": "CohereAsrFeatureExtractor",
        "feature_size": 128,
        "sampling_rate": 16000,
        "n_fft": 512,
        "win_length": 400,
        "hop_length": 160,
        "preemphasis": 0.97,
        "padding_value": 0.0,
        "dither": 1e-05,
        "max_audio_clip_s": 35,
        "overlap_chunk_second": 5
      },
      "prompt_slots": {
        "language": {
          "values": ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"],
          "default": null,
          "auto": "unklang"
        },
        "transcript_mode": {"values": ["verbatim", "clean"], "default": "verbatim"}
      }
    }
    """
}
