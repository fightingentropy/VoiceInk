import Foundation
import MLX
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
                "linear": MLXArray.zeros([4, 8])
            ],
            expectedShapes: [
                "depthwise": [1280, 9, 1],
                "conv2d": [256, 3, 3, 1],
                "matching": [1280, 9, 1],
                "linear": [4, 8]
            ]
        )
        #expect(converted["depthwise"]?.shape == [1280, 9, 1])
        #expect(converted["conv2d"]?.shape == [256, 3, 3, 1])
        #expect(converted["matching"]?.shape == [1280, 9, 1])
        #expect(converted["linear"]?.shape == [4, 8])
    }

    @Test
    func kvCacheGrowsInStepsAndResetsWithoutReallocating() {
        let cache = CohereTranscribe2KVCache()
        let prompt = MLXArray.ones([1, 2, 6, 4])
        let (keys, values) = cache.update(keys: prompt, values: prompt * 2)
        #expect(keys.shape == [1, 2, 6, 4])
        #expect(values.sum().item(Float.self) == 96)
        #expect(cache.offset == 6)
        #expect(cache.capacity == CohereTranscribe2KVCache.step)

        for _ in 0 ..< CohereTranscribe2KVCache.step {
            _ = cache.update(keys: MLXArray.ones([1, 2, 1, 4]), values: MLXArray.ones([1, 2, 1, 4]))
        }
        #expect(cache.offset == 6 + CohereTranscribe2KVCache.step)
        #expect(cache.capacity == 2 * CohereTranscribe2KVCache.step)

        cache.reset()
        #expect(cache.offset == 0)
        let (restarted, _) = cache.update(keys: MLXArray.zeros([1, 2, 3, 4]), values: MLXArray.zeros([1, 2, 3, 4]))
        #expect(restarted.shape == [1, 2, 3, 4])
        #expect(restarted.sum().item(Float.self) == 0)
        #expect(cache.capacity == 2 * CohereTranscribe2KVCache.step)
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
