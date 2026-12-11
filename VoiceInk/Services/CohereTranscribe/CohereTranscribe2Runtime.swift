import Foundation
import MLX
import os

/// Everything about a Cohere Transcribe 2 checkpoint except its weights.
struct CohereTranscribe2Bootstrap: Sendable {
    let modelDirectory: URL
    let config: CohereTranscribe2ModelConfig
    let audioConfiguration: CohereTranscribe2AudioConfiguration
    let supportedLanguages: [String]
    /// Prompt plus generated tokens may not exceed this.
    let maxDecoderLength: Int
    let tokenizer: CohereTranscribe2Tokenizer
    let featureExtractor: CohereTranscribe2FeatureExtractor
    let endOfTextTokenID: Int
    let noSpeechTokenID: Int?

    func promptTokenIDs(language: String, transcriptMode: CohereTranscribe2TranscriptMode) throws -> [Int] {
        try CohereTranscribe2PromptBuilder.promptTokenIDs(
            resolvedLanguage: CohereTranscribe2PromptBuilder.resolvedLanguage(
                language, supportedLanguages: supportedLanguages
            ),
            transcriptMode: transcriptMode,
            decoderStartTokenID: config.decoderStartTokenID,
            tokenizer: tokenizer
        )
    }
}

enum CohereTranscribe2StopReason: Sendable {
    case endOfText
    case noSpeech
    case maxNewTokens
}

struct CohereTranscribe2GenerationResult: Sendable {
    let text: String
    let generatedTokenIDs: [Int]
    let stopReason: CohereTranscribe2StopReason
}

/// Loaded weights and reusable decoder caches. Language and transcript mode
/// only change the prompt, so one prepared state serves every combination.
final class CohereTranscribe2PreparedState: @unchecked Sendable {
    let model: CohereTranscribe2ConditionalGenerationModel
    let selfAttentionCaches: [CohereTranscribe2KVCache]

    init(model: CohereTranscribe2ConditionalGenerationModel) {
        self.model = model
        self.selfAttentionCaches = model.makeSelfAttentionCaches()
    }

    /// Encodes one clip, in `encoderDType` if given (else in the dtype the
    /// encoder's weights are stored in), and resets the self-attention
    /// caches, so the clip never sees positions left from an earlier one.
    /// Returns the clip's greedy decoder.
    func startDecoding(
        _ features: CohereTranscribe2FeatureExtractor.Features,
        encoderDType: DType?
    ) -> CohereTranscribe2ClipDecoder {
        let model = model
        let state = model.prepareDecoderState(
            features: features.values,
            validFrameCount: features.validFrameCount,
            selfAttentionCaches: selfAttentionCaches,
            encoderDType: encoderDType
        )
        return CohereTranscribe2ClipDecoder(encoderOutputIsFinite: state.encoderOutputIsFinite) { inputIDs in
            let logits = model.decode(inputIDs, state: state)
            return logits[0, logits.dim(1) - 1].argMax(axis: -1)
        }
    }
}

/// One encoded clip's greedy decoder.
struct CohereTranscribe2ClipDecoder {
    /// A boolean scalar, true when every value of the clip's encoder output
    /// is finite. Lazy, like the tokens.
    let encoderOutputIsFinite: MLXArray
    /// The argmax token after input token IDs `[1, length]` that follow the
    /// positions decoded so far, as a lazy array.
    let nextToken: (MLXArray) -> MLXArray
}

/// Native MLX runtime for Cohere Transcribe 2 (standard and Nano).
///
/// A model reference is a pinned repository ID or an absolute path to a
/// model directory. At most one model is resident at a time.
actor CohereTranscribe2Runtime {
    static let shared = CohereTranscribe2Runtime()

    private static let logger = Logger(subsystem: "com.fightingentropy.voiceink", category: "CohereTranscribe2Runtime")
    // One transcription's working set is well under 1 GB for both sizes;
    // cached buffers above this are returned to the system.
    private static let mlxCacheLimit = 1024 * 1024 * 1024

    /// The encoder kernels models load with: nil (the app) for this Mac's,
    /// ``CohereTranscribe2KernelPolicy/detected``; another Mac's in tests and
    /// the profiler.
    private let kernelPolicy: CohereTranscribe2KernelPolicy?

    init(kernelPolicy: CohereTranscribe2KernelPolicy? = nil) {
        self.kernelPolicy = kernelPolicy
        _ = Self.commandBufferInputLimit
    }

    /// MLX queues work ahead of the GPU until more than ten command buffers
    /// are in flight, and each buffer keeps the arrays it reads alive until it
    /// completes. With its default of 40-50 MB of inputs (weights included)
    /// per buffer on Macs, about one encoder layer fits in a buffer, so a long
    /// clip keeps some ten layers of activations alive at once. 20 MB lowers
    /// the transient peak by about 250 MB on LibriSpeech and 320 MB on 35 s
    /// chunks (M4 Pro), with no measurable change in speed. MLX reads the
    /// limit only from the environment, once, when it first uses the GPU, so
    /// it is set as the runtime, the app's only MLX user, is created. An
    /// explicit setting wins.
    private static let commandBufferInputLimit: Void = {
        setenv("MLX_MAX_MB_PER_BUFFER", "20", 0)
    }()

    // Duration-based decoder budget for one clip. Dense speech can exceed the
    // estimate, in which case decoding continues up to the decoder limit.
    private static let minimumDefaultNewTokens = 48
    private static let maximumDefaultNewTokens = 192
    private static let estimatedTokensPerSecond = 5.0
    private static let generationSlackTokens = 16

    private var bootstraps: [String: CohereTranscribe2Bootstrap] = [:]
    private var residentModels = CohereTranscribe2ResidentModels<CohereTranscribe2PreparedState>()

    /// The repository must already be downloaded (or the reference must be a
    /// local model directory).
    func prepareBootstrap(modelReference: String) async throws -> CohereTranscribe2Bootstrap {
        if let bootstrap = bootstraps[modelReference] {
            return bootstrap
        }

        let modelDirectory = try await CohereTranscribeModelManager.shared.preparedModelDirectory(for: modelReference)
        let bootstrap = try Self.makeBootstrap(modelDirectory: modelDirectory)
        bootstraps[modelReference] = bootstrap
        return bootstrap
    }

    static func makeBootstrap(modelDirectory: URL) throws -> CohereTranscribe2Bootstrap {
        let decoder = JSONDecoder()
        let config = try decoder.decode(
            CohereTranscribe2ModelConfig.self,
            from: Data(contentsOf: modelDirectory.appendingPathComponent("config.json"))
        )
        try config.validate()

        let processorURL = modelDirectory.appendingPathComponent("processor_config.json")
        let processorConfig = FileManager.default.fileExists(atPath: processorURL.path)
            ? try decoder.decode(CohereTranscribe2ProcessorConfig.self, from: Data(contentsOf: processorURL))
            : nil
        let generationURL = modelDirectory.appendingPathComponent("generation_config.json")
        let generationConfig = FileManager.default.fileExists(atPath: generationURL.path)
            ? try decoder.decode(CohereTranscribe2GenerationConfig.self, from: Data(contentsOf: generationURL))
            : nil

        let tokenizer = try CohereTranscribe2Tokenizer(
            tokenizerURL: modelDirectory.appendingPathComponent("tokenizer.json")
        )
        let audioConfiguration = processorConfig?.audioConfiguration ?? .standard
        let maxDecoderLength = min(
            config.decoder.maxPositionEmbeddings,
            generationConfig?.maxLength ?? config.decoder.maxPositionEmbeddings
        )

        return CohereTranscribe2Bootstrap(
            modelDirectory: modelDirectory,
            config: config,
            audioConfiguration: audioConfiguration,
            supportedLanguages: processorConfig?.supportedLanguages
                ?? CohereTranscribe2PromptBuilder.defaultSupportedLanguages,
            maxDecoderLength: maxDecoderLength,
            tokenizer: tokenizer,
            featureExtractor: CohereTranscribe2FeatureExtractor(configuration: audioConfiguration),
            endOfTextTokenID: config.endOfTextTokenID,
            noSpeechTokenID: tokenizer.tokenID(for: CohereTranscribe2PromptBuilder.noSpeechToken)
        )
    }

    /// Loads the model if it isn't resident and runs a short silent clip
    /// through a newly loaded one, so the next transcription starts without a
    /// cold load or shader compilation. Cheap when the model is already warm.
    func warmupModel(
        modelReference: String,
        language: String,
        transcriptMode: CohereTranscribe2TranscriptMode
    ) async throws {
        let bootstrap = try await prepareBootstrap(modelReference: modelReference)
        guard residentModels[modelReference] == nil else { return }
        let preparedState = try await preparedState(for: modelReference)
        let silence = [Float](repeating: 0, count: bootstrap.audioConfiguration.sampleRate)
        _ = try Self.transcribeClip(
            silence,
            bootstrap: bootstrap,
            preparedState: preparedState,
            promptTokenIDs: bootstrap.promptTokenIDs(language: language, transcriptMode: transcriptMode),
            fixedMaxNewTokens: 4
        )
    }

    /// Transcribes 16 kHz mono audio of any length. `language` is an ISO code
    /// or `auto`; languages the model doesn't support are detected instead.
    /// Audio longer than one clip is split at quiet points and the clip
    /// transcripts are joined.
    func transcribe(
        audioSamples: [Float],
        sampleRate: Int,
        modelReference: String,
        language: String,
        transcriptMode: CohereTranscribe2TranscriptMode
    ) async throws -> CohereTranscribe2GenerationResult {
        let bootstrap = try await prepareBootstrap(modelReference: modelReference)
        let preparedState = try await preparedState(for: modelReference)
        let audioConfiguration = bootstrap.audioConfiguration
        guard sampleRate == audioConfiguration.sampleRate else {
            throw CohereTranscribeAudioError.unsupportedFormat
        }

        let resolvedLanguage = CohereTranscribe2PromptBuilder.resolvedLanguage(
            language, supportedLanguages: bootstrap.supportedLanguages
        )
        if resolvedLanguage == CohereTranscribe2PromptBuilder.automaticLanguage,
           language.lowercased() != CohereTranscribe2PromptBuilder.automaticLanguage {
            Self.logger.notice("Cohere Transcribe 2 does not support language \(language, privacy: .public); detecting the language instead")
        }
        let promptTokenIDs = try bootstrap.promptTokenIDs(language: resolvedLanguage, transcriptMode: transcriptMode)

        let ranges = Self.chunkRanges(
            sampleCount: audioSamples.count,
            sampleRate: audioConfiguration.sampleRate,
            maxClipDuration: audioConfiguration.maxClipDuration,
            boundarySearchDuration: audioConfiguration.boundarySearchDuration,
            energyWindowSampleCount: audioConfiguration.energyWindowSampleCount,
            energy: { range in Self.meanSquare(audioSamples[range]) }
        )
        let results = ranges.map { range in
            Self.transcribeClip(
                Array(audioSamples[range]),
                bootstrap: bootstrap,
                preparedState: preparedState,
                promptTokenIDs: promptTokenIDs,
                fixedMaxNewTokens: nil
            )
        }

        return Self.merge(
            results,
            separator: CohereTranscribe2PromptBuilder.chunkSeparator(
                resolvedLanguage: resolvedLanguage,
                transcripts: results.map(\.text)
            )
        )
    }

    /// Greedy decoding of one clip of at most `maxClipDuration` seconds with
    /// `preparedState`'s model. Warmup, single clips and every chunk of long
    /// audio go through here, so each starts from reset decoder caches.
    static func transcribeClip(
        _ samples: [Float],
        bootstrap: CohereTranscribe2Bootstrap,
        preparedState: CohereTranscribe2PreparedState,
        promptTokenIDs: [Int],
        fixedMaxNewTokens: Int?
    ) -> CohereTranscribe2GenerationResult {
        decodeClip(
            sampleCount: samples.count,
            bootstrap: bootstrap,
            promptTokenIDs: promptTokenIDs,
            fixedMaxNewTokens: fixedMaxNewTokens
        ) { encoderDType in
            preparedState.startDecoding(bootstrap.featureExtractor.extract(from: samples), encoderDType: encoderDType)
        }
    }

    /// Greedy decoding of one clip of `sampleCount` samples.
    ///
    /// Without a fixed budget the clip starts with a duration-based estimate
    /// (``recommendedMaxNewTokens``). If it runs out, decoding continues up to
    /// the full decoder length rather than dropping the tail. A fixed budget
    /// (used by warmup) is never extended.
    ///
    /// `startDecoding` encodes the clip in the given dtype (nil: the encoder's
    /// own) and returns its decoder (see
    /// ``CohereTranscribe2PreparedState/startDecoding(_:encoderDType:)``); it
    /// is not called for clips too short to encode. If the encoder output is
    /// not finite, the clip is encoded once more, in float32, before any token
    /// is checked; that encoding is decoded whatever its output.
    static func decodeClip(
        sampleCount: Int,
        bootstrap: CohereTranscribe2Bootstrap,
        promptTokenIDs: [Int],
        fixedMaxNewTokens: Int?,
        startDecoding: (_ encoderDType: DType?) -> CohereTranscribe2ClipDecoder
    ) -> CohereTranscribe2GenerationResult {
        // Less than one hop of audio has no frames to encode.
        guard bootstrap.featureExtractor.validFrameCount(sampleCount: sampleCount) > 0 else {
            return CohereTranscribe2GenerationResult(text: "", generatedTokenIDs: [], stopReason: .noSpeech)
        }

        let availableNewTokens = max(1, bootstrap.maxDecoderLength - promptTokenIDs.count)
        let estimatedNewTokens = recommendedMaxNewTokens(
            audioSampleCount: sampleCount,
            sampleRate: bootstrap.audioConfiguration.sampleRate,
            promptTokenCount: promptTokenIDs.count,
            maxSequenceLength: bootstrap.maxDecoderLength
        )
        var budget = min(fixedMaxNewTokens ?? estimatedNewTokens, availableNewTokens)

        // Encodes the clip and queues the prompt step, which yields the first
        // token, together with the encoder output check.
        let promptIDs = MLXArray(promptTokenIDs.map(Int32.init), [1, promptTokenIDs.count])
        func prefill(encoderDType: DType?) -> (CohereTranscribe2ClipDecoder, MLXArray) {
            let decoder = startDecoding(encoderDType)
            let firstToken = decoder.nextToken(promptIDs)
            asyncEval([firstToken, decoder.encoderOutputIsFinite])
            return (decoder, firstToken)
        }

        // Decoding is pipelined: step n + 1 is queued on the GPU, fed with
        // step n's argmax as a lazy array, before the CPU reads token n and
        // checks it for a stop. Stopping therefore discards one queued step,
        // which has already added one position to the self-attention caches;
        // the next clip resets them before it decodes.
        var (decoder, nextToken) = prefill(encoderDType: nil)
        var checksEncoderOutput = true

        let endOfTextTokenID = Int32(bootstrap.endOfTextTokenID)
        let noSpeechTokenID = bootstrap.noSpeechTokenID.map(Int32.init)
        var generatedTokenIDs: [Int32] = []
        generatedTokenIDs.reserveCapacity(budget)
        var stopReason: CohereTranscribe2StopReason = .maxNewTokens

        while true {
            let followingToken = decoder.nextToken(nextToken.reshaped([1, 1]))
            asyncEval(followingToken)

            let tokenID = nextToken.item(Int32.self)
            // An encoder overflow (float16 tops out at 65,504) leaves
            // non-finite values in its output. The flag was evaluated with the
            // first token, so reading it adds no wait.
            if checksEncoderOutput {
                checksEncoderOutput = false
                if !decoder.encoderOutputIsFinite.item(Bool.self) {
                    logger.warning("Cohere Transcribe 2 encoder output was not finite; encoding the clip again in float32")
                    (decoder, nextToken) = prefill(encoderDType: .float32)
                    continue
                }
            }
            if tokenID == endOfTextTokenID {
                stopReason = .endOfText
                break
            }
            if generatedTokenIDs.isEmpty, let noSpeechTokenID, tokenID == noSpeechTokenID {
                stopReason = .noSpeech
                break
            }
            generatedTokenIDs.append(tokenID)

            if generatedTokenIDs.count >= budget {
                guard fixedMaxNewTokens == nil, generatedTokenIDs.count < availableNewTokens else {
                    break
                }
                logger.notice("Cohere Transcribe 2 clip reached its estimated token budget; continuing up to the decoder limit")
                budget = availableNewTokens
            }
            nextToken = followingToken
        }

        let tokenIDs = generatedTokenIDs.map(Int.init)
        return CohereTranscribe2GenerationResult(
            text: bootstrap.tokenizer.decode(tokenIDs).trimmingCharacters(in: .whitespacesAndNewlines),
            generatedTokenIDs: tokenIDs,
            stopReason: stopReason
        )
    }

    private static func merge(
        _ results: [CohereTranscribe2GenerationResult],
        separator: String
    ) -> CohereTranscribe2GenerationResult {
        if results.count == 1 {
            return results[0]
        }

        let stopReason: CohereTranscribe2StopReason
        if results.contains(where: { $0.stopReason == .maxNewTokens }) {
            stopReason = .maxNewTokens
        } else if results.allSatisfy({ $0.stopReason == .noSpeech }) {
            stopReason = .noSpeech
        } else {
            stopReason = .endOfText
        }

        return CohereTranscribe2GenerationResult(
            text: results.map(\.text).filter { !$0.isEmpty }.joined(separator: separator),
            generatedTokenIDs: results.flatMap(\.generatedTokenIDs),
            stopReason: stopReason
        )
    }

    /// Splits audio longer than `maxClipDuration` into consecutive clips. Each
    /// cut is placed at the start of the quietest `energyWindowSampleCount`
    /// window within the last `boundarySearchDuration` seconds before the
    /// limit (the earliest one on ties), as in the reference processor. Clips
    /// do not overlap.
    static func chunkRanges(
        sampleCount: Int,
        sampleRate: Int,
        maxClipDuration: Double,
        boundarySearchDuration: Double,
        energyWindowSampleCount: Int,
        energy: (Range<Int>) -> Double
    ) -> [Range<Int>] {
        let chunkLength = max(1, Int((maxClipDuration * Double(sampleRate)).rounded()))
        guard sampleCount > chunkLength else {
            return [0 ..< sampleCount]
        }
        let searchLength = max(1, Int((boundarySearchDuration * Double(sampleRate)).rounded()))
        let windowLength = max(1, energyWindowSampleCount)

        var ranges: [Range<Int>] = []
        var start = 0
        while start < sampleCount {
            if start + chunkLength >= sampleCount {
                ranges.append(start ..< sampleCount)
                break
            }

            let searchStart = max(start, start + chunkLength - searchLength)
            let searchEnd = start + chunkLength
            var cut: Int
            if searchEnd - searchStart <= windowLength {
                cut = (searchStart + searchEnd) / 2
            } else {
                cut = searchStart
                var quietestEnergy = Double.infinity
                var windowStart = searchStart
                while windowStart < searchEnd - windowLength {
                    let windowEnergy = energy(windowStart ..< windowStart + windowLength)
                    if windowEnergy < quietestEnergy {
                        quietestEnergy = windowEnergy
                        cut = windowStart
                    }
                    windowStart += windowLength
                }
            }

            cut = max(start + 1, min(cut, sampleCount))
            ranges.append(start ..< cut)
            start = cut
        }
        return ranges
    }

    private static func meanSquare(_ samples: ArraySlice<Float>) -> Double {
        guard !samples.isEmpty else { return 0 }
        var sum = 0.0
        for sample in samples {
            sum += Double(sample) * Double(sample)
        }
        return sum / Double(samples.count)
    }

    /// Initial decoder budget for a clip: about five tokens per second of
    /// audio plus slack, clamped to 48...192 and to what the decoder can hold.
    static func recommendedMaxNewTokens(
        audioSampleCount: Int,
        sampleRate: Int,
        promptTokenCount: Int,
        maxSequenceLength: Int
    ) -> Int {
        let availableNewTokens = max(1, maxSequenceLength - promptTokenCount)
        guard sampleRate > 0 else {
            return min(minimumDefaultNewTokens, availableNewTokens)
        }

        let durationSeconds = Double(audioSampleCount) / Double(sampleRate)
        let estimatedTokens = Int(ceil(durationSeconds * estimatedTokensPerSecond)) + generationSlackTokens
        let boundedEstimate = min(maximumDefaultNewTokens, estimatedTokens)
        let defaultBudget = max(minimumDefaultNewTokens, boundedEstimate)
        return min(defaultBudget, availableNewTokens)
    }

    /// Releases every loaded model except `retainedModelReference`.
    /// Returns whether a loaded model was released.
    @discardableResult
    func releaseModels(except retainedModelReference: String? = nil) -> Bool {
        bootstraps = bootstraps.filter { $0.key == retainedModelReference }
        return clearingCacheIfReleased(residentModels.releaseAll(except: retainedModelReference))
    }

    /// Releases `modelReference` if it is loaded. Returns whether it was.
    @discardableResult
    func releaseModel(_ modelReference: String) -> Bool {
        bootstraps[modelReference] = nil
        return clearingCacheIfReleased(residentModels.release(modelReference))
    }

    private func clearingCacheIfReleased(_ released: Bool) -> Bool {
        if released {
            Memory.clearCache()
        }
        return released
    }

    /// Keeps at most one Cohere Transcribe 2 model resident: switching
    /// between the standard and Nano models releases the other one first.
    private func preparedState(for modelReference: String) async throws -> CohereTranscribe2PreparedState {
        if let preparedState = residentModels[modelReference] {
            return preparedState
        }

        let bootstrap = try await prepareBootstrap(modelReference: modelReference)
        // Free the other model's memory before loading this one.
        _ = clearingCacheIfReleased(residentModels.releaseAll(except: modelReference))

        Memory.cacheLimit = Self.mlxCacheLimit
        let model = try CohereTranscribe2ModelLoader.loadModel(
            config: bootstrap.config,
            from: bootstrap.modelDirectory,
            kernelPolicy: kernelPolicy ?? .detected
        )
        let preparedState = CohereTranscribe2PreparedState(model: model)
        residentModels.insert(preparedState, for: modelReference)
        return preparedState
    }
}

/// The resident model, keyed by model reference: at most one at a time.
struct CohereTranscribe2ResidentModels<State> {
    private var states: [String: State] = [:]

    var references: Set<String> { Set(states.keys) }

    subscript(modelReference: String) -> State? {
        states[modelReference]
    }

    /// Makes `state` the only resident model, releasing any other.
    mutating func insert(_ state: State, for modelReference: String) {
        states = [modelReference: state]
    }

    /// Releases every model except `retainedModelReference`. Returns whether
    /// one was released.
    mutating func releaseAll(except retainedModelReference: String?) -> Bool {
        let released = states.keys.contains { $0 != retainedModelReference }
        states = states.filter { $0.key == retainedModelReference }
        return released
    }

    /// Releases `modelReference`. Returns whether it was resident.
    mutating func release(_ modelReference: String) -> Bool {
        states.removeValue(forKey: modelReference) != nil
    }
}
