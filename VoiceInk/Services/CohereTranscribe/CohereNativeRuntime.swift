import Foundation
import MLX
import os

struct CohereNativeBootstrap: Sendable {
    let modelDirectory: URL
    let config: CohereNativeModelConfig
    let tokenizer: CohereNativeTokenizer
    let promptText: String
    let promptTokenIDs: [Int]
    let promptTokenIDs32: [Int32]
    let featureExtractor: CohereNativeFeatureExtractor
}

enum CohereNativeGenerationStopReason: Sendable {
    case endOfText
    case noSpeech
    case maxNewTokens
}

struct CohereNativeGenerationResult: Sendable {
    let text: String
    let generatedTokenIDs: [Int]
    let stopReason: CohereNativeGenerationStopReason
}

actor CohereNativeRuntime {
    static let shared = CohereNativeRuntime()
    private let logger = Logger(subsystem: "com.fightingentropy.voiceink", category: "CohereNativeRuntime")
    private static let minimumDefaultNewTokens = 48
    private static let maximumDefaultNewTokens = 192
    private static let estimatedTokensPerSecond = 5.0
    private static let generationSlackTokens = 16

    private var bootstraps: [String: CohereNativeBootstrap] = [:]
    private var preparedStates: [String: CohereNativePreparedState] = [:]

    func prepareBootstrap(
        modelReference: String = LocalCohereTranscribeConfiguration.nativeModelRepository,
        language: String = LocalCohereTranscribeConfiguration.fallbackLanguage,
        punctuation: Bool = true,
        autoDownload: Bool = false
    ) async throws -> CohereNativeBootstrap {
        let cacheKey = "\(modelReference)|\(language.lowercased())|\(punctuation)"
        if let bootstrap = bootstraps[cacheKey] {
            return bootstrap
        }

        let modelDirectory = try await CohereNativeModelManager.shared.preparedModelDirectory(
            for: modelReference,
            autoDownload: autoDownload
        )

        let configURL = modelDirectory.appendingPathComponent("config.json")
        let config = try JSONDecoder().decode(CohereNativeModelConfig.self, from: Data(contentsOf: configURL))
        let tokenizer = try CohereNativeTokenizer(
            modelURL: modelDirectory.appendingPathComponent("tokenizer.model")
        )

        let resolvedLanguage = config.supportedLanguages.contains(language) ? language : LocalCohereTranscribeConfiguration.fallbackLanguage
        let promptText = CohereNativePromptBuilder.buildPrompt(language: resolvedLanguage, punctuation: punctuation)
        let promptTokenIDs = tokenizer.encode(promptText)
        let promptTokenIDs32 = promptTokenIDs.map(Int32.init)
        let featureExtractor = CohereNativeFeatureExtractor(configuration: config.audioConfiguration)

        let bootstrap = CohereNativeBootstrap(
            modelDirectory: modelDirectory,
            config: config,
            tokenizer: tokenizer,
            promptText: promptText,
            promptTokenIDs: promptTokenIDs,
            promptTokenIDs32: promptTokenIDs32,
            featureExtractor: featureExtractor
        )
        bootstraps[cacheKey] = bootstrap
        return bootstrap
    }

    /// Loads the model and caches the prompt for `language`, so the next
    /// transcription starts without a cold load.
    func warmupModel(
        modelReference: String = LocalCohereTranscribeConfiguration.nativeModelRepository,
        language: String = LocalCohereTranscribeConfiguration.fallbackLanguage,
        punctuation: Bool = true,
        autoDownload: Bool = false
    ) async throws {
        _ = try await prepareBootstrap(
            modelReference: modelReference,
            language: language,
            punctuation: punctuation,
            autoDownload: autoDownload
        )
        _ = try await preparedState(
            for: modelReference,
            language: language,
            punctuation: punctuation,
            autoDownload: autoDownload
        )
    }

    func transcribe(
        audioSamples: [Float],
        sampleRate: Int,
        modelReference: String = LocalCohereTranscribeConfiguration.nativeModelRepository,
        language: String = LocalCohereTranscribeConfiguration.fallbackLanguage,
        punctuation: Bool = true,
        autoDownload: Bool = false,
        maxNewTokens requestedMaxNewTokens: Int? = nil
    ) async throws -> CohereNativeGenerationResult {
        let bootstrap = try await prepareBootstrap(
            modelReference: modelReference,
            language: language,
            punctuation: punctuation,
            autoDownload: autoDownload
        )
        let preparedState = try await preparedState(
            for: modelReference,
            language: language,
            punctuation: punctuation,
            autoDownload: autoDownload
        )

        let eosTokenID = bootstrap.tokenizer.tokenID(for: CohereNativePromptBuilder.endOfTextToken)
            ?? bootstrap.tokenizer.tokenID(for: "</s>")
        guard let eosTokenID else {
            throw CohereNativeModelError.missingModelAssets
        }
        let eosTokenID32 = Int32(eosTokenID)
        let noSpeechTokenID32 = bootstrap.tokenizer.tokenID(for: CohereNativePromptBuilder.noSpeechToken).map(Int32.init)

        let audioConfiguration = bootstrap.config.audioConfiguration
        guard sampleRate == audioConfiguration.sampleRate else {
            throw CohereNativeAudioError.unsupportedFormat
        }

        // The encoder accepts at most `maxClipDuration` seconds, so longer
        // dictation is split at the quietest point near each clip limit and
        // the chunk transcripts are joined.
        let chunkRanges = Self.chunkRanges(
            for: audioSamples,
            sampleRate: sampleRate,
            maxClipDuration: audioConfiguration.maxClipDuration,
            boundarySearchDuration: audioConfiguration.overlapDuration
        )
        let chunkResults = try chunkRanges.map { range -> CohereNativeGenerationResult in
            let clip = Array(audioSamples[range])
            let result = try transcribe(
                audioSamples: clip,
                bootstrap: bootstrap,
                preparedState: preparedState,
                eosTokenID32: eosTokenID32,
                noSpeechTokenID32: noSpeechTokenID32,
                requestedMaxNewTokens: requestedMaxNewTokens
            )

            // The duration-based default budget is only an estimate. Dense
            // speech can run past it, so a clip that hit the budget is decoded
            // again with everything the decoder can hold instead of silently
            // dropping the tail. A caller-supplied budget is left alone.
            let availableNewTokens = max(1, bootstrap.config.decoder.config.maxSequenceLength - bootstrap.promptTokenIDs32.count)
            guard requestedMaxNewTokens == nil,
                  Self.shouldRetryWithFullBudget(
                    stopReason: result.stopReason,
                    generatedTokenCount: result.generatedTokenIDs.count,
                    availableNewTokens: availableNewTokens
                  ) else {
                return result
            }
            logger.notice("Cohere clip hit the default token budget; retrying with the full decoder budget")
            return try transcribe(
                audioSamples: clip,
                bootstrap: bootstrap,
                preparedState: preparedState,
                eosTokenID32: eosTokenID32,
                noSpeechTokenID32: noSpeechTokenID32,
                requestedMaxNewTokens: availableNewTokens
            )
        }

        return Self.merge(
            chunkResults,
            separator: CohereNativePromptBuilder.requiresLeadingSpace(language: language) ? " " : ""
        )
    }

    private func transcribe(
        audioSamples: [Float],
        bootstrap: CohereNativeBootstrap,
        preparedState: CohereNativePreparedState,
        eosTokenID32: Int32,
        noSpeechTokenID32: Int32?,
        requestedMaxNewTokens: Int?
    ) throws -> CohereNativeGenerationResult {
        let inputFeatures = bootstrap.featureExtractor
            .extractLogMelFeatures(from: audioSamples)
            .expandedDimensions(axis: 0)
            .asType(preparedState.model.encoder.subsampling.computeDType)
        let (encoderHiddenStates, encodedLengths) = preparedState.model.encode(
            inputFeatures: inputFeatures,
            lengths: [inputFeatures.dim(2)]
        )
        let decoderContext = preparedState.model.prepareDecoderContext(
            encoderHiddenStates: encoderHiddenStates,
            encodedLengths: encodedLengths
        )
        let decoderContextEvalArrays =
            [encoderHiddenStates, decoderContext.encoderHiddenStates, decoderContext.crossAttentionMask]
        eval(decoderContextEvalArrays)

        let promptTokenIDs = bootstrap.promptTokenIDs32
        var decodedTokenIDs = promptTokenIDs
        let maxSequenceLength = bootstrap.config.decoder.config.maxSequenceLength
        let availableNewTokens = max(1, maxSequenceLength - decodedTokenIDs.count)
        let defaultMaxNewTokens = Self.recommendedMaxNewTokens(
            audioSampleCount: audioSamples.count,
            sampleRate: bootstrap.config.audioConfiguration.sampleRate,
            promptTokenCount: decodedTokenIDs.count,
            maxSequenceLength: maxSequenceLength
        )
        let maxNewTokens = min(requestedMaxNewTokens ?? defaultMaxNewTokens, availableNewTokens)
        decodedTokenIDs.reserveCapacity(promptTokenIDs.count + maxNewTokens)

        var stopReason: CohereNativeGenerationStopReason = .maxNewTokens
        let decoderCache = preparedState.decoderCache
        decoderCache.resetForTranscription()

        // Each step evaluates the logits and their argmax in one graph, so
        // reading the next token adds no second GPU round trip.
        let promptLength = promptTokenIDs.count
        var nextToken = Self.greedyNextToken(from: preparedState.model.prefill(
            inputIDs: MLXArray(promptTokenIDs, [1, promptLength]),
            positions: MLXArray(Array(Int32(0) ..< Int32(promptLength)), [1, promptLength]),
            decoderContext: decoderContext,
            cache: decoderCache,
            applyLogSoftmax: false
        ))
        eval(nextToken, decoderCache.arraysForEval())

        for generationIndex in 0 ..< maxNewTokens {
            let nextTokenID = nextToken.item(Int32.self)

            if nextTokenID == eosTokenID32 {
                stopReason = .endOfText
                break
            }

            if let noSpeechTokenID32, decodedTokenIDs.count == promptTokenIDs.count, nextTokenID == noSpeechTokenID32 {
                stopReason = .noSpeech
                break
            }

            decodedTokenIDs.append(nextTokenID)

            if generationIndex < maxNewTokens - 1 {
                nextToken = Self.greedyNextToken(from: preparedState.model.decodeStep(
                    inputIDs: MLXArray([nextTokenID], [1, 1]),
                    positions: preparedState.singleStepPositions[decodedTokenIDs.count - 1],
                    decoderContext: decoderContext,
                    cache: decoderCache,
                    applyLogSoftmax: false
                ))
                eval(nextToken, decoderCache.arraysForEval())
            }
        }

        let generatedTokenIDs = decodedTokenIDs.dropFirst(promptTokenIDs.count).map(Int.init)
        let text = bootstrap.tokenizer.decode(generatedTokenIDs)
            .trimmingCharacters(in: .whitespacesAndNewlines)

        return CohereNativeGenerationResult(
            text: text,
            generatedTokenIDs: generatedTokenIDs,
            stopReason: stopReason
        )
    }

    private static func greedyNextToken(from logits: MLXArray) -> MLXArray {
        logits[0, logits.dim(1) - 1].argMax(axis: -1)
    }

    private static func merge(
        _ results: [CohereNativeGenerationResult],
        separator: String
    ) -> CohereNativeGenerationResult {
        guard results.count > 1 else {
            return results[0]
        }

        let stopReason: CohereNativeGenerationStopReason
        if results.contains(where: { $0.stopReason == .maxNewTokens }) {
            stopReason = .maxNewTokens
        } else if results.allSatisfy({ $0.stopReason == .noSpeech }) {
            stopReason = .noSpeech
        } else {
            stopReason = .endOfText
        }

        return CohereNativeGenerationResult(
            text: results.map(\.text).filter { !$0.isEmpty }.joined(separator: separator),
            generatedTokenIDs: results.flatMap(\.generatedTokenIDs),
            stopReason: stopReason
        )
    }

    /// Splits audio into clips no longer than `maxClipDuration`, cutting each
    /// one at the quietest 20 ms frame within the final `boundarySearchDuration`
    /// seconds so words are not split across clips.
    static func chunkRanges(
        for samples: [Float],
        sampleRate: Int,
        maxClipDuration: Double,
        boundarySearchDuration: Double
    ) -> [Range<Int>] {
        let maxChunkLength = Int(Double(sampleRate) * maxClipDuration)
        guard maxChunkLength > 0, samples.count > maxChunkLength else {
            return [0 ..< samples.count]
        }

        let frameLength = max(1, sampleRate / 50)
        let searchLength = min(maxChunkLength / 2, max(0, Int(Double(sampleRate) * boundarySearchDuration)))
        var ranges: [Range<Int>] = []
        var start = 0

        while samples.count - start > maxChunkLength {
            let searchEnd = start + maxChunkLength
            var cut = searchEnd
            var quietestEnergy = Float.infinity
            var frameStart = searchEnd - searchLength

            while frameStart + frameLength <= searchEnd {
                var energy: Float = 0
                for sample in samples[frameStart ..< frameStart + frameLength] {
                    energy += sample * sample
                }
                if energy <= quietestEnergy {
                    quietestEnergy = energy
                    cut = frameStart + frameLength / 2
                }
                frameStart += frameLength
            }

            ranges.append(start ..< cut)
            start = cut
        }

        ranges.append(start ..< samples.count)
        return ranges
    }

    /// Returns whether a loaded model was released.
    @discardableResult
    func clearPreparedBootstraps() -> Bool {
        let releasedModel = !preparedStates.isEmpty
        bootstraps.removeAll()
        preparedStates.removeAll()
        Memory.clearCache()
        return releasedModel
    }

    /// Weights are shared across languages and punctuation modes, so the
    /// prepared state is keyed by model alone; switching language only swaps
    /// the prompt tokens instead of loading another copy of the model.
    private func preparedState(
        for modelReference: String,
        language: String,
        punctuation: Bool,
        autoDownload: Bool
    ) async throws -> CohereNativePreparedState {
        if let cachedPreparedState = preparedStates[modelReference] {
            return cachedPreparedState
        }

        let bootstrap = try await prepareBootstrap(
            modelReference: modelReference,
            language: language,
            punctuation: punctuation,
            autoDownload: autoDownload
        )
        let loadedPreparedState = try CohereNativeEncoderLoader.loadPreparedState(from: bootstrap)
        preparedStates[modelReference] = loadedPreparedState
        return loadedPreparedState
    }

    /// True when a clip stopped only because it ran out of its estimated
    /// budget and the decoder still has room for more tokens.
    static func shouldRetryWithFullBudget(
        stopReason: CohereNativeGenerationStopReason,
        generatedTokenCount: Int,
        availableNewTokens: Int
    ) -> Bool {
        stopReason == .maxNewTokens && generatedTokenCount < availableNewTokens
    }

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
}
