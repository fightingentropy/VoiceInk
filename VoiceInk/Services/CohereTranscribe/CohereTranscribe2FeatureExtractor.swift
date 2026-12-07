import Foundation
import MLX

/// Log-mel features for Cohere Transcribe 2, matching the reference
/// processor: frames past `samples / hop` are excluded from the per-feature
/// statistics, zeroed and masked in the encoder; dither noise comes from MLX's
/// generator keyed by the clip length (as in the reference, so results are
/// reproducible); and the spectrum uses MLX's real FFT.
final class CohereTranscribe2FeatureExtractor: @unchecked Sendable {
    struct Features {
        /// `[1, frames, melBins]`, float32.
        let values: MLXArray
        /// Frames that carry audio; the rest are padding.
        let validFrameCount: Int
    }

    let configuration: CohereTranscribe2AudioConfiguration

    private let melFilters: MLXArray
    private let window: MLXArray

    private static let logZeroGuardValue = Float(pow(2.0, -24.0))
    private static let normalizationEpsilon: Float = 1e-5

    init(configuration: CohereTranscribe2AudioConfiguration) {
        self.configuration = configuration
        self.melFilters = Self.makeSlaneyMelFilters(
            sampleRate: configuration.sampleRate,
            fftSize: configuration.fftSize,
            melBinCount: configuration.melBinCount
        )
        self.window = Self.makeCenteredHannWindow(
            windowLength: configuration.windowLength,
            fftSize: configuration.fftSize
        )
        eval(melFilters, window)
    }

    /// Frames of the clip that carry audio.
    func validFrameCount(sampleCount: Int) -> Int {
        max(sampleCount / configuration.hopLength, 0)
    }

    func extract(from samples: [Float]) -> Features {
        let sampleCount = samples.count
        var waveform = MLXArray(samples)

        if configuration.dither > 0 {
            let noise = MLXRandom.normal([sampleCount], dtype: .float32, key: MLXRandom.key(UInt64(sampleCount)))
            waveform = waveform + configuration.dither * noise
        }

        if configuration.preemphasis > 0, sampleCount > 1 {
            waveform = concatenated(
                [waveform[0 ..< 1], waveform[1...] - configuration.preemphasis * waveform[..<(sampleCount - 1)]],
                axis: 0
            )
        }

        // Centered STFT with zero padding.
        let padding = configuration.fftSize / 2
        let padded = MLX.padded(waveform, widths: [IntOrPair((padding, padding))])
        let frameCount = 1 + (sampleCount + 2 * padding - configuration.fftSize) / configuration.hopLength
        let frames = asStrided(
            padded,
            [frameCount, configuration.fftSize],
            strides: [configuration.hopLength, 1]
        )
        let spectrum = MLXFFT.rfft(frames * window)
        let power = square(abs(spectrum)).asType(.float32)

        // [melBins, frames]
        var mel = matmul(melFilters, power.transposed())
        mel = log(mel + Self.logZeroGuardValue)

        let validFrames = min(validFrameCount(sampleCount: sampleCount), mel.dim(1))
        if validFrames > 0 {
            let valid = mel[0..., ..<validFrames]
            let mean = valid.mean(axis: 1, keepDims: true)
            let variance: MLXArray
            if validFrames > 1 {
                variance = square(valid - mean).sum(axis: 1, keepDims: true) / Float(validFrames - 1)
            } else {
                variance = zeros(like: mean)
            }
            mel = (mel - mean) / (sqrt(variance) + Self.normalizationEpsilon)
        }
        if validFrames < mel.dim(1) {
            let validMask = MLXArray.arange(mel.dim(1)).expandedDimensions(axis: 0) .< validFrames
            mel = which(validMask, mel, MLXArray(Float(0)))
        }

        return Features(
            values: mel.transposed().asType(.float32).expandedDimensions(axis: 0),
            validFrameCount: validFrames
        )
    }

    /// Symmetric Hann window, zero-padded on both sides to the FFT size.
    private static func makeCenteredHannWindow(windowLength: Int, fftSize: Int) -> MLXArray {
        let denominator = Double(max(windowLength - 1, 1))
        var values = (0 ..< windowLength).map { index in
            Float(0.5 * (1 - Foundation.cos(2 * Double.pi * Double(index) / denominator)))
        }
        if windowLength < fftSize {
            let leftPadding = (fftSize - windowLength) / 2
            let rightPadding = fftSize - windowLength - leftPadding
            values = [Float](repeating: 0, count: leftPadding) + values + [Float](repeating: 0, count: rightPadding)
        }
        return MLXArray(values)
    }

    /// Slaney-scale, Slaney-normalized triangular filters, `[melBins, fftSize / 2 + 1]`,
    /// computed in float32 with the same operations as the reference front end.
    private static func makeSlaneyMelFilters(sampleRate: Int, fftSize: Int, melBinCount: Int) -> MLXArray {
        let frequencySpacing = 200.0 / 3.0
        let minimumLogHz = 1_000.0
        let minimumLogMel = minimumLogHz / frequencySpacing
        let logStep = Foundation.log(6.4) / 27.0

        func hzToMel(_ frequency: Double) -> Double {
            frequency >= minimumLogHz
                ? minimumLogMel + Foundation.log(frequency / minimumLogHz) / logStep
                : frequency / frequencySpacing
        }

        let binCount = fftSize / 2 + 1
        let fftFrequencies = MLX.linspace(Float(0), Float(sampleRate / 2), count: binCount)
        let melPoints = MLX.linspace(
            Float(hzToMel(0)),
            Float(hzToMel(Double(sampleRate) / 2)),
            count: melBinCount + 2
        )
        let filterFrequencies = which(
            melPoints .>= Float(minimumLogMel),
            Float(minimumLogHz) * exp(Float(logStep) * (melPoints - Float(minimumLogMel))),
            Float(frequencySpacing) * melPoints
        )

        let frequencyDifferences = filterFrequencies[1...] - filterFrequencies[..<(melBinCount + 1)]
        let slopes = filterFrequencies.expandedDimensions(axis: 0) - fftFrequencies.expandedDimensions(axis: 1)
        let downSlopes = (-slopes[0..., ..<melBinCount]) / frequencyDifferences[..<melBinCount]
        let upSlopes = slopes[0..., 2...] / frequencyDifferences[1...]
        var filterBank = maximum(zeros(like: downSlopes), minimum(downSlopes, upSlopes))
        let normalization = Float(2) / (filterFrequencies[2 ..< (melBinCount + 2)] - filterFrequencies[..<melBinCount])
        filterBank = filterBank * normalization.expandedDimensions(axis: 0)
        return filterBank.transposed().asType(.float32)
    }
}
