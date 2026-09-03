import SwiftUI

enum AudioVisualizerDynamics {
    static func liveAmplitude(
        audioMeter: AudioMeter,
        index: Int,
        barCount: Int,
        time: TimeInterval
    ) -> Double {
        let average = noiseFloored(audioMeter.averagePower)
        let peak = noiseFloored(audioMeter.peakPower)
        let level = pow((average * 0.68) + (peak * 0.32), 0.72)
        let transient = max(0, peak - average)
        let position = normalizedPosition(for: index, barCount: barCount)

        let envelope = 0.56 + (1 - abs(position)) * 0.44
        let motion = 0.80
            + 0.14 * sin(time * 13 + Double(index) * 1.29)
            + 0.06 * sin(time * 7.5 - Double(index) * 0.74)
        let transientAccent = transient
            * (0.18 + 0.10 * cos(time * 16 - Double(index) * 1.1))

        return clamped(level * envelope * max(0.48, motion) + transientAccent)
    }

    static func processingAmplitude(index: Int, barCount: Int, time: TimeInterval) -> Double {
        let position = normalizedPosition(for: index, barCount: barCount)
        let travellingWave = (sin(time * 6.2 - position * 5.8) + 1) / 2
        let centreEnvelope = 0.62 + (1 - abs(position)) * 0.38
        return 0.08 + travellingWave * centreEnvelope * 0.32
    }

    static func normalizedPosition(for index: Int, barCount: Int) -> Double {
        guard barCount > 1 else { return 0 }
        return (Double(index) / Double(barCount - 1)) * 2 - 1
    }

    private static func noiseFloored(_ value: Double) -> Double {
        clamped((value - 0.08) / 0.92)
    }

    private static func clamped(_ value: Double) -> Double {
        min(max(value, 0), 1)
    }
}

/// A compact voice waveform driven by the microphone meter while recording.
/// During final transcription it settles into a subtle travelling pulse, so the
/// same visual communicates both states without labels or transcript text.
struct AudioVisualizer: View {
    let audioMeter: AudioMeter
    let color: Color
    let isActive: Bool
    let isProcessing: Bool

    private let barCount: Int
    private let barWidth: CGFloat
    private let barSpacing: CGFloat
    private let minHeight: CGFloat
    private let maxHeight: CGFloat
    private let opacity: Double

    init(
        audioMeter: AudioMeter,
        color: Color,
        isActive: Bool,
        isProcessing: Bool = false,
        barCount: Int = 19,
        barWidth: CGFloat = 2.25,
        barSpacing: CGFloat = 2.25,
        minHeight: CGFloat = 2.5,
        maxHeight: CGFloat = 20,
        opacity: Double = 0.92
    ) {
        self.audioMeter = audioMeter
        self.color = color
        self.isActive = isActive
        self.isProcessing = isProcessing
        self.barCount = barCount
        self.barWidth = barWidth
        self.barSpacing = barSpacing
        self.minHeight = minHeight
        self.maxHeight = maxHeight
        self.opacity = opacity
    }

    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 60.0)) { context in
            HStack(spacing: barSpacing) {
                ForEach(0..<barCount, id: \.self) { index in
                    Capsule(style: .continuous)
                        .fill(color.opacity(barOpacity(for: index, at: context.date)))
                        .frame(
                            width: barWidth,
                            height: barHeight(for: index, at: context.date)
                        )
                }
            }
            .frame(maxHeight: maxHeight)
        }
        .animation(.snappy(duration: 0.085), value: audioMeter)
    }

    private func barHeight(for index: Int, at date: Date) -> CGFloat {
        if isProcessing {
            return processingHeight(for: index, at: date)
        }

        guard isActive else { return minHeight }

        let time = date.timeIntervalSinceReferenceDate
        let amplitude = AudioVisualizerDynamics.liveAmplitude(
            audioMeter: audioMeter,
            index: index,
            barCount: barCount,
            time: time
        )

        return minHeight + CGFloat(amplitude) * (maxHeight - minHeight)
    }

    private func processingHeight(for index: Int, at date: Date) -> CGFloat {
        let amplitude = AudioVisualizerDynamics.processingAmplitude(
            index: index,
            barCount: barCount,
            time: date.timeIntervalSinceReferenceDate
        )

        return minHeight + CGFloat(amplitude) * (maxHeight - minHeight)
    }

    private func barOpacity(for index: Int, at date: Date) -> Double {
        if isProcessing {
            let amplitude = AudioVisualizerDynamics.processingAmplitude(
                index: index,
                barCount: barCount,
                time: date.timeIntervalSinceReferenceDate
            )
            return opacity * (0.46 + amplitude)
        }

        guard isActive else { return opacity * 0.42 }
        let amplitude = AudioVisualizerDynamics.liveAmplitude(
            audioMeter: audioMeter,
            index: index,
            barCount: barCount,
            time: date.timeIntervalSinceReferenceDate
        )
        return opacity * (0.58 + amplitude * 0.42)
    }
}
