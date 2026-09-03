import SwiftUI

struct MiniRecorderWaveformLayout {
    static let pillSize = CGSize(width: 84, height: 28)
    static let windowPadding: CGFloat = 12

    static var panelSize: CGSize {
        CGSize(
            width: pillSize.width + windowPadding,
            height: pillSize.height + windowPadding
        )
    }
}

struct MiniRecorderView<S: RecorderStateProvider & ObservableObject>: View {
    @ObservedObject var stateProvider: S
    @ObservedObject var recorder: Recorder
    @EnvironmentObject var windowManager: MiniWindowManager

    private var isRecording: Bool {
        stateProvider.recordingState == .recording
    }

    private var isProcessing: Bool {
        stateProvider.recordingState == .transcribing
    }

    private var recorderPill: some View {
        let shape = Capsule(style: .continuous)

        return AudioVisualizer(
            audioMeter: recorder.audioMeter,
            color: .white,
            isActive: isRecording,
            isProcessing: isProcessing,
            barCount: 15,
            barWidth: 1.75,
            barSpacing: 2,
            minHeight: 2,
            maxHeight: 16,
            opacity: 0.88
        )
        .frame(width: 58, height: 18)
        .frame(
            width: MiniRecorderWaveformLayout.pillSize.width,
            height: MiniRecorderWaveformLayout.pillSize.height
        )
        .background {
            shape
                .fill(.ultraThinMaterial)
                .overlay(shape.fill(Color.black.opacity(0.42)))
        }
        .clipShape(shape)
        .overlay {
            shape.strokeBorder(
                LinearGradient(
                    colors: [.white.opacity(0.18), .white.opacity(0.055)],
                    startPoint: .top,
                    endPoint: .bottom
                ),
                lineWidth: 0.65
            )
        }
        .shadow(color: .black.opacity(0.26), radius: 7, y: 3)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(isRecording ? "Listening" : "Transcribing")
        .accessibilityAddTraits(.updatesFrequently)
    }

    var body: some View {
        if windowManager.isVisible {
            recorderPill
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .center)
                .onAppear {
                    windowManager.resize(to: MiniRecorderWaveformLayout.panelSize)
                }
        }
    }
}
