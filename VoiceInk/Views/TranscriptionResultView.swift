import SwiftUI

struct TranscriptionResultView: View {
    let transcription: Transcription
    
    var body: some View {
        VStack(alignment: .leading, spacing: Spacing.m) {
            SectionHeader(title: "Transcription") {
                HStack(spacing: Spacing.s) {
                    AnimatedCopyButton(textToCopy: transcription.text)
                    AnimatedSaveButton(textToSave: transcription.text)
                }
            }

            VStack(alignment: .leading, spacing: 0) {
                ScrollView {
                    Text(transcription.text)
                        .font(.system(size: 15))
                        .lineSpacing(4)
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(Spacing.card)
                }
                .frame(maxHeight: .infinity)

                MonochromeDivider()

                Label("Duration \(formatDuration(transcription.duration))", systemImage: "clock")
                    .font(.metaLabel)
                    .foregroundColor(.secondary)
                    .padding(.horizontal, Spacing.card)
                    .padding(.vertical, Spacing.m)
            }
            .surfaceCard()
        }
        .frame(maxHeight: .infinity, alignment: .top)
    }
    
    private func formatDuration(_ duration: TimeInterval) -> String {
        let minutes = Int(duration) / 60
        let seconds = Int(duration) % 60
        return String(format: "%d:%02d", minutes, seconds)
    }
}
