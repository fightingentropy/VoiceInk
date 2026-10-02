import SwiftUI

struct ModelCardRowView: View {
    let model: any TranscriptionModel
    let isCurrent: Bool
    var deleteAction: () -> Void
    var setDefaultAction: () -> Void

    var body: some View {
        Group {
            if let cohereModel = model as? LocalCohereTranscribeModel {
                LocalCohereTranscribeModelCardView(
                    model: cohereModel,
                    isCurrent: isCurrent,
                    deleteAction: deleteAction,
                    setDefaultAction: setDefaultAction
                )
            } else if let cloudModel = model as? CloudModel {
                CloudModelCardView(
                    model: cloudModel,
                    isCurrent: isCurrent,
                    setDefaultAction: setDefaultAction
                )
            }
        }
    }
}

func progressDotsWithNumber(value: Double) -> some View {
    HStack(spacing: 4) {
        HStack(spacing: 2) {
            ForEach(0..<5) { index in
                Circle()
                    .fill(index < Int(value / 2) ? MonochromeStyle.primaryText : Color(.quaternaryLabelColor))
                    .frame(width: 6, height: 6)
            }
        }
        Text(String(format: "%.1f", value))
            .font(.system(size: 10, weight: .medium, design: .monospaced))
            .foregroundColor(Color(.secondaryLabelColor))
    }
}
