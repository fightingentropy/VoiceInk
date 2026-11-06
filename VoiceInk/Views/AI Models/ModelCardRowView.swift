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

// MARK: - Shared model card pieces

struct ModelCardHeader<Badge: View>: View {
    let title: String
    @ViewBuilder var badge: () -> Badge

    var body: some View {
        HStack(alignment: .center, spacing: Spacing.s) {
            Text(title)
                .font(.cardTitle)
                .foregroundStyle(MonochromeStyle.primaryText)
                .lineLimit(1)
                .truncationMode(.tail)

            badge()

            Spacer(minLength: 0)
        }
    }
}

struct ModelMetaLabel: View {
    let text: String
    let systemImage: String

    var body: some View {
        Label {
            Text(text)
        } icon: {
            Image(systemName: systemImage)
                .font(.system(size: 11, weight: .medium))
        }
        .font(.metaLabel)
        .foregroundStyle(MonochromeStyle.secondaryText)
        .labelStyle(.titleAndIcon)
        .lineLimit(1)
        .fixedSize()
    }
}

struct ModelDescriptionText: View {
    let text: String

    var body: some View {
        Text(text)
            .font(.rowDetail)
            .foregroundStyle(MonochromeStyle.secondaryText)
            .lineLimit(3)
            .lineSpacing(2)
            .fixedSize(horizontal: false, vertical: true)
    }
}

/// Speed / accuracy shown as a five-segment meter plus the score out of 10.
struct ModelMetric: View {
    let label: String
    /// Score on a 0–10 scale.
    let value: Double

    var body: some View {
        HStack(spacing: Spacing.s) {
            Text(label)
                .font(.metaLabel)
                .foregroundStyle(MonochromeStyle.secondaryText)

            HStack(spacing: 3) {
                ForEach(0..<5, id: \.self) { index in
                    Capsule()
                        .fill(index < Int(value / 2) ? MonochromeStyle.primaryText.opacity(0.9) : Color.primary.opacity(0.14))
                        .frame(width: 14, height: 5)
                }
            }

            Text(String(format: "%.1f", value))
                .font(.system(size: 12.5, weight: .semibold).monospacedDigit())
                .foregroundStyle(MonochromeStyle.primaryText.opacity(0.85))
        }
        .fixedSize()
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("\(label) \(String(format: "%.1f", value)) out of 10")
    }
}

struct ModelMetricsRow: View {
    let speed: Double
    let accuracy: Double

    var body: some View {
        HStack(spacing: Spacing.xl) {
            ModelMetric(label: "Speed", value: speed * 10)
            ModelMetric(label: "Accuracy", value: accuracy * 10)
        }
    }
}

struct ModelOverflowMenu<MenuContent: View>: View {
    @ViewBuilder var content: () -> MenuContent

    var body: some View {
        Menu {
            content()
        } label: {
            Image(systemName: "ellipsis")
                .font(.system(size: 13, weight: .semibold))
                .foregroundStyle(MonochromeStyle.secondaryText)
                .frame(width: 28, height: 28)
                .contentShape(Rectangle())
        }
        .menuStyle(.borderlessButton)
        .menuIndicator(.hidden)
        .fixedSize()
        .help("More")
    }
}
