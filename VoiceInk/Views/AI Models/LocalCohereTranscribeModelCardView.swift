import SwiftUI
import AppKit

struct LocalCohereTranscribeModelCardView: View {
    let model: LocalCohereTranscribeModel
    let isCurrent: Bool
    var deleteAction: () -> Void
    var setDefaultAction: () -> Void

    @ObservedObject private var nativeModelManager = CohereNativeModelManager.shared

    private var availability: CohereNativeModelLocator.Availability {
        nativeModelManager.availability()
    }

    private var downloadState: CohereNativeModelManager.DownloadState {
        nativeModelManager.downloadState()
    }

    private var isDownloaded: Bool {
        nativeModelManager.isModelDownloaded()
    }

    private var isDownloading: Bool {
        downloadState == .downloading
    }

    private var downloadFraction: Double {
        nativeModelManager.downloadProgress[LocalCohereTranscribeConfiguration.nativeModelRepository] ?? 0
    }

    private var downloadButtonLabel: String {
        guard isDownloading else { return "Download" }
        let percent = Int((downloadFraction * 100).rounded())
        return "Downloading \(percent)%"
    }

    private var modelDirectoryURL: URL? {
        switch availability {
        case .appManaged(let url), .externalLocalPath(let url):
            return url
        case .missing:
            return nil
        }
    }

    private var isAppManaged: Bool {
        if case .appManaged = availability {
            return true
        }
        return false
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(alignment: .top, spacing: Spacing.l) {
                VStack(alignment: .leading, spacing: Spacing.s) {
                    headerSection
                    metadataSection
                    descriptionSection
                    ModelMetricsRow(speed: model.speed, accuracy: model.accuracy)
                        .padding(.top, Spacing.xxs)
                }
                .frame(maxWidth: .infinity, alignment: .leading)

                actionSection
            }
            .padding(.horizontal, Spacing.card)
            .padding(.top, Spacing.card)
            .padding(.bottom, isDownloading ? Spacing.m : Spacing.card)

            if isDownloading {
                ProgressView(value: downloadFraction)
                    .progressViewStyle(.linear)
                    .tint(MonochromeStyle.primaryText)
                    .padding(.horizontal, Spacing.card)
                    .padding(.bottom, Spacing.card)
            }

            if let errorMessage = downloadState.errorMessage {
                MonochromeDivider()
                    .padding(.horizontal, Spacing.card)

                Label(errorMessage, systemImage: "exclamationmark.triangle")
                    .font(.rowDetail)
                    .foregroundStyle(MonochromeStyle.secondaryText)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(Spacing.card)
            }
        }
        .surfaceCard(isSelected: isCurrent)
    }

    private var headerSection: some View {
        ModelCardHeader(title: model.displayName) {
            statusBadge
        }
    }

    @ViewBuilder
    private var statusBadge: some View {
        if isCurrent {
            StatusBadge(text: "Default", systemImage: "checkmark", style: .prominent)
        } else if isDownloading {
            StatusBadge(text: "Downloading")
        } else if isDownloaded {
            StatusBadge(text: "Downloaded", style: .positive)
        }
    }

    private var metadataSection: some View {
        HStack(spacing: Spacing.l) {
            ModelMetaLabel(text: model.provider.rawValue, systemImage: "cpu")
            ModelMetaLabel(text: model.language, systemImage: "globe")
            ModelMetaLabel(text: model.size, systemImage: "internaldrive")
        }
    }

    private var descriptionSection: some View {
        ModelDescriptionText(text: model.description)
    }

    private var actionSection: some View {
        HStack(spacing: Spacing.xs) {
            if isCurrent {
                EmptyView()
            } else if isDownloaded {
                Button("Set as Default", action: setDefaultAction)
                    .buttonStyle(.primaryAction(size: .small))
            } else {
                Button {
                    Task {
                        await nativeModelManager.downloadModelIfNeeded()
                    }
                } label: {
                    HStack(spacing: Spacing.xs) {
                        if isDownloading {
                            ProgressView()
                                .controlSize(.mini)
                                .frame(width: 12, height: 12)
                        } else {
                            Image(systemName: "arrow.down")
                        }
                        Text(downloadButtonLabel)
                            .monospacedDigit()
                    }
                }
                .buttonStyle(.primaryAction(size: .small))
                .disabled(isDownloading)
            }

            if modelDirectoryURL != nil {
                ModelOverflowMenu {
                    if isAppManaged {
                        Button(action: deleteAction) {
                            Label("Delete Model", systemImage: "trash")
                        }
                    }

                    if let modelDirectoryURL {
                        Button {
                            NSWorkspace.shared.activateFileViewerSelecting([modelDirectoryURL])
                        } label: {
                            Label("Show in Finder", systemImage: "folder")
                        }
                    }
                }
            }
        }
    }
}
