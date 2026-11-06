import SwiftUI

enum ViewType: String, CaseIterable, Identifiable {
    case transcribeAudio = "Transcribe Audio"
    case models = "Models"
    case permissions = "Permissions"
    case audioInput = "Audio"
    case dictionary = "Dictionary"
    case settings = "Settings"

    var id: String { rawValue }

    var icon: String {
        switch self {
        case .transcribeAudio: return "waveform.badge.plus"
        case .models: return "brain.head.profile"
        case .permissions: return "lock.shield"
        case .audioInput: return "waveform"
        case .dictionary: return "book.closed"
        case .settings: return "gearshape"
        }
    }

    var subtitle: String {
        switch self {
        case .transcribeAudio: return "Transcribe an existing audio or video file"
        case .models: return "Choose and manage transcription models"
        case .permissions: return "Review the access VoiceInk needs"
        case .audioInput: return "Configure microphones and input priority"
        case .dictionary: return "Teach VoiceInk names, phrases, and replacements"
        case .settings: return "Shortcuts, recording behavior, and app preferences"
        }
    }
}

struct ContentView: View {
    @EnvironmentObject private var transcriptionModelManager: TranscriptionModelManager
    @State private var selectedView: ViewType? = .settings

    private let visibleViewTypes: [ViewType] = [
        .models,
        .permissions,
        .audioInput,
        .dictionary,
        .settings
    ]

    private var currentView: ViewType {
        selectedView ?? .settings
    }

    private var appVersion: String? {
        Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String
    }

    var body: some View {
        NavigationSplitView {
            sidebar
                .navigationSplitViewColumnWidth(min: 230, ideal: 244, max: 290)
        } detail: {
            AppPage(
                title: currentView.rawValue,
                subtitle: currentView.subtitle,
                scrolls: currentView != .transcribeAudio
            ) {
                detailView(for: currentView)
            }
            .id(currentView)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(MonochromeStyle.canvas)
        }
        .navigationSplitViewStyle(.balanced)
        .frame(minWidth: 760, minHeight: 540)
        .preferredColorScheme(.dark)
        .onReceive(NotificationCenter.default.publisher(for: .navigateToDestination)) { notification in
            guard let destination = notification.userInfo?["destination"] as? String else {
                return
            }

            switch destination {
            case "Settings":
                selectedView = .settings
            case "Transcribe Audio":
                selectedView = .transcribeAudio
            default:
                break
            }
        }
    }

    private var sidebar: some View {
        VStack(spacing: 0) {
            brandHeader

            List(visibleViewTypes, selection: $selectedView) { viewType in
                let isSelected = selectedView == viewType
                Label {
                    Text(viewType.rawValue)
                } icon: {
                    // An explicit opacity keeps the selected icon a plain color
                    // rather than a vibrant template tint.
                    Image(systemName: viewType.icon)
                        .symbolRenderingMode(.monochrome)
                        .font(.system(size: 16, weight: .medium))
                        .foregroundStyle(
                            isSelected
                                ? MonochromeStyle.primaryText.opacity(0.9)
                                : MonochromeStyle.secondaryText
                        )
                        .frame(width: 24)
                }
                .font(.system(size: 15, weight: isSelected ? .semibold : .medium))
                .foregroundStyle(isSelected ? .primary : .secondary)
                .padding(.vertical, 5)
                .padding(.horizontal, 2)
                .tag(viewType)
                .accessibilityIdentifier("sidebar.\(viewType.id)")
            }
            .listStyle(.sidebar)
            .tint(Color(nsColor: .secondaryLabelColor))
            .scrollContentBackground(.hidden)
            .safeAreaPadding(.horizontal, 8)

            currentModelFooter
        }
        .background(.ultraThinMaterial)
    }

    private var brandHeader: some View {
        HStack(spacing: Spacing.m) {
            Group {
                if let appIcon = NSImage(named: "AppIcon") {
                    Image(nsImage: appIcon)
                        .resizable()
                        .interpolation(.high)
                        .aspectRatio(contentMode: .fit)
                        .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
                } else {
                    Image(systemName: "waveform")
                        .symbolRenderingMode(.hierarchical)
                }
            }
            .frame(width: 38, height: 38)

            VStack(alignment: .leading, spacing: 1) {
                Text("VoiceInk")
                    .font(.system(size: 18, weight: .bold, design: .rounded))

                if let appVersion {
                    Text("Version \(appVersion)")
                        .font(.system(size: 12))
                        .foregroundStyle(.tertiary)
                }
            }

            Spacer(minLength: 0)
        }
        .padding(.horizontal, 20)
        .padding(.top, 16)
        .padding(.bottom, 22)
    }

    /// Glanceable reminder of which model dictation will use; jumps to Models.
    private var currentModelFooter: some View {
        Button {
            selectedView = .models
        } label: {
            HStack(spacing: 10) {
                IconTile(systemName: "waveform", size: 28)

                VStack(alignment: .leading, spacing: 1) {
                    Text("Default model")
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(.secondary)

                    Text(transcriptionModelManager.currentTranscriptionModel?.displayName ?? "None selected")
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(.primary)
                        .lineLimit(1)
                        .truncationMode(.tail)
                }

                Spacer(minLength: 0)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 10)
            .contentShape(Rectangle())
            .surfaceCard(cornerRadius: 14)
        }
        .buttonStyle(.plain)
        .help("Choose the default transcription model")
        .padding(.horizontal, 14)
        .padding(.bottom, 14)
    }

    @ViewBuilder
    private func detailView(for viewType: ViewType) -> some View {
        switch viewType {
        case .models:
            ModelManagementView()
        case .transcribeAudio:
            AudioTranscribeView()
        case .audioInput:
            AudioInputSettingsView()
        case .dictionary:
            DictionarySettingsView()
        case .settings:
            SettingsView()
        case .permissions:
            PermissionsView()
        }
    }
}
