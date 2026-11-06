import SwiftUI

struct DiagnosticsSettingsView: View {
    @State private var isExportingLogs = false
    @State private var exportedLogURL: URL?
    @State private var showLogExportError = false
    @State private var logExportError: String = ""
    @State private var isSystemInfoCopied = false

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            SettingsSubRow(title: "Diagnostic logs") {
                HStack(spacing: Spacing.s) {
                    if isExportingLogs {
                        ProgressView()
                            .controlSize(.small)
                    }

                    if let url = exportedLogURL {
                        Image(systemName: "checkmark.circle.fill")
                            .foregroundStyle(MonochromeStyle.primaryText)

                        Button("Show in Finder") {
                            NSWorkspace.shared.activateFileViewerSelecting([url])
                        }
                    }

                    Button("Export") {
                        exportDiagnosticLogs()
                    }
                    .disabled(isExportingLogs)
                }
                .buttonStyle(.secondaryAction(size: .small))
            }
            .alert("Export Failed", isPresented: $showLogExportError) {
                Button("OK", role: .cancel) { }
            } message: {
                Text(logExportError)
            }

            MonochromeDivider()

            SettingsSubRow(title: "System info") {
                Button {
                    copySystemInfo()
                } label: {
                    if isSystemInfoCopied {
                        Label("Copied", systemImage: "checkmark")
                    } else {
                        Text("Copy")
                    }
                }
                .buttonStyle(.secondaryAction(size: .small))
            }
        }
    }

    private func copySystemInfo() {
        SystemInfoService.shared.copySystemInfoToClipboard()
        isSystemInfoCopied = true

        DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) {
            isSystemInfoCopied = false
        }
    }

    private func exportDiagnosticLogs() {
        isExportingLogs = true
        exportedLogURL = nil

        Task {
            do {
                let url = try await LogExporter.shared.exportLogs()
                await MainActor.run {
                    exportedLogURL = url
                    isExportingLogs = false
                }
            } catch {
                await MainActor.run {
                    logExportError = error.localizedDescription
                    showLogExportError = true
                    isExportingLogs = false
                }
            }
        }
    }
}
