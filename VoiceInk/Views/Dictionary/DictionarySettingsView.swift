import SwiftUI
import SwiftData

struct DictionarySettingsView: View {
    @Environment(\.modelContext) private var modelContext

    var body: some View {
        VStack(alignment: .leading, spacing: Spacing.m) {
            SectionHeader(title: "Word replacements") {
                HStack(spacing: Spacing.s) {
                    Button(action: {
                        DictionaryImportExportService.shared.importDictionary(into: modelContext)
                    }) {
                        Label("Import", systemImage: "square.and.arrow.down")
                    }
                    .help("Import word replacements")

                    Button(action: {
                        DictionaryImportExportService.shared.exportDictionary(from: modelContext)
                    }) {
                        Label("Export", systemImage: "square.and.arrow.up")
                    }
                    .help("Export word replacements")
                }
                .buttonStyle(.secondaryAction(size: .small))
            }

            WordReplacementView()
                .surfaceCard()
        }
    }
}
