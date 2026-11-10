import SwiftUI
import SwiftData

extension String: @retroactive Identifiable {
    public var id: String { self }
}

enum SortMode: String {
    case originalAsc = "originalAsc"
    case originalDesc = "originalDesc"
    case replacementAsc = "replacementAsc"
    case replacementDesc = "replacementDesc"
}

enum SortColumn {
    case original
    case replacement
}

enum WordReplacementSorting {
    static func sorted(_ items: [WordReplacement], by mode: SortMode) -> [WordReplacement] {
        func order(_ key: KeyPath<WordReplacement, String>, _ result: ComparisonResult) -> [WordReplacement] {
            items.sorted { $0[keyPath: key].localizedCaseInsensitiveCompare($1[keyPath: key]) == result }
        }
        switch mode {
        case .originalAsc: return order(\.originalText, .orderedAscending)
        case .originalDesc: return order(\.originalText, .orderedDescending)
        case .replacementAsc: return order(\.replacementText, .orderedAscending)
        case .replacementDesc: return order(\.replacementText, .orderedDescending)
        }
    }
}

struct WordReplacementView: View {
    @Query private var wordReplacements: [WordReplacement]
    @Environment(\.modelContext) private var modelContext
    @State private var showAlert = false
    @State private var editingReplacement: WordReplacement? = nil
    @State private var alertMessage = ""
    @State private var sortMode: SortMode = .originalAsc
    @State private var originalWord = ""
    @State private var replacementWord = ""
    @State private var showInfoPopover = false

    init() {
        if let savedSort = UserDefaults.standard.string(forKey: "wordReplacementSortMode"),
           let mode = SortMode(rawValue: savedSort) {
            _sortMode = State(initialValue: mode)
        }
    }

    private var sortedReplacements: [WordReplacement] {
        WordReplacementSorting.sorted(wordReplacements, by: sortMode)
    }

    private func toggleSort(for column: SortColumn) {
        switch column {
        case .original:
            sortMode = (sortMode == .originalAsc) ? .originalDesc : .originalAsc
        case .replacement:
            sortMode = (sortMode == .replacementAsc) ? .replacementDesc : .replacementAsc
        }
        UserDefaults.standard.set(sortMode.rawValue, forKey: "wordReplacementSortMode")
    }

    private var shouldShowAddButton: Bool {
        !originalWord.isEmpty || !replacementWord.isEmpty
    }
    
    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            VStack(alignment: .leading, spacing: Spacing.m) {
                HStack(spacing: Spacing.s) {
                    Text("Define word replacements to automatically replace specific words or phrases")
                        .font(.rowDetail)
                        .foregroundColor(.secondary)
                        .fixedSize(horizontal: false, vertical: true)

                    Spacer(minLength: Spacing.s)

                    Button(action: { showInfoPopover.toggle() }) {
                        Label("How it works", systemImage: "questionmark.circle")
                            .labelStyle(.titleAndIcon)
                            .font(.metaLabel)
                            .foregroundStyle(MonochromeStyle.secondaryText)
                    }
                    .buttonStyle(.plain)
                    .fixedSize()
                    .popover(isPresented: $showInfoPopover) {
                        WordReplacementInfoPopover()
                    }
                }

                HStack(spacing: Spacing.s) {
                    TextField("Original text (comma-separated)", text: $originalWord)
                        .appTextField()

                    Image(systemName: "arrow.right")
                        .foregroundColor(.secondary)
                        .font(.system(size: 12, weight: .semibold))
                        .frame(width: 16)

                    TextField("Replacement text", text: $replacementWord)
                        .appTextField()
                        .onSubmit { addReplacement() }

                    if shouldShowAddButton {
                        Button(action: addReplacement) {
                            Label("Add", systemImage: "plus")
                        }
                        .buttonStyle(.primaryAction)
                        .disabled(originalWord.isEmpty || replacementWord.isEmpty)
                        .help("Add word replacement")
                        .transition(.opacity.combined(with: .scale(scale: 0.9)))
                    }
                }
                .animation(.easeInOut(duration: 0.2), value: shouldShowAddButton)
            }
            .padding(Spacing.card)

            MonochromeDivider()

            if wordReplacements.isEmpty {
                VStack(spacing: Spacing.xs) {
                    Image(systemName: "character.book.closed")
                        .font(.system(size: 22, weight: .medium))
                        .foregroundStyle(MonochromeStyle.tertiaryText)
                    Text("No replacements yet")
                        .font(.rowTitleEmphasized)
                        .foregroundStyle(.secondary)
                    Text("Add one above, for example “voice ink” → “VoiceInk”.")
                        .font(.rowDetail)
                        .foregroundStyle(MonochromeStyle.tertiaryText)
                }
                .frame(maxWidth: .infinity)
                .padding(.vertical, 36)
            } else {
                // Sort once per body evaluation, not once per row.
                let rows = sortedReplacements
                VStack(spacing: 0) {
                    HStack(spacing: Spacing.m) {
                        sortHeader("Original", column: .original, isActive: sortMode == .originalAsc || sortMode == .originalDesc, isAscending: sortMode == .originalAsc)
                            .help("Sort by original")

                        Color.clear
                            .frame(width: 16, height: 1)

                        sortHeader("Replacement", column: .replacement, isActive: sortMode == .replacementAsc || sortMode == .replacementDesc, isAscending: sortMode == .replacementAsc)
                            .help("Sort by replacement")
                    }
                    .padding(.horizontal, Spacing.card)
                    .padding(.vertical, 10)
                    .background(MonochromeStyle.insetFill)

                    MonochromeDivider()

                    LazyVStack(spacing: 0) {
                        ForEach(rows) { replacement in
                            ReplacementRow(
                                original: replacement.originalText,
                                replacement: replacement.replacementText,
                                onDelete: { removeReplacement(replacement) },
                                onEdit: { editingReplacement = replacement }
                            )

                            if replacement.id != rows.last?.id {
                                MonochromeDivider()
                                    .padding(.horizontal, Spacing.card)
                            }
                        }
                    }
                }
            }
        }
        .sheet(item: $editingReplacement) { replacement in
            EditReplacementSheet(replacement: replacement, modelContext: modelContext)
        }
        .alert("Word Replacement", isPresented: $showAlert) {
            Button("OK", role: .cancel) {}
        } message: {
            Text(alertMessage)
        }
    }

    private func sortHeader(_ title: String, column: SortColumn, isActive: Bool, isAscending: Bool) -> some View {
        Button(action: { toggleSort(for: column) }) {
            HStack(spacing: Spacing.xxs) {
                Text(title)
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundColor(isActive ? .primary : .secondary)

                if isActive {
                    Image(systemName: isAscending ? "chevron.up" : "chevron.down")
                        .font(.system(size: 9, weight: .bold))
                        .foregroundColor(.secondary)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }

    private func addReplacement() {
        let original = originalWord.trimmingCharacters(in: .whitespacesAndNewlines)
        let replacement = replacementWord.trimmingCharacters(in: .whitespacesAndNewlines)

        let tokens = original
            .split(separator: ",")
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        guard !tokens.isEmpty && !replacement.isEmpty else { return }

        // Check for duplicates
        let newTokensPairs = tokens.map { (original: $0, lowercased: $0.lowercased()) }

        for existingReplacement in wordReplacements {
            let existingTokens = existingReplacement.originalText
                .split(separator: ",")
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() }
                .filter { !$0.isEmpty }

            for tokenPair in newTokensPairs {
                if existingTokens.contains(tokenPair.lowercased) {
                    alertMessage = "'\(tokenPair.original)' already exists in word replacements"
                    showAlert = true
                    return
                }
            }
        }

        // Add new replacement
        let newReplacement = WordReplacement(originalText: original, replacementText: replacement)
        modelContext.insert(newReplacement)

        do {
            try modelContext.save()
            originalWord = ""
            replacementWord = ""
        } catch {
            // Rollback the insert to maintain UI consistency
            modelContext.delete(newReplacement)
            alertMessage = "Failed to add replacement: \(error.localizedDescription)"
            showAlert = true
        }
    }

    private func removeReplacement(_ replacement: WordReplacement) {
        modelContext.delete(replacement)

        do {
            try modelContext.save()
        } catch {
            // Rollback the delete to restore UI consistency
            modelContext.rollback()
            alertMessage = "Failed to remove replacement: \(error.localizedDescription)"
            showAlert = true
        }
    }
}

struct WordReplacementInfoPopover: View {
    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("How to use Word Replacements")
                .font(.headline)

            VStack(alignment: .leading, spacing: 8) {
                Text("Separate multiple originals with commas:")
                    .font(.subheadline)
                    .foregroundColor(.secondary)

                Text("Voicing, Voice ink, Voiceing")
                    .font(.callout)
                    .padding(8)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(MonochromeStyle.fieldFill, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
            }

            Divider()

            Text("Examples")
                .font(.subheadline)
                .foregroundColor(.secondary)

            VStack(spacing: 12) {
                HStack(spacing: 8) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text("Original:")
                            .font(.caption)
                            .foregroundColor(.secondary)
                        Text("my website link")
                            .font(.callout)
                    }

                    Image(systemName: "arrow.right")
                        .font(.caption)
                        .foregroundColor(.secondary)

                    VStack(alignment: .leading, spacing: 4) {
                        Text("Replacement:")
                            .font(.caption)
                            .foregroundColor(.secondary)
                        Text("https://github.com/fightingentropy/VoiceInk")
                            .font(.callout)
                    }
                }
                .padding(10)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(MonochromeStyle.fieldFill, in: RoundedRectangle(cornerRadius: 8, style: .continuous))

                HStack(spacing: 8) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text("Original:")
                            .font(.caption)
                            .foregroundColor(.secondary)
                        Text("Voicing, Voice ink")
                            .font(.callout)
                    }

                    Image(systemName: "arrow.right")
                        .font(.caption)
                        .foregroundColor(.secondary)

                    VStack(alignment: .leading, spacing: 4) {
                        Text("Replacement:")
                            .font(.caption)
                            .foregroundColor(.secondary)
                        Text("VoiceInk")
                            .font(.callout)
                    }
                }
                .padding(10)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(MonochromeStyle.fieldFill, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
            }
        }
        .padding(20)
        .frame(width: 400)
    }
}

struct ReplacementRow: View {
    let original: String
    let replacement: String
    let onDelete: () -> Void
    let onEdit: () -> Void
    @State private var isHovered = false

    var body: some View {
        HStack(spacing: Spacing.m) {
            Text(original)
                .font(.rowTitle)
                .lineLimit(2)
                .frame(maxWidth: .infinity, alignment: .leading)

            Image(systemName: "arrow.right")
                .foregroundColor(MonochromeStyle.tertiaryText)
                .font(.system(size: 11, weight: .semibold))
                .frame(width: 16)

            HStack(spacing: Spacing.s) {
                Text(replacement)
                    .font(.rowTitle)
                    .lineLimit(2)
                    .frame(maxWidth: .infinity, alignment: .leading)

                HStack(spacing: 2) {
                    Button(action: onEdit) {
                        Image(systemName: "pencil")
                    }
                    .help("Edit replacement")

                    Button(action: onDelete) {
                        Image(systemName: "xmark")
                    }
                    .help("Remove replacement")
                }
                .buttonStyle(MonochromeIconButtonStyle())
                .opacity(isHovered ? 1 : 0.55)
            }
            .frame(maxWidth: .infinity)
        }
        .padding(.horizontal, Spacing.card)
        .padding(.vertical, 10)
        .frame(minHeight: 48)
        .background(isHovered ? MonochromeStyle.insetFill : Color.clear)
        .onHover { hover in
            withAnimation(.easeInOut(duration: 0.12)) {
                isHovered = hover
            }
        }
    }
}
