import SwiftUI
import SwiftData

// Edit existing word replacement entry
struct EditReplacementSheet: View {
    let replacement: WordReplacement
    let modelContext: ModelContext

    @Environment(\.dismiss) private var dismiss

    @State private var originalWord: String
    @State private var replacementWord: String
    @State private var showAlert = false
    @State private var alertMessage = ""

    // MARK: – Initialiser
    init(replacement: WordReplacement, modelContext: ModelContext) {
        self.replacement = replacement
        self.modelContext = modelContext
        _originalWord = State(initialValue: replacement.originalText)
        _replacementWord = State(initialValue: replacement.replacementText)
    }

    var body: some View {
        VStack(spacing: 0) {
            header
            MonochromeDivider()
            formContent
        }
        .frame(width: 480, height: 460)
        .background(MonochromeStyle.canvas)
        .alert("Word Replacement", isPresented: $showAlert) {
            Button("OK", role: .cancel) {}
        } message: {
            Text(alertMessage)
        }
    }

    // MARK: – Subviews
    private var header: some View {
        HStack {
            Button("Cancel", role: .cancel) { dismiss() }
                .buttonStyle(.secondaryAction(size: .small))
                .keyboardShortcut(.escape, modifiers: [])

            Spacer()

            Text("Edit Word Replacement")
                .font(.rowTitleEmphasized)

            Spacer()

            Button("Save") { saveChanges() }
                .buttonStyle(.primaryAction(size: .small))
                .disabled(originalWord.isEmpty || replacementWord.isEmpty)
                .keyboardShortcut(.return, modifiers: [])
        }
        .padding(.horizontal, Spacing.xl)
        .padding(.vertical, 14)
    }

    private var formContent: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: Spacing.xl) {
                descriptionSection
                inputSection
            }
            .padding(Spacing.xl)
        }
    }

    private var descriptionSection: some View {
        Text("Update the word or phrase that should be automatically replaced.")
            .font(.rowDetail)
            .foregroundColor(.secondary)
            .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var inputSection: some View {
        VStack(alignment: .leading, spacing: Spacing.xl) {
            // Original Text Field
            VStack(alignment: .leading, spacing: Spacing.s) {
                fieldLabel("Original Text")
                TextField("Enter word or phrase to replace (use commas for multiple)", text: $originalWord)
                    .appTextField()
            }

            // Replacement Text Field
            VStack(alignment: .leading, spacing: Spacing.s) {
                fieldLabel("Replacement Text")
                TextEditor(text: $replacementWord)
                    .font(.rowTitle)
                    .scrollContentBackground(.hidden)
                    .frame(height: 120)
                    .padding(Spacing.s)
                    .background(
                        MonochromeStyle.fieldFill,
                        in: RoundedRectangle(cornerRadius: Radius.control, style: .continuous)
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: Radius.control, style: .continuous)
                            .strokeBorder(MonochromeStyle.hairline, lineWidth: 0.75)
                    )
            }
        }
    }

    private func fieldLabel(_ title: String) -> some View {
        HStack(spacing: Spacing.s) {
            Text(title)
                .font(.rowTitleEmphasized)
            Text("Required")
                .font(.metaLabel)
                .foregroundColor(.secondary)
        }
    }

    // MARK: – Actions
    private func saveChanges() {
        let newOriginal = originalWord.trimmingCharacters(in: .whitespacesAndNewlines)
        let newReplacement = replacementWord
        let tokens = newOriginal
            .split(separator: ",")
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        guard !tokens.isEmpty, !newReplacement.isEmpty else { return }

        // Check for duplicates (excluding current replacement)
        let newTokensPairs = tokens.map { (original: $0, lowercased: $0.lowercased()) }

        let descriptor = FetchDescriptor<WordReplacement>()
        if let allReplacements = try? modelContext.fetch(descriptor) {
            for existingReplacement in allReplacements {
                // Skip checking against itself
                if existingReplacement.id == replacement.id {
                    continue
                }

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
        }

        // Update the replacement
        replacement.originalText = newOriginal
        replacement.replacementText = newReplacement

        do {
            try modelContext.save()
            dismiss()
        } catch {
            alertMessage = "Failed to save changes: \(error.localizedDescription)"
            showAlert = true
        }
    }
}