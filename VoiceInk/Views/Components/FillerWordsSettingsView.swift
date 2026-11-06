import SwiftUI

struct FillerWordChip: View {
    let word: String
    let onDelete: () -> Void
    @State private var isHovered = false

    var body: some View {
        HStack(spacing: Spacing.xs) {
            Text(word)
                .font(.system(size: 13))
                .foregroundColor(.primary)

            Button(action: onDelete) {
                Image(systemName: "xmark")
                    .font(.system(size: 9, weight: .bold))
                    .foregroundStyle(isHovered ? MonochromeStyle.primaryText : MonochromeStyle.secondaryText)
                    .frame(width: 16, height: 16)
                    .background(Circle().fill(isHovered ? MonochromeStyle.selectedFill : Color.clear))
            }
            .buttonStyle(.plain)
            .help("Remove “\(word)”")
            .onHover { hover in
                withAnimation(.easeInOut(duration: 0.15)) {
                    isHovered = hover
                }
            }
        }
        .padding(.leading, 11)
        .padding(.trailing, 5)
        .padding(.vertical, 5)
        .background(Capsule().fill(MonochromeStyle.raisedFill))
        .overlay(Capsule().strokeBorder(MonochromeStyle.hairline, lineWidth: 0.75))
    }
}

struct FillerWordsSettingsView: View {
    @AppStorage("RemoveFillerWords") private var removeFillerWords = true
    @StateObject private var fillerWordManager = FillerWordManager.shared
    @State private var newWord = ""
    @State private var showDuplicateAlert = false

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            SettingsToggleRow(
                icon: "text.badge.minus",
                title: "Remove filler words",
                subtitle: "Automatically remove filler words like 'uh', 'um', 'hmm' from transcriptions.",
                isOn: $removeFillerWords
            )

            if removeFillerWords {
                VStack(alignment: .leading, spacing: Spacing.m) {
                    MonochromeDivider()

                    HStack(spacing: Spacing.s) {
                        TextField("Add filler word", text: $newWord)
                            .appTextField()
                            .onSubmit { addWord() }

                        Button(action: addWord) {
                            Label("Add", systemImage: "plus")
                        }
                        .buttonStyle(.secondaryAction)
                        .help("Add filler word")
                        .disabled(newWord.trimmingCharacters(in: .whitespaces).isEmpty)
                    }
                    .padding(.top, Spacing.xxs)

                    if !fillerWordManager.fillerWords.isEmpty {
                        FlowLayout(spacing: Spacing.s) {
                            ForEach(fillerWordManager.fillerWords, id: \.self) { word in
                                FillerWordChip(word: word) {
                                    withAnimation(.easeInOut(duration: 0.2)) {
                                        fillerWordManager.removeWord(word)
                                    }
                                }
                            }
                        }
                    }
                }
                .padding(.leading, Spacing.iconRowInset)
                .padding(.bottom, Spacing.l)
            }
        }
        .alert("Duplicate Word", isPresented: $showDuplicateAlert) {
            Button("OK", role: .cancel) {}
        } message: {
            Text("This filler word is already in the list.")
        }
    }

    private func addWord() {
        let trimmed = newWord.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }

        if fillerWordManager.addWord(trimmed) {
            newWord = ""
        } else {
            showDuplicateAlert = true
        }
    }
}
