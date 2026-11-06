import SwiftUI

struct ModelSettingsView: View {
    @ObservedObject var whisperPrompt: WhisperPrompt
    @AppStorage("SelectedLanguage") private var selectedLanguage: String = "en"
    @AppStorage("IsTextFormattingEnabled") private var isTextFormattingEnabled = true
    @AppStorage("AppendTrailingSpace") private var appendTrailingSpace = true
    @AppStorage("PrewarmModelOnWake") private var prewarmModelOnWake = false
    @AppStorage("ConvertSpokenPunctuation") private var convertSpokenPunctuation = true
    @AppStorage("ConvertLiteralDictationTokens") private var convertLiteralDictationTokens = true
    @AppStorage("LocalModelWarmRetentionSeconds") private var localModelWarmRetention = LocalModelWarmRetention.fiveMinutes.rawValue
    @State private var customPrompt: String = ""
    @State private var isEditing: Bool = false
    
    var body: some View {
        VStack(alignment: .leading, spacing: Spacing.xxl) {
            outputFormatSection
            pastingSection
            localModelSection
            dictationCommandsSection

            SettingsSection("Filler words") {
                FillerWordsSettingsView()
            }
        }
        // Reset the editor when language changes
        .onChange(of: selectedLanguage) { oldValue, newValue in
            if isEditing {
                customPrompt = whisperPrompt.getLanguagePrompt(for: selectedLanguage)
            }
        }
    }

    private var outputFormatSection: some View {
        SettingsSection(
            title: "Output format",
            subtitle: "An example of how you want transcripts to look",
            accessory: {
                HStack(spacing: Spacing.xs) {
                    InfoTip(
                        "Unlike GPT, Voice Models(whisper) follows the style of your prompt rather than instructions. Use examples of your desired output format instead of commands.",
                        learnMoreURL: "https://cookbook.openai.com/examples/whisper_prompting_guide#comparison-with-gpt-prompting"
                    )

                    if isEditing {
                        Button("Save") {
                            whisperPrompt.setCustomPrompt(customPrompt, for: selectedLanguage)
                            isEditing = false
                        }
                        .buttonStyle(.primaryAction(size: .small))
                    } else {
                        Button("Edit") {
                            customPrompt = whisperPrompt.getLanguagePrompt(for: selectedLanguage)
                            isEditing = true
                        }
                        .buttonStyle(.secondaryAction(size: .small))
                    }
                }
            }
        ) {
            Group {
                if isEditing {
                    TextEditor(text: $customPrompt)
                        .font(.system(size: 14))
                        .scrollContentBackground(.hidden)
                        .padding(Spacing.s)
                        .frame(height: 110)
                        .background(
                            RoundedRectangle(cornerRadius: 12, style: .continuous)
                                .fill(MonochromeStyle.fieldFill)
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 12, style: .continuous)
                                .strokeBorder(Color.primary.opacity(0.35), lineWidth: 1)
                        )
                } else {
                    HStack(alignment: .firstTextBaseline, spacing: 14) {
                        Image(systemName: "quote.opening")
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(MonochromeStyle.tertiaryText)
                            .frame(width: IconTile.defaultSize)

                        Text(whisperPrompt.getLanguagePrompt(for: selectedLanguage))
                            .font(.system(size: 15))
                            .foregroundStyle(MonochromeStyle.primaryText.opacity(0.85))
                            .lineSpacing(3)
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                }
            }
            .padding(.vertical, Spacing.l)
        }
    }

    private var pastingSection: some View {
        SettingsSection("Pasting") {
            SettingsToggleRow(
                icon: "space",
                title: "Add space after paste",
                subtitle: "Leaves a trailing space so you can keep dictating",
                isOn: $appendTrailingSpace
            )

            MonochromeDivider(inset: Spacing.iconRowInset)

            SettingsToggleRow(
                icon: "text.alignleft",
                title: "Automatic text formatting",
                subtitle: "Apply intelligent text formatting to break large block of text into paragraphs.",
                isOn: $isTextFormattingEnabled
            )
        }
    }

    private var localModelSection: some View {
        SettingsSection("Local model") {
            SettingsToggleRow(
                icon: "flame",
                title: "Prewarm model on launch and wake",
                subtitle: "Runs a silent local transcription on app launch and wake so the current local model is ready sooner.",
                isOn: $prewarmModelOnWake
            )

            MonochromeDivider(inset: Spacing.iconRowInset)

            SettingsRow(
                icon: "timer",
                title: "Keep local model warm for",
                subtitle: "The timer resets after each successful local transcription or prewarm."
            ) {
                Picker("Keep local model warm for", selection: $localModelWarmRetention) {
                    ForEach(LocalModelWarmRetention.allCases) { retention in
                        Text(retention.displayName).tag(retention.rawValue)
                    }
                }
                .labelsHidden()
                .pickerStyle(.menu)
                .fixedSize()
            }
        }
    }

    private var dictationCommandsSection: some View {
        SettingsSection("Spoken commands") {
            SettingsToggleRow(
                icon: "textformat.abc",
                title: "Convert spoken punctuation",
                subtitle: "Turn spoken phrases like 'comma', 'question mark' or 'open paren' into , ? ( symbols.",
                isOn: $convertSpokenPunctuation
            )

            MonochromeDivider(inset: Spacing.iconRowInset)

            SettingsToggleRow(
                icon: "at",
                title: "Convert slash commands and mentions",
                subtitle: "Turn spoken 'slash command' and 'tag name' phrases into literal /command and @name tokens.",
                isOn: $convertLiteralDictationTokens
            )
        }
    }
}
