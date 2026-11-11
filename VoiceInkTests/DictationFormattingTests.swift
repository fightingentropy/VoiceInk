// Ported from FluidVoice (https://github.com/altic-dev/FluidVoice), GPL-3.0.
// Unit tests over SpokenPunctuationFormatter and DictationLiteralFormatter,
// mirroring FluidVoice's DictationE2ETests expectations.

import Foundation
import Testing
@testable import VoiceInk

struct DictationFormattingTests {

    // MARK: - Spoken punctuation

    @Test func spokenPunctuationConvertsCommonPhrases() {
        #expect(
            SpokenPunctuationFormatter.apply(
                "Hello comma world question mark open paren yes close paren quote done quote"
            ) == "Hello, world? (yes) \"done\""
        )
    }

    @Test func spokenPunctuationLeavesOrdinaryUsesOfAmbiguousWords() {
        #expect(
            SpokenPunctuationFormatter.apply("What is the grace period?") == "What is the grace period?"
        )
        #expect(
            SpokenPunctuationFormatter.apply("Add a dash of salt") == "Add a dash of salt"
        )
        #expect(
            SpokenPunctuationFormatter.apply("That quote is from a book") == "That quote is from a book"
        )
        #expect(
            SpokenPunctuationFormatter.apply("The colon is part of the bowel") == "The colon is part of the bowel"
        )
        #expect(
            SpokenPunctuationFormatter.apply("It is a long time period of rest") == "It is a long time period of rest"
        )
    }

    @Test func spokenPunctuationStillConvertsSentenceEndingPeriod() {
        #expect(SpokenPunctuationFormatter.apply("I am done period") == "I am done.")
        #expect(SpokenPunctuationFormatter.apply("note colon call him") == "note: call him")
    }

    @Test func spokenPunctuationConvertsAfterPronounsAndSentenceFinalWords() {
        #expect(SpokenPunctuationFormatter.apply("call her period") == "call her.")
        #expect(SpokenPunctuationFormatter.apply("keep it short period") == "keep it short.")
        #expect(SpokenPunctuationFormatter.apply("talk to you next time period") == "talk to you next time.")
    }

    @Test func spokenPunctuationLeavesCompoundNounsAndDeterminerQuotes() {
        #expect(
            SpokenPunctuationFormatter.apply("The notice period is thirty days") == "The notice period is thirty days"
        )
        #expect(
            SpokenPunctuationFormatter.apply("During that time period was quiet") == "During that time period was quiet"
        )
        #expect(SpokenPunctuationFormatter.apply("A short period") == "A short period")
        #expect(SpokenPunctuationFormatter.apply("her quote is famous") == "her quote is famous")
        #expect(SpokenPunctuationFormatter.apply("his quote was long") == "his quote was long")
        #expect(SpokenPunctuationFormatter.apply("there is no quote here") == "there is no quote here")
        #expect(SpokenPunctuationFormatter.apply("some quote works") == "some quote works")
        #expect(SpokenPunctuationFormatter.apply("keep it short period") == "keep it short.")
    }

    @Test func spokenPunctuationConvertsAfterSentenceFinalWordWithPreposition() {
        #expect(SpokenPunctuationFormatter.apply("we ran out of time period") == "we ran out of time.")
    }

    @Test func spokenPunctuationConvertsBeforeSentenceStartingContinuationWords() {
        #expect(SpokenPunctuationFormatter.apply("call her period for tomorrow") == "call her. for tomorrow")
        #expect(
            SpokenPunctuationFormatter.apply("keep it short period will you send it")
                == "keep it short. will you send it"
        )
    }

    @Test func spokenPunctuationConvertsAfterPossessiveLedSentenceFinalPhrases() {
        #expect(SpokenPunctuationFormatter.apply("thanks for your time period") == "thanks for your time.")
        #expect(SpokenPunctuationFormatter.apply("we ran out of time period") == "we ran out of time.")
    }

    @Test func spokenQuoteConvertsBeforeOf() {
        #expect(
            SpokenPunctuationFormatter.apply("he said quote of course unquote") == "he said \"of course unquote"
        )
    }

    @Test func wordReplacementMatchesEntriesStartingOrEndingWithSymbols() {
        #expect(WordReplacementService.replacing("c++", with: "C++", in: "I write c++ daily") == "I write C++ daily")
        #expect(WordReplacementService.replacing("c++", with: "C++", in: "I write c++") == "I write C++")
        #expect(WordReplacementService.replacing(".net", with: ".NET", in: "use .net now") == "use .NET now")
        #expect(WordReplacementService.replacing("@handle", with: "@Handle", in: "ping @handle today") == "ping @Handle today")
    }

    @Test func wordReplacementKeepsWholeWordBoundaries() {
        #expect(WordReplacementService.replacing("cat", with: "dog", in: "cat concatenate cat.") == "dog concatenate dog.")
        #expect(WordReplacementService.replacing("@handle", with: "X", in: "mail a@handle") == "mail a@handle")
        #expect(WordReplacementService.replacing("c++", with: "C++", in: "abc++") == "abc++")
    }

    @Test func spokenPunctuationConvertsCodeAndContactPunctuation() {
        #expect(
            SpokenPunctuationFormatter.apply(
                "email at the rate example dot com slash help underscore me"
            ) == "email@example.com/help_me"
        )
        #expect(
            SpokenPunctuationFormatter.apply(
                "email at sign example dot com",
                frontmostAppContext: "com.openai.codex"
            ) == "email@example.com"
        )
        #expect(
            SpokenPunctuationFormatter.apply(
                "email at sign example dot com",
                frontmostAppContext: "Cursor com.todesktop.230313mzl4w4u92"
            ) == "email@example.com"
        )
        #expect(
            SpokenPunctuationFormatter.apply("email at sign example") == "email at sign example"
        )
        #expect(
            SpokenPunctuationFormatter.apply("x hyphen ray costs 50 percent") == "x-ray costs 50%"
        )
        #expect(
            SpokenPunctuationFormatter.apply("a plus b equals c") == "a + b = c"
        )
        #expect(
            SpokenPunctuationFormatter.apply("plus I need the normal word") == "plus I need the normal word"
        )
    }

    @Test func spokenPunctuationKeepsUngatedSingleWordsInProse() {
        #expect(
            SpokenPunctuationFormatter.apply("growing at the rate of 5 percent per year")
                == "growing at the rate of 5% per year"
        )
        #expect(
            SpokenPunctuationFormatter.apply("a million dollar idea") == "a million dollar idea"
        )
        #expect(
            SpokenPunctuationFormatter.apply("the door shut with a bang") == "the door shut with a bang"
        )
        #expect(
            SpokenPunctuationFormatter.apply("a large percent of users") == "a large percent of users"
        )
        #expect(
            SpokenPunctuationFormatter.apply("hash browns and a water pipe")
                == "hash browns and a water pipe"
        )
        #expect(
            SpokenPunctuationFormatter.apply("dollar 50 off") == "$50 off"
        )
    }

    @Test func spokenPunctuationGatesAtSignOnAppContext() {
        #expect(
            SpokenPunctuationFormatter.apply(
                "email at sign example dot com",
                frontmostAppContext: "com.apple.Notes"
            ) == "email at sign example.com"
        )
        #expect(
            SpokenPunctuationFormatter.apply(
                "email at sign example dot com",
                frontmostAppContext: nil
            ) == "email at sign example.com"
        )
    }

    @Test func spokenPunctuationKeepsBareDotInProse() {
        #expect(
            SpokenPunctuationFormatter.apply("the polka dot dress") == "the polka dot dress"
        )
        #expect(
            SpokenPunctuationFormatter.apply("example dot com") == "example.com"
        )
        #expect(
            SpokenPunctuationFormatter.apply("version 1 dot 2") == "version 1.2"
        )
    }

    @Test func spokenPunctuationPreservesSlashCommandSpacing() {
        let text = SpokenPunctuationFormatter.apply("Run slash status and open src slash services")
        #expect(text == "Run slash status and open src/services")
        #expect(
            DictationLiteralFormatter.applySlashCommandFormatting(text) == "Run /status and open src/services"
        )
    }

    @Test func spokenPunctuationCleansGeneratedCommaNoise() {
        #expect(
            SpokenPunctuationFormatter.apply("hyphen comma hyphen comma hyphen") == "---"
        )
        #expect(
            SpokenPunctuationFormatter.apply("50 comma percent") == "50%"
        )
        #expect(
            SpokenPunctuationFormatter.apply("open bracket comma close bracket") == "[]"
        )
        #expect(
            SpokenPunctuationFormatter.apply("open paren comma close paren") == "()"
        )
        #expect(
            SpokenPunctuationFormatter.apply("question mark comma exclamation mark") == "?!"
        )
    }

    @Test func spokenPunctuationPreservesExistingCommasNearSymbols() {
        #expect(
            SpokenPunctuationFormatter.apply("Thanks, @Sam") == "Thanks, @Sam"
        )
        #expect(
            SpokenPunctuationFormatter.apply("Use C++, now") == "Use C++, now"
        )
        #expect(
            SpokenPunctuationFormatter.apply("-,-,-") == "-,-,-"
        )
        #expect(
            SpokenPunctuationFormatter.apply("50, %") == "50, %"
        )
    }

    // MARK: - Slash commands

    @Test func slashCommandFormattingNormalizesSpokenAndLiteralCommands() {
        #expect(
            DictationLiteralFormatter.applySlashCommandFormatting("Run slash status and then / model.")
                == "Run /status and then /model."
        )
        #expect(
            DictationLiteralFormatter.applySlashCommandFormatting("Type forward slash fix-ci.")
                == "Type /fix-ci."
        )
        #expect(
            DictationLiteralFormatter.applySlashCommandFormatting("slash compact") == "/compact"
        )
    }

    @Test func slashCommandFormattingLeavesNonCommandSlashUsageAlone() {
        let text = "Use 1/2 and and/or. Open src slash services. Go to https slash slash example dot com. Slash and burn."

        #expect(DictationLiteralFormatter.applySlashCommandFormatting(text) == text)
    }

    // MARK: - Mentions

    @Test func mentionFormattingExplicitPhrasesWorkWithoutAppContext() {
        #expect(
            DictationLiteralFormatter.applyMentionFormatting("tag Paul") == "@Paul"
        )
        #expect(
            DictationLiteralFormatter.applyMentionFormatting("mention Paul Heinz, please") == "@Paul Heinz, please"
        )
        #expect(
            DictationLiteralFormatter.applyMentionFormatting("at sign maxgaav") == "@maxgaav"
        )
        #expect(
            DictationLiteralFormatter.applyMentionFormatting("at the rate Sarah") == "@Sarah"
        )
        #expect(
            DictationLiteralFormatter.applyMentionFormatting("mention Paul please") == "@Paul please"
        )
        #expect(
            DictationLiteralFormatter.applyMentionFormatting("tag Paul tomorrow") == "@Paul tomorrow"
        )
    }

    @Test func mentionFormattingRelaxedAtNameRequiresMentionAppContext() {
        #expect(
            DictationLiteralFormatter.applyMentionFormatting(
                "at Paul can you check this",
                frontmostAppContext: "com.tinyspeck.slackmacgap"
            ) == "@Paul can you check this"
        )
        #expect(
            DictationLiteralFormatter.applyMentionFormatting(
                "hey at Paul Heinz can you check this",
                frontmostAppContext: "com.hnc.Discord"
            ) == "hey @Paul Heinz can you check this"
        )
        #expect(
            DictationLiteralFormatter.applyMentionFormatting(
                "at Paul can you check this",
                frontmostAppContext: "com.apple.Notes"
            ) == "at Paul can you check this"
        )
    }

    @Test func mentionFormattingLeavesProseAlone() {
        let text = "I am at the store. Meet me at lunch. I am at Paul. Look at Paul's message."

        #expect(
            DictationLiteralFormatter.applyMentionFormatting(
                text,
                frontmostAppContext: "com.tinyspeck.slackmacgap"
            ) == text
        )
    }

    @Test func mentionFormattingLeavesTagAndMentionProseAlone() {
        for text in [
            "Did I mention Berlin is lovely",
            "The price tag was too high",
            "mention me in the thread",
            "tag along with us",
            "I will tag you later",
        ] {
            #expect(DictationLiteralFormatter.applyMentionFormatting(text) == text)
        }
    }

    // MARK: - Terminal autocomplete spacing

    @Test func terminalLiteralAutocompleteSpacingRemovesTrailingSpaceForTargetApps() {
        #expect(
            DictationLiteralFormatter.applyTerminalLiteralAutocompleteSpacing(
                "/model ",
                frontmostAppContext: "com.openai.codex"
            ) == "/model"
        )
        #expect(
            DictationLiteralFormatter.applyTerminalLiteralAutocompleteSpacing(
                "/model ",
                frontmostAppContext: "ChatGPT com.openai.chat"
            ) == "/model"
        )
        #expect(
            DictationLiteralFormatter.applyTerminalLiteralAutocompleteSpacing(
                "hey @Paul Heinz ",
                frontmostAppContext: "com.tinyspeck.slackmacgap"
            ) == "hey @Paul Heinz"
        )
        #expect(
            DictationLiteralFormatter.applyTerminalLiteralAutocompleteSpacing(
                " @Paul ",
                frontmostAppContext: "com.tinyspeck.slackmacgap"
            ) == " @Paul"
        )
        #expect(
            DictationLiteralFormatter.applyTerminalLiteralAutocompleteSpacing(
                "@ross.winn ",
                frontmostAppContext: "com.hnc.Discord"
            ) == "@ross.winn"
        )
    }

    @Test func terminalLiteralAutocompleteSpacingLeavesNonAutocompleteTextAlone() {
        #expect(
            DictationLiteralFormatter.applyTerminalLiteralAutocompleteSpacing(
                "/model ",
                frontmostAppContext: "com.apple.Notes"
            ) == "/model "
        )
        #expect(
            DictationLiteralFormatter.applyTerminalLiteralAutocompleteSpacing(
                "Run /status please ",
                frontmostAppContext: "com.openai.codex"
            ) == "Run /status please "
        )
        #expect(
            DictationLiteralFormatter.applyTerminalLiteralAutocompleteSpacing(
                "@Paul can you check this ",
                frontmostAppContext: "com.tinyspeck.slackmacgap"
            ) == "@Paul can you check this "
        )
    }

    // MARK: - Combined literal formatting

    @Test func combinedLiteralFormattingAppliesSlashCommandsThenMentions() {
        #expect(
            DictationLiteralFormatter.apply(
                "Run slash status and tag Paul",
                frontmostAppContext: "com.tinyspeck.slackmacgap"
            ) == "Run /status and @Paul"
        )
    }

    // MARK: - Dictionary replacements

    @Test func dictionaryReplacementsPreserveLiteralTemplateCharacters() {
        #expect(
            WordReplacementService.replacing("price", with: "$5", in: "The price")
                == "The $5"
        )
        #expect(
            WordReplacementService.replacing("price", with: "cost $1", in: "PRICE")
                == "cost $1"
        )
        #expect(
            WordReplacementService.replacing(
                "folder",
                with: "C:\\temp\\file",
                in: "Open folder"
            ) == "Open C:\\temp\\file"
        )
    }

    @Test func dictionaryReplacementsReuseCompiledPatternsAcrossCalls() {
        #expect(WordReplacementService.replacing("teh", with: "the", in: "teh cat") == "the cat")
        #expect(WordReplacementService.replacing("teh", with: "the", in: "TEH dog, teh end") == "the dog, the end")
    }

    // MARK: - Output filter

    @Test func outputFilterStripsTagsBracketsAndExtraWhitespace() {
        #expect(
            TranscriptionOutputFilter.filter("Hello [music] world (laughs)  <note>aside</note> done {x}")
                == "Hello world done"
        )
    }

    @Test func fillerWordRegexRemovesEveryFillerInOnePassLongestFirst() throws {
        let regex = try #require(
            FillerWordManager.makeFillerWordsRegex(for: ["uh", "um", "uh huh"])
        )
        let text = "Um, so uh huh I think, uh, yes. Umbrella stays."
        let stripped = regex.stringByReplacingMatches(
            in: text,
            range: NSRange(text.startIndex..., in: text),
            withTemplate: ""
        )

        #expect(stripped.split(separator: " ").joined(separator: " ") == "so I think, yes. Umbrella stays.")
    }

    @Test func defaultFillerWordsLeaveUnitsAndTheirPunctuationAlone() throws {
        let regex = try #require(
            FillerWordManager.makeFillerWordsRegex(for: FillerWordManager.defaultFillerWords)
        )
        let text = "The board is 5 mm. The field is 3 ha. Um, hello."
        let stripped = regex.stringByReplacingMatches(
            in: text,
            range: NSRange(text.startIndex..., in: text),
            withTemplate: ""
        )
        #expect(stripped.split(separator: " ").joined(separator: " ") == "The board is 5 mm. The field is 3 ha. hello.")
    }

    @Test func savedFillerListsLoseLegacyUnitWordsOnceOnly() throws {
        let suite = "FillerWordMigrationTests-\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }

        defaults.set(["uh", "mm", "Ha", "ah", "custom"], forKey: "FillerWords")
        #expect(FillerWordManager.savedWordsAfterLegacyCleanup(in: defaults, key: "FillerWords") == ["uh", "custom"])
        #expect(defaults.stringArray(forKey: "FillerWords") == ["uh", "custom"])

        // A deliberate re-add after the cleanup is kept.
        defaults.set(["uh", "mm"], forKey: "FillerWords")
        #expect(FillerWordManager.savedWordsAfterLegacyCleanup(in: defaults, key: "FillerWords") == ["uh", "mm"])
    }

    @Test func wordsAddedBeforeAnyCleanupRunIsKeptOnNextLaunch() throws {
        let suite = "FillerWordMigrationTests-\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }

        // First launch with no saved list.
        #expect(FillerWordManager.savedWordsAfterLegacyCleanup(in: defaults, key: "FillerWords") == nil)

        // The user deliberately adds "ah" and the list is saved; the next launch keeps it.
        defaults.set(["uh", "ah"], forKey: "FillerWords")
        #expect(FillerWordManager.savedWordsAfterLegacyCleanup(in: defaults, key: "FillerWords") == ["uh", "ah"])
    }

    @Test func managerInitRunsTheLegacyCleanupAndSavesLaterChanges() throws {
        let suite = "FillerWordManagerInitTests-\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }

        defaults.set(["uh", "mm", "ah", "custom"], forKey: "FillerWords")
        let manager = FillerWordManager(defaults: defaults)
        #expect(manager.fillerWords == ["uh", "custom"])
        #expect(manager.fillerWordsRegex != nil)

        // The save path writes to the injected defaults, and a relaunch keeps a deliberate re-add.
        #expect(manager.addWord("ah"))
        #expect(defaults.stringArray(forKey: "FillerWords") == ["uh", "custom", "ah"])
        #expect(FillerWordManager(defaults: defaults).fillerWords == ["uh", "custom", "ah"])
    }

    @Test func managerInitUsesDefaultsWhenNothingIsSaved() throws {
        let suite = "FillerWordManagerInitTests-\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }

        #expect(FillerWordManager(defaults: defaults).fillerWords == FillerWordManager.defaultFillerWords)
    }

    @Test func fillerWordRegexIsNilForAnEmptyList() {
        #expect(FillerWordManager.makeFillerWordsRegex(for: []) == nil)
    }
}
