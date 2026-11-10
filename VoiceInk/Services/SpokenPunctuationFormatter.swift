// Ported from FluidVoice (https://github.com/altic-dev/FluidVoice), GPL-3.0.
// Converts spoken punctuation phrases ("comma", "open paren", "at the rate", ...)
// into their symbols, with context guards so prose like "the polka dot dress" is untouched.

import Foundation

enum SpokenPunctuationFormatter {
    private enum Spacing {
        case rightAttached
        case leftAttached
        case noSpaceAround
        case spaceAround
        case toggleDoubleQuote
        case toggleSingleQuote
    }

    private struct PhraseRule {
        let words: [String]
        let symbol: String
        let spacing: Spacing
        var requiresSymbolContext = false
        var requiresDotContext = false
        var requiresSlashPathContext = false
        var requiresAtSignPunctuationApp = false
        var requiresEmailContext = false
        var requiresAdjacentDigitContext = false
        /// Ordinary English words ("period", "dash", "quote") that are only
        /// punctuation when not used as a noun.
        var rejectsNounContext = false
    }

    private enum Token {
        case word(original: String, normalized: String)
        case text(String)

        var normalizedWord: String? {
            if case let .word(_, normalized) = self { return normalized }
            return nil
        }

        var text: String? {
            switch self {
            case let .word(original, _):
                return original
            case let .text(text):
                return text
            }
        }

        var isHorizontalWhitespaceText: Bool {
            guard case let .text(text) = self, !text.isEmpty else { return false }
            return text.allSatisfy(\.isHorizontalWhitespace)
        }
    }

    private enum OutputPart {
        case text(String)
        case punctuation(symbol: String, spacing: Spacing)

        var isHorizontalWhitespaceText: Bool {
            guard case let .text(text) = self, !text.isEmpty else { return false }
            return text.allSatisfy(\.isHorizontalWhitespace)
        }
    }

    private static let rulesByFirstWord: [String: [PhraseRule]] = {
        let rules = Self.makeRules()
        let grouped = Dictionary(grouping: rules) { $0.words.first ?? "" }
        return grouped.mapValues {
            $0.sorted {
                if $0.words.count != $1.words.count { return $0.words.count > $1.words.count }
                return $0.words.joined(separator: " ").count > $1.words.joined(separator: " ").count
            }
        }
    }()

    /// `frontmostAppContext` is a haystack of the frontmost app's name and
    /// bundle identifier; some apps (e.g. Cursor, ChatGPT) have bundle IDs
    /// that don't contain their product name.
    static func apply(_ text: String, frontmostAppContext: String? = nil) -> String {
        guard !text.isEmpty else { return text }

        let isAtSignPunctuationApp = self.isAtSignPunctuationApp(context: frontmostAppContext)
        let tokens = self.tokenize(text)
        guard tokens.contains(where: { $0.normalizedWord != nil }) else {
            return text
        }

        var output: [OutputPart] = []
        var index = 0
        while index < tokens.count {
            if let match = self.matchRule(in: tokens, at: index, isAtSignPunctuationApp: isAtSignPunctuationApp) {
                output.append(.punctuation(symbol: match.rule.symbol, spacing: match.rule.spacing))
                index = match.endIndex
            } else if let text = tokens[index].text {
                output.append(.text(text))
                index += 1
            } else {
                index += 1
            }
        }

        return self.render(self.removingGeneratedCommaNoise(from: output))
    }

    private static func isAtSignPunctuationApp(context: String?) -> Bool {
        guard let haystack = context?.lowercased() else { return false }
        return haystack.contains("codex") ||
            haystack.contains("chatgpt") ||
            haystack.contains("cursor") ||
            haystack.contains("windsurf") ||
            haystack.contains("xcode") ||
            haystack.contains("visual studio code") ||
            haystack.contains("vscode") ||
            haystack.contains("terminal") ||
            haystack.contains("iterm") ||
            haystack.contains("warp") ||
            haystack.contains("ghostty") ||
            haystack.contains("kitty") ||
            haystack.contains("alacritty") ||
            haystack.contains("slack") ||
            haystack.contains("discord") ||
            haystack.contains("teams")
    }

    private static func makeRules() -> [PhraseRule] {
        self.rules(
            symbol: ",",
            spacing: .rightAttached,
            phrases: ["comma"]
        ) +
            self.rules(
                symbol: ".",
                spacing: .rightAttached,
                phrases: ["period"],
                rejectsNounContext: true
            ) +
            self.rules(
                symbol: ".",
                spacing: .rightAttached,
                phrases: ["full stop"]
            ) +
            self.rules(
                symbol: ".",
                spacing: .noSpaceAround,
                phrases: ["dot"],
                requiresDotContext: true
            ) +
            self.rules(
                symbol: "?",
                spacing: .rightAttached,
                phrases: ["question mark", "questionmark"]
            ) +
            self.rules(
                symbol: "!",
                spacing: .rightAttached,
                phrases: ["exclamation mark", "exclamation point"]
            ) +
            self.rules(
                symbol: ":",
                spacing: .rightAttached,
                phrases: ["colon"],
                rejectsNounContext: true
            ) +
            self.rules(
                symbol: ";",
                spacing: .rightAttached,
                phrases: ["semicolon", "semi colon"]
            ) +
            self.rules(
                symbol: "...",
                spacing: .rightAttached,
                phrases: ["ellipsis", "dot dot dot", "three dots"]
            ) +
            self.rules(
                symbol: "/",
                spacing: .noSpaceAround,
                phrases: ["slash", "forward slash", "forwardslash"],
                requiresSlashPathContext: true
            ) +
            self.rules(
                symbol: "\\",
                spacing: .noSpaceAround,
                phrases: ["backslash", "back slash"]
            ) +
            self.rules(
                symbol: "-",
                spacing: .noSpaceAround,
                phrases: ["hyphen"],
                rejectsNounContext: true
            ) +
            self.rules(
                symbol: "-",
                spacing: .spaceAround,
                phrases: ["dash"],
                rejectsNounContext: true
            ) +
            self.rules(
                symbol: "-",
                spacing: .spaceAround,
                phrases: ["minus sign"]
            ) +
            self.rules(
                symbol: "—",
                spacing: .spaceAround,
                phrases: ["em dash", "long dash"]
            ) +
            self.rules(
                symbol: "–",
                spacing: .spaceAround,
                phrases: ["en dash"]
            ) +
            self.rules(
                symbol: "(",
                spacing: .leftAttached,
                phrases: ["open parenthesis", "open parentheses", "left parenthesis", "left parentheses", "open paren", "left paren"]
            ) +
            self.rules(
                symbol: ")",
                spacing: .rightAttached,
                phrases: ["close parenthesis", "close parentheses", "right parenthesis", "right parentheses", "close paren", "right paren"]
            ) +
            self.rules(
                symbol: "[",
                spacing: .leftAttached,
                phrases: ["open bracket", "left bracket", "open square bracket", "left square bracket"]
            ) +
            self.rules(
                symbol: "]",
                spacing: .rightAttached,
                phrases: ["close bracket", "right bracket", "close square bracket", "right square bracket"]
            ) +
            self.rules(
                symbol: "{",
                spacing: .leftAttached,
                phrases: ["open brace", "left brace", "open curly brace", "left curly brace", "open curly bracket", "left curly bracket"]
            ) +
            self.rules(
                symbol: "}",
                spacing: .rightAttached,
                phrases: ["close brace", "right brace", "close curly brace", "right curly brace", "close curly bracket", "right curly bracket"]
            ) +
            self.rules(
                symbol: "<",
                spacing: .leftAttached,
                phrases: ["open angle bracket", "left angle bracket", "less than sign"]
            ) +
            self.rules(
                symbol: ">",
                spacing: .rightAttached,
                phrases: ["close angle bracket", "right angle bracket", "greater than sign"]
            ) +
            self.rules(
                symbol: "\"",
                spacing: .toggleDoubleQuote,
                phrases: ["quote", "quotes"],
                rejectsNounContext: true
            ) +
            self.rules(
                symbol: "\"",
                spacing: .toggleDoubleQuote,
                phrases: ["quotation mark", "double quote"]
            ) +
            self.rules(
                symbol: "\"",
                spacing: .leftAttached,
                phrases: ["open quote", "opening quote", "open double quote", "opening double quote"]
            ) +
            self.rules(
                symbol: "\"",
                spacing: .rightAttached,
                phrases: ["close quote", "closing quote", "close double quote", "closing double quote"]
            ) +
            self.rules(
                symbol: "'",
                spacing: .toggleSingleQuote,
                phrases: ["single quote"]
            ) +
            self.rules(
                symbol: "'",
                spacing: .noSpaceAround,
                phrases: ["apostrophe"]
            ) +
            self.rules(
                symbol: "@",
                spacing: .noSpaceAround,
                phrases: ["at the rate"],
                requiresEmailContext: true
            ) +
            self.rules(
                symbol: "@",
                spacing: .noSpaceAround,
                phrases: ["at sign", "commercial at"],
                requiresAtSignPunctuationApp: true
            ) +
            self.rules(
                symbol: "&",
                spacing: .spaceAround,
                phrases: ["ampersand", "and sign"]
            ) +
            self.rules(
                symbol: "+",
                spacing: .spaceAround,
                phrases: ["plus sign"]
            ) +
            self.rules(
                symbol: "+",
                spacing: .spaceAround,
                phrases: ["plus"],
                requiresSymbolContext: true
            ) +
            self.rules(
                symbol: "=",
                spacing: .spaceAround,
                phrases: ["equals sign", "equal sign"]
            ) +
            self.rules(
                symbol: "=",
                spacing: .spaceAround,
                phrases: ["equal", "equals"],
                requiresSymbolContext: true
            ) +
            self.rules(
                symbol: "%",
                spacing: .rightAttached,
                phrases: ["percent sign", "percentage sign"]
            ) +
            self.rules(
                symbol: "%",
                spacing: .rightAttached,
                phrases: ["percent"],
                requiresAdjacentDigitContext: true
            ) +
            self.rules(
                symbol: "$",
                spacing: .leftAttached,
                phrases: ["dollar sign"]
            ) +
            self.rules(
                symbol: "$",
                spacing: .leftAttached,
                phrases: ["dollar"],
                requiresAdjacentDigitContext: true
            ) +
            self.rules(
                symbol: "#",
                spacing: .noSpaceAround,
                phrases: ["hash sign", "hashtag", "pound sign", "number sign"]
            ) +
            self.rules(
                symbol: "#",
                spacing: .noSpaceAround,
                phrases: ["hash"],
                requiresSymbolContext: true
            ) +
            self.rules(
                symbol: "*",
                spacing: .noSpaceAround,
                phrases: ["asterisk", "star symbol"]
            ) +
            self.rules(
                symbol: "_",
                spacing: .noSpaceAround,
                phrases: ["underscore"]
            ) +
            self.rules(
                symbol: "|",
                spacing: .noSpaceAround,
                phrases: ["vertical bar"]
            ) +
            self.rules(
                symbol: "|",
                spacing: .noSpaceAround,
                phrases: ["pipe"],
                requiresSymbolContext: true
            ) +
            self.rules(
                symbol: "~",
                spacing: .noSpaceAround,
                phrases: ["tilde"]
            ) +
            self.rules(
                symbol: "^",
                spacing: .noSpaceAround,
                phrases: ["caret"]
            ) +
            self.rules(
                symbol: "`",
                spacing: .noSpaceAround,
                phrases: ["backtick", "back tick"]
            )
    }

    private static func rules(
        symbol: String,
        spacing: Spacing,
        phrases: [String],
        requiresSymbolContext: Bool = false,
        requiresDotContext: Bool = false,
        requiresSlashPathContext: Bool = false,
        requiresAtSignPunctuationApp: Bool = false,
        requiresEmailContext: Bool = false,
        requiresAdjacentDigitContext: Bool = false,
        rejectsNounContext: Bool = false
    ) -> [PhraseRule] {
        phrases.compactMap { phrase in
            let words = phrase
                .split(separator: " ")
                .map { String($0).lowercased() }
                .filter { !$0.isEmpty }
            guard !words.isEmpty else { return nil }
            return PhraseRule(
                words: words,
                symbol: symbol,
                spacing: spacing,
                requiresSymbolContext: requiresSymbolContext,
                requiresDotContext: requiresDotContext,
                requiresSlashPathContext: requiresSlashPathContext,
                requiresAtSignPunctuationApp: requiresAtSignPunctuationApp,
                requiresEmailContext: requiresEmailContext,
                requiresAdjacentDigitContext: requiresAdjacentDigitContext,
                rejectsNounContext: rejectsNounContext
            )
        }
    }

    private static func tokenize(_ text: String) -> [Token] {
        var tokens: [Token] = []
        var current = ""
        var isBuildingWord = false

        func flushCurrent() {
            guard !current.isEmpty else { return }
            if isBuildingWord {
                tokens.append(.word(original: current, normalized: current.lowercased()))
            } else {
                tokens.append(.text(current))
            }
            current = ""
        }

        for character in text {
            let isWord = character.isPunctuationPhraseWordCharacter
            if current.isEmpty {
                current.append(character)
                isBuildingWord = isWord
            } else if isWord == isBuildingWord {
                current.append(character)
            } else {
                flushCurrent()
                current.append(character)
                isBuildingWord = isWord
            }
        }
        flushCurrent()
        return tokens
    }

    private static func matchRule(
        in tokens: [Token],
        at index: Int,
        isAtSignPunctuationApp: Bool
    ) -> (rule: PhraseRule, endIndex: Int)? {
        guard let firstWord = tokens[index].normalizedWord,
              let candidates = self.rulesByFirstWord[firstWord]
        else {
            return nil
        }

        for rule in candidates {
            var cursor = index
            var matched = true
            for (wordIndex, expectedWord) in rule.words.enumerated() {
                if wordIndex > 0 {
                    guard cursor < tokens.count, tokens[cursor].isHorizontalWhitespaceText else {
                        matched = false
                        break
                    }
                    while cursor < tokens.count, tokens[cursor].isHorizontalWhitespaceText {
                        cursor += 1
                    }
                }
                guard cursor < tokens.count, tokens[cursor].normalizedWord == expectedWord else {
                    matched = false
                    break
                }
                cursor += 1
            }
            if matched,
               !rule.rejectsNounContext ||
               !self.hasNounContext(
                   in: tokens, startIndex: index, endIndex: cursor, checksFollowingOf: rule.symbol != "\""
               ),
               !rule.requiresSymbolContext ||
               self.hasSymbolContext(in: tokens, startIndex: index, endIndex: cursor),
               !rule.requiresDotContext ||
               self.hasDotContext(in: tokens, startIndex: index, endIndex: cursor),
               !rule.requiresSlashPathContext ||
               self.hasSlashPathContext(in: tokens, startIndex: index, endIndex: cursor),
               !rule.requiresAtSignPunctuationApp || isAtSignPunctuationApp,
               !rule.requiresEmailContext ||
               self.hasEmailContext(in: tokens, endIndex: cursor),
               !rule.requiresAdjacentDigitContext ||
               self.hasAdjacentDigitContext(in: tokens, startIndex: index, endIndex: cursor)
            {
                return (rule, cursor)
            }
        }

        return nil
    }

    /// True when an ambiguous word reads as an ordinary noun: after an article,
    /// possessive or common compound modifier ("the grace period", "a dash of
    /// salt"), before "of", or when the transcript already ends the phrase with
    /// a question mark ("what is the grace period?").
    private static func hasNounContext(
        in tokens: [Token], startIndex: Int, endIndex: Int, checksFollowingOf: Bool = true
    ) -> Bool {
        if let previousWord = self.significantToken(before: startIndex, in: tokens)?.normalizedWord,
           self.nounContextPreviousWords.contains(previousWord)
        {
            return true
        }
        let next = self.significantToken(atOrAfter: endIndex, in: tokens)
        if let previousWord = self.significantToken(before: startIndex, in: tokens)?.normalizedWord {
            // Words that can end a dictated sentence ("call her period") but
            // also head a compound noun ("notice period is thirty days").
            if checksFollowingOf, self.sentenceFinalNounHeads.contains(previousWord),
               let nextWord = next?.normalizedWord, self.continuationWords.contains(nextWord)
            {
                return true
            }
            // "a short period", "the notice period": an article before the head.
            if checksFollowingOf, self.sentenceFinalNounHeads.contains(previousWord),
               let headIndex = tokens[..<startIndex].lastIndex(where: { $0.normalizedWord == previousWord }),
               let before = self.significantToken(before: headIndex, in: tokens)?.normalizedWord,
               self.determiners.contains(before)
            {
                return true
            }
            // A quote mark never follows these determiners or modifiers.
            if !checksFollowingOf, self.quoteRejectedPreviousWords.contains(previousWord) {
                return true
            }
        }
        guard let next else { return false }
        // "quote of course" is dictation, so quotes skip the "of" check.
        if checksFollowingOf, next.normalizedWord == "of" { return true }
        return next.text?.first == "?"
    }

    private static func hasSymbolContext(in tokens: [Token], startIndex: Int, endIndex: Int) -> Bool {
        let previous = self.significantToken(before: startIndex, in: tokens)
        let next = self.significantToken(atOrAfter: endIndex, in: tokens)

        if let previous, let next {
            return self.isSymbolContextToken(previous) || self.isSymbolContextToken(next) ||
                (self.isShortSymbolOperand(previous) && self.isShortSymbolOperand(next))
        }

        if let previous {
            return self.isSymbolContextToken(previous)
        }

        if let next {
            return self.isSymbolContextToken(next)
        }

        return false
    }

    private static func hasDotContext(in tokens: [Token], startIndex: Int, endIndex: Int) -> Bool {
        let previousIndex = self.significantTokenIndex(before: startIndex, in: tokens)
        let nextIndex = self.significantTokenIndex(atOrAfter: endIndex, in: tokens)
        let previous = previousIndex.map { tokens[$0] }
        let next = nextIndex.map { tokens[$0] }

        if previous.map(self.isPathSymbolText) == true || next.map(self.isPathSymbolText) == true {
            return true
        }

        let previousWord = previous?.normalizedWord
        let nextWord = next?.normalizedWord
        if let previousWord, let nextWord {
            if self.dotSuffixWords.contains(nextWord) {
                return !self.dotRejectedPreviousWords.contains(previousWord)
            }
            if self.dotPrefixWords.contains(previousWord) {
                return true
            }
            return self.isShortSymbolOperand(tokens[previousIndex ?? startIndex]) &&
                self.isShortSymbolOperand(tokens[nextIndex ?? endIndex])
        }

        if let previousWord {
            return self.dotPrefixWords.contains(previousWord)
        }

        if let nextWord {
            return self.dotSuffixWords.contains(nextWord)
        }

        return false
    }

    private static func hasSlashPathContext(in tokens: [Token], startIndex: Int, endIndex: Int) -> Bool {
        if self.hasSlashPathContextToken(before: startIndex, in: tokens) ||
            self.hasSlashPathContextToken(atOrAfter: endIndex, in: tokens)
        {
            return true
        }

        if let previousSlashIndex = self.significantTokenIndex(before: startIndex, in: tokens),
           self.isSpokenSlashToken(tokens[previousSlashIndex])
        {
            return self.hasSlashPathContextToken(before: previousSlashIndex, in: tokens)
        }

        if let nextSlashIndex = self.significantTokenIndex(atOrAfter: endIndex, in: tokens),
           self.isSpokenSlashToken(tokens[nextSlashIndex])
        {
            return self.hasSlashPathContextToken(atOrAfter: nextSlashIndex + 1, in: tokens)
        }

        return false
    }

    /// True when the tokens after an "at the rate" phrase look like an
    /// email/handle tail (e.g. "example dot com", "gmail.com"), so prose like
    /// "growing at the rate of 5 percent" stays untouched.
    private static func hasEmailContext(in tokens: [Token], endIndex: Int) -> Bool {
        var cursor = endIndex
        var inspected = 0
        while cursor < tokens.count, inspected < 3 {
            let token = tokens[cursor]
            if token.isHorizontalWhitespaceText {
                cursor += 1
                continue
            }
            if token.normalizedWord == "dot" {
                return true
            }
            if case let .text(text) = token, text.contains(where: { $0 == "." || $0 == "@" }) {
                return true
            }
            inspected += 1
            cursor += 1
        }
        return false
    }

    private static func hasAdjacentDigitContext(in tokens: [Token], startIndex: Int, endIndex: Int) -> Bool {
        if let previous = self.digitContextToken(before: startIndex, in: tokens),
           previous.text?.last?.isASCIIDigit == true
        {
            return true
        }
        if let next = self.significantToken(atOrAfter: endIndex, in: tokens),
           next.text?.first?.isASCIIDigit == true
        {
            return true
        }
        return false
    }

    /// Walks back over spoken commas so "50 comma percent" still counts as digit-adjacent.
    private static func digitContextToken(before index: Int, in tokens: [Token]) -> Token? {
        var cursor = index
        while let tokenIndex = self.significantTokenIndex(before: cursor, in: tokens) {
            if tokens[tokenIndex].normalizedWord == "comma" {
                cursor = tokenIndex
                continue
            }
            return tokens[tokenIndex]
        }
        return nil
    }

    private static func hasSlashPathContextToken(before index: Int, in tokens: [Token]) -> Bool {
        guard let tokenIndex = self.significantTokenIndex(before: index, in: tokens) else { return false }
        return self.isSlashPathContextToken(tokens[tokenIndex])
    }

    private static func hasSlashPathContextToken(atOrAfter index: Int, in tokens: [Token]) -> Bool {
        guard let tokenIndex = self.significantTokenIndex(atOrAfter: index, in: tokens) else { return false }
        return self.isSlashPathContextToken(tokens[tokenIndex])
    }

    private static func significantToken(before index: Int, in tokens: [Token]) -> Token? {
        guard let tokenIndex = self.significantTokenIndex(before: index, in: tokens) else { return nil }
        return tokens[tokenIndex]
    }

    private static func significantTokenIndex(before index: Int, in tokens: [Token]) -> Int? {
        guard index > 0 else { return nil }
        var cursor = index - 1
        while cursor >= 0 {
            if !tokens[cursor].isHorizontalWhitespaceText {
                return cursor
            }
            if cursor == 0 { break }
            cursor -= 1
        }
        return nil
    }

    private static func significantToken(atOrAfter index: Int, in tokens: [Token]) -> Token? {
        guard let tokenIndex = self.significantTokenIndex(atOrAfter: index, in: tokens) else { return nil }
        return tokens[tokenIndex]
    }

    private static func significantTokenIndex(atOrAfter index: Int, in tokens: [Token]) -> Int? {
        var cursor = index
        while cursor < tokens.count {
            if !tokens[cursor].isHorizontalWhitespaceText {
                return cursor
            }
            cursor += 1
        }
        return nil
    }

    private static func isSymbolContextToken(_ token: Token) -> Bool {
        switch token {
        case let .word(_, normalized):
            return self.rulesByFirstWord[normalized]?.contains { $0.symbol != "," && $0.symbol != "." } == true
        case let .text(text):
            return text.contains { self.symbolCommaCleanupCharacters.contains($0) }
        }
    }

    private static func isShortSymbolOperand(_ token: Token) -> Bool {
        switch token {
        case let .word(_, normalized):
            return normalized.count <= 2 || normalized.allSatisfy(\.isASCIIDigit)
        case let .text(text):
            return text.contains { self.symbolCommaCleanupCharacters.contains($0) }
        }
    }

    private static func isSlashPathContextToken(_ token: Token) -> Bool {
        switch token {
        case let .word(_, normalized):
            return self.slashPathContextWords.contains(normalized) ||
                self.dotSuffixWords.contains(normalized) ||
                normalized.allSatisfy(\.isASCIIDigit)
        case .text:
            return self.isPathSymbolText(token)
        }
    }

    private static func isPathSymbolText(_ token: Token) -> Bool {
        guard case let .text(text) = token else { return false }
        return text.contains { self.pathContextCharacters.contains($0) }
    }

    private static func isSpokenSlashToken(_ token: Token) -> Bool {
        token.normalizedWord == "slash" || token.normalizedWord == "forwardslash"
    }

    private static func removingGeneratedCommaNoise(from parts: [OutputPart]) -> [OutputPart] {
        guard parts.contains(where: { part in
            if case let .punctuation(symbol, _) = part { return symbol == "," }
            return false
        }) else {
            return parts
        }

        var result: [OutputPart] = []
        for index in parts.indices {
            if case let .punctuation(symbol, _) = parts[index],
               symbol == ",",
               self.shouldRemoveGeneratedComma(at: index, in: parts)
            {
                continue
            }
            result.append(parts[index])
        }
        return result
    }

    private static func shouldRemoveGeneratedComma(at index: Int, in parts: [OutputPart]) -> Bool {
        let previous = self.significantPart(before: index, in: parts)
        let next = self.significantPart(after: index, in: parts)

        if self.isGeneratedPunctuationPair(previous, next) {
            return true
        }

        if case let .some(.punctuation(symbol, _)) = next,
           symbol == "%",
           self.partEndsWithASCIIDigit(previous)
        {
            return true
        }

        return false
    }

    private static func significantPart(before index: Int, in parts: [OutputPart]) -> OutputPart? {
        guard index > 0 else { return nil }
        var cursor = index - 1
        while cursor >= 0 {
            if !parts[cursor].isHorizontalWhitespaceText {
                return parts[cursor]
            }
            if cursor == 0 { break }
            cursor -= 1
        }
        return nil
    }

    private static func significantPart(after index: Int, in parts: [OutputPart]) -> OutputPart? {
        var cursor = index + 1
        while cursor < parts.count {
            if !parts[cursor].isHorizontalWhitespaceText {
                return parts[cursor]
            }
            cursor += 1
        }
        return nil
    }

    private static func isGeneratedPunctuationPair(_ previous: OutputPart?, _ next: OutputPart?) -> Bool {
        guard case let .punctuation(previousSymbol, _) = previous,
              case let .punctuation(nextSymbol, _) = next,
              let previousCharacter = previousSymbol.first,
              let nextCharacter = nextSymbol.first
        else {
            return false
        }
        return self.punctuationPairCommaCleanupCharacters.contains(previousCharacter) &&
            self.punctuationPairCommaCleanupCharacters.contains(nextCharacter)
    }

    private static func partEndsWithASCIIDigit(_ part: OutputPart?) -> Bool {
        guard case let .text(text) = part else { return false }
        return text.last?.isASCIIDigit == true
    }

    private static func render(_ parts: [OutputPart]) -> String {
        var result = ""
        var index = 0
        var shouldOpenDoubleQuote = true
        var shouldOpenSingleQuote = true

        while index < parts.count {
            switch parts[index] {
            case let .text(text):
                result += text
                index += 1

            case let .punctuation(symbol, spacing):
                let resolvedSpacing: Spacing
                switch spacing {
                case .toggleDoubleQuote:
                    resolvedSpacing = shouldOpenDoubleQuote ? .leftAttached : .rightAttached
                    shouldOpenDoubleQuote.toggle()
                case .toggleSingleQuote:
                    resolvedSpacing = shouldOpenSingleQuote ? .leftAttached : .rightAttached
                    shouldOpenSingleQuote.toggle()
                default:
                    resolvedSpacing = spacing
                }

                switch resolvedSpacing {
                case .rightAttached:
                    self.removeTrailingHorizontalWhitespace(from: &result)
                    result += symbol
                    index += 1
                case .leftAttached:
                    result += symbol
                    index = self.indexSkippingWhitespace(after: index, in: parts)
                case .noSpaceAround:
                    self.removeTrailingHorizontalWhitespace(from: &result)
                    result += symbol
                    index = self.indexSkippingWhitespace(after: index, in: parts)
                case .spaceAround:
                    self.removeTrailingHorizontalWhitespace(from: &result)
                    if !result.isEmpty, result.last?.isNewline != true {
                        result += " "
                    }
                    result += symbol
                    index = self.indexSkippingWhitespace(after: index, in: parts)
                    if self.hasFollowingNonWhitespacePart(in: parts, from: index) {
                        result += " "
                    }
                case .toggleDoubleQuote, .toggleSingleQuote:
                    index += 1
                }
            }
        }

        return result
    }

    private static func removeTrailingHorizontalWhitespace(from text: inout String) {
        while text.last?.isHorizontalWhitespace == true {
            text.removeLast()
        }
    }

    private static func indexSkippingWhitespace(after index: Int, in parts: [OutputPart]) -> Int {
        var nextIndex = index + 1
        while nextIndex < parts.count {
            guard case let .text(text) = parts[nextIndex], text.allSatisfy(\.isHorizontalWhitespace) else {
                break
            }
            nextIndex += 1
        }
        return nextIndex
    }

    private static func hasFollowingNonWhitespacePart(in parts: [OutputPart], from index: Int) -> Bool {
        guard index < parts.count else { return false }
        for part in parts[index...] {
            switch part {
            case let .text(text):
                if text.contains(where: { !$0.isHorizontalWhitespace }) {
                    return true
                }
            case .punctuation:
                return true
            }
        }
        return false
    }

    private static let symbolCommaCleanupCharacters = Set<Character>(
        ["+", "=", "%", "-", "—", "–", "/", "\\", "@", "#", "$", "&", "*", "_", "|", "~", "^", "<", ">"]
    )

    private static let pathContextCharacters = Set<Character>(
        [".", "/", "\\", ":", "@", "_", "~"]
    )

    private static let dotSuffixWords: Set<String> = [
        "ai", "app", "c", "ca", "co", "com", "cpp", "css", "dev", "edu", "go",
        "gov", "h", "hpp", "html", "in", "io", "js", "json", "md", "me", "mm",
        "net", "org", "plist", "py", "rb", "rs", "sh", "swift", "ts", "txt",
        "uk", "us", "xml", "yaml", "yml", "zip",
    ]

    private static let dotPrefixWords: Set<String> = [
        "api", "app", "cdn", "docs", "file", "ftp", "http", "https", "localhost",
        "server", "staging", "v1", "v2", "v3", "web", "www",
    ]

    // Pronouns and words that commonly end a dictated sentence ("call her",
    // "keep it short", "next time") are left out so "... period" still converts.
    private static let nounContextPreviousWords: Set<String> = [
        "a", "an", "the", "this", "that", "these", "those", "my", "your", "our", "their",
        "every", "another", "in", "of", "per", "grace", "trial", "waiting", "cooling",
        "billing", "probation", "reporting", "sample",
    ]

    // Determiners that open a noun phrase ("a short period"). Prepositions such
    // as "of" and "in" and possessives are left out: "ran out of time period"
    // and "thanks for your time period" end a sentence.
    private static let determiners: Set<String> = [
        "a", "an", "the", "this", "that", "these", "those", "another",
    ]

    private static let sentenceFinalNounHeads: Set<String> = [
        "time", "notice", "short", "long", "her", "his", "its", "no", "any", "each", "some",
    ]

    // Words that continue a clause after a noun ("notice period is ..."). Words
    // that can also open the next sentence ("will you", "for tomorrow") are left
    // out so a genuine "period" before them still converts.
    private static let continuationWords: Set<String> = [
        "is", "was", "are", "were", "must", "may", "might", "ends", "begins", "starts", "lasts",
    ]

    private static let quoteRejectedPreviousWords: Set<String> = [
        "her", "his", "its", "no", "any", "each", "some", "notice", "short", "long",
    ]

    private static let dotRejectedPreviousWords: Set<String> = [
        "a", "an", "my", "our", "that", "the", "their", "this", "your",
    ]

    private static let slashPathContextWords: Set<String> = [
        "api", "applications", "bin", "desktop", "documents", "downloads", "etc",
        "file", "files", "folder", "home", "http", "https", "lib", "library",
        "local", "path", "private", "src", "source", "sources", "tmp", "url",
        "user", "users", "usr", "var", "volumes", "www",
    ]

    private static let punctuationPairCommaCleanupCharacters = Set<Character>(
        ["+", "=", "%", "-", "—", "–", "/", "\\", "@", "#", "$", "&", "*", "_", "|", "~", "^", "<", ">", "(", ")", "[", "]", "{", "}", "\"", "'", "`", ".", "?", "!", ":", ";"]
    )
}

private extension Character {
    var isPunctuationPhraseWordCharacter: Bool {
        self.unicodeScalars.allSatisfy { CharacterSet.alphanumerics.contains($0) }
    }

    var isHorizontalWhitespace: Bool {
        self.unicodeScalars.allSatisfy { CharacterSet.whitespaces.contains($0) }
    }

    var isASCIIDigit: Bool {
        guard self.unicodeScalars.count == 1, let scalar = self.unicodeScalars.first else { return false }
        return (48...57).contains(scalar.value)
    }
}
