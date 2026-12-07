import Foundation

enum CohereTranscribe2TokenizerError: LocalizedError, Equatable {
    case malformedTokenizer(String)
    case missingToken(String)

    var errorDescription: String? {
        switch self {
        case .malformedTokenizer(let detail):
            return "The Cohere Transcribe 2 tokenizer.json is malformed: \(detail)."
        case .missingToken(let token):
            return "The Cohere Transcribe 2 tokenizer has no \(token) token."
        }
    }
}

/// Decoder for the `tokenizer.json` that ships with Cohere Transcribe 2.
///
/// Transcription only needs ids to text: the prompt is made of special
/// tokens looked up by name. Decoding follows the file's decoder chain:
/// `▁` becomes a space, `<0xNN>` byte tokens are fused into UTF-8, and one
/// leading space is stripped.
struct CohereTranscribe2Tokenizer: Sendable {
    static let wordBoundaryMarker = "\u{2581}"

    private let tokensByID: [String?]
    private let idsByToken: [String: Int]
    private let specialTokenIDs: Set<Int>

    init(tokenizerURL: URL) throws {
        try self.init(data: Data(contentsOf: tokenizerURL))
    }

    init(data: Data) throws {
        let file: TokenizerFile
        do {
            file = try JSONDecoder().decode(TokenizerFile.self, from: data)
        } catch {
            throw CohereTranscribe2TokenizerError.malformedTokenizer(error.localizedDescription)
        }
        guard file.model.type == "BPE" else {
            throw CohereTranscribe2TokenizerError.malformedTokenizer("expected a BPE model, found \(file.model.type)")
        }
        try self.init(vocabulary: file.model.vocab, addedTokens: file.addedTokens.map {
            AddedToken(id: $0.id, content: $0.content, isSpecial: $0.special)
        })
    }

    struct AddedToken: Sendable, Equatable {
        let id: Int
        let content: String
        let isSpecial: Bool
    }

    init(vocabulary: [String: Int], addedTokens: [AddedToken]) throws {
        var idsByToken = vocabulary
        for token in addedTokens {
            idsByToken[token.content] = token.id
        }

        guard let maximumID = idsByToken.values.max(), maximumID >= 0 else {
            throw CohereTranscribe2TokenizerError.malformedTokenizer("empty vocabulary")
        }
        var tokensByID = [String?](repeating: nil, count: maximumID + 1)
        for (token, id) in idsByToken where id >= 0 {
            tokensByID[id] = token
        }

        self.tokensByID = tokensByID
        self.idsByToken = idsByToken
        self.specialTokenIDs = Set(addedTokens.filter(\.isSpecial).map(\.id))
    }

    var vocabularySize: Int {
        tokensByID.count
    }

    func tokenID(for token: String) -> Int? {
        idsByToken[token]
    }

    func requiredTokenID(for token: String) throws -> Int {
        guard let id = idsByToken[token] else {
            throw CohereTranscribe2TokenizerError.missingToken(token)
        }
        return id
    }

    func token(for id: Int) -> String? {
        guard tokensByID.indices.contains(id) else { return nil }
        return tokensByID[id]
    }

    func isSpecialToken(_ id: Int) -> Bool {
        specialTokenIDs.contains(id)
    }

    /// Equivalent to `tokenizers`' `decode(ids, skip_special_tokens:)`.
    func decode(_ ids: [Int], skipSpecialTokens: Bool = true) -> String {
        var pieces: [String] = []
        pieces.reserveCapacity(ids.count)
        var pendingBytes: [UInt8] = []

        func flushPendingBytes() {
            guard !pendingBytes.isEmpty else { return }
            if let text = String(bytes: pendingBytes, encoding: .utf8) {
                pieces.append(text)
            } else {
                // Like `tokenizers`, one replacement character per byte.
                pieces.append(String(repeating: "\u{FFFD}", count: pendingBytes.count))
            }
            pendingBytes.removeAll(keepingCapacity: true)
        }

        for id in ids {
            guard let token = token(for: id) else { continue }
            if skipSpecialTokens, isSpecialToken(id) { continue }

            if let byte = Self.fallbackByte(token) {
                pendingBytes.append(byte)
                continue
            }
            flushPendingBytes()
            pieces.append(token.replacingOccurrences(of: Self.wordBoundaryMarker, with: " "))
        }
        flushPendingBytes()

        let text = pieces.joined()
        return text.hasPrefix(" ") ? String(text.dropFirst()) : text
    }

    /// The byte of a `<0xNN>` byte-fallback token.
    static func fallbackByte(_ token: String) -> UInt8? {
        let utf8 = Array(token.utf8)
        guard utf8.count == 6,
              utf8[0] == UInt8(ascii: "<"),
              utf8[1] == UInt8(ascii: "0"),
              utf8[2] == UInt8(ascii: "x"),
              utf8[5] == UInt8(ascii: ">") else {
            return nil
        }
        return UInt8(String(decoding: utf8[3 ..< 5], as: UTF8.self), radix: 16)
    }
}

private struct TokenizerFile: Decodable {
    struct Model: Decodable {
        let type: String
        let vocab: [String: Int]
    }

    struct AddedToken: Decodable {
        let id: Int
        let content: String
        let special: Bool
    }

    let model: Model
    let addedTokens: [AddedToken]

    private enum CodingKeys: String, CodingKey {
        case model
        case addedTokens = "added_tokens"
    }
}
