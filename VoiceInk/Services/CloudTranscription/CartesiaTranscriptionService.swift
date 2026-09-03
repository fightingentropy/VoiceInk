import Foundation
import os

final class CartesiaTranscriptionService: @unchecked Sendable {
    static let modelName = "ink-whisper"
    static let apiVersion = CartesiaStreamingProvider.apiVersion
    static let endpoint = URL(string: "https://api.cartesia.ai/stt")!

    private let logger = Logger(subsystem: "com.fightingentropy.voiceink", category: "CartesiaTranscriptionService")

    func transcribe(
        audioData: Data,
        fileName: String,
        apiKey: String,
        language: String?
    ) async throws -> String {
        guard !audioData.isEmpty else {
            throw CloudTranscriptionError.noTranscriptionReturned
        }

        let boundary = "Boundary-\(UUID().uuidString)"
        var request = URLRequest(url: Self.endpoint)
        request.httpMethod = "POST"
        request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        request.setValue(Self.apiVersion, forHTTPHeaderField: "Cartesia-Version")
        request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")

        let body = Self.createRequestBody(
            audioData: audioData,
            fileName: fileName,
            language: normalizeLanguage(language),
            boundary: boundary
        )

        let (data, response) = try await URLSession.shared.upload(for: request, from: body)
        guard let httpResponse = response as? HTTPURLResponse else {
            throw CloudTranscriptionError.networkError(URLError(.badServerResponse))
        }

        guard (200...299).contains(httpResponse.statusCode) else {
            let message = decodeErrorMessage(from: data)
            logger.error("Cartesia STT request failed with status \(httpResponse.statusCode): \(message, privacy: .public)")

            if httpResponse.statusCode == 401 || httpResponse.statusCode == 403 {
                throw CloudTranscriptionError.invalidAPIKey
            }
            throw CloudTranscriptionError.apiRequestFailed(statusCode: httpResponse.statusCode, message: message)
        }

        do {
            let payload = try JSONDecoder().decode(ResponsePayload.self, from: data)
            let text = payload.text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !text.isEmpty else {
                throw CloudTranscriptionError.noTranscriptionReturned
            }
            return text
        } catch let error as CloudTranscriptionError {
            throw error
        } catch {
            logger.error("Failed to decode Cartesia STT response: \(error.localizedDescription, privacy: .public)")
            throw CloudTranscriptionError.noTranscriptionReturned
        }
    }

    static func createRequestBody(
        audioData: Data,
        fileName: String,
        language: String,
        boundary: String
    ) -> Data {
        var body = Data()
        let crlf = "\r\n"

        body.appendCartesiaFormField(name: "model", value: modelName, boundary: boundary)
        body.appendCartesiaFormField(name: "language", value: language, boundary: boundary)

        let safeFileName = sanitizeFileName(fileName)
        body.appendCartesiaString("--\(boundary)\(crlf)")
        body.appendCartesiaString("Content-Disposition: form-data; name=\"file\"; filename=\"\(safeFileName)\"\(crlf)")
        body.appendCartesiaString("Content-Type: \(mimeType(for: safeFileName))\(crlf)\(crlf)")
        body.append(audioData)
        body.appendCartesiaString(crlf)
        body.appendCartesiaString("--\(boundary)--\(crlf)")

        return body
    }

    private func normalizeLanguage(_ language: String?) -> String {
        guard let language,
              !language.isEmpty,
              language != "auto" else {
            return "en"
        }
        return language.split(separator: "-").first.map(String.init) ?? "en"
    }

    private static func sanitizeFileName(_ fileName: String) -> String {
        fileName
            .replacingOccurrences(of: "\"", with: "")
            .replacingOccurrences(of: "\r", with: "")
            .replacingOccurrences(of: "\n", with: "")
    }

    private static func mimeType(for fileName: String) -> String {
        switch URL(fileURLWithPath: fileName).pathExtension.lowercased() {
        case "wav":
            return "audio/wav"
        case "mp3", "mpeg", "mpga":
            return "audio/mpeg"
        case "webm":
            return "audio/webm"
        case "ogg", "oga":
            return "audio/ogg"
        case "flac":
            return "audio/flac"
        case "m4a", "mp4":
            return "audio/mp4"
        default:
            return "application/octet-stream"
        }
    }

    private func decodeErrorMessage(from data: Data) -> String {
        if let payload = try? JSONDecoder().decode(ErrorPayload.self, from: data) {
            return payload.message ?? payload.title ?? "No error message"
        }
        return String(data: data, encoding: .utf8) ?? "No error message"
    }

    private struct ResponsePayload: Decodable {
        let text: String
    }

    private struct ErrorPayload: Decodable {
        let title: String?
        let message: String?
    }
}

private extension Data {
    mutating func appendCartesiaString(_ string: String) {
        if let data = string.data(using: .utf8) {
            append(data)
        }
    }

    mutating func appendCartesiaFormField(name: String, value: String, boundary: String) {
        let crlf = "\r\n"
        appendCartesiaString("--\(boundary)\(crlf)")
        appendCartesiaString("Content-Disposition: form-data; name=\"\(name)\"\(crlf)\(crlf)")
        appendCartesiaString(value)
        appendCartesiaString(crlf)
    }
}
