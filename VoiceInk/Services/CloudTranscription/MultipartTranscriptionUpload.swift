import Foundation
import os

/// Multipart upload and response handling shared by the OpenAI, xAI and Codex
/// file transcription endpoints.
enum MultipartTranscriptionUpload {
    typealias FormField = (name: String, value: String)

    /// Uploads `audioData` after the given form fields and returns the trimmed
    /// `text` of the JSON response.
    static func transcribe(
        endpoint: URL,
        apiKey: String,
        fields: [FormField],
        audioData: Data,
        fileName: String,
        providerName: String,
        logger: Logger,
        additionalHeaders: [String: String] = [:]
    ) async throws -> String {
        guard !audioData.isEmpty else {
            throw CloudTranscriptionError.noTranscriptionReturned
        }

        let boundary = "Boundary-\(UUID().uuidString)"
        var request = URLRequest(url: endpoint)
        request.httpMethod = "POST"
        request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        for (name, value) in additionalHeaders {
            request.setValue(value, forHTTPHeaderField: name)
        }

        let body = requestBody(fields: fields, audioData: audioData, fileName: fileName, boundary: boundary)
        let (data, response) = try await URLSession.shared.upload(for: request, from: body)
        guard let httpResponse = response as? HTTPURLResponse else {
            throw CloudTranscriptionError.networkError(URLError(.badServerResponse))
        }

        guard (200...299).contains(httpResponse.statusCode) else {
            let message = errorMessage(from: data)
            logger.error("\(providerName, privacy: .public) transcription request failed with status \(httpResponse.statusCode): \(message, privacy: .public)")

            if httpResponse.statusCode == 401 {
                throw CloudTranscriptionError.invalidAPIKey
            }

            throw CloudTranscriptionError.apiRequestFailed(statusCode: httpResponse.statusCode, message: message)
        }

        let payload: ResponsePayload
        do {
            payload = try JSONDecoder().decode(ResponsePayload.self, from: data)
        } catch {
            logger.error("Failed to decode \(providerName, privacy: .public) transcription response: \(error.localizedDescription, privacy: .public)")
            throw CloudTranscriptionError.noTranscriptionReturned
        }

        let text = payload.text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else {
            throw CloudTranscriptionError.noTranscriptionReturned
        }
        return text
    }

    /// Builds the form body. The file is always the final field, which xAI requires.
    static func requestBody(
        fields: [FormField],
        audioData: Data,
        fileName: String,
        boundary: String
    ) -> Data {
        var body = Data()
        let crlf = "\r\n"

        for field in fields {
            body.appendUTF8("--\(boundary)\(crlf)")
            body.appendUTF8("Content-Disposition: form-data; name=\"\(field.name)\"\(crlf)\(crlf)")
            body.appendUTF8(field.value)
            body.appendUTF8(crlf)
        }

        let safeFileName = fileName
            .replacingOccurrences(of: "\"", with: "")
            .replacingOccurrences(of: "\r", with: "")
            .replacingOccurrences(of: "\n", with: "")

        body.appendUTF8("--\(boundary)\(crlf)")
        body.appendUTF8("Content-Disposition: form-data; name=\"file\"; filename=\"\(safeFileName)\"\(crlf)")
        body.appendUTF8("Content-Type: \(mimeType(for: safeFileName))\(crlf)\(crlf)")
        body.append(audioData)
        body.appendUTF8(crlf)
        body.appendUTF8("--\(boundary)--\(crlf)")

        return body
    }

    private static func mimeType(for fileName: String) -> String {
        switch URL(fileURLWithPath: fileName).pathExtension.lowercased() {
        case "wav":
            return "audio/wav"
        case "mp3":
            return "audio/mpeg"
        case "webm":
            return "audio/webm"
        case "ogg":
            return "audio/ogg"
        case "opus":
            return "audio/opus"
        case "flac":
            return "audio/flac"
        case "aac":
            return "audio/aac"
        case "m4a", "mp4":
            return "audio/mp4"
        case "mkv":
            return "video/x-matroska"
        default:
            return "application/octet-stream"
        }
    }

    private static func errorMessage(from data: Data) -> String {
        if let payload = try? JSONDecoder().decode(ErrorPayload.self, from: data) {
            if let message = payload.message, !message.isEmpty {
                return message
            }
            if let message = payload.error?.message, !message.isEmpty {
                return message
            }
        }

        return String(data: data, encoding: .utf8) ?? "No error message"
    }

    private struct ResponsePayload: Decodable {
        let text: String
    }

    private struct ErrorPayload: Decodable {
        let message: String?
        let error: ErrorDetail?
    }

    private struct ErrorDetail: Decodable {
        let message: String?
    }
}

private extension Data {
    mutating func appendUTF8(_ string: String) {
        append(Data(string.utf8))
    }
}
