import Accelerate
import Foundation

enum CohereTranscribeAudio {
    /// Converts the recorder's 16-bit little-endian mono PCM to samples in [-1, 1].
    static func decodePCM16Mono(_ data: Data) throws -> [Float] {
        guard !data.isEmpty else {
            throw CohereTranscribeAudioError.emptyAudio
        }

        guard data.count.isMultiple(of: MemoryLayout<Int16>.size) else {
            throw CohereTranscribeAudioError.unsupportedFormat
        }

        let sampleCount = data.count / MemoryLayout<Int16>.size
        return data.withUnsafeBytes { rawBuffer -> [Float] in
            guard let base = rawBuffer.baseAddress else { return [] }
            let sampleByteCount = sampleCount * MemoryLayout<Int16>.size
            let isAligned = Int(bitPattern: base).isMultiple(of: MemoryLayout<Int16>.alignment)

            if isAligned {
                let samples = UnsafeRawBufferPointer(start: base, count: sampleByteCount)
                    .bindMemory(to: Int16.self)
                var floats = [Float](repeating: 0, count: sampleCount)
                vDSP.convertElements(of: samples, to: &floats)
                vDSP.multiply(1.0 / 32767.0, floats, result: &floats)
                vDSP.clip(floats, to: -1.0...1.0, result: &floats)
                return floats
            }

            return [Float](unsafeUninitializedCapacity: sampleCount) { buffer, initializedCount in
                let scale: Float = 1.0 / 32767.0
                for index in 0..<sampleCount {
                    let raw = base.loadUnaligned(fromByteOffset: index * MemoryLayout<Int16>.size, as: Int16.self)
                    let sample = Float(Int16(littleEndian: raw)) * scale
                    buffer[index] = max(-1.0, min(sample, 1.0))
                }
                initializedCount = sampleCount
            }
        }
    }
}

enum CohereTranscribeAudioError: LocalizedError {
    case emptyAudio
    case unsupportedFormat

    var errorDescription: String? {
        switch self {
        case .emptyAudio:
            return "The recording did not contain any audio yet."
        case .unsupportedFormat:
            return "The recorded audio format is not supported by Cohere Transcribe."
        }
    }
}
