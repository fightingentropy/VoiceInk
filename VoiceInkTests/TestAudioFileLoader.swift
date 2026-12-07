@preconcurrency import AVFoundation
import Foundation

/// Reads benchmark and smoke-test audio files as mono float samples at the
/// requested rate. The app itself only transcribes the recorder's PCM.
enum TestAudioFileLoader {
    enum LoadError: Error {
        case emptyFile
        case unsupportedFormat
        case bufferAllocationFailed
        case conversionFailed
        case missingChannelData
    }

    static func loadMonoSamples(_ url: URL, sampleRate: Int) throws -> [Float] {
        let audioFile = try AVAudioFile(forReading: url)
        guard audioFile.length > 0 else {
            throw LoadError.emptyFile
        }

        let inputFormat = audioFile.processingFormat
        guard let outputFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: Double(sampleRate),
            channels: 1,
            interleaved: false
        ) else {
            throw LoadError.unsupportedFormat
        }

        guard let inputBuffer = AVAudioPCMBuffer(
            pcmFormat: inputFormat,
            frameCapacity: AVAudioFrameCount(audioFile.length)
        ) else {
            throw LoadError.bufferAllocationFailed
        }
        try audioFile.read(into: inputBuffer)

        let convertedBuffer: AVAudioPCMBuffer
        if inputFormat.sampleRate == Double(sampleRate), inputFormat.channelCount == 1 {
            convertedBuffer = inputBuffer
        } else {
            guard let converter = AVAudioConverter(from: inputFormat, to: outputFormat) else {
                throw LoadError.conversionFailed
            }

            let ratio = Double(sampleRate) / inputFormat.sampleRate
            let outputFrameCapacity = AVAudioFrameCount(Double(inputBuffer.frameLength) * ratio) + 1
            guard let outputBuffer = AVAudioPCMBuffer(
                pcmFormat: outputFormat,
                frameCapacity: outputFrameCapacity
            ) else {
                throw LoadError.bufferAllocationFailed
            }

            var conversionError: NSError?
            let inputProvider = SingleBufferInputProvider(buffer: inputBuffer)
            let status = converter.convert(to: outputBuffer, error: &conversionError) { _, outStatus in
                inputProvider.nextBuffer(outStatus: outStatus)
            }
            if let conversionError {
                throw conversionError
            }
            guard status != .error else {
                throw LoadError.conversionFailed
            }
            convertedBuffer = outputBuffer
        }

        guard let channelData = convertedBuffer.floatChannelData else {
            throw LoadError.missingChannelData
        }
        return Array(UnsafeBufferPointer(start: channelData[0], count: Int(convertedBuffer.frameLength)))
    }
}

private final class SingleBufferInputProvider: @unchecked Sendable {
    private let buffer: AVAudioPCMBuffer
    private var consumed = false

    init(buffer: AVAudioPCMBuffer) {
        self.buffer = buffer
    }

    func nextBuffer(outStatus: UnsafeMutablePointer<AVAudioConverterInputStatus>) -> AVAudioBuffer? {
        if consumed {
            outStatus.pointee = .endOfStream
            return nil
        }
        consumed = true
        outStatus.pointee = .haveData
        return buffer
    }
}
