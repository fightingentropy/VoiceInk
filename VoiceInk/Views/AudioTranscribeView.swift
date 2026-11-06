import SwiftUI
import SwiftData
import UniformTypeIdentifiers
import AVFoundation
import os

private let audioTranscribeLogger = Logger(subsystem: "com.fightingentropy.voiceink", category: "AudioTranscribeView")

struct AudioTranscribeView: View {
    @Environment(\.modelContext) private var modelContext
    @EnvironmentObject private var engine: VoiceInkEngine
    @StateObject private var transcriptionManager = AudioTranscriptionManager.shared
    @State private var isDropTargeted = false
    @State private var selectedAudioURL: URL?
    @State private var isAudioFileSelected = false

    private var currentTranscriptionModel: (any TranscriptionModel)? {
        engine.transcriptionModelManager.currentTranscriptionModel
    }

    private var canTranscribeSelectedAudioFile: Bool {
        currentTranscriptionModel?.supportsAudioFileTranscription == true
    }
    
    var body: some View {
        VStack(alignment: .leading, spacing: Spacing.xl) {
            if transcriptionManager.isProcessing {
                processingView
            } else {
                dropZoneView
            }

            // Show current transcription result
            if let transcription = transcriptionManager.currentTranscription {
                TranscriptionResultView(transcription: transcription)
            } else {
                Spacer(minLength: 0)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
        .contentShape(Rectangle())
        .onDrop(of: [.fileURL, .data, .audio, .movie], isTargeted: $isDropTargeted) { providers in
            if !transcriptionManager.isProcessing && !isAudioFileSelected {
                handleDroppedFile(providers)
                return true
            }
            return false
        }
        .alert("Error", isPresented: .constant(transcriptionManager.errorMessage != nil)) {
            Button("OK", role: .cancel) {
                transcriptionManager.errorMessage = nil
            }
        } message: {
            if let errorMessage = transcriptionManager.errorMessage {
                Text(errorMessage)
            }
        }
        .onReceive(NotificationCenter.default.publisher(for: .openFileForTranscription)) { notification in
            if let url = notification.userInfo?["url"] as? URL {
                // Do not auto-start; only select file for manual transcription
                validateAndSetAudioFile(url)
            }
        }
    }
    
    private var dropZoneView: some View {
        VStack(alignment: .leading, spacing: Spacing.m) {
            if isAudioFileSelected {
                selectedFileCard
            } else {
                let shape = RoundedRectangle(cornerRadius: Radius.card, style: .continuous)
                VStack(spacing: Spacing.l) {
                    IconTile(systemName: "arrow.down.doc", size: 52, isProminent: isDropTargeted)

                    VStack(spacing: Spacing.xs) {
                        Text("Drop an audio or video file here")
                            .font(.cardTitle)

                        Text("or choose one from your Mac")
                            .font(.rowDetail)
                            .foregroundStyle(.secondary)
                    }

                    Button("Choose File…") {
                        selectFile()
                    }
                    .buttonStyle(.secondaryAction)
                }
                .frame(maxWidth: .infinity)
                .frame(height: 260)
                .background(shape.fill(isDropTargeted ? MonochromeStyle.selectedCardFill : MonochromeStyle.insetFill))
                .overlay(
                    shape.strokeBorder(
                        isDropTargeted ? Color.primary.opacity(0.55) : Color.primary.opacity(0.18),
                        style: StrokeStyle(lineWidth: 1.5, dash: [7, 6])
                    )
                )
                .animation(.easeOut(duration: 0.15), value: isDropTargeted)
            }
            
            Text("Supported formats: WAV, MP3, M4A, AIFF, MP4, MOV, AAC, FLAC, CAF, AMR, OGG, OPUS, 3GP")
                .font(.metaLabel)
                .foregroundStyle(MonochromeStyle.tertiaryText)
                .padding(.horizontal, Spacing.xxs)
        }
    }

    private var selectedFileCard: some View {
        HStack(alignment: .top, spacing: 14) {
            IconTile(systemName: "waveform", size: 44, isProminent: true)

            VStack(alignment: .leading, spacing: Spacing.m) {
                VStack(alignment: .leading, spacing: 3) {
                    Text(selectedAudioURL?.lastPathComponent ?? "")
                        .font(.cardTitle)
                        .lineLimit(2)
                        .truncationMode(.middle)

                    if !canTranscribeSelectedAudioFile, let currentTranscriptionModel {
                        Text("\(currentTranscriptionModel.displayName) only supports live recorder transcription.")
                            .font(.rowDetail)
                            .foregroundStyle(.secondary)
                    } else {
                        Text("Ready to transcribe")
                            .font(.rowDetail)
                            .foregroundStyle(.secondary)
                    }
                }

                // Action Buttons in a row
                HStack(spacing: Spacing.s) {
                    Button("Start Transcription") {
                        if let url = selectedAudioURL {
                            transcriptionManager.startProcessing(
                                url: url,
                                modelContext: modelContext,
                                engine: engine
                            )
                        }
                    }
                    .buttonStyle(.primaryAction)
                    .disabled(!canTranscribeSelectedAudioFile)
                    
                    Button("Choose Different File") {
                        selectedAudioURL = nil
                        isAudioFileSelected = false
                    }
                    .buttonStyle(.secondaryAction)
                }
            }

            Spacer(minLength: 0)
        }
        .padding(Spacing.card)
        .surfaceCard()
    }
    
    private var processingView: some View {
        HStack(spacing: 14) {
            ProgressView()
                .controlSize(.small)
            Text(transcriptionManager.processingPhase.message)
                .font(.rowTitleEmphasized)
            Spacer(minLength: 0)
        }
        .padding(Spacing.card)
        .frame(minHeight: 72)
        .surfaceCard()
    }
    
    private func selectFile() {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        panel.canChooseFiles = true
        panel.allowedContentTypes = [
            .audio, .movie
        ]
        
        if panel.runModal() == .OK {
            if let url = panel.url {
                selectedAudioURL = url
                isAudioFileSelected = true
            }
        }
    }
    
    private func handleDroppedFile(_ providers: [NSItemProvider]) {
        guard let provider = providers.first else { return }
        
        // List of type identifiers to try
        let typeIdentifiers = [
            UTType.fileURL.identifier,
            UTType.audio.identifier,
            UTType.movie.identifier,
            UTType.data.identifier,
            "public.file-url"
        ]
        
        // Try each type identifier
        for typeIdentifier in typeIdentifiers {
            if provider.hasItemConformingToTypeIdentifier(typeIdentifier) {
                provider.loadItem(forTypeIdentifier: typeIdentifier, options: nil) { (item, error) in
                    if let error = error {
                        audioTranscribeLogger.error("Error loading dropped file with type \(typeIdentifier, privacy: .public): \(error.localizedDescription, privacy: .public)")
                        return
                    }
                    
                    var fileURL: URL?
                    
                    if let url = item as? URL {
                        fileURL = url
                    } else if let data = item as? Data {
                        // Try to create URL from data
                        if let url = URL(dataRepresentation: data, relativeTo: nil) {
                            fileURL = url
                        } else if let urlString = String(data: data, encoding: .utf8),
                                  let url = URL(string: urlString) {
                            fileURL = url
                        }
                    } else if let urlString = item as? String {
                        fileURL = URL(string: urlString)
                    }
                    
                    if let finalURL = fileURL {
                        DispatchQueue.main.async {
                            self.validateAndSetAudioFile(finalURL)
                        }
                        return
                    }
                }
                break // Stop trying other types once we find a compatible one
            }
        }
    }
    
    private func validateAndSetAudioFile(_ url: URL) {
        audioTranscribeLogger.debug("Attempting to validate file: \(url.path, privacy: .private)")

        // Check if file exists
        guard FileManager.default.fileExists(atPath: url.path) else {
            audioTranscribeLogger.warning("File does not exist at path: \(url.path, privacy: .private)")
            return
        }

        // Try to access security scoped resource
        let accessing = url.startAccessingSecurityScopedResource()
        defer {
            if accessing {
                url.stopAccessingSecurityScopedResource()
            }
        }

        // Validate file type
        guard SupportedMedia.isSupported(url: url) else { return }

        audioTranscribeLogger.debug("File validated successfully: \(url.lastPathComponent, privacy: .private)")
        selectedAudioURL = url
        isAudioFileSelected = true
    }
}
