import AppKit
import Foundation
import SwiftUI
import Testing
@testable import VoiceInk

/// Renders the real main window (as opened by the test host app) for each
/// sidebar page into PNGs. Opt-in only: set `VOICEINK_SNAPSHOT_DIR` (pass it
/// to xcodebuild as `TEST_RUNNER_VOICEINK_SNAPSHOT_DIR`). Not part of `make test`.
@MainActor
struct MainWindowSnapshotTests {
    private static let mainWindowIdentifier = NSUserInterfaceItemIdentifier("com.fightingentropy.voiceink.mainWindow")

    @Test
    func renderMainWindowPages() async throws {
        guard let outputPath = ProcessInfo.processInfo.environment["VOICEINK_SNAPSHOT_DIR"], !outputPath.isEmpty else {
            return
        }
        let outputDirectory = URL(fileURLWithPath: outputPath, isDirectory: true)
        try FileManager.default.createDirectory(at: outputDirectory, withIntermediateDirectories: true)

        var window: NSWindow?
        for _ in 0..<100 {
            window = NSApp.windows.first { $0.identifier == Self.mainWindowIdentifier }
                ?? NSApp.windows.first { $0.contentView is NSHostingView<AnyView> || String(describing: type(of: $0.contentView)).contains("Hosting") }
            if window != nil { break }
            try await Task.sleep(nanoseconds: 100_000_000)
        }
        let mainWindow = try #require(window, "Main window never appeared")

        // Never let snapshot resizing leak into the user's saved window frame.
        mainWindow.setFrameAutosaveName("")
        mainWindow.appearance = NSAppearance(named: .darkAqua)

        let sizes: [(String, NSSize)] = [
            ("default", NSSize(width: 900, height: 640)),
            ("tall", NSSize(width: 1000, height: 1300))
        ]

        let pages: [(String, String)] = [
            ("models", "Models"),
            ("permissions", "Permissions"),
            ("audio", "Audio"),
            ("dictionary", "Dictionary"),
            ("settings", "Settings")
        ]

        for (sizeName, size) in sizes {
            mainWindow.setFrame(NSRect(origin: NSPoint(x: 40, y: 40), size: size), display: true)
            try await Task.sleep(nanoseconds: 300_000_000)

            for (index, page) in pages.enumerated() {
                try await select(page: page.1, index: index, in: mainWindow)
                try await Task.sleep(nanoseconds: 700_000_000)
                try write(mainWindow, to: outputDirectory.appendingPathComponent("\(page.0)-\(sizeName).png"))
            }

            NotificationCenter.default.post(
                name: .navigateToDestination,
                object: nil,
                userInfo: ["destination": "Transcribe Audio"]
            )
            try await Task.sleep(nanoseconds: 700_000_000)
            try write(mainWindow, to: outputDirectory.appendingPathComponent("transcribe-\(sizeName).png"))
        }

        // Extra states at the default size.
        mainWindow.setFrame(NSRect(origin: NSPoint(x: 40, y: 40), size: NSSize(width: 1000, height: 1300)), display: true)
        try await Task.sleep(nanoseconds: 300_000_000)

        try await select(page: "Models", index: 0, in: mainWindow)
        try await Task.sleep(nanoseconds: 700_000_000)
        if let segmented = Self.descendants(of: mainWindow.contentView!).compactMap({ $0 as? NSSegmentedControl }).first {
            segmented.selectedSegment = 1
            _ = segmented.sendAction(segmented.action, to: segmented.target)
            try await Task.sleep(nanoseconds: 700_000_000)
            try write(mainWindow, to: outputDirectory.appendingPathComponent("models-formatting-tall.png"))
        }

        if let sampleAudio = ProcessInfo.processInfo.environment["VOICEINK_SNAPSHOT_AUDIO"] {
            NotificationCenter.default.post(name: .navigateToDestination, object: nil, userInfo: ["destination": "Transcribe Audio"])
            try await Task.sleep(nanoseconds: 500_000_000)
            NotificationCenter.default.post(
                name: .openFileForTranscription,
                object: nil,
                userInfo: ["url": URL(fileURLWithPath: sampleAudio)]
            )
            try await Task.sleep(nanoseconds: 700_000_000)
            try write(mainWindow, to: outputDirectory.appendingPathComponent("transcribe-selected-tall.png"))
        }

        NotificationCenter.default.post(
            name: .navigateToDestination,
            object: nil,
            userInfo: ["destination": "Settings"]
        )

        try await renderGallery(to: outputDirectory)
        try await renderOnboarding(to: outputDirectory)
    }

    private func renderGallery(to outputDirectory: URL) async throws {
        let gallery = VStack(alignment: .leading, spacing: 32) {
            SettingsSection("Expanded rows") {
                ExpandableSettingsRow(
                    isExpanded: .constant(true),
                    isEnabled: .constant(true),
                    icon: "speaker.wave.2",
                    label: "Sound feedback",
                    subtitle: "Play a sound when recording starts and stops"
                ) {
                    CustomSoundSettingsView()
                }
                MonochromeDivider(inset: Spacing.iconRowInset)
                ExpandableSettingsRow(
                    isExpanded: .constant(true),
                    isEnabled: .constant(true),
                    icon: "doc.on.clipboard",
                    label: "Restore clipboard",
                    subtitle: "Put your previous clipboard back after pasting"
                ) {
                    SettingsSubRow(title: "Restore after") {
                        Picker("Restore after", selection: .constant(2.0)) {
                            Text("2 sec").tag(2.0)
                        }
                        .labelsHidden()
                        .fixedSize()
                    }
                }
            }

            SettingsSection("Diagnostics") {
                DiagnosticsSettingsView()
            }

            TranscriptionResultView(
                transcription: Transcription(
                    text: "This is what a finished file transcription looks like. The text is selectable, set at a comfortable reading size, and sits on the same card surface as the rest of the window.",
                    duration: 74
                )
            )
            .frame(height: 260)

            VStack(spacing: 0) {
                ReplacementRow(original: "voice ink, voicing", replacement: "VoiceInk", onDelete: {}, onEdit: {})
                MonochromeDivider().padding(.horizontal, Spacing.card)
                ReplacementRow(original: "my website link", replacement: "https://github.com/fightingentropy/VoiceInk", onDelete: {}, onEdit: {})
            }
            .surfaceCard()

            HStack(spacing: 10) {
                StatusBadge(text: "Default", systemImage: "checkmark", style: .prominent)
                StatusBadge(text: "Signed In", systemImage: "checkmark", style: .positive)
                StatusBadge(text: "Setup Required")
                Button("Set as Default") {}.buttonStyle(.primaryAction(size: .small))
                Button("Configure") {}.buttonStyle(.secondaryAction(size: .small))
                Button("Disabled") {}.buttonStyle(.primaryAction).disabled(true)
            }
        }
        .padding(40)
        .frame(width: 780)
        .background(MonochromeStyle.canvas)
        .environment(\.colorScheme, .dark)

        try await renderStandalone(gallery, size: NSSize(width: 780, height: 1250), to: outputDirectory.appendingPathComponent("gallery.png"))
    }

    private func renderOnboarding(to outputDirectory: URL) async throws {
        let onboarding = OnboardingView(hasCompletedOnboarding: .constant(false))
        try await renderStandalone(
            onboarding,
            size: NSSize(width: 900, height: 780),
            settle: 2_500_000_000,
            to: outputDirectory.appendingPathComponent("onboarding-welcome.png")
        )
    }

    private func renderStandalone<V: View>(
        _ view: V,
        size: NSSize,
        settle: UInt64 = 700_000_000,
        to url: URL
    ) async throws {
        let window = NSWindow(
            contentRect: NSRect(origin: NSPoint(x: 60, y: 60), size: size),
            styleMask: [.titled, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        window.isReleasedWhenClosed = false
        window.titlebarAppearsTransparent = true
        window.appearance = NSAppearance(named: .darkAqua)
        window.contentView = NSHostingView(rootView: view)
        window.orderFrontRegardless()
        try await Task.sleep(nanoseconds: settle)
        try write(window, to: url)
        window.close()
    }

    private func select(page: String, index: Int, in window: NSWindow) async throws {
        if page == "Settings" {
            NotificationCenter.default.post(name: .navigateToDestination, object: nil, userInfo: ["destination": "Settings"])
            return
        }
        guard let contentView = window.contentView else { return }
        let tables = Self.descendants(of: contentView).compactMap { $0 as? NSTableView }
        let table = try #require(tables.first, "No sidebar table found")
        let row = index
        table.selectRowIndexes(IndexSet(integer: row), byExtendingSelection: false)
        // Clicking is the most faithful way to drive SwiftUI's selection binding.
        let rowRect = table.rect(ofRow: row)
        let pointInWindow = table.convert(NSPoint(x: rowRect.midX, y: rowRect.midY), to: nil)
        for type in [NSEvent.EventType.leftMouseDown, .leftMouseUp] {
            if let event = NSEvent.mouseEvent(
                with: type,
                location: pointInWindow,
                modifierFlags: [],
                timestamp: ProcessInfo.processInfo.systemUptime,
                windowNumber: window.windowNumber,
                context: nil,
                eventNumber: 0,
                clickCount: 1,
                pressure: 1
            ) {
                window.sendEvent(event)
            }
        }
    }

    private static func descendants(of view: NSView) -> [NSView] {
        view.subviews + view.subviews.flatMap { descendants(of: $0) }
    }

    private func write(_ window: NSWindow, to url: URL) throws {
        let view = try #require(window.contentView?.superview ?? window.contentView)
        view.layoutSubtreeIfNeeded()
        view.displayIfNeeded()
        let bounds = view.bounds
        let rep = try #require(view.bitmapImageRepForCachingDisplay(in: bounds))
        view.cacheDisplay(in: bounds, to: rep)
        let data = try #require(rep.representation(using: .png, properties: [:]))
        try data.write(to: url)
    }
}
