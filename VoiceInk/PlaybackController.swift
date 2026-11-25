import AppKit
import Combine
import Foundation
import SwiftUI
import MediaRemoteAdapter
@MainActor
class PlaybackController: ObservableObject {
    static let shared = PlaybackController()
    private var mediaController: MediaRemoteAdapter.MediaController
    private var wasPlayingWhenRecordingStarted = false
    private var isMediaPlaying = false
    private var lastKnownTrackInfo: TrackInfo?
    private var originalMediaAppBundleId: String?
    private var resumeTask: Task<Void, Never>?
    /// True once the media-remote listener has reported after this app sent its pause.
    /// Until then the last known state is stale and says nothing about the user.
    private var trackInfoReceivedSincePause = false

    @Published var isPauseMediaEnabled: Bool = UserDefaults.standard.bool(forKey: "isPauseMediaEnabled") {
        didSet {
            UserDefaults.standard.set(isPauseMediaEnabled, forKey: "isPauseMediaEnabled")

            if isPauseMediaEnabled {
                startMediaTracking()
            } else {
                stopMediaTracking()
            }
        }
    }
    
    private init() {
        mediaController = MediaRemoteAdapter.MediaController()

        setupMediaControllerCallbacks()

        if isPauseMediaEnabled {
            startMediaTracking()
        }
    }
    
    private func setupMediaControllerCallbacks() {
        mediaController.onTrackInfoReceived = { [weak self] trackInfo in
            self?.isMediaPlaying = trackInfo.payload.isPlaying ?? false
            self?.lastKnownTrackInfo = trackInfo
            self?.trackInfoReceivedSincePause = true
        }
        
        mediaController.onListenerTerminated = { }
    }
    
    private func startMediaTracking() {
        mediaController.startListening()
    }
    
    private func stopMediaTracking() {
        mediaController.stopListening()
        isMediaPlaying = false
        lastKnownTrackInfo = nil
        wasPlayingWhenRecordingStarted = false
        originalMediaAppBundleId = nil
    }
    
    func pauseMedia() async {
        resumeTask?.cancel()
        resumeTask = nil

        wasPlayingWhenRecordingStarted = false
        originalMediaAppBundleId = nil

        guard isPauseMediaEnabled,
              isMediaPlaying,
              lastKnownTrackInfo?.payload.isPlaying == true,
              let bundleId = lastKnownTrackInfo?.payload.bundleIdentifier else {
            return
        }

        wasPlayingWhenRecordingStarted = true
        originalMediaAppBundleId = bundleId

        try? await Task.sleep(nanoseconds: 50_000_000)

        trackInfoReceivedSincePause = false
        mediaController.pause()
    }

    /// Whether to send the resume key after this app paused the media: only once the
    /// listener has reported since our pause and says the same app is now paused.
    /// With no report the pause changed nothing (the "playing" state was stale, e.g.
    /// a video that ended or a closed tab), and a Play key with no now-playing app
    /// makes macOS open Apple Music.
    nonisolated static func shouldResumeAfterOwnPause(
        reportedSincePause: Bool,
        currentBundleId: String?,
        currentIsPlaying: Bool?,
        pausedBundleId: String
    ) -> Bool {
        guard reportedSincePause else { return false }
        return currentBundleId == pausedBundleId && currentIsPlaying == false
    }

    /// How long a resume waits for the listener to report our pause, so a very
    /// short recording that ends before the report still resumes.
    private static let pauseReportTimeout: Duration = .seconds(1)

    func resumeMedia() async {
        let shouldResume = wasPlayingWhenRecordingStarted
        let originalBundleId = originalMediaAppBundleId
        let delay = MediaController.shared.audioResumptionDelay

        defer {
            wasPlayingWhenRecordingStarted = false
            originalMediaAppBundleId = nil
        }

        guard isPauseMediaEnabled,
              shouldResume,
              let bundleId = originalBundleId else {
            return
        }

        guard isAppStillRunning(bundleId: bundleId) else {
            return
        }

        let task = Task { @MainActor in
            try? await Task.sleep(nanoseconds: UInt64(delay * 1_000_000_000))

            if Task.isCancelled {
                return
            }

            let deadline = ContinuousClock.now + Self.pauseReportTimeout
            while !trackInfoReceivedSincePause && ContinuousClock.now < deadline {
                try? await Task.sleep(for: .milliseconds(50))
                if Task.isCancelled {
                    return
                }
            }

            // Decided after the delay so the listener has had time to report our pause.
            guard Self.shouldResumeAfterOwnPause(
                reportedSincePause: trackInfoReceivedSincePause,
                currentBundleId: lastKnownTrackInfo?.payload.bundleIdentifier,
                currentIsPlaying: lastKnownTrackInfo?.payload.isPlaying,
                pausedBundleId: bundleId
            ) else { return }

            Self.sendMediaPlayPauseKey()
        }

        resumeTask = task
        await task.value
    }

    /// Resume media this app paused, immediately, when the app quits
    /// mid-recording (the delayed resume would never run).
    func resumeMediaForTermination() {
        resumeTask?.cancel()
        resumeTask = nil

        defer {
            wasPlayingWhenRecordingStarted = false
            originalMediaAppBundleId = nil
        }

        guard isPauseMediaEnabled,
              wasPlayingWhenRecordingStarted,
              let bundleId = originalMediaAppBundleId,
              isAppStillRunning(bundleId: bundleId),
              Self.shouldResumeAfterOwnPause(
                reportedSincePause: trackInfoReceivedSincePause,
                currentBundleId: lastKnownTrackInfo?.payload.bundleIdentifier,
                currentIsPlaying: lastKnownTrackInfo?.payload.isPlaying,
                pausedBundleId: bundleId
              ) else {
            return
        }

        Self.sendMediaPlayPauseKey()
    }

    /// Simulate the hardware media Play/Pause key (NX_KEYTYPE_PLAY = 16).
    /// Some apps (e.g. Plexamp) ignore the MediaRemote `play` command but
    /// respond to the same HID key event the physical F8 key produces.
    private static func sendMediaPlayPauseKey() {
        func post(down: Bool) {
            let flags: UInt = down ? 0xa00 : 0xb00
            let data1 = Int((16 << 16) | ((down ? 0xa : 0xb) << 8))
            let event = NSEvent.otherEvent(
                with: .systemDefined,
                location: .zero,
                modifierFlags: NSEvent.ModifierFlags(rawValue: flags),
                timestamp: 0,
                windowNumber: 0,
                context: nil,
                subtype: 8,
                data1: data1,
                data2: -1
            )
            event?.cgEvent?.post(tap: .cghidEventTap)
        }
        post(down: true)
        post(down: false)
    }

    private func isAppStillRunning(bundleId: String) -> Bool {
        let runningApps = NSWorkspace.shared.runningApplications
        return runningApps.contains { $0.bundleIdentifier == bundleId }
    }
}

