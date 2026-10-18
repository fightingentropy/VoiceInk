//
//  VoiceInkTests.swift
//  VoiceInkTests
//
//  Created by Prakash Joshi on 15/10/2024.
//

import Foundation
import Testing
@testable import VoiceInk

struct VoiceInkTests {

    @Test func removedMiddleClickPreferencesAreCleared() {
        let suiteName = "VoiceInkTests.middleClickMigration.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        defaults.set(true, forKey: "isMiddleClickToggleEnabled")
        defaults.set(200, forKey: "middleClickActivationDelay")

        AppDefaults.clearRemovedFeatureValues(in: defaults)

        #expect(defaults.object(forKey: "isMiddleClickToggleEnabled") == nil)
        #expect(defaults.object(forKey: "middleClickActivationDelay") == nil)
    }

    @Test func appStoragePathsStayInsideVoiceInkAppSupportFolder() async throws {
        let appSupportPath = AppStoragePaths.applicationSupportDirectory.path

        #expect(appSupportPath.contains("/Library/Application Support/com.fightingentropy.VoiceInk"))
        #expect(!AppStoragePaths.customSoundsDirectory.path.contains("/Library/Application Support/VoiceInk/"))
        #expect(AppStoragePaths.recordingsDirectory.deletingLastPathComponent() == AppStoragePaths.applicationSupportDirectory)
        #expect(AppStoragePaths.modelsDirectory.deletingLastPathComponent() == AppStoragePaths.applicationSupportDirectory)
        #expect(AppStoragePaths.cohereTranscribeDirectory.deletingLastPathComponent() == AppStoragePaths.modelsDirectory)
    }

    @Test func miniRecorderWaveformUsesAFixedCompactPill() {
        #expect(MiniRecorderWaveformLayout.pillSize == CGSize(width: 84, height: 28))
        #expect(MiniRecorderWaveformLayout.panelSize == CGSize(width: 96, height: 40))
        #expect(MiniRecorderPanel.initialContentSize == MiniRecorderWaveformLayout.panelSize)
    }

    @Test func miniRecorderWaveformRespondsToLiveInputEnergy() {
        let quietAmplitude = AudioVisualizerDynamics.liveAmplitude(
            audioMeter: AudioMeter(averagePower: 0.05, peakPower: 0.08),
            index: 7,
            barCount: 15,
            time: 10
        )
        let speakingAmplitude = AudioVisualizerDynamics.liveAmplitude(
            audioMeter: AudioMeter(averagePower: 0.65, peakPower: 0.85),
            index: 7,
            barCount: 15,
            time: 10
        )

        #expect(quietAmplitude == 0)
        #expect(speakingAmplitude > quietAmplitude)
        #expect(speakingAmplitude <= 1)
    }

    @Test func dismissIntentRoutesThroughRecorderCancellation() {
        #expect(DismissMiniRecorderIntent.cancellationNotification == .cancelMiniRecorder)
        #expect(DismissMiniRecorderIntent.cancellationNotification != .dismissMiniRecorder)
    }

}
