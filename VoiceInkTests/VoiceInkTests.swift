//
//  VoiceInkTests.swift
//  VoiceInkTests
//
//  Created by Prakash Joshi on 15/10/2024.
//

import AppKit
import Foundation
import Testing
@testable import VoiceInk

struct VoiceInkTests {

    @MainActor
    @Test func ordinaryTestHostRunsWithoutAppWindows() {
        guard (ProcessInfo.processInfo.environment["VOICEINK_SNAPSHOT_DIR"] ?? "").isEmpty else { return }

        let app = NSApplication.shared
        #expect(app.activationPolicy() == .accessory)
        #expect(app.mainWindow == nil)
        #expect(!app.windows.contains { $0.isVisible })
    }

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

    @Test func retiredCohereModelFilesAreCleanedUpButShippedOnesAreNot() {
        let retired = Set(
            AppStoragePaths.retiredModelDirectories(includingCohereV1Weights: true).map(\.standardizedFileURL)
        )
        let v1Directory = AppStoragePaths.cohereTranscribeNativeDirectory
            .appendingPathComponent("beshkenadze--cohere-transcribe-03-2026-mlx-8bit", isDirectory: true)

        #expect(retired.contains(v1Directory.standardizedFileURL))
        for repository in LocalCohereTranscribe2Configuration.pinnedRevisions.keys {
            let shipped = CohereTranscribeModelLocator.appManagedModelDirectory(for: repository)
            #expect(!retired.contains(shipped.standardizedFileURL))
        }
        #expect(!retired.contains(AppStoragePaths.cohereTranscribeNativeDirectory.standardizedFileURL))

        // A build that isn't installed leaves the v1 weights to the installed app.
        let keptByBuilds = Set(
            AppStoragePaths.retiredModelDirectories(includingCohereV1Weights: false).map(\.standardizedFileURL)
        )
        #expect(!keptByBuilds.contains(v1Directory.standardizedFileURL))
        #expect(!keptByBuilds.contains { $0.lastPathComponent.contains("cohere-transcribe-03-2026") })
        #expect(keptByBuilds.isStrictSubset(of: retired))
    }

    @Test func onlyAppsInAnApplicationsFolderCountAsInstalled() {
        let home = URL(fileURLWithPath: "/Users/someone", isDirectory: true)
        func isInstalled(_ path: String) -> Bool {
            AppStoragePaths.isInstalledApp(bundleURL: URL(fileURLWithPath: path, isDirectory: true), homeDirectory: home)
        }

        #expect(isInstalled("/Applications/VoiceInk.app"))
        #expect(isInstalled("/Users/someone/Applications/VoiceInk.app"))
        #expect(!isInstalled("/Users/someone/Library/Developer/Xcode/DerivedData/VoiceInk/Build/Products/Debug/VoiceInk.app"))
        #expect(!isInstalled("/Users/someone/Developer/VoiceInk/.codex-build/cohere2-port/dd-release/Build/Products/Release/VoiceInk.app"))
        #expect(!isInstalled("/Applications/Tools/VoiceInk.app"))
    }

    @Test func removingRetiredDirectoriesDeletesOnlyTheListedOnes() throws {
        let fileManager = FileManager.default
        let root = fileManager.temporaryDirectory
            .appendingPathComponent("VoiceInkTests.retired.\(UUID().uuidString)", isDirectory: true)
        defer { try? fileManager.removeItem(at: root) }
        let retired = root.appendingPathComponent("NativeMLX/old-model", isDirectory: true)
        let partial = root.appendingPathComponent("NativeMLX/old-model.download", isDirectory: true)
        let kept = root.appendingPathComponent("NativeMLX/new-model", isDirectory: true)
        for directory in [retired, partial, kept] {
            try fileManager.createDirectory(at: directory, withIntermediateDirectories: true)
            try Data("weights".utf8).write(to: directory.appendingPathComponent("model.safetensors"))
        }
        let missing = root.appendingPathComponent("NativeMLX/never-downloaded", isDirectory: true)

        AppStoragePaths.removeDirectories([retired, partial, missing], fileManager: fileManager)

        #expect(!fileManager.fileExists(atPath: retired.path))
        #expect(!fileManager.fileExists(atPath: partial.path))
        #expect(fileManager.fileExists(atPath: kept.appendingPathComponent("model.safetensors").path))
        #expect(fileManager.fileExists(atPath: root.appendingPathComponent("NativeMLX").path))
    }

    @Test func retiredCohereOverridesAreCleared() {
        let suiteName = "VoiceInkTests.cohereOverrides.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }
        defaults.set("beshkenadze/cohere-transcribe-03-2026-mlx-fp16", forKey: "LocalCohereTranscribeRepository")
        defaults.set("abc", forKey: "LocalCohereTranscribeRevision")

        AppDefaults.clearRemovedFeatureValues(in: defaults)

        #expect(defaults.object(forKey: "LocalCohereTranscribeRepository") == nil)
        #expect(defaults.object(forKey: "LocalCohereTranscribeRevision") == nil)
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
    }

}
