import Foundation
import Testing
@testable import VoiceInk

struct MediaControllerTests {
    private final class FakeOutput: @unchecked Sendable {
        var muted: Bool
        init(muted: Bool) { self.muted = muted }
    }

    private func makeController(_ output: FakeOutput) -> MediaController {
        MediaController(
            isSystemMuteEnabled: true,
            readMuted: { output.muted },
            writeMuted: { output.muted = $0; return true }
        )
    }

    @Test
    func terminationUnmutesAudioMutedForRecording() async {
        let output = FakeOutput(muted: false)
        let controller = makeController(output)

        _ = await controller.muteSystemAudio()
        #expect(output.muted)

        controller.restoreSystemAudioForTermination()
        #expect(!output.muted)
    }

    @Test
    func terminationLeavesAudioTheUserMutedThemselves() async {
        let output = FakeOutput(muted: true)
        let controller = makeController(output)

        _ = await controller.muteSystemAudio()
        controller.restoreSystemAudioForTermination()

        #expect(output.muted)
    }
}

@MainActor
struct RecorderDuckingTests {
    private final class Log {
        var events: [String] = []
    }

    @Test
    func cancellingBeforeThePauseFinishesSkipsTheMute() async {
        let log = Log()
        let task = Recorder.startDucking(
            pause: {
                try? await Task.sleep(nanoseconds: 50_000_000)
                log.events.append("pause")
            },
            mute: { log.events.append("mute") }
        )
        task.cancel()
        await task.value
        #expect(log.events == ["pause"])
    }

    @Test
    func uncancelledDuckingPausesThenMutes() async {
        let log = Log()
        let task = Recorder.startDucking(
            pause: { log.events.append("pause") },
            mute: { log.events.append("mute") }
        )
        await task.value
        #expect(log.events == ["pause", "mute"])
    }

    @Test
    func resumeOnlyAfterTheSameAppReportsOurPause() {
        let id = "com.example.player"
        // Pause never reported back: the playing state was stale and nothing was
        // paused, so no Play key (it would open Apple Music).
        #expect(!PlaybackController.shouldResumeAfterOwnPause(
            reportedSincePause: false, currentBundleId: id, currentIsPlaying: true, pausedBundleId: id))
        #expect(!PlaybackController.shouldResumeAfterOwnPause(
            reportedSincePause: false, currentBundleId: nil, currentIsPlaying: nil, pausedBundleId: id))
        // Reported paused: resume.
        #expect(PlaybackController.shouldResumeAfterOwnPause(
            reportedSincePause: true, currentBundleId: id, currentIsPlaying: false, pausedBundleId: id))
        // Reported playing after our pause: the user resumed it, leave it alone.
        #expect(!PlaybackController.shouldResumeAfterOwnPause(
            reportedSincePause: true, currentBundleId: id, currentIsPlaying: true, pausedBundleId: id))
        // Another app took over.
        #expect(!PlaybackController.shouldResumeAfterOwnPause(
            reportedSincePause: true, currentBundleId: "other", currentIsPlaying: false, pausedBundleId: id))
    }
}
