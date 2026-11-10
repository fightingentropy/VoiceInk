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
