import CoreAudio
import Testing
@testable import VoiceInk

struct AudioDeviceSwitchTests {
    @Test
    func systemDefaultRecordingStaysPutWhileItsDeviceIsPresent() {
        #expect(
            AudioDeviceManager.systemDefaultSwitchTarget(
                recordingDeviceID: 10,
                availableDeviceIDs: [10, 20],
                systemDefaultDeviceID: 20,
                fallbackDeviceID: 20
            ) == nil
        )
    }

    @Test
    func systemDefaultRecordingMovesToNewDefaultWhenDeviceDisappears() {
        #expect(
            AudioDeviceManager.systemDefaultSwitchTarget(
                recordingDeviceID: 10,
                availableDeviceIDs: [20, 30],
                systemDefaultDeviceID: 30,
                fallbackDeviceID: 20
            ) == 30
        )
    }

    @Test
    func systemDefaultRecordingFallsBackWhenDefaultIsUnavailable() {
        #expect(
            AudioDeviceManager.systemDefaultSwitchTarget(
                recordingDeviceID: 10,
                availableDeviceIDs: [20],
                systemDefaultDeviceID: 10,
                fallbackDeviceID: 20
            ) == 20
        )
    }

    @Test
    func noSwitchTargetWhenNothingIsRecordingOrNothingIsAvailable() {
        #expect(
            AudioDeviceManager.systemDefaultSwitchTarget(
                recordingDeviceID: nil,
                availableDeviceIDs: [20],
                systemDefaultDeviceID: 20,
                fallbackDeviceID: 20
            ) == nil
        )
        #expect(
            AudioDeviceManager.systemDefaultSwitchTarget(
                recordingDeviceID: 10,
                availableDeviceIDs: [],
                systemDefaultDeviceID: nil,
                fallbackDeviceID: nil
            ) == nil
        )
    }
}
