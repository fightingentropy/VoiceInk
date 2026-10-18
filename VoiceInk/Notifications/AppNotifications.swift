import Foundation

extension Notification.Name {
    static let AppSettingsDidChange = Notification.Name("appSettingsDidChange")
    static let languageDidChange = Notification.Name("languageDidChange")
    static let toggleMiniRecorder = Notification.Name("toggleMiniRecorder")
    static let cancelMiniRecorder = Notification.Name("cancelMiniRecorder")
    static let didChangeModel = Notification.Name("didChangeModel")
    static let navigateToDestination = Notification.Name("navigateToDestination")
    static let openFileForTranscription = Notification.Name("openFileForTranscription")
    static let audioDeviceSwitchRequired = Notification.Name("audioDeviceSwitchRequired")
    static let localModelDidUse = Notification.Name("localModelDidUse")
    static let cohereTranscribeAvailabilityDidChange = Notification.Name("cohereTranscribeAvailabilityDidChange")
}
