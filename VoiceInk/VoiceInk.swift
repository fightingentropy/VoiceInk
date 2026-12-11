import SwiftUI
import SwiftData
import AppKit
import OSLog
import AppIntents
import Security

@main
enum VoiceInkMain {
    @MainActor
    static func main() {
        // XCTest needs the AppKit event loop. Starting the SwiftUI app would also
        // open windows, create a status item and listen for the user's shortcuts.
        // Only the opt-in snapshot suite needs the real window.
        if KeychainService.isHostingTests(),
           (ProcessInfo.processInfo.environment["VOICEINK_SNAPSHOT_DIR"] ?? "").isEmpty {
            AppDefaults.registerDefaults(clearingRemovedValues: false)
            NSApplication.shared.run()
            return
        }

        VoiceInkApp.main()
    }
}

struct VoiceInkApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var appDelegate
    let container: ModelContainer
    let containerInitializationFailed: Bool

    @StateObject private var engine: VoiceInkEngine
    @StateObject private var transcriptionModelManager: TranscriptionModelManager
    @StateObject private var recorderUIManager: RecorderUIManager
    @StateObject private var hotkeyManager: HotkeyManager
    @StateObject private var menuBarManager: MenuBarManager
    @AppStorage("hasCompletedOnboarding") private var hasCompletedOnboarding = false
    @State private var showMenuBarIcon = true

    // Model prewarm service for optimizing model on wake from sleep
    @StateObject private var prewarmService: ModelPrewarmService

    init() {
        // Signpost the full sync init so cold-launch time can be captured in
        // Instruments (Points of Interest instrument → com.fightingentropy.voiceink.launch).
        let launchSignpost = OSSignposter(subsystem: "com.fightingentropy.voiceink.launch", category: .pointsOfInterest)
        let initState = launchSignpost.beginInterval("app-init")
        defer { launchSignpost.endInterval("app-init", initState) }

        let launchClock = ContinuousClock()
        let initStartedAt = launchClock.now

        // A test host is this app, sharing the installed app's preferences
        // and Application Support folder, so it must not migrate or delete
        // anything there.
        let isHostingTests = KeychainService.isHostingTests()

        AppDefaults.registerDefaults(clearingRemovedValues: !isHostingTests)

        let logger = Logger(subsystem: "com.fightingentropy.voiceink", category: "Initialization")
        let schema = Schema([
            Transcription.self,
            WordReplacement.self
        ])
        var initializationFailed = false

        // Attempt 1: Persist dictionary data while keeping transcript objects
        // memory-only. VoiceInk never opens or writes a transcript history store.
        if let persistentContainer = Self.createPersistentContainer(schema: schema, logger: logger) {
            container = persistentContainer
        }
        // Attempt 2: Try in-memory storage
        else if let memoryContainer = Self.createInMemoryContainer(schema: schema, logger: logger) {
            container = memoryContainer

            logger.warning("Using in-memory storage as fallback. Dictionary changes will not persist between sessions.")

            // Show alert to user about storage issue
            DispatchQueue.main.async {
                let alert = NSAlert()
                alert.messageText = "Storage Warning"
                alert.informativeText = "VoiceInk couldn't access its storage location. Dictionary changes will not be saved between sessions."
                alert.alertStyle = .warning
                alert.addButton(withTitle: "OK")
                alert.runModal()
            }
        }
        // All attempts failed
        else {
            logger.critical("ModelContainer initialization failed")
            initializationFailed = true

            // Create minimal in-memory container to satisfy initialization
            let config = ModelConfiguration(schema: schema, isStoredInMemoryOnly: true)
            container = (try? ModelContainer(for: schema, configurations: [config])) ?? {
                preconditionFailure("Unable to create ModelContainer. SwiftData is unavailable.")
            }()
        }

        containerInitializationFailed = initializationFailed

        // 1. Create model managers
        let transcriptionModelManager = TranscriptionModelManager()

        // 2. Create UI manager
        let recorderUIManager = RecorderUIManager()

        // 3. Create engine
        let engine = VoiceInkEngine(
            modelContext: container.mainContext,
            transcriptionModelManager: transcriptionModelManager
        )

        // 4. Configure circular deps
        recorderUIManager.configure(engine: engine, recorder: engine.recorder)
        engine.recorderUIManager = recorderUIManager

        // 5. Publish managers now; populate their caches asynchronously after the
        // window appears so disk enumeration doesn't block first paint.
        _transcriptionModelManager = StateObject(wrappedValue: transcriptionModelManager)
        _recorderUIManager = StateObject(wrappedValue: recorderUIManager)
        _engine = StateObject(wrappedValue: engine)

        // 7. Create other services that depend on engine
        let hotkeyManager = HotkeyManager(engine: engine, recorderUIManager: recorderUIManager)
        _hotkeyManager = StateObject(wrappedValue: hotkeyManager)

        let menuBarManager = MenuBarManager()
        _menuBarManager = StateObject(wrappedValue: menuBarManager)

        let prewarmService = ModelPrewarmService(engine: engine)
        _prewarmService = StateObject(wrappedValue: prewarmService)

        appDelegate.menuBarManager = menuBarManager
        appDelegate.engine = engine

        // Ensure no lingering recording state from previous runs
        Task {
            await recorderUIManager.resetOnLaunch()
        }

        // Populate model caches after init returns so directory enumeration and
        // UserDefaults lookups don't stall first paint on cold launch.
        Task { @MainActor in
            transcriptionModelManager.refreshAllAvailableModels()
            // Loading the saved selection can migrate it and start a model
            // download.
            if !isHostingTests {
                transcriptionModelManager.loadCurrentTranscriptionModel()
            }
            ClaudeCodeLoginKeeper.shared.start { [weak transcriptionModelManager] in
                transcriptionModelManager?.currentTranscriptionModel?.provider == .claudeCode
            }
        }

        // Reclaim disk from model engines and versions that were removed from
        // the app.
        if !isHostingTests {
            let retiredDirectories = AppStoragePaths.retiredModelDirectories(
                includingCohereV1Weights: AppStoragePaths.isInstalledApp()
            )
            Task.detached(priority: .utility) {
                AppStoragePaths.removeDirectories(retiredDirectories)
            }
        }

        AppShortcuts.updateAppShortcutParameters()

        let initElapsed = launchClock.now - initStartedAt
        let elapsedComps = initElapsed.components
        let initElapsedMs =
            Double(elapsedComps.seconds) * 1_000 +
            Double(elapsedComps.attoseconds) / 1_000_000_000_000_000
        logger.notice("🚀 VoiceInkApp.init completed in \(String(format: "%.1f", initElapsedMs), privacy: .public) ms")
    }

    // MARK: - Container Creation Helpers

    private static func createPersistentContainer(schema: Schema, logger: Logger) -> ModelContainer? {
        do {
            // Create app-specific Application Support directory URL
            let appSupportURL = AppStoragePaths.applicationSupportDirectory

            // Create the directory if it doesn't exist
            try? AppStoragePaths.createDirectoryIfNeeded(at: appSupportURL)

            // Define the only persistent storage location.
            let dictionaryStoreURL = AppStoragePaths.dictionaryStoreURL

            // Transcript values exist only long enough to render imported-file
            // results. They are intentionally never backed by a disk store.
            let transcriptSchema = Schema([Transcription.self])
            let transcriptConfig = ModelConfiguration(
                "default",
                schema: transcriptSchema,
                isStoredInMemoryOnly: true
            )

            // Dictionary configuration
            let dictionarySchema = Schema([WordReplacement.self])
            let dictionaryCloudKit = dictionaryCloudKitDatabase(logger: logger)
            let dictionaryConfig = ModelConfiguration(
                "dictionary",
                schema: dictionarySchema,
                url: dictionaryStoreURL,
                cloudKitDatabase: dictionaryCloudKit
            )

            // Initialize container
            return try ModelContainer(
                for: schema,
                configurations: transcriptConfig, dictionaryConfig
            )
        } catch {
            logger.error("❌ Failed to create persistent ModelContainer: \(error.localizedDescription, privacy: .public)")
            return nil
        }
    }

    private static func createInMemoryContainer(schema: Schema, logger: Logger) -> ModelContainer? {
        do {
            // Transcript configuration
            let transcriptSchema = Schema([Transcription.self])
            let transcriptConfig = ModelConfiguration(
                "default",
                schema: transcriptSchema,
                isStoredInMemoryOnly: true
            )

            // Dictionary configuration
            let dictionarySchema = Schema([WordReplacement.self])
            let dictionaryConfig = ModelConfiguration(
                "dictionary",
                schema: dictionarySchema,
                isStoredInMemoryOnly: true
            )

            return try ModelContainer(for: schema, configurations: transcriptConfig, dictionaryConfig)
        } catch {
            logger.error("❌ Failed to create in-memory ModelContainer: \(error.localizedDescription, privacy: .public)")
            return nil
        }
    }

    private static func dictionaryCloudKitDatabase(logger: Logger) -> ModelConfiguration.CloudKitDatabase {
        #if LOCAL_BUILD || OPEN_SOURCE_DISTRIBUTION
        return .none
        #else
        let containerIdentifier = "iCloud.com.fightingentropy.VoiceInk"

        guard runtimeCloudKitIsAvailable(requiredContainerIdentifier: containerIdentifier, logger: logger) else {
            return .none
        }

        return .private(containerIdentifier)
        #endif
    }

    private static func runtimeCloudKitIsAvailable(requiredContainerIdentifier: String, logger: Logger) -> Bool {
        guard let task = SecTaskCreateFromSelf(nil) else {
            logger.warning("CloudKit disabled because the current code signature could not be inspected.")
            return false
        }

        let services = SecTaskCopyValueForEntitlement(task, "com.apple.developer.icloud-services" as CFString, nil) as? [String]
        let containers = SecTaskCopyValueForEntitlement(task, "com.apple.developer.icloud-container-identifiers" as CFString, nil) as? [String]

        guard services?.contains("CloudKit") == true,
              containers?.contains(requiredContainerIdentifier) == true else {
            logger.notice("CloudKit disabled because the runtime signature does not expose the required iCloud entitlements.")
            return false
        }

        guard let teamIdentifier = signingTeamIdentifier(),
              !teamIdentifier.isEmpty else {
            logger.notice("CloudKit disabled because the runtime signature has no team identifier.")
            return false
        }

        return true
    }

    private static func signingTeamIdentifier() -> String? {
        guard let executableURL = Bundle.main.executableURL else {
            return nil
        }

        var staticCode: SecStaticCode?
        guard SecStaticCodeCreateWithPath(executableURL as CFURL, [], &staticCode) == errSecSuccess,
              let staticCode else {
            return nil
        }

        var signingInfo: CFDictionary?
        guard SecCodeCopySigningInformation(staticCode, SecCSFlags(rawValue: kSecCSSigningInformation), &signingInfo) == errSecSuccess,
              let info = signingInfo as? [String: Any] else {
            return nil
        }

        return info[kSecCodeInfoTeamIdentifier as String] as? String
    }

    var body: some Scene {
        WindowGroup {
            if hasCompletedOnboarding {
                ContentView()
                    .environmentObject(engine)
                    .environmentObject(transcriptionModelManager)
                    .environmentObject(recorderUIManager)
                    .environmentObject(hotkeyManager)
                    .environmentObject(menuBarManager)
                    .modelContainer(container)
                    .onAppear {
                        // Check if container initialization failed
                        if containerInitializationFailed {
                            let alert = NSAlert()
                            alert.messageText = "Critical Storage Error"
                            alert.informativeText = "VoiceInk cannot initialize its storage system. The app cannot continue.\n\nPlease try reinstalling the app or contact support if the issue persists."
                            alert.alertStyle = .critical
                            alert.addButton(withTitle: "Quit")
                            alert.runModal()

                            NSApplication.shared.terminate(nil)
                            return
                        }

                        // Process any pending open-file request now that the main ContentView is ready.
                        if let pendingURL = appDelegate.pendingOpenFileURL {
                            NotificationCenter.default.post(name: .navigateToDestination, object: nil, userInfo: ["destination": "Transcribe Audio"])
                            DispatchQueue.main.asyncAfter(deadline: .now() + 0.3) {
                                NotificationCenter.default.post(name: .openFileForTranscription, object: nil, userInfo: ["url": pendingURL])
                            }
                            appDelegate.pendingOpenFileURL = nil
                        }
                    }
                    .background(WindowAccessor { window in
                        WindowManager.shared.configureWindow(window)
                        DispatchQueue.main.async {
                            menuBarManager.applyActivationPolicy()
                        }
                    })
                    .onDisappear {
                        prewarmService.handleWindowDidDisappear()
                    }
            } else {
                OnboardingView(hasCompletedOnboarding: $hasCompletedOnboarding)
                    .environmentObject(hotkeyManager)
                    .environmentObject(engine)
                    .environmentObject(transcriptionModelManager)
                    .environmentObject(recorderUIManager)
                    .frame(minWidth: 880, minHeight: 780)
                    .background(WindowAccessor { window in
                        if window.identifier == nil || window.identifier != NSUserInterfaceItemIdentifier("com.fightingentropy.voiceink.onboardingWindow") {
                            WindowManager.shared.configureOnboardingPanel(window)
                        }
                    })
            }
        }
        .windowStyle(.hiddenTitleBar)
        .defaultSize(width: 820, height: 600)
        .windowResizability(.contentMinSize)

        MenuBarExtra(isInserted: $showMenuBarIcon) {
            MenuBarView()
                .environmentObject(engine)
                .environmentObject(transcriptionModelManager)
                .environmentObject(recorderUIManager)
                .environmentObject(hotkeyManager)
                .environmentObject(menuBarManager)
        } label: {
            let image: NSImage = {
                let ratio = $0.size.height / $0.size.width
                $0.size.height = 22
                $0.size.width = 22 / ratio
                return $0
            }(NSImage(named: "menuBarIcon")!)

            Image(nsImage: image)
        }
        .menuBarExtraStyle(.menu)
    }
}

struct WindowAccessor: NSViewRepresentable {
    let callback: (NSWindow) -> Void

    func makeNSView(context: Context) -> NSView {
        let view = NSView()
        DispatchQueue.main.async {
            if let window = view.window {
                callback(window)
            }
        }
        return view
    }

    func updateNSView(_ nsView: NSView, context: Context) {}
}
