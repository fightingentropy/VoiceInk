import Foundation
import Security
import os

/// Stores and retrieves API keys in the Keychain.
///
/// Signed builds use the data-protection keychain (iCloud-syncable). Local and
/// open-source builds, and signed builds without a keychain-access-groups
/// entitlement, use the user's file-based login keychain, because the
/// data-protection keychain does not persist across unsigned rebuilds. Secrets
/// are never written to UserDefaults. Older builds did; those entries are moved
/// into the keychain once, and removed only after a verified read-back.
final class KeychainService: @unchecked Sendable {
    /// When the app is only hosting tests (`make test` runs them inside the
    /// unsigned VoiceInk.app, which shares the real bundle id), the shared
    /// instance uses an in-memory store and an empty throwaway defaults suite,
    /// so app startup never migrates or deletes the user's real keys.
    static let shared: KeychainService = isHostingTests() ? isolatedForTests() : KeychainService()

    static let legacyDefaultsPrefix = "LocalKeychain_"

    /// True for the shared instance created while hosting tests.
    private(set) var isIsolatedForTests = false

    static func isHostingTests(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        xcTestLoaded: Bool = NSClassFromString("XCTestCase") != nil
    ) -> Bool {
        environment["XCTestConfigurationFilePath"] != nil || xcTestLoaded
    }

    private static func isolatedForTests() -> KeychainService {
        // Never written to (secrets are not stored in UserDefaults), so no
        // preferences file is created. The name is unique and never the app's
        // bundle id or the global domain, so the initialiser cannot fail.
        let suite = "com.fightingentropy.VoiceInk.tests.keychain.\(UUID().uuidString)"
        let store = InMemorySecretStore()
        let service = KeychainService(
            store: store,
            fileStore: store,
            usingFileKeychain: true,
            defaults: UserDefaults(suiteName: suite)!,
            legacyPrefix: legacyDefaultsPrefix,
            reportError: { _ in }
        )
        service.isIsolatedForTests = true
        return service
    }
    private static let serviceName = "com.fightingentropy.VoiceInk"

    private let logger = Logger(subsystem: "com.fightingentropy.voiceink", category: "KeychainService")
    private let defaults: UserDefaults
    private let legacyPrefix: String
    private let fileStore: SecretStore
    private let reportError: (String) -> Void

    private let lock = NSLock()
    private var store: SecretStore
    private var usingFileKeychain: Bool
    private var migrationAttempted = false

    private convenience init() {
        let fileBased = Self.shouldUseFileKeychain()
        self.init(
            store: SecItemSecretStore(service: Self.serviceName, useDataProtectionKeychain: !fileBased),
            fileStore: SecItemSecretStore(service: Self.serviceName, useDataProtectionKeychain: false),
            usingFileKeychain: fileBased,
            defaults: .standard,
            legacyPrefix: Self.legacyDefaultsPrefix,
            reportError: { message in
                Task { @MainActor in
                    NotificationManager.shared.showNotification(title: message, type: .error, duration: 8.0)
                }
            }
        )
    }

    init(
        store: SecretStore,
        fileStore: SecretStore,
        usingFileKeychain: Bool,
        defaults: UserDefaults,
        legacyPrefix: String,
        reportError: @escaping (String) -> Void
    ) {
        self.store = store
        self.fileStore = fileStore
        self.usingFileKeychain = usingFileKeychain
        self.defaults = defaults
        self.legacyPrefix = legacyPrefix
        self.reportError = reportError
    }

    // MARK: - Public API

    /// Saves a string value to the Keychain.
    @discardableResult
    func save(_ value: String, forKey key: String, syncable: Bool = true) -> Bool {
        guard let data = value.data(using: .utf8) else {
            logger.error("Failed to convert value to data for key: \(key, privacy: .public)")
            return false
        }
        return save(data: data, forKey: key, syncable: syncable)
    }

    /// Saves data to the Keychain. On failure nothing is written elsewhere and
    /// any not yet migrated UserDefaults copy is left as it was. If the write
    /// failed, the previous Keychain value is untouched too; if only the
    /// read-back failed, the Keychain may already hold the new value and the
    /// error says so.
    @discardableResult
    func save(data: Data, forKey key: String, syncable: Bool = true) -> Bool {
        ensureMigrated()
        var wrote = false
        do {
            try perform { store, sync in
                wrote = false
                try store.write(data, account: key, syncable: sync && syncable)
                wrote = true
                guard try store.read(account: key, syncable: sync && syncable) == data else {
                    throw SecretStoreError(status: errSecInternalComponent)
                }
            }
        } catch {
            logger.error("Failed to save keychain item for key: \(key, privacy: .public), wrote: \(wrote, privacy: .public), status: \((error as? SecretStoreError)?.status ?? -1, privacy: .public)")
            if wrote {
                reportError("The API key was written to the Keychain but could not be read back to confirm it. Check the key and save it again.")
            } else {
                reportError("Could not save the API key to the Keychain. Nothing was changed.")
            }
            return false
        }
        // The keychain now holds a verified copy; drop any plaintext leftover
        // and any backup of an older copy that conflicted with it.
        defaults.removeObject(forKey: legacyPrefix + key)
        _ = try? perform { store, _ in
            try store.delete(account: LegacyDefaultsMigrator.backupAccount(for: key), syncable: false)
        }
        logger.info("Successfully saved keychain item for key: \(key, privacy: .public)")
        return true
    }

    /// Retrieves a string value from the Keychain.
    func getString(forKey key: String, syncable: Bool = true) -> String? {
        guard let data = getData(forKey: key, syncable: syncable) else {
            return nil
        }
        return String(data: data, encoding: .utf8)
    }

    /// Retrieves data from the Keychain. If a legacy UserDefaults copy could not
    /// be migrated yet, it is returned read-only so the key keeps working.
    func getData(forKey key: String, syncable: Bool = true) -> Data? {
        ensureMigrated()
        do {
            if let data = try perform({ store, sync in try store.read(account: key, syncable: sync && syncable) }) {
                return data
            }
        } catch {
            logger.error("Failed to retrieve keychain item for key: \(key, privacy: .public), status: \((error as? SecretStoreError)?.status ?? -1, privacy: .public)")
        }
        return defaults.data(forKey: legacyPrefix + key)
    }

    /// Deletes an item from the Keychain (and any backup or legacy UserDefaults
    /// copy). On failure nothing is removed and, unless `reportFailure` is
    /// false, an error is shown.
    @discardableResult
    func delete(forKey key: String, syncable: Bool = true, reportFailure: Bool = true) -> Bool {
        ensureMigrated()
        do {
            try perform { store, sync in
                try store.delete(account: key, syncable: sync && syncable)
                try store.delete(account: LegacyDefaultsMigrator.backupAccount(for: key), syncable: false)
            }
        } catch {
            logger.error("Failed to delete keychain item for key: \(key, privacy: .public), status: \((error as? SecretStoreError)?.status ?? -1, privacy: .public)")
            if reportFailure {
                reportError("Could not remove the API key from the Keychain. It is still saved.")
            }
            return false
        }
        defaults.removeObject(forKey: legacyPrefix + key)
        return true
    }

    /// Checks if a key exists.
    func exists(forKey key: String, syncable: Bool = true) -> Bool {
        getData(forKey: key, syncable: syncable) != nil
    }

    // MARK: - Migration

    /// Moves legacy UserDefaults secrets into the active keychain, once per launch.
    func ensureMigrated() {
        lock.lock()
        if migrationAttempted {
            lock.unlock()
            return
        }
        migrationAttempted = true
        lock.unlock()

        var migrator = LegacyDefaultsMigrator(defaults: defaults, prefix: legacyPrefix, store: currentStore().store)
        migrator.syncable = !currentStore().fileBased
        guard !migrator.pendingAccounts().isEmpty else { return }

        var report = migrator.migrate()
        if report.sawMissingEntitlement, !currentStore().fileBased {
            useFileKeychain()
            migrator = LegacyDefaultsMigrator(defaults: defaults, prefix: legacyPrefix, store: fileStore)
            report = migrator.migrate()
        }

        if !report.migrated.isEmpty {
            logger.info("Moved \(report.migrated.count, privacy: .public) API key(s) from UserDefaults to the Keychain")
        }
        if !report.keptAsBackup.isEmpty {
            logger.notice("Moved \(report.keptAsBackup.count, privacy: .public) conflicting API key copy(ies) from UserDefaults to a Keychain backup")
            reportError("An older saved API key did not match the one in the Keychain. The Keychain key is still used and the other copy was moved into the Keychain. If the key does not work, enter it again.")
        }
        if !report.failed.isEmpty {
            logger.error("Could not move \(report.failed.count, privacy: .public) API key(s) to the Keychain; they stay in UserDefaults for now")
            reportError("Could not move saved API keys into the Keychain. They were left in place and will be retried next launch.")
        }
    }

    // MARK: - Private Helpers

    private func currentStore() -> (store: SecretStore, fileBased: Bool) {
        lock.lock()
        defer { lock.unlock() }
        return (store, usingFileKeychain)
    }

    private func useFileKeychain() {
        lock.lock()
        store = fileStore
        usingFileKeychain = true
        lock.unlock()
    }

    /// Runs an operation on the active store. A data-protection keychain that
    /// reports a missing entitlement switches to the file keychain and retries.
    private func perform<T>(_ operation: (SecretStore, Bool) throws -> T) throws -> T {
        let current = currentStore()
        do {
            return try operation(current.store, !current.fileBased)
        } catch let error as SecretStoreError where error.isMissingEntitlement && !current.fileBased {
            useFileKeychain()
            return try operation(fileStore, false)
        }
    }

    private static func shouldUseFileKeychain() -> Bool {
        #if !LOCAL_BUILD && !OPEN_SOURCE_DISTRIBUTION
        guard let task = SecTaskCreateFromSelf(nil),
              let accessGroups = SecTaskCopyValueForEntitlement(task, "keychain-access-groups" as CFString, nil) as? [String],
              !accessGroups.isEmpty else {
            return true
        }
        return false
        #else
        true
        #endif
    }
}
