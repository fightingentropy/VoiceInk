import Foundation
import Security
import Testing
@testable import VoiceInk

/// In-memory store with switchable failures.
private final class FakeSecretStore: SecretStore {
    var items: [String: Data] = [:]
    var failWrites: OSStatus?
    var failReads: OSStatus?
    /// Once set, every read after the next successful write returns garbage.
    var corruptReadBack = false
    var failDeletes: OSStatus?
    /// Once set, every read after the next successful write throws this.
    var failReadsAfterWrite: OSStatus?
    private var wroteOnce = false

    func read(account: String, syncable: Bool) throws -> Data? {
        if let failReads { throw SecretStoreError(status: failReads) }
        if wroteOnce, let failReadsAfterWrite { throw SecretStoreError(status: failReadsAfterWrite) }
        if wroteOnce, corruptReadBack { return Data("wrong".utf8) }
        return items[account]
    }

    func write(_ data: Data, account: String, syncable: Bool) throws {
        if let failWrites { throw SecretStoreError(status: failWrites) }
        items[account] = data
        wroteOnce = true
    }

    func delete(account: String, syncable: Bool) throws {
        if let failDeletes { throw SecretStoreError(status: failDeletes) }
        items[account] = nil
    }
}

private let prefix = "LocalKeychain_"

private func makeDefaults() -> (UserDefaults, () -> Void) {
    let name = "VoiceInkTests.KeychainMigration.\(UUID().uuidString)"
    let defaults = UserDefaults(suiteName: name)!
    return (defaults, { defaults.removePersistentDomain(forName: name) })
}

struct KeychainMigrationTests {
    @Test
    func migratesLegacyKeysAndRemovesThemOnlyAfterVerifiedWrite() {
        let (defaults, cleanup) = makeDefaults()
        defer { cleanup() }
        let store = FakeSecretStore()
        defaults.set(Data("sk-openai".utf8), forKey: prefix + "openAIAPIKey")
        defaults.set(Data("xai-key".utf8), forKey: prefix + "xAIAPIKey")
        defaults.set("unrelated", forKey: "SomethingElse")

        let report = LegacyDefaultsMigrator(defaults: defaults, prefix: prefix, store: store).migrate()

        #expect(Set(report.migrated) == ["openAIAPIKey", "xAIAPIKey"])
        #expect(report.failed.isEmpty)
        #expect(store.items["openAIAPIKey"] == Data("sk-openai".utf8))
        #expect(store.items["xAIAPIKey"] == Data("xai-key".utf8))
        #expect(defaults.object(forKey: prefix + "openAIAPIKey") == nil)
        #expect(defaults.object(forKey: prefix + "xAIAPIKey") == nil)
        #expect(defaults.string(forKey: "SomethingElse") == "unrelated")
    }

    @Test
    func failedKeychainWriteLeavesUserDefaultsValueUntouched() {
        let (defaults, cleanup) = makeDefaults()
        defer { cleanup() }
        let store = FakeSecretStore()
        store.failWrites = errSecInteractionNotAllowed
        defaults.set(Data("sk-openai".utf8), forKey: prefix + "openAIAPIKey")

        let report = LegacyDefaultsMigrator(defaults: defaults, prefix: prefix, store: store).migrate()

        #expect(report.migrated.isEmpty)
        #expect(report.failed["openAIAPIKey"] != nil)
        #expect(defaults.data(forKey: prefix + "openAIAPIKey") == Data("sk-openai".utf8))
    }

    @Test
    func mismatchedReadBackKeepsUserDefaultsValue() {
        let (defaults, cleanup) = makeDefaults()
        defer { cleanup() }
        let store = FakeSecretStore()
        store.corruptReadBack = true
        defaults.set(Data("sk-openai".utf8), forKey: prefix + "openAIAPIKey")

        let report = LegacyDefaultsMigrator(defaults: defaults, prefix: prefix, store: store).migrate()

        #expect(report.migrated.isEmpty)
        #expect(report.failed["openAIAPIKey"] == "keychain read-back did not match")
        #expect(defaults.data(forKey: prefix + "openAIAPIKey") == Data("sk-openai".utf8))
    }

    @Test
    func mismatchedBackupReadBackKeepsUserDefaultsValue() {
        let (defaults, cleanup) = makeDefaults()
        defer { cleanup() }
        let store = FakeSecretStore()
        store.items["openAIAPIKey"] = Data("newer".utf8)
        store.corruptReadBack = true
        defaults.set(Data("older".utf8), forKey: prefix + "openAIAPIKey")

        let report = LegacyDefaultsMigrator(defaults: defaults, prefix: prefix, store: store).migrate()

        #expect(report.keptAsBackup.isEmpty)
        #expect(report.failed["openAIAPIKey"] == "keychain backup read-back did not match")
        #expect(store.items["openAIAPIKey"] == Data("newer".utf8))
        #expect(defaults.data(forKey: prefix + "openAIAPIKey") == Data("older".utf8))
    }

    @Test
    func existingDifferentKeychainValueIsNotOverwrittenAndPlaintextMovesToBackup() {
        let (defaults, cleanup) = makeDefaults()
        defer { cleanup() }
        let store = FakeSecretStore()
        store.items["openAIAPIKey"] = Data("newer".utf8)
        defaults.set(Data("older".utf8), forKey: prefix + "openAIAPIKey")

        let report = LegacyDefaultsMigrator(defaults: defaults, prefix: prefix, store: store).migrate()

        #expect(report.failed.isEmpty)
        #expect(report.keptAsBackup == ["openAIAPIKey"])
        #expect(store.items["openAIAPIKey"] == Data("newer".utf8))
        #expect(store.items[LegacyDefaultsMigrator.backupAccount(for: "openAIAPIKey")] == Data("older".utf8))
        #expect(defaults.object(forKey: prefix + "openAIAPIKey") == nil)
    }

    @Test
    func conflictingCopyStaysInUserDefaultsWhenBackupSlotHoldsAnotherValue() {
        let (defaults, cleanup) = makeDefaults()
        defer { cleanup() }
        let store = FakeSecretStore()
        let backup = LegacyDefaultsMigrator.backupAccount(for: "openAIAPIKey")
        store.items["openAIAPIKey"] = Data("newer".utf8)
        store.items[backup] = Data("first-backup".utf8)
        defaults.set(Data("older".utf8), forKey: prefix + "openAIAPIKey")

        let report = LegacyDefaultsMigrator(defaults: defaults, prefix: prefix, store: store).migrate()

        #expect(report.failed["openAIAPIKey"] != nil)
        #expect(store.items["openAIAPIKey"] == Data("newer".utf8))
        #expect(store.items[backup] == Data("first-backup".utf8))
        #expect(defaults.data(forKey: prefix + "openAIAPIKey") == Data("older".utf8))
    }

    @Test
    func conflictingCopyIsReportedOnceAndNotRetriedNextLaunch() {
        let (defaults, cleanup) = makeDefaults()
        defer { cleanup() }
        let store = FakeSecretStore()
        store.items["openAIAPIKey"] = Data("newer".utf8)
        defaults.set(Data("older".utf8), forKey: prefix + "openAIAPIKey")
        var errors: [String] = []
        func launch() -> KeychainService {
            KeychainService(
                store: store, fileStore: store, usingFileKeychain: true,
                defaults: defaults, legacyPrefix: prefix, reportError: { errors.append($0) }
            )
        }

        #expect(launch().getString(forKey: "openAIAPIKey") == "newer")
        #expect(errors.count == 1)
        #expect(errors.first?.contains("retried") == false)
        #expect(defaults.dictionaryRepresentation().keys.allSatisfy { !$0.hasPrefix(prefix) })

        // Next launch: nothing left to migrate, no further message.
        #expect(launch().getString(forKey: "openAIAPIKey") == "newer")
        #expect(errors.count == 1)
    }

    @Test
    func failedDeleteReturnsFalseReportsErrorAndKeepsKey() {
        let (defaults, cleanup) = makeDefaults()
        defer { cleanup() }
        let store = FakeSecretStore()
        var errors: [String] = []
        let service = KeychainService(
            store: store, fileStore: store, usingFileKeychain: true,
            defaults: defaults, legacyPrefix: prefix, reportError: { errors.append($0) }
        )
        #expect(service.save("sk-key", forKey: "openAIAPIKey"))

        store.failDeletes = errSecInteractionNotAllowed
        #expect(service.delete(forKey: "openAIAPIKey") == false)
        #expect(errors.count == 1)
        #expect(service.getString(forKey: "openAIAPIKey") == "sk-key")

        // Background cleanup of retired keys stays quiet.
        #expect(service.delete(forKey: "cartesiaAPIKey", reportFailure: false) == false)
        #expect(errors.count == 1)
    }

    @Test
    func saveAndDeleteRemoveTheConflictBackup() {
        let (defaults, cleanup) = makeDefaults()
        defer { cleanup() }
        let store = FakeSecretStore()
        let backup = LegacyDefaultsMigrator.backupAccount(for: "openAIAPIKey")
        let service = KeychainService(
            store: store, fileStore: store, usingFileKeychain: true,
            defaults: defaults, legacyPrefix: prefix, reportError: { _ in }
        )

        store.items[backup] = Data("older".utf8)
        #expect(service.save("sk-new", forKey: "openAIAPIKey"))
        #expect(store.items[backup] == nil)

        store.items[backup] = Data("older".utf8)
        #expect(service.delete(forKey: "openAIAPIKey"))
        #expect(store.items.isEmpty)
    }

    @Test
    func serviceNeverWritesSecretsToUserDefaults() {
        let (defaults, cleanup) = makeDefaults()
        defer { cleanup() }
        let store = FakeSecretStore()
        var errors: [String] = []
        let service = KeychainService(
            store: store, fileStore: store, usingFileKeychain: true,
            defaults: defaults, legacyPrefix: prefix, reportError: { errors.append($0) }
        )

        #expect(service.save("sk-new", forKey: "openAIAPIKey"))
        #expect(store.items["openAIAPIKey"] == Data("sk-new".utf8))
        #expect(service.getString(forKey: "openAIAPIKey") == "sk-new")
        #expect(defaults.dictionaryRepresentation().keys.allSatisfy { !$0.hasPrefix(prefix) })
        #expect(errors.isEmpty)
    }

    @Test
    func failedSaveReturnsFalseSurfacesErrorAndKeepsExistingValue() {
        let (defaults, cleanup) = makeDefaults()
        defer { cleanup() }
        let store = FakeSecretStore()
        store.failWrites = errSecAuthFailed
        defaults.set(Data("old-key".utf8), forKey: prefix + "openAIAPIKey")
        var errors: [String] = []
        let service = KeychainService(
            store: store, fileStore: store, usingFileKeychain: true,
            defaults: defaults, legacyPrefix: prefix, reportError: { errors.append($0) }
        )

        // The migration runs first and reports its own failure; the save must
        // add a separate error of its own on top of that.
        service.ensureMigrated()
        let errorsAfterMigration = errors.count

        #expect(service.save("sk-new", forKey: "openAIAPIKey") == false)

        // Not silently stored in UserDefaults, old value untouched and still readable.
        #expect(defaults.data(forKey: prefix + "openAIAPIKey") == Data("old-key".utf8))
        #expect(service.getString(forKey: "openAIAPIKey") == "old-key")
        #expect(errors.count == errorsAfterMigration + 1)
        #expect(errors.last?.contains("Could not save the API key") == true)
    }

    @Test
    func failedSaveWithoutLegacyEntriesStillReportsError() {
        let (defaults, cleanup) = makeDefaults()
        defer { cleanup() }
        let store = FakeSecretStore()
        store.failWrites = errSecAuthFailed
        var errors: [String] = []
        let service = KeychainService(
            store: store, fileStore: store, usingFileKeychain: true,
            defaults: defaults, legacyPrefix: prefix, reportError: { errors.append($0) }
        )

        #expect(service.save("sk-new", forKey: "openAIAPIKey") == false)
        #expect(errors.count == 1)
        #expect(errors.first?.contains("Nothing was changed") == true)
        #expect(store.items.isEmpty)
        #expect(defaults.dictionaryRepresentation().keys.allSatisfy { !$0.hasPrefix(prefix) })
    }

    @Test
    func saveWhoseReadBackFailsDoesNotClaimNothingChanged() {
        for breakReadBack in [{ (s: FakeSecretStore) in s.corruptReadBack = true },
                              { (s: FakeSecretStore) in s.failReadsAfterWrite = errSecInteractionNotAllowed }] {
            let (defaults, cleanup) = makeDefaults()
            defer { cleanup() }
            let store = FakeSecretStore()
            breakReadBack(store)
            defaults.set(Data("old-key".utf8), forKey: prefix + "openAIAPIKey")
            var errors: [String] = []
            let service = KeychainService(
                store: store, fileStore: store, usingFileKeychain: true,
                defaults: defaults, legacyPrefix: prefix, reportError: { errors.append($0) }
            )
            service.ensureMigrated()
            let errorsAfterMigration = errors.count

            #expect(service.save("sk-new", forKey: "openAIAPIKey") == false)
            #expect(errors.count == errorsAfterMigration + 1)
            #expect(errors.last?.contains("Nothing was changed") == false)
            #expect(errors.last?.contains("could not be read back") == true)
            // Unverified, so the legacy copy is not removed.
            #expect(defaults.data(forKey: prefix + "openAIAPIKey") == Data("old-key".utf8))
        }
    }

    @Test
    func serviceMigratesLegacyKeysOnFirstAccess() {
        let (defaults, cleanup) = makeDefaults()
        defer { cleanup() }
        let store = FakeSecretStore()
        defaults.set(Data("sk-openai".utf8), forKey: prefix + "openAIAPIKey")
        defaults.set(Data("xai-key".utf8), forKey: prefix + "xAIAPIKey")
        var errors: [String] = []
        let service = KeychainService(
            store: store, fileStore: store, usingFileKeychain: true,
            defaults: defaults, legacyPrefix: prefix, reportError: { errors.append($0) }
        )

        #expect(service.getString(forKey: "openAIAPIKey") == "sk-openai")
        #expect(store.items["openAIAPIKey"] == Data("sk-openai".utf8))
        #expect(store.items["xAIAPIKey"] == Data("xai-key".utf8))
        #expect(defaults.dictionaryRepresentation().keys.allSatisfy { !$0.hasPrefix(prefix) })
        #expect(service.getString(forKey: "xAIAPIKey") == "xai-key")
        #expect(errors.isEmpty)
    }

    @Test
    func missingEntitlementDuringMigrationRerunsItAgainstFileKeychain() {
        let (defaults, cleanup) = makeDefaults()
        defer { cleanup() }
        let dataProtection = FakeSecretStore()
        dataProtection.failWrites = errSecMissingEntitlement
        dataProtection.failReads = errSecMissingEntitlement
        let file = FakeSecretStore()
        defaults.set(Data("sk-openai".utf8), forKey: prefix + "openAIAPIKey")
        var errors: [String] = []
        let service = KeychainService(
            store: dataProtection, fileStore: file, usingFileKeychain: false,
            defaults: defaults, legacyPrefix: prefix, reportError: { errors.append($0) }
        )

        service.ensureMigrated()

        #expect(file.items["openAIAPIKey"] == Data("sk-openai".utf8))
        #expect(dataProtection.items.isEmpty)
        #expect(defaults.object(forKey: prefix + "openAIAPIKey") == nil)
        #expect(errors.isEmpty)
        // Later reads go straight to the file keychain.
        #expect(service.getString(forKey: "openAIAPIKey") == "sk-openai")
    }

    @Test
    func successfulSaveClearsStaleLegacyCopyAfterReadBack() {
        let (defaults, cleanup) = makeDefaults()
        defer { cleanup() }
        let store = FakeSecretStore()
        store.failWrites = errSecAuthFailed // migration fails, legacy copy stays
        defaults.set(Data("old-key".utf8), forKey: prefix + "openAIAPIKey")
        let service = KeychainService(
            store: store, fileStore: store, usingFileKeychain: true,
            defaults: defaults, legacyPrefix: prefix, reportError: { _ in }
        )
        #expect(service.getString(forKey: "openAIAPIKey") == "old-key")

        store.failWrites = nil
        #expect(service.save("sk-new", forKey: "openAIAPIKey"))
        #expect(defaults.object(forKey: prefix + "openAIAPIKey") == nil)
        #expect(service.getString(forKey: "openAIAPIKey") == "sk-new")
    }

    @Test
    func missingEntitlementSwitchesToFileKeychainInsteadOfUserDefaults() {
        let (defaults, cleanup) = makeDefaults()
        defer { cleanup() }
        let dataProtection = FakeSecretStore()
        dataProtection.failWrites = errSecMissingEntitlement
        dataProtection.failReads = errSecMissingEntitlement
        let file = FakeSecretStore()
        let service = KeychainService(
            store: dataProtection, fileStore: file, usingFileKeychain: false,
            defaults: defaults, legacyPrefix: prefix, reportError: { _ in }
        )

        #expect(service.save("sk-new", forKey: "openAIAPIKey"))
        #expect(file.items["openAIAPIKey"] == Data("sk-new".utf8))
        #expect(defaults.dictionaryRepresentation().keys.allSatisfy { !$0.hasPrefix(prefix) })
    }

    @Test
    func sharedInstanceIsIsolatedWhileHostingTests() throws {
        #expect(KeychainService.isHostingTests(environment: ["XCTestConfigurationFilePath": "/tmp/x"], xcTestLoaded: false))
        #expect(KeychainService.isHostingTests(environment: [:], xcTestLoaded: true))
        #expect(!KeychainService.isHostingTests(environment: [:], xcTestLoaded: false))

        // This process is a test host: the shared instance must not be the
        // real keychain on UserDefaults.standard. Stop here if it is, before
        // anything below could touch real data.
        try #require(KeychainService.isHostingTests())
        try #require(KeychainService.shared.isIsolatedForTests)
        let account = "isolation.check.\(UUID().uuidString)"
        #expect(KeychainService.shared.save("value", forKey: account))
        #expect(KeychainService.shared.getString(forKey: account) == "value")
        #expect(UserDefaults.standard.object(forKey: KeychainService.legacyDefaultsPrefix + account) == nil)
        #expect(KeychainService.shared.delete(forKey: account))
    }

    @Test
    func realFileKeychainRoundTripUsesIsolatedService() throws {
        let service = "com.fightingentropy.VoiceInk.tests.\(UUID().uuidString)"
        let store = SecItemSecretStore(service: service, useDataProtectionKeychain: false)
        let account = "test.account.\(UUID().uuidString)"
        defer { try? store.delete(account: account, syncable: false) }

        try store.write(Data("one".utf8), account: account, syncable: false)
        try store.write(Data("two".utf8), account: account, syncable: false)
        #expect(try store.read(account: account, syncable: false) == Data("two".utf8))
        try store.delete(account: account, syncable: false)
        #expect(try store.read(account: account, syncable: false) == nil)
    }
}
