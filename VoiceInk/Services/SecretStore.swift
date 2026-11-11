import Foundation
import Security

/// Minimal secret storage used by `KeychainService`. Keeping it behind a
/// protocol lets the migration and failure handling be tested with a fake.
protocol SecretStore: AnyObject {
    /// Returns nil when no item exists for the account.
    func read(account: String, syncable: Bool) throws -> Data?
    func write(_ data: Data, account: String, syncable: Bool) throws
    func delete(account: String, syncable: Bool) throws
}

struct SecretStoreError: Error, Equatable {
    let status: OSStatus

    var isMissingEntitlement: Bool { status == errSecMissingEntitlement }
}

/// SecItem-backed store.
///
/// With `useDataProtectionKeychain` it targets the data-protection keychain
/// (signed builds, optionally iCloud-synced). Without it, it targets the user's
/// file-based login keychain, which also works for unsigned and ad-hoc signed
/// builds. Items in the file keychain are never made synchronizable.
final class SecItemSecretStore: SecretStore {
    private let service: String
    private let useDataProtectionKeychain: Bool

    init(service: String, useDataProtectionKeychain: Bool) {
        self.service = service
        self.useDataProtectionKeychain = useDataProtectionKeychain
    }

    func read(account: String, syncable: Bool) throws -> Data? {
        var query = baseQuery(account: account, syncable: syncable)
        query[kSecReturnData as String] = kCFBooleanTrue
        query[kSecMatchLimit as String] = kSecMatchLimitOne

        var result: AnyObject?
        let status = SecItemCopyMatching(query as CFDictionary, &result)
        switch status {
        case errSecSuccess: return result as? Data
        case errSecItemNotFound: return nil
        default: throw SecretStoreError(status: status)
        }
    }

    /// Updates in place when the item exists, so a failed write never destroys
    /// the previous value.
    func write(_ data: Data, account: String, syncable: Bool) throws {
        let query = baseQuery(account: account, syncable: syncable)
        let updateStatus = SecItemUpdate(query as CFDictionary, [kSecValueData as String: data] as CFDictionary)
        if updateStatus == errSecSuccess { return }
        guard updateStatus == errSecItemNotFound else { throw SecretStoreError(status: updateStatus) }

        var addQuery = query
        addQuery[kSecValueData as String] = data
        let addStatus = SecItemAdd(addQuery as CFDictionary, nil)
        guard addStatus == errSecSuccess else { throw SecretStoreError(status: addStatus) }
    }

    func delete(account: String, syncable: Bool) throws {
        let status = SecItemDelete(baseQuery(account: account, syncable: syncable) as CFDictionary)
        guard status == errSecSuccess || status == errSecItemNotFound else {
            throw SecretStoreError(status: status)
        }
    }

    private func baseQuery(account: String, syncable: Bool) -> [String: Any] {
        var query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account
        ]
        if useDataProtectionKeychain {
            query[kSecUseDataProtectionKeychain as String] = true
            if syncable {
                query[kSecAttrSynchronizable as String] = kCFBooleanTrue
            }
        }
        return query
    }
}

/// Process-local store with no persistence. Used when the app is only hosting
/// tests, so nothing reaches the user's real keychain.
final class InMemorySecretStore: SecretStore, @unchecked Sendable {
    private let lock = NSLock()
    private var items: [String: Data] = [:]

    func read(account: String, syncable: Bool) throws -> Data? {
        lock.lock()
        defer { lock.unlock() }
        return items[account]
    }

    func write(_ data: Data, account: String, syncable: Bool) throws {
        lock.lock()
        defer { lock.unlock() }
        items[account] = data
    }

    func delete(account: String, syncable: Bool) throws {
        lock.lock()
        defer { lock.unlock() }
        items[account] = nil
    }
}

/// Moves secrets that older builds wrote to UserDefaults into a `SecretStore`.
struct LegacyDefaultsMigrator {
    struct Report: Equatable {
        var migrated: [String] = []
        /// Accounts whose UserDefaults copy differed from the value already in
        /// the store. The store's value stays in use; the other copy was saved
        /// in the store under `backupAccount(for:)`, read back, and only then
        /// removed from UserDefaults.
        var keptAsBackup: [String] = []
        /// Accounts left untouched in UserDefaults, with the reason.
        var failed: [String: String] = [:]
        var sawMissingEntitlement = false
    }

    /// Store account that holds a UserDefaults copy which conflicted with the
    /// store's own value. Never synchronizable.
    static func backupAccount(for account: String) -> String {
        account + ".fromUserDefaults"
    }

    let defaults: UserDefaults
    let prefix: String
    let store: SecretStore
    var syncable: Bool = false

    /// Accounts that still have a plaintext copy in UserDefaults.
    func pendingAccounts() -> [String] {
        defaults.dictionaryRepresentation().keys
            .filter { $0.hasPrefix(prefix) && defaults.data(forKey: $0) != nil }
            .map { String($0.dropFirst(prefix.count)) }
            .sorted()
    }

    /// The UserDefaults entry is removed only after the value has been written
    /// to the store and read back identical. Any failure leaves it untouched.
    func migrate() -> Report {
        var report = Report()
        for account in pendingAccounts() {
            let defaultsKey = prefix + account
            guard let data = defaults.data(forKey: defaultsKey) else { continue }
            do {
                if let existing = try store.read(account: account, syncable: syncable), existing != data {
                    // Neither value is overwritten: keep the store's value in
                    // use and move the plaintext copy into the store beside it.
                    let backup = Self.backupAccount(for: account)
                    if let previous = try store.read(account: backup, syncable: false), previous != data {
                        report.failed[account] = "keychain already holds a different value and a different backup"
                        continue
                    }
                    try store.write(data, account: backup, syncable: false)
                    guard try store.read(account: backup, syncable: false) == data else {
                        report.failed[account] = "keychain backup read-back did not match"
                        continue
                    }
                    defaults.removeObject(forKey: defaultsKey)
                    report.keptAsBackup.append(account)
                    continue
                }
                try store.write(data, account: account, syncable: syncable)
                guard try store.read(account: account, syncable: syncable) == data else {
                    report.failed[account] = "keychain read-back did not match"
                    continue
                }
                defaults.removeObject(forKey: defaultsKey)
                report.migrated.append(account)
            } catch {
                if (error as? SecretStoreError)?.isMissingEntitlement == true {
                    report.sawMissingEntitlement = true
                }
                report.failed[account] = "keychain error \((error as? SecretStoreError)?.status ?? -1)"
            }
        }
        return report
    }
}
