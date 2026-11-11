import Foundation
import os

/// Manages API keys using secure Keychain storage.
final class APIKeyManager: @unchecked Sendable {
    static let shared = APIKeyManager()

    private let logger = Logger(subsystem: "com.fightingentropy.voiceink", category: "APIKeyManager")
    private let keychain = KeychainService.shared
    private let userDefaults = UserDefaults.standard

    /// Provider to Keychain identifier mapping (iOS compatible for iCloud sync).
    private static let providerToKeychainKey: [String: String] = [
        "openai": "openAIAPIKey",
        "xai": "xAIAPIKey"
    ]

    /// Keychain items left by providers that were removed, and plaintext
    /// UserDefaults entries left by removed providers or pre-Keychain builds.
    private static let retiredKeychainKeys = ["huggingFaceAccessToken", "cartesiaAPIKey"]
    private static let retiredUserDefaultsKeys = [
        "CartesiaAPIKey", "customCloudModels", "OpenAIAPIKey", "XAIAPIKey", "xAIAPIKey"
    ]

    private init() {
        deleteRetiredProviderKeys()
    }

    // MARK: - Standard Provider API Keys

    /// Saves an API key for a provider.
    @discardableResult
    func saveAPIKey(_ key: String, forProvider provider: String) -> Bool {
        let keyIdentifier = keychainIdentifier(forProvider: provider)
        let success = keychain.save(key, forKey: keyIdentifier)
        if success {
            logger.info("Saved API key for provider: \(provider, privacy: .public) with key: \(keyIdentifier, privacy: .public)")
        }
        return success
    }

    /// Retrieves an API key for a provider.
    func getAPIKey(forProvider provider: String) -> String? {
        let keyIdentifier = keychainIdentifier(forProvider: provider)
        guard let key = keychain.getString(forKey: keyIdentifier), !key.isEmpty else {
            return nil
        }
        return key
    }

    /// Deletes an API key for a provider.
    @discardableResult
    func deleteAPIKey(forProvider provider: String) -> Bool {
        let keyIdentifier = keychainIdentifier(forProvider: provider)
        let success = keychain.delete(forKey: keyIdentifier)
        if success {
            logger.info("Deleted API key for provider: \(provider, privacy: .public)")
        }
        return success
    }

    /// Checks if an API key exists for a provider.
    func hasAPIKey(forProvider provider: String) -> Bool {
        return getAPIKey(forProvider: provider) != nil
    }

    // MARK: - Retired Keys

    /// Deletes stored keys for providers the app no longer offers, including
    /// the per-model keys of removed custom OpenAI-compatible models.
    private func deleteRetiredProviderKeys() {
        struct RetiredCustomModel: Decodable {
            let id: UUID
        }

        var keychainKeys = Self.retiredKeychainKeys
        if let data = userDefaults.data(forKey: "customCloudModels"),
           let customModels = try? JSONDecoder().decode([RetiredCustomModel].self, from: data) {
            keychainKeys += customModels.map { "customModel_\($0.id.uuidString)_APIKey" }
        }

        // Best-effort background cleanup; a failure here is retried next launch
        // and is not worth an error toast.
        for key in keychainKeys {
            keychain.delete(forKey: key, reportFailure: false)
        }
        for key in Self.retiredUserDefaultsKeys {
            userDefaults.removeObject(forKey: key)
        }
    }

    // MARK: - Key Identifier Helpers

    /// Returns Keychain identifier for a provider (case-insensitive).
    private func keychainIdentifier(forProvider provider: String) -> String {
        let lowercased = provider.lowercased()
        if let mapped = Self.providerToKeychainKey[lowercased] {
            return mapped
        }
        return "\(lowercased)APIKey"
    }
}
