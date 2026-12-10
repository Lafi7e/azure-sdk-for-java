// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

package com.azure.ai.agents.hybrid.android;

/**
 * Supplies decryption keys for encrypted on-device speech and voice models.
 * Production apps typically retrieve keys from Android Keystore or a secure vehicle provisioning service.
 */
@FunctionalInterface
public interface ModelKeyProvider {
    /** Provider for unencrypted local or development models; always returns an empty key. */
    ModelKeyProvider NONE = modelId -> "";

    /**
     * Returns the decryption key associated with the specified logical model identifier.
     *
     * @param modelId Model identifier declared in {@code models.json} (or discovered model name).
     * @return Decryption key string, or an empty string/{@code null} for unencrypted models.
     */
    String getKey(String modelId);
}

