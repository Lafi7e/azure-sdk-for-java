// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

package com.azure.ai.agents;

import com.azure.core.util.BinaryData;

/**
 * Pluggable on-device speech synthesizer for {@link CascadedOfflineEngine}.
 */
public interface LocalSpeechSynthesizer extends AutoCloseable {
    /**
     * Synthesizes verified reply text into 24 kHz mono PCM16 little-endian audio.
     *
     * @param text Complete UTF-8 reply text.
     * @return 24 kHz mono PCM16 little-endian samples.
     */
    BinaryData synthesize(String text);

    /** Releases any native or runtime resources held by this synthesizer. */
    @Override
    default void close() {
    }
}
