// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

package com.azure.ai.agents;

import com.azure.core.util.BinaryData;

/**
 * Pluggable on-device speech recognizer for {@link CascadedOfflineEngine}.
 */
public interface LocalSpeechRecognizer extends AutoCloseable {
    /**
     * Transcribes one complete 24 kHz mono PCM16 little-endian recording.
     *
     * @param audio 24 kHz mono PCM16 little-endian samples.
     * @return Recognized UTF-8 transcript, or empty string when no speech was recognized.
     */
    String transcribe(BinaryData audio);

    /** Releases any native or runtime resources held by this recognizer. */
    @Override
    default void close() {
    }
}
