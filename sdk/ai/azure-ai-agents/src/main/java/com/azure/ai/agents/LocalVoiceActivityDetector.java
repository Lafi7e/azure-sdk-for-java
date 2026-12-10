// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

package com.azure.ai.agents;

import com.azure.core.util.BinaryData;

import java.util.Objects;

/**
 * Pluggable client-side voice activity detector (VAD) for hands-free streaming audio capture, offline utterance
 * segmentation, local barge-in detection, and pre-failover audio buffering.
 *
 * <p>When no custom detector is configured on {@link HybridVoiceAgentClient.Builder}, the SDK uses
 * {@link AdaptiveEnergyVoiceActivityDetector} as a built-in pure-Java default. Production automotive deployments
 * running in noisy cabins may supply a neural VAD or hardware DSP VAD through this interface.</p>
 */
public interface LocalVoiceActivityDetector extends AutoCloseable {
    /** Speech state transition observed for an audio frame. */
    enum SpeechEvent {
        /** No active speech detected in this frame. */
        SILENCE,
        /** Speech onset confirmed; the caller may stop TTS playback for local barge-in. */
        SPEECH_START,
        /** Speech is continuing (including brief intra-utterance pauses shorter than end-of-speech silence). */
        SPEECH_CONTINUE,
        /** End of utterance detected after trailing silence; buffered speech is ready to process. */
        SPEECH_END
    }

    /**
     * Evaluates one 24 kHz mono PCM16 little-endian audio frame (typically 20 ms / 960 bytes when called by
     * {@link HybridVoiceAgentSession#appendAudio(BinaryData, HybridVoiceAgentClient.TurnListener)}).
     *
     * @param pcm24kFrame Buffer containing 24 kHz mono PCM16 little-endian samples.
     * @param offset Starting byte offset within {@code pcm24kFrame}.
     * @param length Number of bytes to inspect (must be a positive even number).
     * @return The {@link SpeechEvent} observed for this frame.
     */
    SpeechEvent processFrame(byte[] pcm24kFrame, int offset, int length);

    /**
     * Convenience overload evaluating a {@link BinaryData} PCM16 frame.
     *
     * @param pcm24kFrame 24 kHz mono PCM16 little-endian audio frame.
     * @return The {@link SpeechEvent} observed for this frame.
     */
    default SpeechEvent processFrame(BinaryData pcm24kFrame) {
        byte[] bytes = Objects.requireNonNull(pcm24kFrame, "'pcm24kFrame' cannot be null.").toBytes();
        return processFrame(bytes, 0, bytes.length);
    }

    /** Resets internal detector state between utterances or after cancellation. */
    default void reset() {
    }

    /** Releases any native or runtime resources held by this detector. */
    @Override
    default void close() {
    }
}
