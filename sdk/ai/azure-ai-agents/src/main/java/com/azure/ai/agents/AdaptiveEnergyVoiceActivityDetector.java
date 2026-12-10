// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

package com.azure.ai.agents;

import com.azure.core.util.logging.ClientLogger;

import java.time.Duration;
import java.util.Objects;

/**
 * Pure-Java, zero-dependency adaptive energy voice activity detector used as the built-in default for
 * {@link HybridVoiceAgentClient}. Tracks a rolling background noise floor while idle and applies speech-onset and
 * trailing-silence hysteresis to segment hands-free utterances cleanly across quiet rooms and AEC-filtered streams.
 */
public final class AdaptiveEnergyVoiceActivityDetector implements LocalVoiceActivityDetector {
    private static final ClientLogger LOGGER = new ClientLogger(AdaptiveEnergyVoiceActivityDetector.class);
    private static final double DEFAULT_MIN_SPEECH_RMS = 0.015;
    private static final double DEFAULT_INITIAL_NOISE_FLOOR = 0.005;
    private static final double DEFAULT_SPEECH_TO_NOISE_RATIO = 2.8;
    private static final Duration DEFAULT_MIN_SPEECH_DURATION = Duration.ofMillis(120);
    private static final Duration DEFAULT_END_SILENCE_DURATION = Duration.ofMillis(700);
    private static final double MIN_NOISE_FLOOR = 0.001;
    private static final double NOISE_FLOOR_ALPHA = 0.05;
    private static final double SUSTAIN_RATIO = 0.8;

    private final double minSpeechRms;
    private final double initialNoiseFloor;
    private final double speechToNoiseRatio;
    private final double minSpeechDurationMs;
    private final double endSilenceDurationMs;
    private final int sampleRate;

    private double noiseFloor;
    private boolean inSpeech;
    private double pendingSpeechMs;
    private double trailingSilenceMs;

    /** Creates an {@link AdaptiveEnergyVoiceActivityDetector} with default 24 kHz automotive-friendly settings. */
    public AdaptiveEnergyVoiceActivityDetector() {
        this(new Builder());
    }

    private AdaptiveEnergyVoiceActivityDetector(Builder builder) {
        this.minSpeechRms = builder.minSpeechRms;
        this.initialNoiseFloor = builder.initialNoiseFloor;
        this.speechToNoiseRatio = builder.speechToNoiseRatio;
        this.minSpeechDurationMs = builder.minSpeechDuration.toMillis();
        this.endSilenceDurationMs = builder.endSilenceDuration.toMillis();
        this.sampleRate = builder.sampleRate;
        this.noiseFloor = builder.initialNoiseFloor;
    }

    @Override
    public SpeechEvent processFrame(byte[] pcm24kFrame, int offset, int length) {
        Objects.requireNonNull(pcm24kFrame, "'pcm24kFrame' cannot be null.");
        if (offset < 0
            || length <= 0
            || length % HybridAudioUtils.PCM_FRAME_BYTES != 0
            || offset > pcm24kFrame.length - length) {
            throw LOGGER.logExceptionAsError(
                new IllegalArgumentException("Expected a valid non-empty range of complete PCM16 frames."));
        }
        double rms = computeRms(pcm24kFrame, offset, length);
        int sampleCount = length / HybridAudioUtils.PCM_FRAME_BYTES;
        double frameMs = (sampleCount * 1000.0) / sampleRate;
        double threshold = Math.max(minSpeechRms, noiseFloor * speechToNoiseRatio);

        if (!inSpeech) {
            if (rms >= threshold) {
                pendingSpeechMs += frameMs;
                if (pendingSpeechMs >= minSpeechDurationMs) {
                    inSpeech = true;
                    pendingSpeechMs = 0.0;
                    trailingSilenceMs = 0.0;
                    return SpeechEvent.SPEECH_START;
                }
                return SpeechEvent.SILENCE;
            }
            pendingSpeechMs = 0.0;
            noiseFloor = Math.max(MIN_NOISE_FLOOR, noiseFloor * (1.0 - NOISE_FLOOR_ALPHA) + rms * NOISE_FLOOR_ALPHA);
            return SpeechEvent.SILENCE;
        }

        double sustainThreshold = threshold * SUSTAIN_RATIO;
        if (rms >= sustainThreshold) {
            trailingSilenceMs = 0.0;
            return SpeechEvent.SPEECH_CONTINUE;
        }

        trailingSilenceMs += frameMs;
        if (trailingSilenceMs >= endSilenceDurationMs) {
            inSpeech = false;
            trailingSilenceMs = 0.0;
            pendingSpeechMs = 0.0;
            return SpeechEvent.SPEECH_END;
        }
        return SpeechEvent.SPEECH_CONTINUE;
    }

    @Override
    public void reset() {
        inSpeech = false;
        pendingSpeechMs = 0.0;
        trailingSilenceMs = 0.0;
        noiseFloor = initialNoiseFloor;
    }

    /**
     * Gets the current estimated background noise floor (normalized RMS in {@code [0, 1]}).
     *
     * @return Current noise floor estimate.
     */
    public double getNoiseFloor() {
        return noiseFloor;
    }

    private static double computeRms(byte[] pcm, int offset, int length) {
        double sumSquares = 0.0;
        int end = offset + length;
        for (int i = offset; i < end; i += HybridAudioUtils.PCM_FRAME_BYTES) {
            short sample = (short) ((pcm[i] & 0xFF) | (pcm[i + 1] << 8));
            double normalized = sample / 32768.0;
            sumSquares += normalized * normalized;
        }
        int samples = length / HybridAudioUtils.PCM_FRAME_BYTES;
        return Math.sqrt(sumSquares / samples);
    }

    /** Fluent builder for {@link AdaptiveEnergyVoiceActivityDetector}. */
    public static final class Builder {
        private double minSpeechRms = DEFAULT_MIN_SPEECH_RMS;
        private double initialNoiseFloor = DEFAULT_INITIAL_NOISE_FLOOR;
        private double speechToNoiseRatio = DEFAULT_SPEECH_TO_NOISE_RATIO;
        private Duration minSpeechDuration = DEFAULT_MIN_SPEECH_DURATION;
        private Duration endSilenceDuration = DEFAULT_END_SILENCE_DURATION;
        private int sampleRate = HybridAudioUtils.SAMPLE_RATE_24KHZ;

        /** Creates a builder with default settings. */
        public Builder() {
        }

        /**
         * Sets the minimum normalized RMS amplitude required to consider a frame speech.
         *
         * @param minSpeechRms Normalized RMS threshold in {@code (0, 1)}.
         * @return This builder.
         */
        public Builder minSpeechRms(double minSpeechRms) {
            if (!Double.isFinite(minSpeechRms) || minSpeechRms <= 0.0 || minSpeechRms >= 1.0) {
                throw LOGGER.logExceptionAsError(
                    new IllegalArgumentException("'minSpeechRms' must be finite and between 0 and 1."));
            }
            this.minSpeechRms = minSpeechRms;
            return this;
        }

        /**
         * Sets the initial normalized RMS background noise floor estimate.
         *
         * @param initialNoiseFloor Initial noise floor in {@code (0, 1)}.
         * @return This builder.
         */
        public Builder initialNoiseFloor(double initialNoiseFloor) {
            if (!Double.isFinite(initialNoiseFloor) || initialNoiseFloor <= 0.0 || initialNoiseFloor >= 1.0) {
                throw LOGGER.logExceptionAsError(
                    new IllegalArgumentException("'initialNoiseFloor' must be finite and between 0 and 1."));
            }
            this.initialNoiseFloor = initialNoiseFloor;
            return this;
        }

        /**
         * Sets the multiplier above the adaptive noise floor required to detect speech onset.
         *
         * @param speechToNoiseRatio Multiplier strictly greater than {@code 1.0}.
         * @return This builder.
         */
        public Builder speechToNoiseRatio(double speechToNoiseRatio) {
            if (!Double.isFinite(speechToNoiseRatio) || speechToNoiseRatio <= 1.0) {
                throw LOGGER.logExceptionAsError(
                    new IllegalArgumentException("'speechToNoiseRatio' must be finite and greater than 1.0."));
            }
            this.speechToNoiseRatio = speechToNoiseRatio;
            return this;
        }

        /**
         * Sets the consecutive speech duration required before firing {@link SpeechEvent#SPEECH_START}.
         *
         * @param minSpeechDuration Positive speech onset confirmation duration.
         * @return This builder.
         */
        public Builder minSpeechDuration(Duration minSpeechDuration) {
            Objects.requireNonNull(minSpeechDuration, "'minSpeechDuration' cannot be null.");
            if (minSpeechDuration.isZero() || minSpeechDuration.isNegative()) {
                throw LOGGER.logExceptionAsError(new IllegalArgumentException("'minSpeechDuration' must be positive."));
            }
            this.minSpeechDuration = minSpeechDuration;
            return this;
        }

        /**
         * Sets the trailing silence duration required before firing {@link SpeechEvent#SPEECH_END}.
         *
         * @param endSilenceDuration Positive trailing silence duration.
         * @return This builder.
         */
        public Builder endSilenceDuration(Duration endSilenceDuration) {
            Objects.requireNonNull(endSilenceDuration, "'endSilenceDuration' cannot be null.");
            if (endSilenceDuration.isZero() || endSilenceDuration.isNegative()) {
                throw LOGGER
                    .logExceptionAsError(new IllegalArgumentException("'endSilenceDuration' must be positive."));
            }
            this.endSilenceDuration = endSilenceDuration;
            return this;
        }

        /**
         * Sets the expected PCM16 sample rate in Hz (defaults to 24000 Hz).
         *
         * @param sampleRate Positive sample rate in Hz.
         * @return This builder.
         */
        public Builder sampleRate(int sampleRate) {
            if (sampleRate <= 0) {
                throw LOGGER.logExceptionAsError(new IllegalArgumentException("'sampleRate' must be positive."));
            }
            this.sampleRate = sampleRate;
            return this;
        }

        /**
         * Builds the {@link AdaptiveEnergyVoiceActivityDetector}.
         *
         * @return Configured detector instance.
         */
        public AdaptiveEnergyVoiceActivityDetector build() {
            return new AdaptiveEnergyVoiceActivityDetector(this);
        }
    }
}
