// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

package com.azure.ai.agents;

import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Objects;

/**
 * Pure-Java PCM16 mono audio utilities shared across desktop JVM and Android offline speech adapters.
 */
public final class HybridAudioUtils {
    /** Standard sample rate used across cloud Foundry Realtime and {@link HybridVoiceAgentSession}. */
    public static final int SAMPLE_RATE_24KHZ = 24000;
    /** Standard sample rate expected by many embedded speech recognition models. */
    public static final int SAMPLE_RATE_16KHZ = 16000;
    /** Number of bits per PCM sample. */
    public static final int BITS_PER_SAMPLE = 16;
    /** Mono channel count. */
    public static final int CHANNELS_MONO = 1;
    /** Bytes per 16-bit mono PCM frame. */
    public static final int PCM_FRAME_BYTES = 2;

    private static final int WAV_HEADER_BYTES = 44;

    private HybridAudioUtils() {
    }

    /**
     * Wraps raw 16-bit little-endian mono PCM frames in a standard RIFF/WAVE header.
     *
     * @param pcm Raw PCM16 little-endian mono bytes.
     * @param sampleRate Sample rate in Hz (for example 24000 or 16000).
     * @return Complete RIFF/WAVE byte array.
     * @throws IllegalArgumentException If {@code pcm} has an odd byte length or {@code sampleRate} is not positive.
     */
    public static byte[] encodePcm16MonoToWav(byte[] pcm, int sampleRate) {
        Objects.requireNonNull(pcm, "'pcm' cannot be null.");
        if (pcm.length % PCM_FRAME_BYTES != 0) {
            throw new IllegalArgumentException("PCM16 audio must contain complete 2-byte frames.");
        }
        if (sampleRate <= 0) {
            throw new IllegalArgumentException("'sampleRate' must be positive.");
        }
        int dataSize = pcm.length;
        int byteRate = sampleRate * CHANNELS_MONO * PCM_FRAME_BYTES;
        byte[] wav = new byte[WAV_HEADER_BYTES + dataSize];
        writeAscii(wav, 0, "RIFF");
        writeIntLE(wav, 4, 36 + dataSize);
        writeAscii(wav, 8, "WAVE");
        writeAscii(wav, 12, "fmt ");
        writeIntLE(wav, 16, 16);
        writeShortLE(wav, 20, 1);
        writeShortLE(wav, 22, CHANNELS_MONO);
        writeIntLE(wav, 24, sampleRate);
        writeIntLE(wav, 28, byteRate);
        writeShortLE(wav, 32, PCM_FRAME_BYTES);
        writeShortLE(wav, 34, BITS_PER_SAMPLE);
        writeAscii(wav, 36, "data");
        writeIntLE(wav, 40, dataSize);
        System.arraycopy(pcm, 0, wav, WAV_HEADER_BYTES, dataSize);
        return wav;
    }

    /**
     * Validates a RIFF/WAVE PCM16 mono payload and returns its raw PCM frames.
     *
     * @param wav Complete RIFF/WAVE byte array.
     * @param expectedSampleRate Expected sample rate in Hz.
     * @param maxPcmBytes Maximum permitted PCM payload length in bytes.
     * @return Raw 16-bit little-endian mono PCM frames.
     * @throws IllegalArgumentException If the WAV header is invalid, mismatched, or exceeds {@code maxPcmBytes}.
     */
    public static byte[] decodeWavToPcm16Mono(byte[] wav, int expectedSampleRate, int maxPcmBytes) {
        Objects.requireNonNull(wav, "'wav' cannot be null.");
        if (expectedSampleRate <= 0 || maxPcmBytes <= 0) {
            throw new IllegalArgumentException("'expectedSampleRate' and 'maxPcmBytes' must be positive.");
        }
        if (wav.length < WAV_HEADER_BYTES || !matchesAscii(wav, 0, "RIFF") || !matchesAscii(wav, 8, "WAVE")) {
            throw new IllegalArgumentException("Invalid RIFF/WAVE audio header.");
        }
        boolean foundFmt = false;
        int offset = 12;
        while (offset + 8 <= wav.length) {
            int chunkSize = readIntLE(wav, offset + 4);
            int chunkDataStart = offset + 8;
            if (chunkSize < 0 || chunkDataStart + chunkSize > wav.length) {
                throw new IllegalArgumentException("Truncated or malformed WAV chunk.");
            }
            if (matchesAscii(wav, offset, "fmt ")) {
                if (chunkSize < 16) {
                    throw new IllegalArgumentException("WAV fmt chunk is too short.");
                }
                int audioFormat = readShortLE(wav, chunkDataStart);
                int channels = readShortLE(wav, chunkDataStart + 2);
                int sampleRate = readIntLE(wav, chunkDataStart + 4);
                int bitsPerSample = readShortLE(wav, chunkDataStart + 14);
                if (audioFormat != 1
                    || channels != CHANNELS_MONO
                    || sampleRate != expectedSampleRate
                    || bitsPerSample != BITS_PER_SAMPLE) {
                    throw new IllegalArgumentException("Expected " + expectedSampleRate + " Hz mono PCM16 WAV audio.");
                }
                foundFmt = true;
            } else if (matchesAscii(wav, offset, "data")) {
                if (!foundFmt) {
                    throw new IllegalArgumentException("WAV data chunk appeared before fmt chunk.");
                }
                if (chunkSize == 0 || chunkSize > maxPcmBytes || chunkSize % PCM_FRAME_BYTES != 0) {
                    throw new IllegalArgumentException("WAV PCM payload is empty, oversized, or misaligned.");
                }
                return Arrays.copyOfRange(wav, chunkDataStart, chunkDataStart + chunkSize);
            }
            offset = chunkDataStart + chunkSize + (chunkSize & 1);
        }
        throw new IllegalArgumentException("WAV audio did not contain a valid data chunk.");
    }

    /**
     * Resamples 16-bit little-endian mono PCM audio between two sample rates using linear interpolation.
     *
     * @param pcm Input PCM16 little-endian mono bytes.
     * @param fromRate Input sample rate in Hz.
     * @param toRate Target sample rate in Hz.
     * @return Resampled PCM16 little-endian mono bytes.
     * @throws IllegalArgumentException If {@code pcm} is misaligned or rates are not positive.
     */
    public static byte[] resamplePcm16Mono(byte[] pcm, int fromRate, int toRate) {
        Objects.requireNonNull(pcm, "'pcm' cannot be null.");
        if (pcm.length % PCM_FRAME_BYTES != 0) {
            throw new IllegalArgumentException("PCM16 audio must contain complete 2-byte frames.");
        }
        if (fromRate <= 0 || toRate <= 0) {
            throw new IllegalArgumentException("Sample rates must be positive.");
        }
        if (pcm.length == 0 || fromRate == toRate) {
            return Arrays.copyOf(pcm, pcm.length);
        }
        int inSamples = pcm.length / PCM_FRAME_BYTES;
        int outSamples = (int) Math.max(1L, Math.round((double) inSamples * toRate / fromRate));
        byte[] out = new byte[outSamples * PCM_FRAME_BYTES];
        double ratio = (double) fromRate / toRate;
        for (int i = 0; i < outSamples; i++) {
            double srcPos = i * ratio;
            int idx0 = (int) srcPos;
            if (idx0 >= inSamples - 1) {
                short sample = readSignedShortLE(pcm, (inSamples - 1) * PCM_FRAME_BYTES);
                writeShortLE(out, i * PCM_FRAME_BYTES, sample);
            } else {
                double frac = srcPos - idx0;
                short s0 = readSignedShortLE(pcm, idx0 * PCM_FRAME_BYTES);
                short s1 = readSignedShortLE(pcm, (idx0 + 1) * PCM_FRAME_BYTES);
                int interpolated = (int) Math.round(s0 + (s1 - s0) * frac);
                if (interpolated > Short.MAX_VALUE) {
                    interpolated = Short.MAX_VALUE;
                } else if (interpolated < Short.MIN_VALUE) {
                    interpolated = Short.MIN_VALUE;
                }
                writeShortLE(out, i * PCM_FRAME_BYTES, interpolated);
            }
        }
        return out;
    }

    private static void writeAscii(byte[] target, int offset, String value) {
        byte[] bytes = value.getBytes(StandardCharsets.US_ASCII);
        System.arraycopy(bytes, 0, target, offset, bytes.length);
    }

    private static boolean matchesAscii(byte[] source, int offset, String expected) {
        for (int i = 0; i < expected.length(); i++) {
            if (source[offset + i] != (byte) expected.charAt(i)) {
                return false;
            }
        }
        return true;
    }

    private static void writeShortLE(byte[] target, int offset, int value) {
        target[offset] = (byte) (value & 0xFF);
        target[offset + 1] = (byte) ((value >>> 8) & 0xFF);
    }

    private static void writeIntLE(byte[] target, int offset, int value) {
        target[offset] = (byte) (value & 0xFF);
        target[offset + 1] = (byte) ((value >>> 8) & 0xFF);
        target[offset + 2] = (byte) ((value >>> 16) & 0xFF);
        target[offset + 3] = (byte) ((value >>> 24) & 0xFF);
    }

    private static int readShortLE(byte[] source, int offset) {
        return (source[offset] & 0xFF) | ((source[offset + 1] & 0xFF) << 8);
    }

    private static short readSignedShortLE(byte[] source, int offset) {
        return (short) readShortLE(source, offset);
    }

    private static int readIntLE(byte[] source, int offset) {
        return (source[offset] & 0xFF) | ((source[offset + 1] & 0xFF) << 8) | ((source[offset + 2] & 0xFF) << 16)
            | ((source[offset + 3] & 0xFF) << 24);
    }
}
