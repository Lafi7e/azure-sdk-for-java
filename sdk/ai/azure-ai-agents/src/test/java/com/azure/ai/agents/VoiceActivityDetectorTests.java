// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

package com.azure.ai.agents;

import com.azure.ai.agents.HybridVoiceAgentClient.Mode;
import com.azure.ai.agents.HybridVoiceAgentClient.OfflineEngine;
import com.azure.ai.agents.HybridVoiceAgentClient.ToolCall;
import com.azure.ai.agents.HybridVoiceAgentClient.ToolResult;
import com.azure.ai.agents.HybridVoiceAgentClient.TurnListener;
import com.azure.ai.agents.LocalVoiceActivityDetector.SpeechEvent;
import com.azure.ai.agents.models.VoiceAgentFunctionTool;
import com.azure.core.util.BinaryData;
import org.junit.jupiter.api.Test;

import java.time.Duration;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class VoiceActivityDetectorTests {
    private static final int FRAME_20MS_BYTES = 960; // 480 samples at 24 kHz mono PCM16
    private static final BinaryData REPLY_PCM = BinaryData.fromBytes(new byte[] { 1, 2, 3, 4 });

    private static byte[] toneFrame(int bytes, short amplitude) {
        byte[] pcm = new byte[bytes];
        for (int i = 0; i < bytes; i += 2) {
            int sampleIndex = i / 2;
            short sample = (sampleIndex % 2 == 0) ? amplitude : (short) -amplitude;
            pcm[i] = (byte) (sample & 0xFF);
            pcm[i + 1] = (byte) ((sample >> 8) & 0xFF);
        }
        return pcm;
    }

    private static byte[] silenceFrame(int bytes) {
        return new byte[bytes];
    }

    @Test
    void adaptiveEnergyVadIgnoresBriefSpikesAndDetectsUtteranceBoundaries() {
        AdaptiveEnergyVoiceActivityDetector vad
            = new AdaptiveEnergyVoiceActivityDetector.Builder().minSpeechDuration(Duration.ofMillis(100))
                .endSilenceDuration(Duration.ofMillis(200))
                .build();

        // Silence stays SILENCE
        for (int i = 0; i < 5; i++) {
            assertEquals(SpeechEvent.SILENCE, vad.processFrame(silenceFrame(FRAME_20MS_BYTES), 0, FRAME_20MS_BYTES));
        }

        // Brief 40 ms click (< 100 ms onset requirement) must not trigger SPEECH_START
        for (int i = 0; i < 2; i++) {
            assertEquals(SpeechEvent.SILENCE,
                vad.processFrame(toneFrame(FRAME_20MS_BYTES, (short) 4000), 0, FRAME_20MS_BYTES));
        }
        assertEquals(SpeechEvent.SILENCE, vad.processFrame(silenceFrame(FRAME_20MS_BYTES), 0, FRAME_20MS_BYTES));

        // 5 consecutive 20 ms speech frames = 100 ms -> SPEECH_START on frame 5
        for (int i = 0; i < 4; i++) {
            assertEquals(SpeechEvent.SILENCE,
                vad.processFrame(toneFrame(FRAME_20MS_BYTES, (short) 5000), 0, FRAME_20MS_BYTES));
        }
        assertEquals(SpeechEvent.SPEECH_START,
            vad.processFrame(toneFrame(FRAME_20MS_BYTES, (short) 5000), 0, FRAME_20MS_BYTES));

        // Brief 80 ms mid-sentence pause (< 200 ms) remains SPEECH_CONTINUE
        for (int i = 0; i < 4; i++) {
            assertEquals(SpeechEvent.SPEECH_CONTINUE,
                vad.processFrame(silenceFrame(FRAME_20MS_BYTES), 0, FRAME_20MS_BYTES));
        }
        // Resume speaking resets trailing silence
        assertEquals(SpeechEvent.SPEECH_CONTINUE,
            vad.processFrame(toneFrame(FRAME_20MS_BYTES, (short) 5000), 0, FRAME_20MS_BYTES));

        // 10 consecutive 20 ms silent frames = 200 ms -> SPEECH_END on frame 10
        for (int i = 0; i < 9; i++) {
            assertEquals(SpeechEvent.SPEECH_CONTINUE,
                vad.processFrame(silenceFrame(FRAME_20MS_BYTES), 0, FRAME_20MS_BYTES));
        }
        assertEquals(SpeechEvent.SPEECH_END, vad.processFrame(silenceFrame(FRAME_20MS_BYTES), 0, FRAME_20MS_BYTES));

        // Subsequent silence returns SILENCE again
        assertEquals(SpeechEvent.SILENCE, vad.processFrame(silenceFrame(FRAME_20MS_BYTES), 0, FRAME_20MS_BYTES));
    }

    @Test
    void adaptiveEnergyVadAdaptsToSteadyCabinNoiseFloor() {
        AdaptiveEnergyVoiceActivityDetector vad
            = new AdaptiveEnergyVoiceActivityDetector.Builder().initialNoiseFloor(0.02)
                .minSpeechRms(0.015)
                .speechToNoiseRatio(2.5)
                .minSpeechDuration(Duration.ofMillis(60))
                .endSilenceDuration(Duration.ofMillis(100))
                .build();

        // Steady cabin road hum (~0.03 RMS = ~980 amplitude) stays below 2.5x floor and adapts floor upward
        byte[] roadHum = toneFrame(FRAME_20MS_BYTES, (short) 980);
        for (int i = 0; i < 40; i++) {
            assertEquals(SpeechEvent.SILENCE, vad.processFrame(roadHum, 0, FRAME_20MS_BYTES));
        }
        assertTrue(vad.getNoiseFloor() > 0.025);

        // Louder speech (~0.18 RMS = ~6000 amplitude) clearly exceeds threshold and triggers speech
        byte[] speech = toneFrame(FRAME_20MS_BYTES, (short) 6000);
        assertEquals(SpeechEvent.SILENCE, vad.processFrame(speech, 0, FRAME_20MS_BYTES));
        assertEquals(SpeechEvent.SILENCE, vad.processFrame(speech, 0, FRAME_20MS_BYTES));
        assertEquals(SpeechEvent.SPEECH_START, vad.processFrame(speech, 0, FRAME_20MS_BYTES));
    }

    @Test
    void defaultBuiltInVadSegmentsStreamingOfflineTurnWithPreRoll() {
        AtomicReference<byte[]> transcribedPcm = new AtomicReference<>();
        AtomicInteger speechStarts = new AtomicInteger();
        AtomicInteger speechEnds = new AtomicInteger();
        AtomicReference<String> toolExecuted = new AtomicReference<>();

        OfflineEngine offline = new OfflineEngine() {
            @Override
            public String transcribe(BinaryData audio) {
                transcribedPcm.set(audio.toBytes());
                return "Set temperature to 22";
            }

            @Override
            public ToolCall selectTool(String transcript, List<VoiceAgentFunctionTool> tools) {
                return new ToolCall("set_cabin_temperature", BinaryData.fromString("{\"temperature_c\":22}"));
            }

            @Override
            public BinaryData synthesize(String text) {
                return REPLY_PCM;
            }
        };

        // Note: no .voiceActivityDetector(...) call — verifies built-in default VAD works out of the box!
        HybridVoiceAgentClient client = new HybridVoiceAgentClient.Builder().offline(offline)
            .registerTool(new VoiceAgentFunctionTool("set_cabin_temperature"), args -> {
                toolExecuted.set(args.toString());
                return new ToolResult(BinaryData.fromString("{\"ok\":true}"), "Set to 22.");
            })
            .buildClient();

        TurnListener listener = new TurnListener() {
            @Override
            public void onSpeechStarted() {
                speechStarts.incrementAndGet();
            }

            @Override
            public void onSpeechEnded() {
                speechEnds.incrementAndGet();
            }
        };

        try (HybridVoiceAgentClient managed = client;
            HybridVoiceAgentSession session = managed.openSession(Mode.OFFLINE)) {
            // Feed 400 ms silence (populates 300 ms pre-roll)
            for (int i = 0; i < 20; i++) {
                assertNull(session.appendAudio(BinaryData.fromBytes(silenceFrame(FRAME_20MS_BYTES)), listener));
            }
            assertEquals(0, speechStarts.get());

            // Feed 300 ms speech (default minSpeechDuration is 120 ms)
            for (int i = 0; i < 15; i++) {
                assertNull(
                    session.appendAudio(BinaryData.fromBytes(toneFrame(FRAME_20MS_BYTES, (short) 6000)), listener));
            }
            assertEquals(1, speechStarts.get());
            assertEquals(0, speechEnds.get());

            // Feed 800 ms trailing silence (default endSilenceDuration is 700 ms -> triggers on frame 35)
            BinaryData reply = null;
            for (int i = 0; i < 40 && reply == null; i++) {
                reply = session.appendAudio(BinaryData.fromBytes(silenceFrame(FRAME_20MS_BYTES)), listener);
            }
            assertNotNull(reply);
            assertArrayEquals(REPLY_PCM.toBytes(), reply.toBytes());
            assertEquals(1, speechStarts.get());
            assertEquals(1, speechEnds.get());
            assertEquals("{\"temperature_c\":22}", toolExecuted.get());
            assertNotNull(transcribedPcm.get());
            // Utterance must include the 300 ms pre-roll (15 frames) + speech + trailing silence
            assertTrue(transcribedPcm.get().length > 15 * FRAME_20MS_BYTES);
        }
    }

    @Test
    void midUtteranceTunnelDropFailsOverBufferedSpeechLocallyInHybridMode() {
        AtomicInteger cloudCalls = new AtomicInteger();
        AtomicInteger offlineCalls = new AtomicInteger();
        AtomicInteger speechStarts = new AtomicInteger();
        AtomicInteger speechEnds = new AtomicInteger();

        HybridVoiceAgentClient client
            = new HybridVoiceAgentClient.Builder().onlineFactory(dispatch -> new CloudTurnChannel() {
                @Override
                public BinaryData process(byte[] audio, TurnListener listener, String seedContext) {
                    cloudCalls.incrementAndGet();
                    return REPLY_PCM;
                }

                @Override
                public void close() {
                }
            }).offline(new OfflineEngine() {
                @Override
                public String transcribe(BinaryData audio) {
                    offlineCalls.incrementAndGet();
                    return "Raise temperature by 2";
                }

                @Override
                public ToolCall selectTool(String transcript, List<VoiceAgentFunctionTool> tools) {
                    return new ToolCall("set_cabin_temperature", BinaryData.fromString("{\"temperature_c\":24}"));
                }

                @Override
                public BinaryData synthesize(String text) {
                    return REPLY_PCM;
                }
            })
                .voiceActivityDetector(
                    () -> new AdaptiveEnergyVoiceActivityDetector.Builder().minSpeechDuration(Duration.ofMillis(60))
                        .endSilenceDuration(Duration.ofMillis(120))
                        .build())
                .registerTool(new VoiceAgentFunctionTool("set_cabin_temperature"),
                    args -> new ToolResult(BinaryData.fromString("{\"ok\":true,\"temperature_c\":24}"), "Set to 24."))
                .buildClient();

        TurnListener listener = new TurnListener() {
            @Override
            public void onSpeechStarted() {
                speechStarts.incrementAndGet();
            }

            @Override
            public void onSpeechEnded() {
                speechEnds.incrementAndGet();
            }
        };

        try (HybridVoiceAgentClient managed = client;
            HybridVoiceAgentSession session = managed.openSession(Mode.HYBRID)) {
            assertEquals(Mode.ONLINE, session.getActiveMode());

            // Start speaking while online (60 ms -> onSpeechStarted fires)
            for (int i = 0; i < 4; i++) {
                assertNull(
                    session.appendAudio(BinaryData.fromBytes(toneFrame(FRAME_20MS_BYTES, (short) 6000)), listener));
            }
            assertEquals(1, speechStarts.get());

            // Simulate tunnel disconnect mid-utterance!
            session.setNetworkAvailable(false);
            assertEquals(Mode.OFFLINE, session.getActiveMode());

            // Continue speaking & finish sentence with 120 ms silence
            for (int i = 0; i < 3; i++) {
                assertNull(
                    session.appendAudio(BinaryData.fromBytes(toneFrame(FRAME_20MS_BYTES, (short) 6000)), listener));
            }
            BinaryData reply = null;
            for (int i = 0; i < 10 && reply == null; i++) {
                reply = session.appendAudio(BinaryData.fromBytes(silenceFrame(FRAME_20MS_BYTES)), listener);
            }
            assertNotNull(reply);
            assertEquals(1, speechEnds.get());
            assertEquals(0, cloudCalls.get());
            assertEquals(1, offlineCalls.get());
        }
    }

    @Test
    void customVadFlushClearAndCloseLifecycleAreEnforced() {
        AtomicInteger resets = new AtomicInteger();
        AtomicBoolean sharedClosed = new AtomicBoolean();
        AtomicBoolean factoryClosed = new AtomicBoolean();

        LocalVoiceActivityDetector sharedVad = new LocalVoiceActivityDetector() {
            private int count;

            @Override
            public SpeechEvent processFrame(byte[] pcm24kFrame, int offset, int length) {
                count++;
                return count == 1 ? SpeechEvent.SPEECH_START : SpeechEvent.SPEECH_CONTINUE;
            }

            @Override
            public void reset() {
                count = 0;
                resets.incrementAndGet();
            }

            @Override
            public void close() {
                sharedClosed.set(true);
            }
        };

        OfflineEngine offline = new OfflineEngine() {
            @Override
            public String transcribe(BinaryData audio) {
                return "Status";
            }

            @Override
            public ToolCall selectTool(String transcript, List<VoiceAgentFunctionTool> tools) {
                return null;
            }

            @Override
            public BinaryData synthesize(String text) {
                return REPLY_PCM;
            }
        };

        HybridVoiceAgentClient sharedClient
            = new HybridVoiceAgentClient.Builder().offline(offline).voiceActivityDetector(sharedVad).buildClient();

        TurnListener noop = new TurnListener() {
        };
        try (HybridVoiceAgentSession session = sharedClient.openSession(Mode.OFFLINE)) {
            assertEquals(1, resets.get());
            assertNull(session.appendAudio(BinaryData.fromBytes(silenceFrame(FRAME_20MS_BYTES)), noop));
            session.clearAudioBuffer();
            assertNull(session.flushAudio(noop));

            // Buffer speech then explicitly flushAudio()
            assertNull(session.appendAudio(BinaryData.fromBytes(silenceFrame(FRAME_20MS_BYTES)), noop));
            BinaryData flushed = session.flushAudio(noop);
            assertNotNull(flushed);
            assertArrayEquals(REPLY_PCM.toBytes(), flushed.toBytes());
        }
        // Session close must NOT close a client-shared VAD; client close DOES close it.
        assertEquals(false, sharedClosed.get());
        sharedClient.close();
        assertTrue(sharedClosed.get());

        // Factory-created VAD IS closed when its session closes.
        HybridVoiceAgentClient factoryClient = new HybridVoiceAgentClient.Builder().offline(offline)
            .voiceActivityDetector(() -> new LocalVoiceActivityDetector() {
                @Override
                public SpeechEvent processFrame(byte[] pcm24kFrame, int offset, int length) {
                    return SpeechEvent.SILENCE;
                }

                @Override
                public void close() {
                    factoryClosed.set(true);
                }
            })
            .buildClient();
        try (HybridVoiceAgentClient managed = factoryClient;
            HybridVoiceAgentSession session = managed.openSession(Mode.OFFLINE)) {
            assertNull(session.appendAudio(BinaryData.fromBytes(new byte[0]), noop));
        }
        assertTrue(factoryClosed.get());

        assertThrows(IllegalArgumentException.class,
            () -> new AdaptiveEnergyVoiceActivityDetector.Builder().minSpeechRms(0.0));
        assertThrows(IllegalArgumentException.class,
            () -> new AdaptiveEnergyVoiceActivityDetector.Builder().speechToNoiseRatio(1.0));
        assertThrows(IllegalArgumentException.class,
            () -> new AdaptiveEnergyVoiceActivityDetector().processFrame(new byte[3], 0, 3));
    }
}
