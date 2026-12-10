// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

package com.azure.ai.agents;

import com.azure.ai.agents.HybridVoiceAgentClient.Mode;
import com.azure.ai.agents.HybridVoiceAgentClient.OfflineEngine;
import com.azure.ai.agents.HybridVoiceAgentClient.ToolCall;
import com.azure.ai.agents.HybridVoiceAgentClient.ToolResult;
import com.azure.ai.agents.HybridVoiceAgentClient.TurnListener;
import com.azure.ai.agents.models.VoiceAgentFunctionTool;
import com.azure.core.util.BinaryData;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class HybridVoiceAgentClientTests {
    private static final BinaryData PCM = BinaryData.fromBytes(new byte[] { 0, 0 });
    private static final BinaryData CLOUD_PCM = BinaryData.fromBytes(new byte[] { 1, 2 });
    private static final BinaryData OFFLINE_PCM = BinaryData.fromBytes(new byte[] { 3, 4 });

    @Test
    void offlineSynthesizesVerifiedToolResultWithoutAzure() {
        List<String> stages = new ArrayList<>();
        HybridVoiceAgentClient client
            = new HybridVoiceAgentClient.Builder().offline(new TestEngine("set_temperature", stages))
                .registerTool(new VoiceAgentFunctionTool("set_temperature"), arguments -> {
                    stages.add("dispatch");
                    return new ToolResult(BinaryData.fromString("{\"ok\":true}"), "Verified setpoint is 22.");
                })
                .buildClient();
        try (HybridVoiceAgentSession session = client.openSession(Mode.OFFLINE)) {
            assertArrayEquals(PCM.toBytes(), session.processAudio(PCM, new TurnListener() {
                @Override
                public void onToolResult(String name, BinaryData output) {
                    stages.add(output.toString());
                }
            }).toBytes());
        }
        assertEquals(Arrays.asList("dispatch", "{\"ok\":true}", "Verified setpoint is 22."), stages);
    }

    @Test
    void unknownOfflineToolDoesNotRunARegisteredHandler() {
        AtomicInteger calls = new AtomicInteger();
        List<String> spoken = new ArrayList<>();
        HybridVoiceAgentClient client
            = new HybridVoiceAgentClient.Builder().offline(new TestEngine("unknown_tool", spoken))
                .registerTool(new VoiceAgentFunctionTool("set_temperature"), arguments -> {
                    calls.incrementAndGet();
                    throw new AssertionError("Unexpected action");
                })
                .buildClient();
        try (HybridVoiceAgentSession session = client.openSession(Mode.OFFLINE)) {
            session.processAudio(PCM, new TurnListener() {
            });
        }
        assertEquals(0, calls.get());
        assertEquals(Arrays.asList("That action is unavailable."), spoken);
    }

    @Test
    void malformedRecordingDoesNotReachTheEngine() {
        List<String> spoken = new ArrayList<>();
        HybridVoiceAgentClient client
            = new HybridVoiceAgentClient.Builder().offline(new TestEngine("set_temperature", spoken)).buildClient();
        try (HybridVoiceAgentSession session = client.openSession(Mode.OFFLINE)) {
            assertThrows(IllegalArgumentException.class,
                () -> session.processAudio(BinaryData.fromBytes(new byte[1]), new TurnListener() {
                }));
        }
        assertEquals(0, spoken.size());
    }

    @Test
    void hybridFailsOverAutomaticallyWhenCloudDropsBeforeToolExecution() {
        List<Mode> routeChanges = new ArrayList<>();
        List<String> spoken = new ArrayList<>();
        HybridVoiceAgentClient client
            = new HybridVoiceAgentClient.Builder().onlineFactory(dispatch -> new CloudTurnChannel() {
                @Override
                public BinaryData process(byte[] audio, TurnListener listener, String seedContext) {
                    throw new IllegalStateException("Simulated socket drop");
                }

                @Override
                public void close() {
                }
            })
                .offline(new TestEngine("set_temperature", spoken, OFFLINE_PCM))
                .registerTool(new VoiceAgentFunctionTool("set_temperature"),
                    arguments -> new ToolResult(BinaryData.fromString("{\"ok\":true,\"temperature_c\":24}"),
                        "Cabin set to 24."))
                .buildClient();
        try (HybridVoiceAgentSession session = client.openSession(Mode.HYBRID)) {
            BinaryData reply = session.processAudio(PCM, new TurnListener() {
                @Override
                public void onRouteChanged(Mode activeMode, String reason) {
                    routeChanges.add(activeMode);
                }
            });
            assertArrayEquals(OFFLINE_PCM.toBytes(), reply.toBytes());
            assertEquals(Mode.OFFLINE, session.getActiveMode());
        }
        assertTrue(routeChanges.contains(Mode.OFFLINE));
        assertEquals(Arrays.asList("Cabin set to 24."), spoken);
    }

    @Test
    void hybridDoesNotDuplicateToolWhenCloudDropsAfterToolExecution() {
        AtomicInteger toolExecutions = new AtomicInteger();
        AtomicInteger offlineCalls = new AtomicInteger();
        HybridVoiceAgentClient client
            = new HybridVoiceAgentClient.Builder().onlineFactory(dispatch -> new CloudTurnChannel() {
                @Override
                public BinaryData process(byte[] audio, TurnListener listener, String seedContext) {
                    dispatch.apply(new ToolCall("set_temperature", BinaryData.fromString("{\"temperature_c\":22}")),
                        listener);
                    throw new IllegalStateException("Simulated drop after tool call");
                }

                @Override
                public void close() {
                }
            }).offline(new OfflineEngine() {
                @Override
                public String transcribe(BinaryData audio) {
                    offlineCalls.incrementAndGet();
                    return "Set temperature";
                }

                @Override
                public ToolCall selectTool(String transcript, List<VoiceAgentFunctionTool> tools) {
                    offlineCalls.incrementAndGet();
                    return null;
                }

                @Override
                public BinaryData synthesize(String text) {
                    offlineCalls.incrementAndGet();
                    return OFFLINE_PCM;
                }
            }).registerTool(new VoiceAgentFunctionTool("set_temperature"), arguments -> {
                toolExecutions.incrementAndGet();
                return new ToolResult(BinaryData.fromString("{\"ok\":true}"), "Cabin set to 22.");
            }).buildClient();
        try (HybridVoiceAgentSession session = client.openSession(Mode.HYBRID)) {
            assertThrows(IllegalStateException.class, () -> session.processAudio(PCM, new TurnListener() {
            }));
        }
        assertEquals(1, toolExecutions.get());
        assertEquals(0, offlineCalls.get());
    }

    @Test
    void hybridTunnelDropAndReconnectPropagatesBoundedHandoff() {
        AtomicInteger cloudOpens = new AtomicInteger();
        AtomicReference<String> observedOfflineHandoff = new AtomicReference<>();
        AtomicReference<String> observedReconnectSeed = new AtomicReference<>();
        AtomicInteger turn = new AtomicInteger();
        HybridVoiceAgentClient client = new HybridVoiceAgentClient.Builder().onlineFactory(dispatch -> {
            int openNumber = cloudOpens.incrementAndGet();
            return new CloudTurnChannel() {
                @Override
                public BinaryData process(byte[] audio, TurnListener listener, String seedContext) {
                    if (openNumber == 1) {
                        listener.onTranscript(true, "Set the cabin temperature to 22 degrees.");
                        dispatch.apply(
                            new ToolCall("set_cabin_temperature", BinaryData.fromString("{\"temperature_c\":22}")),
                            listener);
                        listener.onTranscript(false, "Cabin set to 22 degrees Celsius.");
                    } else {
                        observedReconnectSeed.set(seedContext);
                        listener.onTranscript(true, "现在空调是多少度？");
                        listener.onTranscript(false, "现在空调是 24 摄氏度。");
                    }
                    return CLOUD_PCM;
                }

                @Override
                public void close() {
                }
            };
        }).offline(new OfflineEngine() {
            @Override
            public String transcribe(BinaryData audio) {
                return "有点冷，把空调调高两度。";
            }

            @Override
            public ToolCall selectTool(String transcript, List<VoiceAgentFunctionTool> tools) {
                return null;
            }

            @Override
            public ToolCall selectTool(String transcript, List<VoiceAgentFunctionTool> tools, String handoffContext) {
                observedOfflineHandoff.set(handoffContext);
                return new ToolCall("set_cabin_temperature", BinaryData.fromString("{\"temperature_c\":24}"));
            }

            @Override
            public String formatReply(String transcript, String toolName, ToolResult result) {
                return "空调已调至 24 度。";
            }

            @Override
            public BinaryData synthesize(String text) {
                return OFFLINE_PCM;
            }
        }).registerTool(new VoiceAgentFunctionTool("set_cabin_temperature"), arguments -> {
            int call = turn.incrementAndGet();
            int temp = call == 1 ? 22 : 24;
            return new ToolResult(BinaryData.fromString("{\"ok\":true,\"state\":{\"temperature_c\":" + temp + "}}"),
                "Cabin set to " + temp + ".");
        }).buildClient();

        try (HybridVoiceAgentSession session = client.openSession(Mode.HYBRID)) {
            assertArrayEquals(CLOUD_PCM.toBytes(), session.processAudio(PCM, new TurnListener() {
            }).toBytes());
            assertTrue(session.getHandoffSummary().contains("\"temperature_c\":22"));

            session.setNetworkAvailable(false);
            assertFalse(session.isNetworkAvailable());
            assertArrayEquals(OFFLINE_PCM.toBytes(), session.processAudio(PCM, new TurnListener() {
            }).toBytes());
            assertNotNull(observedOfflineHandoff.get());
            assertTrue(observedOfflineHandoff.get().contains("\"temperature_c\":22"));

            session.setNetworkAvailable(true);
            assertTrue(session.isNetworkAvailable());
            assertArrayEquals(CLOUD_PCM.toBytes(), session.processAudio(PCM, new TurnListener() {
            }).toBytes());
            assertNotNull(observedReconnectSeed.get());
            assertTrue(observedReconnectSeed.get().contains("\"temperature_c\":24"));
            assertEquals(2, cloudOpens.get());
        }
    }

    @Test
    void handoffRecordRemainsBounded() {
        HandoffRecord record = new HandoffRecord();
        StringBuilder large = new StringBuilder();
        for (int i = 0; i < 600; i++) {
            large.append('x');
        }
        for (int i = 0; i < 20; i++) {
            record.recordToolOutcome(Mode.OFFLINE, "tool_" + i, large.toString());
            record.recordTurn(Mode.ONLINE, "user_" + i + "_" + large, "assistant_" + i + "_" + large);
        }
        String summary = record.toSummary();
        assertTrue(summary.length() <= HandoffRecord.MAX_SUMMARY_CHARS);
        assertTrue(summary.contains("tool_19"));
        assertFalse(summary.contains("tool_0 "));
    }

    private static final class TestEngine implements OfflineEngine {
        private final String name;
        private final List<String> spoken;
        private final BinaryData replyAudio;

        private TestEngine(String name, List<String> spoken) {
            this(name, spoken, PCM);
        }

        private TestEngine(String name, List<String> spoken, BinaryData replyAudio) {
            this.name = name;
            this.spoken = spoken;
            this.replyAudio = replyAudio;
        }

        @Override
        public String transcribe(BinaryData audio) {
            return "Set the temperature.";
        }

        @Override
        public ToolCall selectTool(String transcript, List<VoiceAgentFunctionTool> tools) {
            return new ToolCall(name, BinaryData.fromString("{\"temperature_c\":22}"));
        }

        @Override
        public BinaryData synthesize(String text) {
            spoken.add(text);
            return replyAudio;
        }
    }
}
