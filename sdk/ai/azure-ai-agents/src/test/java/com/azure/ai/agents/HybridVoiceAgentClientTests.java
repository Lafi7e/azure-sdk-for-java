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

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class HybridVoiceAgentClientTests {
    private static final BinaryData PCM = BinaryData.fromBytes(new byte[] { 0, 0 });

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

    private static final class TestEngine implements OfflineEngine {
        private final String name;
        private final List<String> spoken;

        private TestEngine(String name, List<String> spoken) {
            this.name = name;
            this.spoken = spoken;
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
            return PCM;
        }
    }
}
