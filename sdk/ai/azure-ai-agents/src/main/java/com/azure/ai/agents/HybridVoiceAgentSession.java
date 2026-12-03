// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

package com.azure.ai.agents;

import com.azure.ai.agents.HybridVoiceAgentClient.OfflineEngine;
import com.azure.ai.agents.HybridVoiceAgentClient.ToolCall;
import com.azure.ai.agents.HybridVoiceAgentClient.ToolResult;
import com.azure.ai.agents.HybridVoiceAgentClient.TurnListener;
import com.azure.ai.agents.models.VoiceAgentFunctionTool;
import com.azure.core.util.BinaryData;
import com.azure.core.util.logging.ClientLogger;

import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.Function;

/**
 * Processes one complete audio turn at a time. Applications should run turns off their UI thread.
 */
public final class HybridVoiceAgentSession implements AutoCloseable {
    private static final ClientLogger LOGGER = new ClientLogger(HybridVoiceAgentSession.class);
    private static final int PCM_BYTES_PER_SECOND = 24000 * 2;
    private static final int MAX_INPUT_BYTES = 15 * PCM_BYTES_PER_SECOND;
    static final int MAX_OUTPUT_BYTES = 30 * PCM_BYTES_PER_SECOND;
    private static final int MAX_TOOL_ARGUMENT_BYTES = 4096;
    private static final ToolResult UNKNOWN_TOOL = new ToolResult(
        BinaryData.fromString("{\"ok\":false,\"error\":\"Tool unavailable\"}"), "That action is unavailable.");

    private final CloudVoiceTurns online;
    private final OfflineEngine offline;
    private final List<VoiceAgentFunctionTool> tools;
    private final Map<String, Function<BinaryData, ToolResult>> handlers;
    private final AtomicBoolean running = new AtomicBoolean();
    private volatile boolean closed;

    HybridVoiceAgentSession(VoiceAgentsWebSocketSessionClient online, OfflineEngine offline,
        List<VoiceAgentFunctionTool> tools, Map<String, Function<BinaryData, ToolResult>> handlers) {
        this.online = online == null ? null : new CloudVoiceTurns(online, this::executeTool);
        this.offline = offline;
        this.tools = tools;
        this.handlers = handlers;
    }

    /**
     * Processes one recording and returns the reply audio while reporting transcripts and tool outcomes.
     *
     * @param audio Up to 15 seconds of 24 kHz mono PCM16 little-endian samples.
     * @param listener Observer for this turn.
     * @return Reply audio in the same format.
     * @throws IllegalArgumentException If the recording is empty, oversized, or ends with a partial sample.
     * @throws IllegalStateException If a turn is already running, the session is closed, or inference fails.
     * @throws RuntimeException If an engine or the listener fails during the turn.
     */
    public BinaryData processAudio(BinaryData audio, TurnListener listener) {
        byte[] pcm = Objects.requireNonNull(audio, "'audio' cannot be null.").toBytes();
        Objects.requireNonNull(listener, "'listener' cannot be null.");
        if (pcm.length == 0 || pcm.length > MAX_INPUT_BYTES || pcm.length % 2 != 0) {
            throw LOGGER.logExceptionAsError(
                new IllegalArgumentException("Expected up to 15 seconds of complete PCM16 input frames."));
        }
        if (!running.compareAndSet(false, true)) {
            throw LOGGER.logExceptionAsError(new IllegalStateException("Wait for the current voice turn to finish."));
        }
        try {
            ensureOpen();
            BinaryData reply
                = online == null ? processOffline(BinaryData.fromBytes(pcm), listener) : online.process(pcm, listener);
            return validateReply(reply);
        } catch (RuntimeException error) {
            if (online != null) {
                close();
            }
            throw LOGGER.logExceptionAsError(error);
        } finally {
            running.set(false);
        }
    }

    private BinaryData processOffline(BinaryData audio, TurnListener listener) {
        String transcript = offline.transcribe(audio);
        if (transcript == null || transcript.trim().isEmpty()) {
            throw LOGGER.logExceptionAsError(new IllegalStateException("No speech was recognized."));
        }
        listener.onTranscript(true, transcript);
        ToolCall call = offline.selectTool(transcript, tools);
        String reply = call == null ? "That request is unavailable offline." : executeTool(call, listener).reply;
        ensureOpen();
        listener.onTranscript(false, reply);
        return offline.synthesize(reply);
    }

    private synchronized ToolResult executeTool(ToolCall call, TurnListener listener) {
        ensureOpen();
        Function<BinaryData, ToolResult> handler = handlers.get(call.name);
        ToolResult result = handler == null || call.arguments.toBytes().length > MAX_TOOL_ARGUMENT_BYTES
            ? UNKNOWN_TOOL
            : Objects.requireNonNull(handler.apply(call.arguments), "Tool returned no result.");
        listener.onToolResult(handler == null ? "unregistered_tool" : call.name, result.output);
        return result;
    }

    private static BinaryData validateReply(BinaryData reply) {
        byte[] pcm = Objects.requireNonNull(reply, "The voice engine returned no audio.").toBytes();
        if (pcm.length == 0 || pcm.length > MAX_OUTPUT_BYTES || pcm.length % 2 != 0) {
            throw LOGGER
                .logExceptionAsError(new IllegalStateException("The voice engine returned invalid PCM16 audio."));
        }
        return reply;
    }

    private void ensureOpen() {
        if (closed) {
            throw LOGGER.logExceptionAsError(new IllegalStateException("The hybrid voice session is closed."));
        }
    }

    /** Closes the session and prevents further tool calls. */
    @Override
    public void close() {
        synchronized (this) {
            if (closed) {
                return;
            }
            closed = true;
        }
        if (online != null) {
            online.close();
        }
    }
}
