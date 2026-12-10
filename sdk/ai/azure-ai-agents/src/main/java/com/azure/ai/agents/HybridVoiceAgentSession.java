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
import com.azure.core.util.logging.ClientLogger;

import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.BiFunction;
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

    private final Mode mode;
    private final Function<BiFunction<ToolCall, TurnListener, ToolResult>, CloudTurnChannel> cloudFactory;
    private final OfflineEngine offline;
    private final List<VoiceAgentFunctionTool> tools;
    private final Map<String, Function<BinaryData, ToolResult>> handlers;
    private final HandoffRecord handoff = new HandoffRecord();
    private final Object cloudLock = new Object();
    private final AtomicBoolean running = new AtomicBoolean();
    private CloudTurnChannel cloud;
    private volatile boolean networkAvailable = true;
    private volatile boolean needsCloudSeed;
    private volatile Mode activeMode;
    private volatile boolean closed;

    HybridVoiceAgentSession(Mode mode,
        Function<BiFunction<ToolCall, TurnListener, ToolResult>, CloudTurnChannel> cloudFactory, OfflineEngine offline,
        List<VoiceAgentFunctionTool> tools, Map<String, Function<BinaryData, ToolResult>> handlers) {
        this.mode = mode;
        this.cloudFactory = cloudFactory;
        this.offline = offline;
        this.tools = tools;
        this.handlers = handlers;
        if (mode == Mode.OFFLINE) {
            this.activeMode = Mode.OFFLINE;
        } else if (mode == Mode.ONLINE) {
            this.activeMode = Mode.ONLINE;
            this.cloud = cloudFactory.apply(this::executeOnlineTool);
        } else {
            this.activeMode = Mode.ONLINE;
            tryOpenInitialHybridCloud();
        }
    }

    private void tryOpenInitialHybridCloud() {
        try {
            synchronized (cloudLock) {
                this.cloud = cloudFactory.apply(this::executeOnlineTool);
            }
        } catch (RuntimeException error) {
            LOGGER.warning("Initial cloud voice connection failed in HYBRID mode; starting offline.", error);
            this.activeMode = Mode.OFFLINE;
            this.needsCloudSeed = true;
        }
    }

    /**
     * Gets the engine currently active for this session ({@link Mode#ONLINE} or {@link Mode#OFFLINE}).
     *
     * @return The active execution mode.
     */
    public Mode getActiveMode() {
        return activeMode;
    }

    /**
     * Indicates whether cloud connectivity is currently marked available for hybrid routing.
     *
     * @return {@code true} when cloud turns may be attempted.
     */
    public boolean isNetworkAvailable() {
        return networkAvailable;
    }

    /**
     * Updates connectivity state for a {@link Mode#HYBRID} session, for example from OS connectivity callbacks
     * or a simulated tunnel drop. When set to {@code false}, any open cloud session is closed so subsequent turns
     * route locally. When restored to {@code true}, the next turn opens a fresh cloud session seeded with the
     * bounded handoff record.
     *
     * @param available Whether cloud connectivity is available.
     */
    public void setNetworkAvailable(boolean available) {
        if (mode != Mode.HYBRID) {
            return;
        }
        networkAvailable = available;
        if (!available) {
            needsCloudSeed = true;
            activeMode = Mode.OFFLINE;
            closeCloudQuietly();
        } else {
            needsCloudSeed = true;
            activeMode = Mode.ONLINE;
        }
    }

    /**
     * Gets the current bounded car-side handoff summary, or an empty string if no turns have been recorded.
     *
     * @return Bounded handoff summary text.
     */
    public String getHandoffSummary() {
        return handoff.toSummary();
    }

    /**
     * Gets an immutable snapshot of the current bounded car-side handoff context.
     *
     * @return Structured handoff context snapshot, or {@link HandoffContext#empty()} if none is recorded.
     */
    public HandoffContext getHandoffContext() {
        return handoff.toContext();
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
            BinaryData reply;
            if (mode == Mode.OFFLINE) {
                reply = processOffline(BinaryData.fromBytes(pcm), listener);
            } else if (mode == Mode.ONLINE) {
                reply = processOnlineOnly(pcm, listener);
            } else {
                reply = processHybrid(pcm, listener);
            }
            return validateReply(reply);
        } catch (RuntimeException error) {
            if (mode == Mode.ONLINE) {
                close();
            }
            throw LOGGER.logExceptionAsError(error);
        } finally {
            running.set(false);
        }
    }

    private BinaryData processOnlineOnly(byte[] pcm, TurnListener listener) {
        TurnTracker tracker = new TurnTracker(Mode.ONLINE, listener);
        CloudTurnChannel channel = currentCloud();
        if (channel == null) {
            throw LOGGER.logExceptionAsError(new IllegalStateException("The cloud voice session is closed."));
        }
        BinaryData reply = channel.process(pcm, tracker, null);
        handoff.recordTurn(Mode.ONLINE, tracker.userTranscript, tracker.assistantTranscript);
        return reply;
    }

    private BinaryData processHybrid(byte[] pcm, TurnListener listener) {
        if (!networkAvailable) {
            activeMode = Mode.OFFLINE;
            needsCloudSeed = true;
            listener.onRouteChanged(Mode.OFFLINE, "Network offline; routing turn locally on device.");
            return processOffline(BinaryData.fromBytes(pcm), listener);
        }
        TurnTracker tracker = new TurnTracker(Mode.ONLINE, listener);
        boolean seededThisTurn = false;
        try {
            boolean reconnecting = currentCloud() == null;
            CloudTurnChannel channel = ensureCloudChannel();
            String seed = (needsCloudSeed && handoff.hasContext()) ? handoff.toCloudSeedMessage() : null;
            seededThisTurn = seed != null;
            if (reconnecting || activeMode != Mode.ONLINE || seededThisTurn) {
                activeMode = Mode.ONLINE;
                String reason = seededThisTurn
                    ? "Network restored; reconnected to Foundry with bounded handoff context."
                    : "Connected to Foundry Voice Agent.";
                listener.onRouteChanged(Mode.ONLINE, reason);
            }
            BinaryData reply = channel.process(pcm, tracker, seed);
            needsCloudSeed = false;
            activeMode = Mode.ONLINE;
            handoff.recordTurn(Mode.ONLINE, tracker.userTranscript, tracker.assistantTranscript);
            return reply;
        } catch (RuntimeException cloudError) {
            closeCloudQuietly();
            needsCloudSeed = true;
            activeMode = Mode.OFFLINE;
            if (tracker.toolAttempted.get()) {
                listener.onRouteChanged(Mode.OFFLINE,
                    "Cloud voice disconnected after local tool execution; verify vehicle state before retrying.");
                throw LOGGER.logExceptionAsError(new IllegalStateException(
                    "Cloud voice disconnected after executing a local tool. Check vehicle state before retrying.",
                    cloudError));
            }
            LOGGER.warning("Cloud voice turn failed before tool execution; failing over locally.", cloudError);
            listener.onRouteChanged(Mode.OFFLINE,
                "Cloud voice disconnected before tool execution; failed over to local engine.");
            return processOffline(BinaryData.fromBytes(pcm), listener);
        }
    }

    private BinaryData processOffline(BinaryData audio, TurnListener listener) {
        String transcript = offline.transcribe(audio);
        if (transcript == null || transcript.trim().isEmpty()) {
            throw LOGGER.logExceptionAsError(new IllegalStateException("No speech was recognized."));
        }
        listener.onTranscript(true, transcript);
        HandoffContext handoffContext = handoff.toContext();
        ToolCall call = offline.selectTool(transcript, tools, handoffContext);
        ToolResult result = call == null ? null : executeTool(Mode.OFFLINE, call, listener);
        String reply = offline.formatReply(transcript, call == null ? null : call.name, result);
        if (reply == null || reply.trim().isEmpty()) {
            reply = result == null ? "That request is unavailable offline." : result.reply;
        }
        ensureOpen();
        listener.onTranscript(false, reply);
        handoff.recordTurn(Mode.OFFLINE, transcript, reply);
        if (mode == Mode.HYBRID) {
            needsCloudSeed = true;
        }
        return offline.synthesize(reply);
    }

    private ToolResult executeOnlineTool(ToolCall call, TurnListener listener) {
        if (listener instanceof TurnTracker) {
            ((TurnTracker) listener).toolAttempted.set(true);
        }
        return executeTool(Mode.ONLINE, call, listener);
    }

    private synchronized ToolResult executeTool(Mode route, ToolCall call, TurnListener listener) {
        ensureOpen();
        Function<BinaryData, ToolResult> handler = handlers.get(call.name);
        ToolResult result = handler == null || call.arguments.toBytes().length > MAX_TOOL_ARGUMENT_BYTES
            ? UNKNOWN_TOOL
            : Objects.requireNonNull(handler.apply(call.arguments), "Tool returned no result.");
        String reportedName = handler == null ? "unregistered_tool" : call.name;
        handoff.recordToolOutcome(route, reportedName, result.output.toString());
        listener.onToolResult(reportedName, result.output);
        return result;
    }

    private CloudTurnChannel currentCloud() {
        synchronized (cloudLock) {
            return cloud;
        }
    }

    private CloudTurnChannel ensureCloudChannel() {
        synchronized (cloudLock) {
            ensureOpen();
            if (cloud == null) {
                cloud = cloudFactory.apply(this::executeOnlineTool);
            }
            return cloud;
        }
    }

    private void closeCloudQuietly() {
        CloudTurnChannel existing;
        synchronized (cloudLock) {
            existing = cloud;
            cloud = null;
        }
        if (existing != null) {
            try {
                existing.close();
            } catch (RuntimeException error) {
                LOGGER.warning("Closing cloud voice session failed.", error);
            }
        }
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
        closeCloudQuietly();
    }

    private static final class TurnTracker implements TurnListener {
        private final Mode route;
        private final TurnListener delegate;
        private final AtomicBoolean toolAttempted = new AtomicBoolean();
        private String userTranscript;
        private String assistantTranscript;

        private TurnTracker(Mode route, TurnListener delegate) {
            this.route = route;
            this.delegate = delegate;
        }

        @Override
        public void onTranscript(boolean user, String text) {
            if (user) {
                userTranscript = text;
            } else {
                assistantTranscript = text;
            }
            delegate.onTranscript(user, text);
        }

        @Override
        public void onToolResult(String name, BinaryData output) {
            delegate.onToolResult(name, output);
        }

        @Override
        public void onRouteChanged(Mode activeMode, String reason) {
            delegate.onRouteChanged(activeMode == null ? route : activeMode, reason);
        }
    }
}
