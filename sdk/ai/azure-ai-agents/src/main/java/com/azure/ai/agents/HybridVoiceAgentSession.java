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
import com.azure.core.util.logging.ClientLogger;

import java.io.ByteArrayOutputStream;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.BiFunction;
import java.util.function.Function;

/**
 * Processes complete utterances via {@link #processAudio(BinaryData, TurnListener)} or hands-free streaming audio
 * chunks via {@link #appendAudio(BinaryData, TurnListener)} using a pluggable {@link LocalVoiceActivityDetector}.
 * Applications should run turns off their UI thread.
 */
public final class HybridVoiceAgentSession implements AutoCloseable {
    private static final ClientLogger LOGGER = new ClientLogger(HybridVoiceAgentSession.class);
    private static final int PCM_BYTES_PER_SECOND = 24000 * 2;
    private static final int VAD_FRAME_BYTES = 960; // 20 ms at 24 kHz mono PCM16
    private static final int PRE_ROLL_BYTES = 15 * VAD_FRAME_BYTES; // 300 ms lead-in before confirmed speech start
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
    private final LocalVoiceActivityDetector vad;
    private final boolean ownsVad;
    private final HandoffRecord handoff = new HandoffRecord();
    private final Object cloudLock = new Object();
    private final Object audioBufferLock = new Object();
    private final ByteArrayOutputStream pendingVadBytes = new ByteArrayOutputStream(VAD_FRAME_BYTES * 2);
    private final ByteArrayOutputStream utteranceBuffer = new ByteArrayOutputStream(PCM_BYTES_PER_SECOND * 2);
    private final byte[] preRollBuffer = new byte[PRE_ROLL_BYTES];
    private int preRollLength;
    private int preRollWritePos;
    private boolean inSpeech;
    private final AtomicBoolean running = new AtomicBoolean();
    private CloudTurnChannel cloud;
    private volatile boolean networkAvailable = true;
    private volatile boolean needsCloudSeed;
    private volatile Mode activeMode;
    private volatile boolean closed;

    HybridVoiceAgentSession(Mode mode,
        Function<BiFunction<ToolCall, TurnListener, ToolResult>, CloudTurnChannel> cloudFactory, OfflineEngine offline,
        List<VoiceAgentFunctionTool> tools, Map<String, Function<BinaryData, ToolResult>> handlers,
        LocalVoiceActivityDetector vad, boolean ownsVad) {
        this.mode = mode;
        this.cloudFactory = cloudFactory;
        this.offline = offline;
        this.tools = tools;
        this.handlers = handlers;
        this.vad = Objects.requireNonNull(vad, "'vad' cannot be null.");
        this.ownsVad = ownsVad;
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
     * Indicates whether this session is still open and able to accept turns.
     *
     * @return {@code true} while open.
     */
    public boolean isOpen() {
        return !closed;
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

    /**
     * Feeds a streaming 24 kHz mono PCM16 microphone chunk into the session's {@link LocalVoiceActivityDetector} and
     * rolling pre-failover utterance buffer. When speech onset is confirmed, {@link TurnListener#onSpeechStarted()} is
     * invoked so the application may stop speaker playback for local barge-in. When end-of-utterance is detected (or
     * the 15-second utterance cap is reached), {@link TurnListener#onSpeechEnded()} is invoked and the complete
     * buffered utterance is executed through {@link #processAudio(BinaryData, TurnListener)}.
     *
     * <p>Because the active utterance is buffered locally while streaming, a connectivity drop occurring mid-sentence
     * in {@link Mode#HYBRID} fails over that same utterance cleanly to the offline engine without asking the speaker
     * to repeat.</p>
     *
     * @param pcmChunk Up to 15 seconds of 24 kHz mono PCM16 little-endian audio bytes (may be empty).
     * @param listener Observer for VAD events and the resulting turn.
     * @return Reply audio in 24 kHz mono PCM16 if this chunk completed an utterance, or {@code null} while still
     * listening or buffering speech.
     * @throws IllegalArgumentException If {@code pcmChunk} exceeds 15 seconds or contains a partial 2-byte sample.
     * @throws IllegalStateException If the session is closed or another turn is already running.
     */
    public BinaryData appendAudio(BinaryData pcmChunk, TurnListener listener) {
        byte[] chunk = Objects.requireNonNull(pcmChunk, "'pcmChunk' cannot be null.").toBytes();
        Objects.requireNonNull(listener, "'listener' cannot be null.");
        if (chunk.length > MAX_INPUT_BYTES || chunk.length % HybridAudioUtils.PCM_FRAME_BYTES != 0) {
            throw LOGGER.logExceptionAsError(
                new IllegalArgumentException("Expected up to 15 seconds of complete PCM16 input frames."));
        }
        ensureOpen();
        if (chunk.length == 0) {
            return null;
        }
        synchronized (audioBufferLock) {
            ensureOpen();
            pendingVadBytes.write(chunk, 0, chunk.length);
        }
        while (true) {
            byte[] frame;
            synchronized (audioBufferLock) {
                ensureOpen();
                if (pendingVadBytes.size() < VAD_FRAME_BYTES) {
                    return null;
                }
                byte[] allPending = pendingVadBytes.toByteArray();
                frame = new byte[VAD_FRAME_BYTES];
                System.arraycopy(allPending, 0, frame, 0, VAD_FRAME_BYTES);
                pendingVadBytes.reset();
                if (allPending.length > VAD_FRAME_BYTES) {
                    pendingVadBytes.write(allPending, VAD_FRAME_BYTES, allPending.length - VAD_FRAME_BYTES);
                }
            }
            boolean speechStarted = false;
            byte[] completedUtterance = null;
            synchronized (audioBufferLock) {
                ensureOpen();
                SpeechEvent event = vad.processFrame(frame, 0, frame.length);
                if (event == SpeechEvent.SILENCE) {
                    if (inSpeech) {
                        completedUtterance = appendUtteranceFrameOrFinish(frame, false);
                    } else {
                        appendPreRollFrame(frame);
                    }
                } else if (event == SpeechEvent.SPEECH_START) {
                    if (!inSpeech) {
                        beginUtterance(frame);
                        speechStarted = true;
                    } else {
                        completedUtterance = appendUtteranceFrameOrFinish(frame, false);
                    }
                } else if (event == SpeechEvent.SPEECH_CONTINUE) {
                    if (!inSpeech) {
                        beginUtterance(frame);
                        speechStarted = true;
                    } else {
                        completedUtterance = appendUtteranceFrameOrFinish(frame, false);
                    }
                } else if (event == SpeechEvent.SPEECH_END) {
                    if (inSpeech) {
                        completedUtterance = appendUtteranceFrameOrFinish(frame, true);
                    } else {
                        appendPreRollFrame(frame);
                    }
                }
            }
            if (speechStarted) {
                listener.onSpeechStarted();
            }
            if (completedUtterance != null) {
                listener.onSpeechEnded();
                return processAudio(BinaryData.fromBytes(completedUtterance), listener);
            }
        }
    }

    /**
     * Submits any currently buffered speech from {@link #appendAudio(BinaryData, TurnListener)} immediately (for
     * example when a listening window times out or the driver taps stop) and resets the VAD state.
     *
     * @param listener Observer for the resulting turn.
     * @return Reply audio if speech was buffered, or {@code null} if no active speech was present.
     * @throws IllegalStateException If the session is closed or another turn is already running.
     */
    public BinaryData flushAudio(TurnListener listener) {
        Objects.requireNonNull(listener, "'listener' cannot be null.");
        ensureOpen();
        byte[] utterance = null;
        synchronized (audioBufferLock) {
            ensureOpen();
            if (inSpeech && utteranceBuffer.size() > 0) {
                if (pendingVadBytes.size() > 0 && utteranceBuffer.size() + pendingVadBytes.size() <= MAX_INPUT_BYTES) {
                    byte[] tail = pendingVadBytes.toByteArray();
                    utteranceBuffer.write(tail, 0, tail.length);
                }
                utterance = utteranceBuffer.toByteArray();
            }
            resetAudioBuffersLocked();
        }
        if (utterance == null || utterance.length == 0) {
            return null;
        }
        listener.onSpeechEnded();
        return processAudio(BinaryData.fromBytes(utterance), listener);
    }

    /**
     * Discards any buffered streaming audio and resets the voice activity detector (for example on wake-word abort
     * or user cancellation).
     */
    public void clearAudioBuffer() {
        synchronized (audioBufferLock) {
            resetAudioBuffersLocked();
        }
    }

    private void appendPreRollFrame(byte[] frame) {
        System.arraycopy(frame, 0, preRollBuffer, preRollWritePos, VAD_FRAME_BYTES);
        preRollWritePos = (preRollWritePos + VAD_FRAME_BYTES) % PRE_ROLL_BYTES;
        if (preRollLength < PRE_ROLL_BYTES) {
            preRollLength = Math.min(PRE_ROLL_BYTES, preRollLength + VAD_FRAME_BYTES);
        }
    }

    private void beginUtterance(byte[] firstSpeechFrame) {
        utteranceBuffer.reset();
        if (preRollLength == PRE_ROLL_BYTES) {
            utteranceBuffer.write(preRollBuffer, preRollWritePos, PRE_ROLL_BYTES - preRollWritePos);
            if (preRollWritePos > 0) {
                utteranceBuffer.write(preRollBuffer, 0, preRollWritePos);
            }
        } else if (preRollLength > 0) {
            utteranceBuffer.write(preRollBuffer, 0, preRollLength);
        }
        preRollLength = 0;
        preRollWritePos = 0;
        utteranceBuffer.write(firstSpeechFrame, 0, firstSpeechFrame.length);
        inSpeech = true;
    }

    private byte[] appendUtteranceFrameOrFinish(byte[] frame, boolean forceFinish) {
        if (utteranceBuffer.size() + frame.length <= MAX_INPUT_BYTES) {
            utteranceBuffer.write(frame, 0, frame.length);
            if (!forceFinish && utteranceBuffer.size() < MAX_INPUT_BYTES) {
                return null;
            }
        }
        byte[] completed = utteranceBuffer.toByteArray();
        utteranceBuffer.reset();
        inSpeech = false;
        preRollLength = 0;
        preRollWritePos = 0;
        vad.reset();
        return completed;
    }

    private void resetAudioBuffersLocked() {
        pendingVadBytes.reset();
        utteranceBuffer.reset();
        preRollLength = 0;
        preRollWritePos = 0;
        inSpeech = false;
        vad.reset();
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
            String reasonDetail = cloudError.getMessage();
            String reason = (reasonDetail != null && !reasonDetail.trim().isEmpty())
                ? "Cloud voice unavailable (" + reasonDetail.trim() + "); failed over to local engine."
                : "Cloud voice unavailable; failed over to local engine.";
            listener.onRouteChanged(Mode.OFFLINE, reason);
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
            if (cloud != null && !cloud.isOpen()) {
                try {
                    cloud.close();
                } catch (RuntimeException ignored) {
                    // Best-effort cleanup before reconnecting closed idle cloud channel.
                }
                cloud = null;
                needsCloudSeed = true;
            }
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
        synchronized (audioBufferLock) {
            pendingVadBytes.reset();
            utteranceBuffer.reset();
            preRollLength = 0;
            preRollWritePos = 0;
            inSpeech = false;
        }
        if (ownsVad) {
            try {
                vad.close();
            } catch (RuntimeException error) {
                LOGGER.warning("Closing voice activity detector failed.", error);
            }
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
