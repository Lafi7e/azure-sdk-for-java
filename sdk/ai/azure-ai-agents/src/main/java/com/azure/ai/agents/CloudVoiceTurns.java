// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

package com.azure.ai.agents;

import com.azure.ai.agents.HybridVoiceAgentClient.ToolCall;
import com.azure.ai.agents.HybridVoiceAgentClient.ToolResult;
import com.azure.ai.agents.HybridVoiceAgentClient.TurnListener;
import com.azure.ai.agents.models.RealtimeConversationItem;
import com.azure.ai.agents.models.RealtimeConversationItemAddedEvent;
import com.azure.ai.agents.models.RealtimeConversationItemCreatedEvent;
import com.azure.ai.agents.models.RealtimeConversationItemDoneEvent;
import com.azure.ai.agents.models.RealtimeConversationItemFunctionCall;
import com.azure.ai.agents.models.RealtimeConversationItemFunctionCallOutput;
import com.azure.ai.agents.models.RealtimeConversationItemInputAudioTranscriptionCompletedEvent;
import com.azure.ai.agents.models.RealtimeConversationItemSystemMessage;
import com.azure.ai.agents.models.RealtimeErrorEvent;
import com.azure.ai.agents.models.RealtimeInputAudioBufferCommittedEvent;
import com.azure.ai.agents.models.RealtimeInputAudioBufferSpeechStartedEvent;
import com.azure.ai.agents.models.RealtimeInputAudioBufferSpeechStoppedEvent;
import com.azure.ai.agents.models.RealtimeResponseAudioDeltaEvent;
import com.azure.ai.agents.models.RealtimeResponseAudioTranscriptDoneEvent;
import com.azure.ai.agents.models.RealtimeResponseCreatedEvent;
import com.azure.ai.agents.models.RealtimeResponseDoneEvent;
import com.azure.ai.agents.models.RealtimeServerEvent;
import com.azure.ai.agents.models.RealtimeSessionCreatedEvent;
import com.azure.ai.agents.models.RealtimeSessionUpdatedEvent;
import com.azure.ai.agents.models.VoiceAgentAzureSemanticVadEnglishTurnDetection;
import com.azure.ai.agents.models.VoiceAgentAzureSemanticVadMultilingualTurnDetection;
import com.azure.ai.agents.models.VoiceAgentAzureSemanticVadTurnDetection;
import com.azure.ai.agents.models.VoiceAgentRealtimeResponse;
import com.azure.ai.agents.models.VoiceAgentSemanticVadTurnDetection;
import com.azure.ai.agents.models.VoiceAgentServerVadTurnDetection;
import com.azure.ai.agents.models.VoiceAgentSessionResponseConfiguration;
import com.azure.ai.agents.models.VoiceAgentTurnDetectionConfiguration;
import com.azure.core.util.BinaryData;
import com.azure.core.util.logging.ClientLogger;
import com.openai.models.realtime.RealtimeError;
import com.openai.models.realtime.RealtimeConversationItemSystemMessage.Content;

import java.io.ByteArrayOutputStream;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.Iterator;
import java.util.List;
import java.util.Set;
import java.util.concurrent.TimeoutException;
import java.util.function.BiFunction;

final class CloudVoiceTurns implements CloudTurnChannel {
    private static final ClientLogger LOGGER = new ClientLogger(CloudVoiceTurns.class);
    private static final int INPUT_CHUNK_BYTES = 4800; // 100 ms of 24 kHz mono PCM16
    private static final int PCM_BYTES_PER_MS = 48;
    private static final byte[] SILENCE_CHUNK = new byte[INPUT_CHUNK_BYTES];
    private static final long LEADING_SILENCE_MS = 100L;
    private static final long DEFAULT_SERVER_VAD_SILENCE_MS = 500L;
    private static final long DEFAULT_SEMANTIC_VAD_SILENCE_MS = 1500L;
    private static final long MIN_SERVER_VAD_SILENCE_MS = 500L;
    private static final long MAX_SERVER_VAD_SILENCE_MS = 5000L;
    private static final long SILENCE_MARGIN_MS = 500L;
    private static final long EXTRA_SILENCE_NUDGE_MS = 1000L;
    private static final int MAX_SILENCE_NUDGES = 2;
    private static final int MAX_TOOL_ROUNDS = 4;
    private static final Duration DEFAULT_POLL_TIMEOUT = Duration.ofSeconds(1);
    private static final Duration DEFAULT_VAD_POLL_WINDOW = Duration.ofSeconds(3);
    private static final Duration EVENT_TIMEOUT = Duration.ofSeconds(25);
    private static final Duration TURN_TIMEOUT = Duration.ofSeconds(65);

    private final VoiceAgentsWebSocketSessionClient session;
    private final Iterator<RealtimeServerEvent> events;
    private final BiFunction<ToolCall, TurnListener, ToolResult> dispatch;
    private final Duration vadPollWindow;
    private boolean ready;
    private boolean seeded;
    private boolean serverVadEnabled;
    private boolean autoCreateResponse;
    private long trailingSilenceMs;
    private boolean committedThisTurn;
    private boolean allowStaleCommitEmpty;

    CloudVoiceTurns(VoiceAgentsWebSocketSessionClient session,
        BiFunction<ToolCall, TurnListener, ToolResult> dispatch) {
        this(session, dispatch, DEFAULT_POLL_TIMEOUT, DEFAULT_VAD_POLL_WINDOW);
    }

    CloudVoiceTurns(VoiceAgentsWebSocketSessionClient session, BiFunction<ToolCall, TurnListener, ToolResult> dispatch,
        Duration pollTimeout, Duration vadPollWindow) {
        this.session = session;
        this.events = session.receiveEvents(pollTimeout).iterator();
        this.dispatch = dispatch;
        this.vadPollWindow = vadPollWindow;
    }

    @Override
    public BinaryData process(byte[] audio, TurnListener listener, String seedContext) {
        long deadline = System.nanoTime() + TURN_TIMEOUT.toNanos();
        committedThisTurn = false;
        if (!ready) {
            awaitSessionUpdated(deadline, listener);
            ready = true;
        }
        if (!seeded && seedContext != null && !seedContext.isEmpty()) {
            seedHandoffContext(seedContext, deadline, listener);
            seeded = true;
        }
        if (serverVadEnabled) {
            // Under server-side VAD (especially AOAI server_vad), append trailing silence beyond silence_duration_ms
            // so the server commits the turn naturally instead of racing a manual input_audio_buffer.commit against
            // server speech_started handling.
            appendSilence(LEADING_SILENCE_MS);
            appendAudioChunks(audio);
            appendSilence(trailingSilenceMs);
            CommitOutcome outcome = awaitServerVadCommitted(deadline, listener);
            committedThisTurn = true;
            if (!outcome.responseAlreadyStarted && (!autoCreateResponse || outcome.usedManualFallback)) {
                session.createResponse();
            }
        } else {
            appendAudioChunks(audio);
            session.commitInputAudio();
            awaitManualCommitted(deadline, listener);
            committedThisTurn = true;
            session.createResponse();
        }
        BinaryData reply = finishTurn(deadline, listener);
        allowStaleCommitEmpty = true;
        return reply;
    }

    private void appendAudioChunks(byte[] audio) {
        for (int offset = 0; offset < audio.length; offset += INPUT_CHUNK_BYTES) {
            int end = Math.min(offset + INPUT_CHUNK_BYTES, audio.length);
            session.appendInputAudio(BinaryData.fromBytes(Arrays.copyOfRange(audio, offset, end)));
        }
    }

    private void appendSilence(long durationMs) {
        if (durationMs <= 0L) {
            return;
        }
        long remaining = (durationMs * PCM_BYTES_PER_MS) & ~1L;
        while (remaining > 0L) {
            int chunkLen = (int) Math.min(remaining, SILENCE_CHUNK.length);
            byte[] payload = chunkLen == SILENCE_CHUNK.length ? SILENCE_CHUNK : new byte[chunkLen];
            session.appendInputAudio(BinaryData.fromBytes(payload));
            remaining -= chunkLen;
        }
    }

    private void configureTurnDetection(VoiceAgentSessionResponseConfiguration config) {
        if (config == null || config.getAudio() == null || config.getAudio().getInput() == null) {
            return;
        }
        VoiceAgentTurnDetectionConfiguration td = config.getAudio().getInput().getTurnDetection();
        if (td == null) {
            serverVadEnabled = false;
            autoCreateResponse = false;
            trailingSilenceMs = 0L;
            LOGGER.info("Configured cloud turn commit mode: manual (turn_detection=null).");
            return;
        }
        serverVadEnabled = true;
        if (td instanceof VoiceAgentServerVadTurnDetection) {
            VoiceAgentServerVadTurnDetection vad = (VoiceAgentServerVadTurnDetection) td;
            autoCreateResponse = vad.isCreateResponse() == null || vad.isCreateResponse().booleanValue();
            trailingSilenceMs = clampSilencePaddingMs(
                vad.getSilenceDuration() != null ? vad.getSilenceDuration().toMillis() : DEFAULT_SERVER_VAD_SILENCE_MS);
        } else if (td instanceof VoiceAgentSemanticVadTurnDetection) {
            VoiceAgentSemanticVadTurnDetection vad = (VoiceAgentSemanticVadTurnDetection) td;
            autoCreateResponse = vad.isCreateResponse() == null || vad.isCreateResponse().booleanValue();
            trailingSilenceMs = DEFAULT_SEMANTIC_VAD_SILENCE_MS;
        } else if (td instanceof VoiceAgentAzureSemanticVadTurnDetection) {
            VoiceAgentAzureSemanticVadTurnDetection vad = (VoiceAgentAzureSemanticVadTurnDetection) td;
            autoCreateResponse = vad.isCreateResponse() == null || vad.isCreateResponse().booleanValue();
            trailingSilenceMs = clampSilencePaddingMs(
                vad.getSilenceDuration() != null ? vad.getSilenceDuration().toMillis() : DEFAULT_SERVER_VAD_SILENCE_MS);
        } else if (td instanceof VoiceAgentAzureSemanticVadEnglishTurnDetection) {
            VoiceAgentAzureSemanticVadEnglishTurnDetection vad = (VoiceAgentAzureSemanticVadEnglishTurnDetection) td;
            autoCreateResponse = vad.isCreateResponse() == null || vad.isCreateResponse().booleanValue();
            trailingSilenceMs = clampSilencePaddingMs(
                vad.getSilenceDuration() != null ? vad.getSilenceDuration().toMillis() : DEFAULT_SERVER_VAD_SILENCE_MS);
        } else if (td instanceof VoiceAgentAzureSemanticVadMultilingualTurnDetection) {
            VoiceAgentAzureSemanticVadMultilingualTurnDetection vad
                = (VoiceAgentAzureSemanticVadMultilingualTurnDetection) td;
            autoCreateResponse = vad.isCreateResponse() == null || vad.isCreateResponse().booleanValue();
            trailingSilenceMs = clampSilencePaddingMs(
                vad.getSilenceDuration() != null ? vad.getSilenceDuration().toMillis() : DEFAULT_SERVER_VAD_SILENCE_MS);
        } else {
            autoCreateResponse = true;
            trailingSilenceMs = clampSilencePaddingMs(DEFAULT_SERVER_VAD_SILENCE_MS);
        }
        LOGGER.info("Configured cloud turn commit mode: serverVad=true (type={}), autoCreateResponse={}, "
            + "trailingSilenceMs={}.", td.getType(), autoCreateResponse, trailingSilenceMs);
    }

    private static long clampSilencePaddingMs(long silenceMs) {
        long clamped = Math.max(MIN_SERVER_VAD_SILENCE_MS, Math.min(silenceMs, MAX_SERVER_VAD_SILENCE_MS));
        return clamped + SILENCE_MARGIN_MS;
    }

    private void seedHandoffContext(String seedContext, long deadline, TurnListener listener) {
        Content content = Content.builder().type(Content.Type.INPUT_TEXT).text(seedContext).build();
        session.createConversationItem(new RealtimeConversationItemSystemMessage(Collections.singletonList(content)));
        while (true) {
            RealtimeServerEvent event = next(deadline, listener);
            if (event instanceof RealtimeConversationItemCreatedEvent
                || event instanceof RealtimeConversationItemAddedEvent
                || event instanceof RealtimeConversationItemDoneEvent) {
                return;
            }
        }
    }

    private BinaryData finishTurn(long deadline, TurnListener listener) {
        Set<String> calls = new HashSet<>();
        for (int round = 0; round <= MAX_TOOL_ROUNDS; round++) {
            CloudReply reply = readReply(deadline, listener);
            if (reply.calls.isEmpty()) {
                if (reply.transcript != null) {
                    listener.onTranscript(false, reply.transcript);
                }
                return BinaryData.fromBytes(reply.audio.toByteArray());
            }
            dispatchCalls(reply.calls, calls, listener);
        }
        throw LOGGER.logExceptionAsError(new IllegalStateException("The voice agent exceeded the tool round limit."));
    }

    private void dispatchCalls(List<RealtimeConversationItemFunctionCall> batch, Set<String> calls,
        TurnListener listener) {
        for (RealtimeConversationItemFunctionCall call : batch) {
            if (calls.size() >= MAX_TOOL_ROUNDS || call.getCallId() == null || !calls.add(call.getCallId())) {
                throw LOGGER.logExceptionAsError(
                    new IllegalStateException("The voice agent exceeded the tool limit or repeated a call."));
            }
            ToolCall request = new ToolCall(call.getName(), BinaryData.fromString(call.getArguments()));
            ToolResult result = dispatch.apply(request, listener);
            session.createConversationItem(
                new RealtimeConversationItemFunctionCallOutput(call.getCallId(), result.output.toString()));
        }
        session.createResponse();
    }

    private CloudReply readReply(long deadline, TurnListener listener) {
        CloudReply reply = new CloudReply();
        while (true) {
            RealtimeServerEvent event = next(deadline, listener);
            if (event instanceof RealtimeResponseAudioDeltaEvent) {
                reply.append(((RealtimeResponseAudioDeltaEvent) event).getDelta());
            } else if (event instanceof RealtimeResponseAudioTranscriptDoneEvent) {
                reply.transcript = ((RealtimeResponseAudioTranscriptDoneEvent) event).getTranscript();
            } else if (event instanceof RealtimeResponseDoneEvent) {
                reply.calls.addAll(completedTools(((RealtimeResponseDoneEvent) event).getResponse()));
                return reply;
            }
        }
    }

    private static List<RealtimeConversationItemFunctionCall> completedTools(VoiceAgentRealtimeResponse response) {
        if (response.getStatus() == null || !"completed".equals(response.getStatus().asString())) {
            throw LOGGER
                .logExceptionAsError(new IllegalStateException("The voice agent did not complete its response."));
        }
        List<RealtimeConversationItemFunctionCall> found = new ArrayList<>();
        if (response.getOutput() != null) {
            for (RealtimeConversationItem item : response.getOutput()) {
                if (item instanceof RealtimeConversationItemFunctionCall) {
                    found.add((RealtimeConversationItemFunctionCall) item);
                }
            }
        }
        return found;
    }

    private void awaitSessionUpdated(long deadline, TurnListener listener) {
        while (true) {
            RealtimeServerEvent event = next(deadline, listener);
            if (event instanceof RealtimeSessionCreatedEvent) {
                configureTurnDetection(((RealtimeSessionCreatedEvent) event).getSessionResponseConfiguration());
            } else if (event instanceof RealtimeSessionUpdatedEvent) {
                configureTurnDetection(((RealtimeSessionUpdatedEvent) event).getSessionResponseConfiguration());
                return;
            }
        }
    }

    private void awaitManualCommitted(long deadline, TurnListener listener) {
        while (true) {
            if (next(deadline, listener) instanceof RealtimeInputAudioBufferCommittedEvent) {
                return;
            }
        }
    }

    private CommitOutcome awaitServerVadCommitted(long deadline, TurnListener listener) {
        boolean sawSpeechStarted = false;
        boolean sawSpeechStopped = false;
        boolean responseAlreadyStarted = false;
        boolean usedManualFallback = false;
        int silenceNudges = 0;
        long eventDeadline = Math.min(deadline, System.nanoTime() + EVENT_TIMEOUT.toNanos());
        while (true) {
            long now = System.nanoTime();
            if (now - eventDeadline >= 0) {
                throw disconnectedOrTimedOut();
            }
            long windowDeadline = Math.min(eventDeadline, now + vadPollWindow.toNanos());
            RealtimeServerEvent event = pollNext(windowDeadline, listener);
            if (event == null) {
                if (usedManualFallback) {
                    continue;
                }
                if (sawSpeechStarted && !sawSpeechStopped && silenceNudges < MAX_SILENCE_NUDGES) {
                    silenceNudges++;
                    LOGGER.info("Server VAD detected speech start; appending extra trailing silence ({}/{}).",
                        silenceNudges, MAX_SILENCE_NUDGES);
                    appendSilence(EXTRA_SILENCE_NUDGE_MS);
                } else if (!sawSpeechStarted) {
                    // Server VAD never fired speech_started (e.g. quiet/short utterance), so no server-VAD input
                    // item waiter is racing a manual commit.
                    LOGGER.info("Server VAD did not detect speech; falling back to manual input_audio_buffer.commit.");
                    usedManualFallback = true;
                    session.commitInputAudio();
                }
                continue;
            }
            if (event instanceof RealtimeInputAudioBufferSpeechStartedEvent) {
                sawSpeechStarted = true;
            } else if (event instanceof RealtimeInputAudioBufferSpeechStoppedEvent) {
                sawSpeechStopped = true;
            } else if (event instanceof RealtimeResponseCreatedEvent) {
                responseAlreadyStarted = true;
            } else if (event instanceof RealtimeInputAudioBufferCommittedEvent) {
                return new CommitOutcome(usedManualFallback, responseAlreadyStarted);
            }
        }
    }

    private RealtimeServerEvent next(long deadline, TurnListener listener) {
        long eventDeadline = Math.min(deadline, System.nanoTime() + EVENT_TIMEOUT.toNanos());
        RealtimeServerEvent event = pollNext(eventDeadline, listener);
        if (event == null) {
            throw disconnectedOrTimedOut();
        }
        return event;
    }

    private RealtimeServerEvent pollNext(long pollDeadline, TurnListener listener) {
        while (true) {
            if (System.nanoTime() - pollDeadline >= 0) {
                return null;
            }
            boolean hasNext;
            try {
                hasNext = events.hasNext();
            } catch (RuntimeException error) {
                if (isReceiveTimeout(error)) {
                    if (System.nanoTime() - pollDeadline >= 0) {
                        return null;
                    }
                    continue;
                }
                throw error;
            }
            if (!hasNext) {
                throw disconnectedOrTimedOut();
            }
            RealtimeServerEvent event = events.next();
            if (event instanceof RealtimeErrorEvent) {
                RealtimeErrorEvent errorEvent = (RealtimeErrorEvent) event;
                if (isRedundantCommitEmptyError(errorEvent)) {
                    allowStaleCommitEmpty = false;
                    LOGGER.info("Ignoring redundant input_audio_buffer_commit_empty after server VAD commit.");
                    continue;
                }
                throw LOGGER.logExceptionAsError(new IllegalStateException(formatRealtimeError(errorEvent)));
            }
            if (event instanceof RealtimeConversationItemInputAudioTranscriptionCompletedEvent) {
                listener.onTranscript(true,
                    ((RealtimeConversationItemInputAudioTranscriptionCompletedEvent) event).getTranscript());
            }
            return event;
        }
    }

    private RuntimeException disconnectedOrTimedOut() {
        Integer closeCode = session.getCloseCode();
        String closeReason = session.getCloseReason();
        String detail = closeCode != null
            ? " (close=" + closeCode + (closeReason != null && !closeReason.isEmpty() ? " " + closeReason : "") + ")"
            : "";
        return LOGGER.logExceptionAsError(
            new IllegalStateException("The Foundry voice turn timed out or disconnected" + detail + "."));
    }

    private static boolean isReceiveTimeout(Throwable error) {
        Throwable current = error;
        int depth = 0;
        while (current != null && depth < 8) {
            if (current instanceof TimeoutException) {
                return true;
            }
            current = current.getCause();
            depth++;
        }
        return false;
    }

    private boolean isRedundantCommitEmptyError(RealtimeErrorEvent errorEvent) {
        if (!committedThisTurn && !allowStaleCommitEmpty) {
            return false;
        }
        RealtimeError err = errorEvent.getError();
        if (err == null) {
            return false;
        }
        String code = err.code().orElse("");
        return "input_audio_buffer_commit_empty".equals(code);
    }

    private static String formatRealtimeError(RealtimeErrorEvent errorEvent) {
        RealtimeError err = errorEvent.getError();
        if (err == null) {
            return "The Foundry voice agent reported a realtime error.";
        }
        String code = err.code().orElse(err.type());
        String message = err.message();
        if (code != null && !code.isEmpty() && message != null && !message.isEmpty()) {
            return "Foundry realtime error [" + code + "]: " + message;
        }
        if (message != null && !message.isEmpty()) {
            return "Foundry realtime error: " + message;
        }
        if (code != null && !code.isEmpty()) {
            return "Foundry realtime error [" + code + "].";
        }
        return "The Foundry voice agent reported a realtime error.";
    }

    @Override
    public boolean isOpen() {
        return session.isOpen();
    }

    @Override
    public void close() {
        session.close();
    }

    private static final class CommitOutcome {
        private final boolean usedManualFallback;
        private final boolean responseAlreadyStarted;

        private CommitOutcome(boolean usedManualFallback, boolean responseAlreadyStarted) {
            this.usedManualFallback = usedManualFallback;
            this.responseAlreadyStarted = responseAlreadyStarted;
        }
    }

    private static final class CloudReply {
        private final ByteArrayOutputStream audio = new ByteArrayOutputStream();
        private String transcript;
        private final List<RealtimeConversationItemFunctionCall> calls = new ArrayList<>();

        private void append(byte[] chunk) {
            if (chunk.length > HybridVoiceAgentSession.MAX_OUTPUT_BYTES - audio.size()) {
                throw LOGGER
                    .logExceptionAsError(new IllegalStateException("The voice agent exceeded the audio reply limit."));
            }
            audio.write(chunk, 0, chunk.length);
        }
    }
}
