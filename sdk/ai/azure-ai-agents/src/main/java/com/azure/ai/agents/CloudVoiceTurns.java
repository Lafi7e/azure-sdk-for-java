// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

package com.azure.ai.agents;

import com.azure.ai.agents.HybridVoiceAgentClient.ToolCall;
import com.azure.ai.agents.HybridVoiceAgentClient.ToolResult;
import com.azure.ai.agents.HybridVoiceAgentClient.TurnListener;
import com.azure.ai.agents.models.RealtimeConversationItem;
import com.azure.ai.agents.models.RealtimeConversationItemFunctionCall;
import com.azure.ai.agents.models.RealtimeConversationItemInputAudioTranscriptionCompletedEvent;
import com.azure.ai.agents.models.RealtimeErrorEvent;
import com.azure.ai.agents.models.RealtimeInputAudioBufferCommittedEvent;
import com.azure.ai.agents.models.RealtimeResponseAudioDeltaEvent;
import com.azure.ai.agents.models.RealtimeResponseAudioTranscriptDoneEvent;
import com.azure.ai.agents.models.RealtimeResponseDoneEvent;
import com.azure.ai.agents.models.RealtimeServerEvent;
import com.azure.ai.agents.models.RealtimeSessionUpdatedEvent;
import com.azure.ai.agents.models.VoiceAgentRealtimeResponse;
import com.azure.core.util.BinaryData;
import com.azure.core.util.logging.ClientLogger;

import java.io.ByteArrayOutputStream;
import java.time.Duration;
import java.util.Arrays;
import java.util.HashSet;
import java.util.Iterator;
import java.util.Set;
import java.util.function.BiFunction;

final class CloudVoiceTurns {
    private static final ClientLogger LOGGER = new ClientLogger(CloudVoiceTurns.class);
    private static final int INPUT_CHUNK_BYTES = 4800;
    private static final int MAX_TOOL_ROUNDS = 4;
    private static final Duration EVENT_TIMEOUT = Duration.ofSeconds(25);
    private static final Duration TURN_TIMEOUT = Duration.ofSeconds(65);

    private final VoiceAgentsWebSocketSessionClient session;
    private final Iterator<RealtimeServerEvent> events;
    private final BiFunction<ToolCall, TurnListener, ToolResult> dispatch;
    private boolean ready;

    CloudVoiceTurns(VoiceAgentsWebSocketSessionClient session,
        BiFunction<ToolCall, TurnListener, ToolResult> dispatch) {
        this.session = session;
        this.events = session.receiveEvents(EVENT_TIMEOUT).iterator();
        this.dispatch = dispatch;
    }

    BinaryData process(byte[] audio, TurnListener listener) {
        long deadline = System.nanoTime() + TURN_TIMEOUT.toNanos();
        if (!ready) {
            await(RealtimeSessionUpdatedEvent.class, deadline, listener);
            ready = true;
        }
        for (int offset = 0; offset < audio.length; offset += INPUT_CHUNK_BYTES) {
            int end = Math.min(offset + INPUT_CHUNK_BYTES, audio.length);
            session.appendInputAudio(BinaryData.fromBytes(Arrays.copyOfRange(audio, offset, end)));
        }
        session.commitInputAudio();
        await(RealtimeInputAudioBufferCommittedEvent.class, deadline, listener);
        session.createResponse();
        return finishTurn(deadline, listener);
    }

    private BinaryData finishTurn(long deadline, TurnListener listener) {
        Set<String> calls = new HashSet<>();
        for (int round = 0; round <= MAX_TOOL_ROUNDS; round++) {
            CloudReply reply = readReply(deadline, listener);
            if (reply.call == null) {
                if (reply.transcript != null) {
                    listener.onTranscript(false, reply.transcript);
                }
                return BinaryData.fromBytes(reply.audio.toByteArray());
            }
            dispatchCall(reply.call, calls, listener);
        }
        throw LOGGER.logExceptionAsError(new IllegalStateException("The voice agent exceeded the tool round limit."));
    }

    private void dispatchCall(RealtimeConversationItemFunctionCall call, Set<String> calls, TurnListener listener) {
        if (calls.size() == MAX_TOOL_ROUNDS || call.getCallId() == null || !calls.add(call.getCallId())) {
            throw LOGGER.logExceptionAsError(
                new IllegalStateException("The voice agent exceeded the tool limit or repeated a call."));
        }
        ToolCall request = new ToolCall(call.getName(), BinaryData.fromString(call.getArguments()));
        ToolResult result = dispatch.apply(request, listener);
        session.sendFunctionCallOutput(call.getCallId(), result.output.toString());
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
                reply.call = completedTool(((RealtimeResponseDoneEvent) event).getResponse());
                return reply;
            }
        }
    }

    private static RealtimeConversationItemFunctionCall completedTool(VoiceAgentRealtimeResponse response) {
        if (response.getStatus() == null || !"completed".equals(response.getStatus().asString())) {
            throw LOGGER
                .logExceptionAsError(new IllegalStateException("The voice agent did not complete its response."));
        }
        RealtimeConversationItemFunctionCall call = null;
        if (response.getOutput() != null) {
            for (RealtimeConversationItem item : response.getOutput()) {
                if (item instanceof RealtimeConversationItemFunctionCall) {
                    if (call != null) {
                        throw LOGGER
                            .logExceptionAsError(new IllegalStateException("Expected one tool call per response."));
                    }
                    call = (RealtimeConversationItemFunctionCall) item;
                }
            }
        }
        return call;
    }

    private void await(Class<? extends RealtimeServerEvent> kind, long deadline, TurnListener listener) {
        while (true) {
            if (kind.isInstance(next(deadline, listener))) {
                return;
            }
        }
    }

    private RealtimeServerEvent next(long deadline, TurnListener listener) {
        if (System.nanoTime() - deadline >= 0 || !events.hasNext()) {
            throw LOGGER
                .logExceptionAsError(new IllegalStateException("The Foundry voice turn timed out or disconnected."));
        }
        RealtimeServerEvent event = events.next();
        if (event instanceof RealtimeErrorEvent) {
            throw LOGGER
                .logExceptionAsError(new IllegalStateException("The Foundry voice agent reported a realtime error."));
        }
        if (event instanceof RealtimeConversationItemInputAudioTranscriptionCompletedEvent) {
            listener.onTranscript(true,
                ((RealtimeConversationItemInputAudioTranscriptionCompletedEvent) event).getTranscript());
        }
        return event;
    }

    void close() {
        session.close();
    }

    private static final class CloudReply {
        private final ByteArrayOutputStream audio = new ByteArrayOutputStream();
        private String transcript;
        private RealtimeConversationItemFunctionCall call;

        private void append(byte[] chunk) {
            if (chunk.length > HybridVoiceAgentSession.MAX_OUTPUT_BYTES - audio.size()) {
                throw LOGGER
                    .logExceptionAsError(new IllegalStateException("The voice agent exceeded the audio reply limit."));
            }
            audio.write(chunk, 0, chunk.length);
        }
    }
}
