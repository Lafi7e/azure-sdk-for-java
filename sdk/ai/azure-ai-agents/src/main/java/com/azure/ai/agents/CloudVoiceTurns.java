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
import com.azure.ai.agents.models.RealtimeResponseAudioDeltaEvent;
import com.azure.ai.agents.models.RealtimeResponseAudioTranscriptDoneEvent;
import com.azure.ai.agents.models.RealtimeResponseDoneEvent;
import com.azure.ai.agents.models.RealtimeServerEvent;
import com.azure.ai.agents.models.RealtimeSessionUpdatedEvent;
import com.azure.ai.agents.models.VoiceAgentRealtimeResponse;
import com.azure.core.util.BinaryData;
import com.azure.core.util.logging.ClientLogger;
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
import java.util.function.BiFunction;

final class CloudVoiceTurns implements CloudTurnChannel {
    private static final ClientLogger LOGGER = new ClientLogger(CloudVoiceTurns.class);
    private static final int INPUT_CHUNK_BYTES = 4800;
    private static final int MAX_TOOL_ROUNDS = 4;
    private static final Duration EVENT_TIMEOUT = Duration.ofSeconds(25);
    private static final Duration TURN_TIMEOUT = Duration.ofSeconds(65);

    private final VoiceAgentsWebSocketSessionClient session;
    private final Iterator<RealtimeServerEvent> events;
    private final BiFunction<ToolCall, TurnListener, ToolResult> dispatch;
    private boolean ready;
    private boolean seeded;

    CloudVoiceTurns(VoiceAgentsWebSocketSessionClient session,
        BiFunction<ToolCall, TurnListener, ToolResult> dispatch) {
        this.session = session;
        this.events = session.receiveEvents(EVENT_TIMEOUT).iterator();
        this.dispatch = dispatch;
    }

    @Override
    public BinaryData process(byte[] audio, TurnListener listener, String seedContext) {
        long deadline = System.nanoTime() + TURN_TIMEOUT.toNanos();
        if (!ready) {
            awaitSessionUpdated(deadline, listener);
            ready = true;
        }
        if (!seeded && seedContext != null && !seedContext.isEmpty()) {
            seedHandoffContext(seedContext, deadline, listener);
            seeded = true;
        }
        for (int offset = 0; offset < audio.length; offset += INPUT_CHUNK_BYTES) {
            int end = Math.min(offset + INPUT_CHUNK_BYTES, audio.length);
            session.appendInputAudio(BinaryData.fromBytes(Arrays.copyOfRange(audio, offset, end)));
        }
        session.commitInputAudio();
        awaitCommitted(deadline, listener);
        session.createResponse();
        return finishTurn(deadline, listener);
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
            if (next(deadline, listener) instanceof RealtimeSessionUpdatedEvent) {
                return;
            }
        }
    }

    private void awaitCommitted(long deadline, TurnListener listener) {
        while (true) {
            if (next(deadline, listener) instanceof RealtimeInputAudioBufferCommittedEvent) {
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

    @Override
    public void close() {
        session.close();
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
