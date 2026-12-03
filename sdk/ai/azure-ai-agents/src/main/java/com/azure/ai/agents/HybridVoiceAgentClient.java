// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

package com.azure.ai.agents;

import com.azure.ai.agents.models.VoiceAgentFunctionTool;
import com.azure.ai.agents.models.VoiceAgentWebSocketConnectionOptions;
import com.azure.core.util.BinaryData;
import com.azure.core.util.logging.ClientLogger;

import java.time.Duration;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.function.Function;

/**
 * Opens an online or offline voice session using the same client-side tool handlers.
 * The application supplies the offline engines and owns audio capture and playback.
 */
public final class HybridVoiceAgentClient {
    private static final ClientLogger LOGGER = new ClientLogger(HybridVoiceAgentClient.class);

    /** Selects the engine when opening a session. */
    public enum Mode {
        /** Use a named Foundry voice agent. */
        ONLINE,
        /** Use the installed local speech and intent engines. */
        OFFLINE
    }

    /** Implements local speech recognition, action selection, and synthesis. */
    public interface OfflineEngine {
        /**
         * Recognizes one complete recording.
         *
         * @param audio 24 kHz mono PCM16 little-endian samples.
         * @return Final text, or an empty string when no speech was recognized.
         */
        String transcribe(BinaryData audio);

        /**
         * Selects an action from the registered schemas.
         *
         * @param transcript The recognized text.
         * @param tools Available action schemas.
         * @return A requested action, or null when the request is unsupported.
         */
        ToolCall selectTool(String transcript, List<VoiceAgentFunctionTool> tools);

        /**
         * Synthesizes the reply.
         *
         * @param text The reply based on the tool outcome.
         * @return 24 kHz mono PCM16 little-endian samples.
         */
        BinaryData synthesize(String text);
    }

    /** A model's proposed action. */
    public static final class ToolCall {
        final String name;
        final BinaryData arguments;

        /**
         * Creates an action proposal.
         *
         * @param name Function name.
         * @param arguments JSON arguments.
         */
        public ToolCall(String name, BinaryData arguments) {
            this.name = Objects.requireNonNull(name, "'name' cannot be null.");
            this.arguments = Objects.requireNonNull(arguments, "'arguments' cannot be null.");
        }
    }

    /** The verified result returned by an application tool handler. */
    public static final class ToolResult {
        final BinaryData output;
        final String reply;

        /**
         * Creates a tool result.
         *
         * @param output Structured JSON result for the online voice agent.
         * @param reply Reply text for offline synthesis.
         */
        public ToolResult(BinaryData output, String reply) {
            this.output = Objects.requireNonNull(output, "'output' cannot be null.");
            this.reply = Objects.requireNonNull(reply, "'reply' cannot be null.");
        }
    }

    /** Observes the same turn events in either mode, on the thread running the turn. */
    public interface TurnListener {
        /**
         * Receives recognized input or reply text.
         *
         * @param user Whether this was the user's input.
         * @param text Final text.
         */
        default void onTranscript(boolean user, String text) {
        }

        /**
         * Receives the result of dispatching a tool.
         *
         * @param name Tool name.
         * @param output Structured JSON outcome.
         */
        default void onToolResult(String name, BinaryData output) {
        }
    }

    private final VoiceAgentsWebSocketClient online;
    private final String agentName;
    private final OfflineEngine offline;
    private final List<VoiceAgentFunctionTool> tools;
    private final Map<String, Function<BinaryData, ToolResult>> handlers;

    private HybridVoiceAgentClient(Builder builder) {
        this.online = builder.online;
        this.agentName = builder.agentName;
        this.offline = builder.offline;
        this.tools = Collections.unmodifiableList(new ArrayList<>(builder.tools));
        this.handlers = Collections.unmodifiableMap(new LinkedHashMap<>(builder.handlers));
    }

    /**
     * Opens a session in the specified mode.
     *
     * @param mode Selected engine.
     * @return The session, which the caller must close.
     * @throws IllegalStateException If the selected engine was not configured.
     */
    public HybridVoiceAgentSession openSession(Mode mode) {
        Objects.requireNonNull(mode, "'mode' cannot be null.");
        if (mode == Mode.OFFLINE && offline != null) {
            return new HybridVoiceAgentSession(null, offline, tools, handlers);
        }
        if (mode == Mode.ONLINE && online != null) {
            VoiceAgentWebSocketConnectionOptions options
                = new VoiceAgentWebSocketConnectionOptions().setHandshakeTimeout(Duration.ofSeconds(15))
                    .setStoreEnabled(false);
            return new HybridVoiceAgentSession(online.openWebSocketSession(agentName, options), null, tools, handlers);
        }
        throw LOGGER.logExceptionAsError(new IllegalStateException("The selected voice engine is not configured."));
    }

    /** Configures a hybrid client and its shared tool registry. */
    public static final class Builder {
        private VoiceAgentsWebSocketClient online;
        private String agentName;
        private OfflineEngine offline;
        private final List<VoiceAgentFunctionTool> tools = new ArrayList<>();
        private final Map<String, Function<BinaryData, ToolResult>> handlers = new LinkedHashMap<>();

        /** Creates a builder. */
        public Builder() {
        }

        /**
         * Configures a named voice agent with compatible PCM formats, manual audio commit, and tool schemas.
         *
         * @param client The existing Foundry WebSocket client.
         * @param agentName Name of the configured Foundry voice agent.
         * @return This builder.
         */
        public Builder online(VoiceAgentsWebSocketClient client, String agentName) {
            this.online = Objects.requireNonNull(client, "'client' cannot be null.");
            this.agentName = Objects.requireNonNull(agentName, "'agentName' cannot be null.");
            return this;
        }

        /**
         * Configures the local engine.
         *
         * @param engine The installed speech and intent engine.
         * @return This builder.
         */
        public Builder offline(OfflineEngine engine) {
            this.offline = Objects.requireNonNull(engine, "'engine' cannot be null.");
            return this;
        }

        /**
         * Registers a tool once for both engines. The handler validates arguments and applies local policy.
         *
         * @param tool Definition also provisioned on the named Foundry agent.
         * @param handler Function that executes the tool and returns a verified result.
         * @return This builder.
         * @throws IllegalArgumentException If the tool name is already registered.
         */
        public Builder registerTool(VoiceAgentFunctionTool tool, Function<BinaryData, ToolResult> handler) {
            Objects.requireNonNull(tool, "'tool' cannot be null.");
            Objects.requireNonNull(handler, "'handler' cannot be null.");
            if (handlers.putIfAbsent(tool.getName(), handler) != null) {
                throw LOGGER.logExceptionAsError(new IllegalArgumentException("The tool name is already registered."));
            }
            tools.add(tool);
            return this;
        }

        /**
         * Builds the client.
         *
         * @return The client.
         * @throws IllegalStateException If neither engine was configured.
         */
        public HybridVoiceAgentClient buildClient() {
            if (online == null && offline == null) {
                throw LOGGER.logExceptionAsError(new IllegalStateException("Configure at least one voice engine."));
            }
            return new HybridVoiceAgentClient(this);
        }
    }
}
