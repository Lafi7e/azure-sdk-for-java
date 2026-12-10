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
import java.util.function.BiFunction;
import java.util.function.Function;
import java.util.function.Supplier;

/**
 * Opens an online, offline, or automatic hybrid voice session using the same client-side tool handlers.
 * The application supplies the offline engines and owns audio capture and playback.
 */
public final class HybridVoiceAgentClient implements AutoCloseable {
    private static final ClientLogger LOGGER = new ClientLogger(HybridVoiceAgentClient.class);

    /** Selects the engine strategy when opening a session. */
    public enum Mode {
        /** Use a named Foundry voice agent only. */
        ONLINE,
        /** Use the installed local speech and intent engines only. */
        OFFLINE,
        /** Use Foundry online when connected, failing over automatically to offline with a bounded handoff record. */
        HYBRID
    }

    /** Implements local speech recognition, action selection, and synthesis. */
    public interface OfflineEngine extends AutoCloseable {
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
         * Selects an action from the registered schemas using bounded handoff context from earlier turns.
         *
         * @param transcript The recognized text.
         * @param tools Available action schemas.
         * @param handoffContext Bounded summary of recent verified outcomes and turns, or empty when unavailable.
         * @return A requested action, or null when the request is unsupported.
         */
        default ToolCall selectTool(String transcript, List<VoiceAgentFunctionTool> tools, String handoffContext) {
            return selectTool(transcript, tools);
        }

        /**
         * Selects an action from the registered schemas using structured bounded handoff context from earlier turns.
         *
         * @param transcript The recognized text.
         * @param tools Available action schemas.
         * @param handoff Structured bounded handoff context from earlier turns.
         * @return A requested action, or null when the request is unsupported.
         */
        default ToolCall selectTool(String transcript, List<VoiceAgentFunctionTool> tools, HandoffContext handoff) {
            return selectTool(transcript, tools, handoff == null ? "" : handoff.getSummary());
        }

        /**
         * Formats a verified tool outcome into reply text for local speech synthesis.
         *
         * @param transcript The recognized user input for this turn.
         * @param toolName The executed tool name, or null when no tool matched.
         * @param result The verified tool result, or null when the request is unsupported offline.
         * @return Reply text derived from the verified outcome.
         */
        default String formatReply(String transcript, String toolName, ToolResult result) {
            return result == null ? "That request is unavailable offline." : result.getReply();
        }

        /**
         * Synthesizes the reply.
         *
         * @param text The reply based on the tool outcome.
         * @return 24 kHz mono PCM16 little-endian samples.
         */
        BinaryData synthesize(String text);

        /** Releases resources held by this offline engine. */
        @Override
        default void close() {
        }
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

        /**
         * Gets the proposed function name.
         *
         * @return Function name.
         */
        public String getName() {
            return name;
        }

        /**
         * Gets the proposed JSON arguments.
         *
         * @return JSON arguments.
         */
        public BinaryData getArguments() {
            return arguments;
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

        /**
         * Gets the structured JSON result.
         *
         * @return Structured JSON result.
         */
        public BinaryData getOutput() {
            return output;
        }

        /**
         * Gets the reply text for offline synthesis.
         *
         * @return Reply text.
         */
        public String getReply() {
            return reply;
        }
    }

    /** Observes the same turn events in any mode, on the thread running the turn. */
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

        /**
         * Receives notification when the active execution route changes or failover occurs.
         *
         * @param activeMode The engine handling the turn ({@link Mode#ONLINE} or {@link Mode#OFFLINE}).
         * @param reason Short human-readable explanation of the route change.
         */
        default void onRouteChanged(Mode activeMode, String reason) {
        }

        /**
         * Receives notification when the client-side voice activity detector detects speech onset during streaming
         * audio input ({@link HybridVoiceAgentSession#appendAudio(BinaryData, TurnListener)}). Applications may stop
         * any active speaker playback here for local barge-in.
         */
        default void onSpeechStarted() {
        }

        /**
         * Receives notification when the client-side voice activity detector detects end-of-utterance and submits
         * the buffered recording to the active voice engine.
         */
        default void onSpeechEnded() {
        }
    }

    private final Function<BiFunction<ToolCall, TurnListener, ToolResult>, CloudTurnChannel> cloudFactory;
    private final OfflineEngine offline;
    private final LocalVoiceActivityDetector sharedVad;
    private final Supplier<LocalVoiceActivityDetector> vadFactory;
    private final List<VoiceAgentFunctionTool> tools;
    private final Map<String, Function<BinaryData, ToolResult>> handlers;

    private HybridVoiceAgentClient(Builder builder) {
        this.cloudFactory = builder.cloudFactory != null
            ? builder.cloudFactory
            : builder.online == null ? null : createCloudFactory(builder.online, builder.agentName);
        this.offline = builder.offline;
        this.sharedVad = builder.sharedVad;
        this.vadFactory = builder.sharedVad != null
            ? null
            : builder.vadFactory != null ? builder.vadFactory : AdaptiveEnergyVoiceActivityDetector::new;
        this.tools = Collections.unmodifiableList(new ArrayList<>(builder.tools));
        this.handlers = Collections.unmodifiableMap(new LinkedHashMap<>(builder.handlers));
    }

    private static Function<BiFunction<ToolCall, TurnListener, ToolResult>, CloudTurnChannel>
        createCloudFactory(VoiceAgentsWebSocketClient online, String agentName) {
        return dispatch -> {
            VoiceAgentWebSocketConnectionOptions options
                = new VoiceAgentWebSocketConnectionOptions().setHandshakeTimeout(Duration.ofSeconds(30))
                    .setStoreEnabled(false);
            return new CloudVoiceTurns(online.openWebSocketSession(agentName, options), dispatch);
        };
    }

    /**
     * Opens a session in the specified mode.
     *
     * @param mode Selected engine strategy.
     * @return The session, which the caller must close.
     * @throws IllegalStateException If the selected engine strategy is not configured.
     */
    public HybridVoiceAgentSession openSession(Mode mode) {
        Objects.requireNonNull(mode, "'mode' cannot be null.");
        if (mode == Mode.OFFLINE && offline != null) {
            return openSessionWithVad(Mode.OFFLINE, null, offline);
        }
        if (mode == Mode.ONLINE && cloudFactory != null) {
            return openSessionWithVad(Mode.ONLINE, cloudFactory, null);
        }
        if (mode == Mode.HYBRID && cloudFactory != null && offline != null) {
            return openSessionWithVad(Mode.HYBRID, cloudFactory, offline);
        }
        throw LOGGER.logExceptionAsError(new IllegalStateException("The selected voice engine is not configured."));
    }

    private HybridVoiceAgentSession openSessionWithVad(Mode mode,
        Function<BiFunction<ToolCall, TurnListener, ToolResult>, CloudTurnChannel> channelFactory,
        OfflineEngine localEngine) {
        LocalVoiceActivityDetector detector;
        boolean ownsDetector;
        if (sharedVad != null) {
            sharedVad.reset();
            detector = sharedVad;
            ownsDetector = false;
        } else {
            detector = Objects.requireNonNull(vadFactory.get(), "'vadFactory' returned null.");
            ownsDetector = true;
        }
        return new HybridVoiceAgentSession(mode, channelFactory, localEngine, tools, handlers, detector, ownsDetector);
    }

    /** Closes the configured offline engine and shared voice activity detector, if any. */
    @Override
    public void close() {
        RuntimeException failure = null;
        if (offline != null) {
            try {
                offline.close();
            } catch (RuntimeException error) {
                failure = error;
            }
        }
        if (sharedVad != null) {
            try {
                sharedVad.close();
            } catch (RuntimeException error) {
                if (failure == null) {
                    failure = error;
                } else {
                    failure.addSuppressed(error);
                }
            }
        }
        if (failure != null) {
            throw LOGGER.logExceptionAsError(failure);
        }
    }

    /** Configures a hybrid client and its shared tool registry. */
    public static final class Builder {
        private VoiceAgentsWebSocketClient online;
        private String agentName;
        private Function<BiFunction<ToolCall, TurnListener, ToolResult>, CloudTurnChannel> cloudFactory;
        private OfflineEngine offline;
        private LocalVoiceActivityDetector sharedVad;
        private Supplier<LocalVoiceActivityDetector> vadFactory;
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
            this.cloudFactory = null;
            return this;
        }

        Builder onlineFactory(Function<BiFunction<ToolCall, TurnListener, ToolResult>, CloudTurnChannel> factory) {
            this.cloudFactory = Objects.requireNonNull(factory, "'factory' cannot be null.");
            this.online = null;
            this.agentName = null;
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
         * Configures a custom client-side voice activity detector (such as a neural VAD or OEM audio DSP adapter)
         * for hands-free streaming audio in {@link HybridVoiceAgentSession#appendAudio(BinaryData, TurnListener)}.
         * When omitted, the SDK uses {@link AdaptiveEnergyVoiceActivityDetector} by default.
         *
         * @param detector Custom voice activity detector instance (reset on each session open and closed with the
         * client).
         * @return This builder.
         */
        public Builder voiceActivityDetector(LocalVoiceActivityDetector detector) {
            this.sharedVad = Objects.requireNonNull(detector, "'detector' cannot be null.");
            this.vadFactory = null;
            return this;
        }

        /**
         * Configures a factory creating an independent {@link LocalVoiceActivityDetector} per opened session.
         * When omitted, the SDK creates a fresh {@link AdaptiveEnergyVoiceActivityDetector} per session.
         *
         * @param detectorFactory Factory producing a voice activity detector for each opened session.
         * @return This builder.
         */
        public Builder voiceActivityDetector(Supplier<LocalVoiceActivityDetector> detectorFactory) {
            this.vadFactory = Objects.requireNonNull(detectorFactory, "'detectorFactory' cannot be null.");
            this.sharedVad = null;
            return this;
        }

        /**
         * Registers a tool once for all modes. The handler validates arguments and applies local policy.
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
            if (online == null && cloudFactory == null && offline == null) {
                throw LOGGER.logExceptionAsError(new IllegalStateException("Configure at least one voice engine."));
            }
            return new HybridVoiceAgentClient(this);
        }
    }
}
