// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

package com.azure.ai.agents;

import com.azure.ai.agents.HybridVoiceAgentClient.OfflineEngine;
import com.azure.ai.agents.HybridVoiceAgentClient.ToolCall;
import com.azure.ai.agents.HybridVoiceAgentClient.ToolResult;
import com.azure.ai.agents.models.VoiceAgentFunctionTool;
import com.azure.core.util.BinaryData;
import com.azure.core.util.logging.ClientLogger;

import java.util.Collections;
import java.util.List;
import java.util.Objects;

/**
 * Standard {@link OfflineEngine} implementation composing pluggable local STT, intent, and TTS components
 * under the same audio and tool contracts used by cloud Foundry Voice Agent turns.
 */
public final class CascadedOfflineEngine implements OfflineEngine {
    private static final ClientLogger LOGGER = new ClientLogger(CascadedOfflineEngine.class);
    private static final int DEFAULT_MAX_TRANSCRIPT_CHARS = 2000;
    private static final LocalReplyFormatter DEFAULT_FORMATTER
        = (transcript, toolName, result) -> result == null ? "That request is unavailable offline." : result.getReply();

    private final LocalSpeechRecognizer recognizer;
    private final LocalIntentModel intentModel;
    private final LocalSpeechSynthesizer synthesizer;
    private final LocalReplyFormatter replyFormatter;
    private final int maxTranscriptCharacters;

    private CascadedOfflineEngine(Builder builder) {
        this.recognizer = Objects.requireNonNull(builder.recognizer, "'recognizer' cannot be null.");
        this.intentModel = Objects.requireNonNull(builder.intentModel, "'intentModel' cannot be null.");
        this.synthesizer = Objects.requireNonNull(builder.synthesizer, "'synthesizer' cannot be null.");
        this.replyFormatter = builder.replyFormatter == null ? DEFAULT_FORMATTER : builder.replyFormatter;
        this.maxTranscriptCharacters = builder.maxTranscriptCharacters;
    }

    @Override
    public String transcribe(BinaryData audio) {
        Objects.requireNonNull(audio, "'audio' cannot be null.");
        String raw = recognizer.transcribe(audio);
        String transcript = raw == null ? "" : raw.trim();
        if (transcript.length() > maxTranscriptCharacters) {
            throw LOGGER.logExceptionAsError(new IllegalStateException("Local transcript exceeded its size limit."));
        }
        return transcript;
    }

    @Override
    public ToolCall selectTool(String transcript, List<VoiceAgentFunctionTool> tools) {
        return selectTool(transcript, tools, HandoffContext.empty());
    }

    @Override
    public ToolCall selectTool(String transcript, List<VoiceAgentFunctionTool> tools, String handoffContext) {
        HandoffContext context = (handoffContext == null || handoffContext.trim().isEmpty())
            ? HandoffContext.empty()
            : new HandoffContext(null, null, Collections.<String>emptyList(), Collections.<String>emptyList(),
                handoffContext);
        return selectTool(transcript, tools, context);
    }

    @Override
    public ToolCall selectTool(String transcript, List<VoiceAgentFunctionTool> tools, HandoffContext handoff) {
        Objects.requireNonNull(transcript, "'transcript' cannot be null.");
        Objects.requireNonNull(tools, "'tools' cannot be null.");
        return intentModel.selectTool(transcript, tools, handoff == null ? HandoffContext.empty() : handoff);
    }

    @Override
    public String formatReply(String transcript, String toolName, ToolResult result) {
        String formatted = replyFormatter.formatReply(transcript, toolName, result);
        if (formatted == null || formatted.trim().isEmpty()) {
            return DEFAULT_FORMATTER.formatReply(transcript, toolName, result);
        }
        return formatted;
    }

    @Override
    public BinaryData synthesize(String text) {
        Objects.requireNonNull(text, "'text' cannot be null.");
        BinaryData audio
            = Objects.requireNonNull(synthesizer.synthesize(text), "Local speech synthesizer returned no audio.");
        byte[] pcm = audio.toBytes();
        if (pcm.length == 0 || pcm.length % HybridAudioUtils.PCM_FRAME_BYTES != 0) {
            throw LOGGER.logExceptionAsError(
                new IllegalStateException("Local speech synthesizer returned invalid PCM16 audio."));
        }
        return audio;
    }

    @Override
    public void close() {
        RuntimeException failure = null;
        failure = closeQuietly(recognizer, failure);
        failure = closeQuietly(intentModel, failure);
        failure = closeQuietly(synthesizer, failure);
        if (failure != null) {
            throw LOGGER.logExceptionAsError(failure);
        }
    }

    private static RuntimeException closeQuietly(AutoCloseable resource, RuntimeException existing) {
        try {
            resource.close();
            return existing;
        } catch (Exception error) {
            RuntimeException wrapped = error instanceof RuntimeException
                ? (RuntimeException) error
                : new IllegalStateException("Failed to close offline voice component.", error);
            if (existing == null) {
                return wrapped;
            }
            existing.addSuppressed(wrapped);
            return existing;
        }
    }

    /** Fluent builder for {@link CascadedOfflineEngine}. */
    public static final class Builder {
        private LocalSpeechRecognizer recognizer;
        private LocalIntentModel intentModel;
        private LocalSpeechSynthesizer synthesizer;
        private LocalReplyFormatter replyFormatter;
        private int maxTranscriptCharacters = DEFAULT_MAX_TRANSCRIPT_CHARS;

        /** Creates a builder. */
        public Builder() {
        }

        /**
         * Configures the local speech recognizer.
         *
         * @param recognizer Speech-to-text implementation.
         * @return This builder.
         */
        public Builder recognizer(LocalSpeechRecognizer recognizer) {
            this.recognizer = Objects.requireNonNull(recognizer, "'recognizer' cannot be null.");
            return this;
        }

        /**
         * Configures the local intent or small language model.
         *
         * @param intentModel Intent / tool-selection implementation.
         * @return This builder.
         */
        public Builder intentModel(LocalIntentModel intentModel) {
            this.intentModel = Objects.requireNonNull(intentModel, "'intentModel' cannot be null.");
            return this;
        }

        /**
         * Configures the local speech synthesizer.
         *
         * @param synthesizer Text-to-speech implementation.
         * @return This builder.
         */
        public Builder synthesizer(LocalSpeechSynthesizer synthesizer) {
            this.synthesizer = Objects.requireNonNull(synthesizer, "'synthesizer' cannot be null.");
            return this;
        }

        /**
         * Configures an optional localized reply formatter.
         *
         * @param replyFormatter Reply formatter, or {@code null} for the default formatter.
         * @return This builder.
         */
        public Builder replyFormatter(LocalReplyFormatter replyFormatter) {
            this.replyFormatter = replyFormatter;
            return this;
        }

        /**
         * Sets the maximum accepted transcript length in characters.
         *
         * @param maxTranscriptCharacters Positive character limit (default 2000).
         * @return This builder.
         * @throws IllegalArgumentException If {@code maxTranscriptCharacters} is not positive.
         */
        public Builder maxTranscriptCharacters(int maxTranscriptCharacters) {
            if (maxTranscriptCharacters <= 0) {
                throw LOGGER
                    .logExceptionAsError(new IllegalArgumentException("'maxTranscriptCharacters' must be positive."));
            }
            this.maxTranscriptCharacters = maxTranscriptCharacters;
            return this;
        }

        /**
         * Builds the {@link CascadedOfflineEngine}.
         *
         * @return Configured {@link CascadedOfflineEngine}.
         */
        public CascadedOfflineEngine build() {
            return new CascadedOfflineEngine(this);
        }
    }
}
