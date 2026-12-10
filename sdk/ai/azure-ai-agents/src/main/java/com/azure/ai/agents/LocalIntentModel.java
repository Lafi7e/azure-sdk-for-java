// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

package com.azure.ai.agents;

import com.azure.ai.agents.HybridVoiceAgentClient.ToolCall;
import com.azure.ai.agents.models.VoiceAgentFunctionTool;

import java.util.List;

/**
 * Pluggable on-device intent or small language model for {@link CascadedOfflineEngine}.
 */
public interface LocalIntentModel extends AutoCloseable {
    /**
     * Selects at most one registered tool call for the user's latest transcript.
     *
     * @param transcript Finalized user transcript.
     * @param tools Registered tool definitions shared with the online voice agent.
     * @param handoff Structured bounded car-side handoff context from earlier turns.
     * @return The proposed {@link ToolCall}, or {@code null} when the request is unsupported offline.
     */
    ToolCall selectTool(String transcript, List<VoiceAgentFunctionTool> tools, HandoffContext handoff);

    /** Releases any native or runtime resources held by this intent model. */
    @Override
    default void close() {
    }
}
