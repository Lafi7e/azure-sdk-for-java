// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

package com.azure.ai.agents;

import com.azure.ai.agents.HybridVoiceAgentClient.ToolResult;

/**
 * Formats a verified offline tool outcome into spoken reply text before local synthesis.
 */
@FunctionalInterface
public interface LocalReplyFormatter {
    /**
     * Builds spoken reply text derived from the verified tool outcome.
     *
     * @param transcript Recognized user transcript for the current turn.
     * @param toolName Executed tool name, or {@code null} when no tool matched.
     * @param result Verified tool outcome, or {@code null} when the request is unsupported offline.
     * @return Spoken reply text for local TTS synthesis.
     */
    String formatReply(String transcript, String toolName, ToolResult result);
}
