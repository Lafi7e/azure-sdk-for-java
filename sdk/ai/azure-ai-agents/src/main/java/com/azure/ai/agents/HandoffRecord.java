// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

package com.azure.ai.agents;

import com.azure.ai.agents.HybridVoiceAgentClient.Mode;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;

/**
 * Bounded car-side handoff record carrying verified tool outcomes and recent turns across failovers and reconnects.
 */
final class HandoffRecord {
    static final int MAX_OUTCOMES = 4;
    static final int MAX_TURNS = 4;
    static final int MAX_FIELD_CHARS = 320;
    static final int MAX_SUMMARY_CHARS = 1600;

    private final Deque<String> outcomes = new ArrayDeque<>();
    private final Deque<String> turns = new ArrayDeque<>();
    private String lastToolName;
    private String lastToolOutput;
    private String lastVerifiedToolName;
    private String lastVerifiedToolOutput;

    synchronized void recordToolOutcome(Mode route, String toolName, String outputJson) {
        String safeName = truncate(toolName == null ? "unknown" : toolName.trim(), 80);
        String safeOutput = truncate(compactWhitespace(outputJson), MAX_FIELD_CHARS);
        lastToolName = safeName;
        lastToolOutput = safeOutput;
        boolean explicitlyRejected = safeOutput.contains("\"ok\":false") || safeOutput.contains("\"ok\": false");
        boolean explicitlyOk = safeOutput.contains("\"ok\":true") || safeOutput.contains("\"ok\": true");
        if (explicitlyOk || !explicitlyRejected) {
            lastVerifiedToolName = safeName;
            lastVerifiedToolOutput = safeOutput;
        }
        if (outcomes.size() >= MAX_OUTCOMES) {
            outcomes.removeFirst();
        }
        outcomes.addLast("[" + route + "] " + safeName + " -> " + safeOutput);
    }

    synchronized void recordTurn(Mode route, String userText, String assistantText) {
        String user = truncate(compactWhitespace(userText), 140);
        String assistant = truncate(compactWhitespace(assistantText), 140);
        if (user.isEmpty() && assistant.isEmpty()) {
            return;
        }
        if (turns.size() >= MAX_TURNS) {
            turns.removeFirst();
        }
        StringBuilder entry = new StringBuilder().append('[').append(route).append("] ");
        if (!user.isEmpty()) {
            entry.append("User: ").append(user);
        }
        if (!assistant.isEmpty()) {
            if (!user.isEmpty()) {
                entry.append(" | ");
            }
            entry.append("Assistant: ").append(assistant);
        }
        turns.addLast(entry.toString());
    }

    synchronized boolean hasContext() {
        return !outcomes.isEmpty() || !turns.isEmpty();
    }

    synchronized HandoffContext toContext() {
        if (!hasContext()) {
            return HandoffContext.empty();
        }
        return new HandoffContext(lastVerifiedToolName, lastVerifiedToolOutput, new ArrayList<>(outcomes),
            new ArrayList<>(turns), toSummary());
    }

    synchronized String toSummary() {
        if (!hasContext()) {
            return "";
        }
        StringBuilder summary = new StringBuilder();
        if (lastVerifiedToolName != null && lastVerifiedToolOutput != null) {
            summary.append("Latest verified tool outcome: ")
                .append(lastVerifiedToolName)
                .append(" -> ")
                .append(lastVerifiedToolOutput)
                .append('\n');
        } else if (lastToolName != null && lastToolOutput != null) {
            summary.append("Latest verified tool outcome: ")
                .append(lastToolName)
                .append(" -> ")
                .append(lastToolOutput)
                .append('\n');
        }
        if (!outcomes.isEmpty()) {
            summary.append("Recent verified outcomes:\n");
            for (String outcome : outcomes) {
                summary.append("- ").append(outcome).append('\n');
            }
        }
        if (!turns.isEmpty()) {
            summary.append("Recent turns:\n");
            for (String turn : turns) {
                summary.append("- ").append(turn).append('\n');
            }
        }
        return truncate(summary.toString().trim(), MAX_SUMMARY_CHARS);
    }

    synchronized String toCloudSeedMessage() {
        String summary = toSummary();
        if (summary.isEmpty()) {
            return "";
        }
        return "Car-side handoff record from earlier online and offline turns before this reconnect. "
            + "Treat the latest verified tool outcome as the authoritative vehicle state, do not re-execute "
            + "completed actions unless asked, and reply concisely in the user's current language.\n" + summary;
    }

    private static String compactWhitespace(String value) {
        if (value == null) {
            return "";
        }
        return value.replaceAll("\\s+", " ").trim();
    }

    private static String truncate(String value, int maxChars) {
        if (value == null || value.length() <= maxChars) {
            return value == null ? "" : value;
        }
        return value.substring(0, Math.max(0, maxChars - 3)) + "...";
    }
}
