// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

package com.azure.ai.agents;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Immutable snapshot of the bounded car-side handoff state carried across offline failovers and cloud reconnects.
 */
public final class HandoffContext {
    private static final HandoffContext EMPTY
        = new HandoffContext(null, null, Collections.<String>emptyList(), Collections.<String>emptyList(), "");

    private final String latestVerifiedToolName;
    private final String latestVerifiedToolOutput;
    private final List<String> recentOutcomes;
    private final List<String> recentTurns;
    private final String summary;

    HandoffContext(String latestVerifiedToolName, String latestVerifiedToolOutput, List<String> recentOutcomes,
        List<String> recentTurns, String summary) {
        this.latestVerifiedToolName = latestVerifiedToolName;
        this.latestVerifiedToolOutput = latestVerifiedToolOutput;
        this.recentOutcomes = Collections.unmodifiableList(new ArrayList<>(recentOutcomes));
        this.recentTurns = Collections.unmodifiableList(new ArrayList<>(recentTurns));
        this.summary = summary == null ? "" : summary;
    }

    /**
     * Returns an empty handoff context with no recorded outcomes or turns.
     *
     * @return An empty {@link HandoffContext}.
     */
    public static HandoffContext empty() {
        return EMPTY;
    }

    /**
     * Indicates whether any verified outcomes or turns have been recorded.
     *
     * @return {@code true} if handoff context is present.
     */
    public boolean hasContext() {
        return !summary.isEmpty() || !recentOutcomes.isEmpty() || !recentTurns.isEmpty();
    }

    /**
     * Gets the name of the latest verified successful tool call, or {@code null} if none succeeded yet.
     *
     * @return Latest verified tool name, or {@code null}.
     */
    public String getLatestVerifiedToolName() {
        return latestVerifiedToolName;
    }

    /**
     * Gets the JSON output of the latest verified successful tool call, or {@code null} if none succeeded yet.
     *
     * @return Latest verified tool output JSON, or {@code null}.
     */
    public String getLatestVerifiedToolOutput() {
        return latestVerifiedToolOutput;
    }

    /**
     * Gets the bounded list of recent tool outcomes in chronological order.
     *
     * @return Unmodifiable list of recent tool outcome entries.
     */
    public List<String> getRecentOutcomes() {
        return recentOutcomes;
    }

    /**
     * Gets the bounded list of recent turn summaries in chronological order.
     *
     * @return Unmodifiable list of recent turn entries.
     */
    public List<String> getRecentTurns() {
        return recentTurns;
    }

    /**
     * Gets the bounded formatted summary text suitable for prompt context or diagnostics.
     *
     * @return Bounded summary string, or empty string when no context is recorded.
     */
    public String getSummary() {
        return summary;
    }
}
