// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

package com.azure.ai.agents.hybrid.android;

/**
 * Controls when local offline speech and intent models are loaded during {@link AndroidHybridVoiceAgent} startup.
 */
public enum WarmupPolicy {
    /**
     * Loads and initializes offline models before {@link AndroidHybridVoiceAgent.Builder#buildAsync()} completes,
     * ensuring immediate failover readiness on the first voice turn.
     */
    EAGER,

    /**
     * Completes {@link AndroidHybridVoiceAgent.Builder#buildAsync()} immediately and loads offline models on a
     * background worker thread. Opening an {@code OFFLINE} or {@code HYBRID} session awaits warmup completion.
     */
    BACKGROUND
}

