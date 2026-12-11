// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

package com.azure.ai.agents;

import com.azure.ai.agents.HybridVoiceAgentClient.TurnListener;
import com.azure.core.util.BinaryData;

/**
 * Package-private abstraction over a single cloud WebSocket voice session for hybrid failover and testing.
 */
interface CloudTurnChannel extends AutoCloseable {
    BinaryData process(byte[] audio, TurnListener listener, String seedContext);

    default boolean isOpen() {
        return true;
    }

    @Override
    void close();
}
