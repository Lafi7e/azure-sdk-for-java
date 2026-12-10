// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

package com.azure.ai.agents.hybrid.android;

import android.content.Context;
import android.net.ConnectivityManager;
import android.net.Network;
import android.net.NetworkCapabilities;
import com.azure.ai.agents.HybridVoiceAgentSession;

import java.time.Duration;
import java.util.Collections;
import java.util.Objects;
import java.util.Set;
import java.util.WeakHashMap;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.ScheduledFuture;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Monitors Android validated internet connectivity via {@link ConnectivityManager} and automatically updates
 * attached {@link HybridVoiceAgentSession} instances with debounced disconnect handling and immediate recovery.
 */
public final class AndroidConnectivityMonitor implements AutoCloseable {
    private static final Duration DEFAULT_LOSS_DEBOUNCE = Duration.ofMillis(1500);

    private final ConnectivityManager connectivityManager;
    private final long lossDebounceMillis;
    private final ScheduledExecutorService scheduler;
    private final Object stateLock = new Object();
    private final Set<HybridVoiceAgentSession> sessions
        = Collections.newSetFromMap(new WeakHashMap<HybridVoiceAgentSession, Boolean>());
    private final AtomicBoolean closed = new AtomicBoolean();
    private final ConnectivityManager.NetworkCallback networkCallback;

    private volatile boolean online;
    private ScheduledFuture<?> pendingOfflineTask;

    /**
     * Creates and registers a connectivity monitor using the default 1.5-second loss debounce.
     *
     * @param context Android context (only {@code getApplicationContext()} is retained).
     */
    public AndroidConnectivityMonitor(Context context) {
        this(context, DEFAULT_LOSS_DEBOUNCE);
    }

    /**
     * Creates and registers a connectivity monitor with a custom loss debounce window.
     *
     * @param context Android context (only {@code getApplicationContext()} is retained).
     * @param lossDebounce Non-negative delay before propagating connectivity loss to sessions.
     * @throws IllegalArgumentException If {@code lossDebounce} is negative.
     * @throws IllegalStateException If {@link ConnectivityManager} is unavailable.
     */
    public AndroidConnectivityMonitor(Context context, Duration lossDebounce) {
        Context appContext = Objects.requireNonNull(context, "'context' cannot be null.").getApplicationContext();
        Objects.requireNonNull(lossDebounce, "'lossDebounce' cannot be null.");
        if (lossDebounce.isNegative()) {
            throw new IllegalArgumentException("'lossDebounce' cannot be negative.");
        }
        ConnectivityManager manager = (ConnectivityManager) appContext.getSystemService(Context.CONNECTIVITY_SERVICE);
        if (manager == null) {
            throw new IllegalStateException("Android ConnectivityManager service is unavailable.");
        }
        this.connectivityManager = manager;
        this.lossDebounceMillis = lossDebounce.toMillis();
        this.scheduler = Executors.newSingleThreadScheduledExecutor(runnable -> {
            Thread thread = new Thread(runnable, "azure-hybrid-voice-connectivity");
            thread.setDaemon(true);
            return thread;
        });
        this.online = checkActiveNetworkValidated();
        this.networkCallback = new ConnectivityManager.NetworkCallback() {
            @Override
            public void onAvailable(Network network) {
                evaluateConnectivity();
            }

            @Override
            public void onCapabilitiesChanged(Network network, NetworkCapabilities networkCapabilities) {
                evaluateConnectivity();
            }

            @Override
            public void onLost(Network network) {
                evaluateConnectivity();
            }
        };
        this.connectivityManager.registerDefaultNetworkCallback(this.networkCallback);
    }

    /**
     * Returns the current debounced connectivity status.
     *
     * @return {@code true} when validated internet connectivity is available.
     */
    public boolean isOnline() {
        return online;
    }

    /**
     * Attaches a session so future connectivity changes automatically invoke
     * {@link HybridVoiceAgentSession#setNetworkAvailable(boolean)}. Also applies the current state immediately.
     *
     * @param session Hybrid session to monitor.
     */
    public void attachSession(HybridVoiceAgentSession session) {
        Objects.requireNonNull(session, "'session' cannot be null.");
        boolean current;
        synchronized (stateLock) {
            if (closed.get()) {
                return;
            }
            sessions.add(session);
            current = online;
        }
        session.setNetworkAvailable(current);
    }

    /**
     * Detaches a previously attached session.
     *
     * @param session Hybrid session to stop updating.
     */
    public void detachSession(HybridVoiceAgentSession session) {
        if (session == null) {
            return;
        }
        synchronized (stateLock) {
            sessions.remove(session);
        }
    }

    private void evaluateConnectivity() {
        if (closed.get()) {
            return;
        }
        boolean validatedNow = checkActiveNetworkValidated();
        if (validatedNow) {
            handleOnlineRestored();
        } else {
            scheduleOfflineTransition();
        }
    }

    private void handleOnlineRestored() {
        boolean shouldNotify;
        synchronized (stateLock) {
            cancelPendingOfflineLocked();
            shouldNotify = !online;
            online = true;
        }
        if (shouldNotify) {
            broadcastConnectivity(true);
        }
    }

    private void scheduleOfflineTransition() {
        boolean notifyImmediately = false;
        synchronized (stateLock) {
            if (!online || closed.get()) {
                return;
            }
            if (lossDebounceMillis == 0L) {
                online = false;
                notifyImmediately = true;
            } else if (pendingOfflineTask == null || pendingOfflineTask.isDone()) {
                pendingOfflineTask = scheduler.schedule(this::confirmOfflineTransition, lossDebounceMillis,
                    TimeUnit.MILLISECONDS);
            }
        }
        if (notifyImmediately) {
            broadcastConnectivity(false);
        }
    }

    private void confirmOfflineTransition() {
        if (closed.get()) {
            return;
        }
        boolean stillOffline = !checkActiveNetworkValidated();
        boolean shouldNotify = false;
        synchronized (stateLock) {
            pendingOfflineTask = null;
            if (stillOffline && online) {
                online = false;
                shouldNotify = true;
            }
        }
        if (shouldNotify) {
            broadcastConnectivity(false);
        }
    }

    private void broadcastConnectivity(boolean available) {
        HybridVoiceAgentSession[] snapshot;
        synchronized (stateLock) {
            snapshot = sessions.toArray(new HybridVoiceAgentSession[0]);
        }
        for (HybridVoiceAgentSession session : snapshot) {
            if (session != null) {
                session.setNetworkAvailable(available);
            }
        }
    }

    private boolean checkActiveNetworkValidated() {
        Network active = connectivityManager.getActiveNetwork();
        if (active == null) {
            return false;
        }
        NetworkCapabilities caps = connectivityManager.getNetworkCapabilities(active);
        return caps != null
            && caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
            && caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_VALIDATED);
    }

    private void cancelPendingOfflineLocked() {
        if (pendingOfflineTask != null) {
            pendingOfflineTask.cancel(false);
            pendingOfflineTask = null;
        }
    }

    /** Unregisters the Android network callback and shuts down the debounce scheduler. */
    @Override
    public void close() {
        if (!closed.compareAndSet(false, true)) {
            return;
        }
        synchronized (stateLock) {
            cancelPendingOfflineLocked();
            sessions.clear();
        }
        try {
            connectivityManager.unregisterNetworkCallback(networkCallback);
        } catch (RuntimeException ignored) {
            // Callback may already be unregistered during process teardown.
        }
        scheduler.shutdownNow();
    }
}

