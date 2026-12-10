// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

package com.azure.ai.agents.hybrid.android;

import android.content.Context;
import com.azure.ai.agents.CascadedOfflineEngine;
import com.azure.ai.agents.HybridVoiceAgentClient;
import com.azure.ai.agents.HybridVoiceAgentClient.Mode;
import com.azure.ai.agents.HybridVoiceAgentClient.OfflineEngine;
import com.azure.ai.agents.HybridVoiceAgentClient.ToolResult;
import com.azure.ai.agents.HybridVoiceAgentSession;
import com.azure.ai.agents.LocalIntentModel;
import com.azure.ai.agents.LocalModelManifest;
import com.azure.ai.agents.LocalReplyFormatter;
import com.azure.ai.agents.LocalVoiceActivityDetector;
import com.azure.ai.agents.OpenAiCompatibleLocalIntentModel;
import com.azure.ai.agents.VoiceAgentsWebSocketClient;
import com.azure.ai.agents.models.VoiceAgentFunctionTool;
import com.azure.core.util.BinaryData;

import java.io.File;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.Executor;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.Function;
import java.util.function.Supplier;

/**
 * Android-first facade over {@link HybridVoiceAgentClient} that handles {@code ApplicationContext} safety,
 * off-UI-thread offline model warmup, manifest-driven Embedded Speech setup, and debounced
 * {@link AndroidConnectivityMonitor} integration.
 */
public final class AndroidHybridVoiceAgent implements AutoCloseable {
    private static final Duration DEFAULT_CONNECTIVITY_DEBOUNCE = Duration.ofMillis(1500);

    private final CompletableFuture<HybridVoiceAgentClient> clientFuture;
    private final AndroidConnectivityMonitor connectivityMonitor;
    private final ExecutorService ownedExecutor;
    private final AtomicBoolean closed = new AtomicBoolean();

    private AndroidHybridVoiceAgent(CompletableFuture<HybridVoiceAgentClient> clientFuture,
        AndroidConnectivityMonitor connectivityMonitor, ExecutorService ownedExecutor) {
        this.clientFuture = clientFuture;
        this.connectivityMonitor = connectivityMonitor;
        this.ownedExecutor = ownedExecutor;
    }

    /**
     * Indicates whether the underlying {@link HybridVoiceAgentClient} (including any local offline engine warmup)
     * has finished initializing without error.
     *
     * @return {@code true} when initialization is complete and succeeded.
     */
    public boolean isOfflineReady() {
        return clientFuture.isDone() && !clientFuture.isCompletedExceptionally();
    }

    /**
     * Returns whether validated internet connectivity is currently reported available by the monitor.
     * When connectivity monitoring is disabled, returns {@code true}.
     *
     * @return {@code true} if online.
     */
    public boolean isNetworkAvailable() {
        return connectivityMonitor == null || connectivityMonitor.isOnline();
    }

    /**
     * Returns the initialized pure-Java {@link HybridVoiceAgentClient}, waiting for background warmup if needed.
     * Call off the Android main thread if {@link WarmupPolicy#BACKGROUND} was selected.
     *
     * @return Initialized {@link HybridVoiceAgentClient}.
     */
    public HybridVoiceAgentClient getClient() {
        ensureOpen();
        return unwrap(clientFuture.join());
    }

    /**
     * Opens a hybrid, online, or offline voice session. When connectivity monitoring is enabled, {@link Mode#HYBRID}
     * sessions are automatically subscribed to debounced network status updates.
     *
     * @param mode Selected engine strategy.
     * @return An open {@link HybridVoiceAgentSession} that the caller must close.
     */
    public HybridVoiceAgentSession openSession(Mode mode) {
        Objects.requireNonNull(mode, "'mode' cannot be null.");
        ensureOpen();
        HybridVoiceAgentSession session = getClient().openSession(mode);
        if (mode == Mode.HYBRID && connectivityMonitor != null) {
            connectivityMonitor.attachSession(session);
        }
        return session;
    }

    /**
     * Stops Android connectivity monitoring, closes the underlying {@link HybridVoiceAgentClient} and its offline
     * engines, and releases any internally created warmup thread pool.
     */
    @Override
    public void close() {
        if (!closed.compareAndSet(false, true)) {
            return;
        }
        if (connectivityMonitor != null) {
            connectivityMonitor.close();
        }
        clientFuture.whenComplete((client, error) -> {
            if (client != null) {
                try {
                    client.close();
                } catch (RuntimeException ignored) {
                    // Best-effort native cleanup on shutdown.
                }
            }
            if (ownedExecutor != null) {
                ownedExecutor.shutdown();
            }
        });
    }

    private void ensureOpen() {
        if (closed.get()) {
            throw new IllegalStateException("AndroidHybridVoiceAgent is closed.");
        }
    }

    private static HybridVoiceAgentClient unwrap(HybridVoiceAgentClient client) {
        return Objects.requireNonNull(client, "HybridVoiceAgentClient failed to initialize.");
    }

    /** Fluent builder for {@link AndroidHybridVoiceAgent}. */
    public static final class Builder {
        private final Context appContext;
        private VoiceAgentsWebSocketClient onlineClient;
        private String onlineAgentName;
        private OfflineEngine customOfflineEngine;
        private File offlineModelsDirectory;
        private ModelKeyProvider modelKeyProvider = ModelKeyProvider.NONE;
        private LocalIntentModel explicitIntentModel;
        private Function<LocalModelManifest, LocalIntentModel> intentModelFactory;
        private LocalReplyFormatter replyFormatter;
        private Function<String, String> ttsLocaleSelector;
        private LocalVoiceActivityDetector sharedVad;
        private Supplier<LocalVoiceActivityDetector> vadFactory;
        private final List<RegisteredTool> tools = new ArrayList<>();
        private boolean monitorConnectivity = true;
        private Duration connectivityDebounce = DEFAULT_CONNECTIVITY_DEBOUNCE;
        private WarmupPolicy warmupPolicy = WarmupPolicy.EAGER;
        private Executor warmupExecutor;

        /**
         * Creates a builder bound to the application context.
         *
         * @param context Any Android {@link Context}; only {@code getApplicationContext()} is retained.
         */
        public Builder(Context context) {
            Context nonNull = Objects.requireNonNull(context, "'context' cannot be null.");
            Context application = nonNull.getApplicationContext();
            this.appContext = application != null ? application : nonNull;
        }

        /**
         * Configures the cloud Foundry Voice Agent used when online.
         *
         * @param client Existing {@link VoiceAgentsWebSocketClient}.
         * @param agentName Provisioned Foundry voice agent name.
         * @return This builder.
         */
        public Builder online(VoiceAgentsWebSocketClient client, String agentName) {
            this.onlineClient = Objects.requireNonNull(client, "'client' cannot be null.");
            this.onlineAgentName = Objects.requireNonNull(agentName, "'agentName' cannot be null.");
            return this;
        }

        /**
         * Configures a custom {@link OfflineEngine} implementation directly (for custom NPU/ONNX/OEM pipelines).
         * Clears any directory-based model configuration.
         *
         * @param engine Custom {@link OfflineEngine}.
         * @return This builder.
         */
        public Builder offline(OfflineEngine engine) {
            this.customOfflineEngine = Objects.requireNonNull(engine, "'engine' cannot be null.");
            this.offlineModelsDirectory = null;
            return this;
        }

        /**
         * Configures manifest-driven offline Embedded Speech models from a local directory containing
         * {@code models.json} (unencrypted models).
         *
         * @param modelsDirectory Directory containing {@code models.json} and model subdirectories.
         * @return This builder.
         */
        public Builder offlineModelsFromDirectory(File modelsDirectory) {
            return offlineModelsFromDirectory(modelsDirectory, ModelKeyProvider.NONE);
        }

        /**
         * Configures manifest-driven offline Embedded Speech models from a local directory containing
         * {@code models.json} with a custom decryption key provider.
         *
         * @param modelsDirectory Directory containing {@code models.json} and model subdirectories.
         * @param keyProvider Provider returning decryption keys for encrypted models.
         * @return This builder.
         */
        public Builder offlineModelsFromDirectory(File modelsDirectory, ModelKeyProvider keyProvider) {
            this.offlineModelsDirectory = Objects.requireNonNull(modelsDirectory, "'modelsDirectory' cannot be null.");
            this.modelKeyProvider = keyProvider == null ? ModelKeyProvider.NONE : keyProvider;
            this.customOfflineEngine = null;
            return this;
        }

        /**
         * Supplies a pre-built {@link LocalIntentModel} when using {@link #offlineModelsFromDirectory(File, ModelKeyProvider)}.
         *
         * @param intentModel On-device intent or small language model.
         * @return This builder.
         */
        public Builder intentModel(LocalIntentModel intentModel) {
            this.explicitIntentModel = Objects.requireNonNull(intentModel, "'intentModel' cannot be null.");
            this.intentModelFactory = null;
            return this;
        }

        /**
         * Supplies a factory creating a {@link LocalIntentModel} from the parsed {@link LocalModelManifest} on the
         * background warmup thread.
         *
         * @param factory Factory receiving the loaded {@link LocalModelManifest}.
         * @return This builder.
         */
        public Builder intentModelFactory(Function<LocalModelManifest, LocalIntentModel> factory) {
            this.intentModelFactory = Objects.requireNonNull(factory, "'factory' cannot be null.");
            this.explicitIntentModel = null;
            return this;
        }

        /**
         * Configures an optional localized reply formatter for manifest-driven {@link CascadedOfflineEngine}.
         *
         * @param replyFormatter Reply formatter.
         * @return This builder.
         */
        public Builder replyFormatter(LocalReplyFormatter replyFormatter) {
            this.replyFormatter = Objects.requireNonNull(replyFormatter, "'replyFormatter' cannot be null.");
            return this;
        }

        /**
         * Configures an optional text-to-locale selector used by {@link AndroidEmbeddedSynthesizer} when multiple
         * locale voices are installed.
         *
         * @param localeSelector Function mapping reply text to a BCP-47 locale or language prefix.
         * @return This builder.
         */
        public Builder localeSelector(Function<String, String> localeSelector) {
            this.ttsLocaleSelector = Objects.requireNonNull(localeSelector, "'localeSelector' cannot be null.");
            return this;
        }

        /**
         * Configures a custom client-side {@link LocalVoiceActivityDetector} (for example a neural VAD or OEM audio
         * DSP adapter) for hands-free streaming audio in {@link HybridVoiceAgentSession#appendAudio}. When omitted,
         * the core SDK provides {@link com.azure.ai.agents.AdaptiveEnergyVoiceActivityDetector} as a built-in default.
         *
         * @param detector Custom voice activity detector instance.
         * @return This builder.
         */
        public Builder voiceActivityDetector(LocalVoiceActivityDetector detector) {
            this.sharedVad = Objects.requireNonNull(detector, "'detector' cannot be null.");
            this.vadFactory = null;
            return this;
        }

        /**
         * Configures a factory creating a fresh {@link LocalVoiceActivityDetector} per opened session. When omitted,
         * the core SDK uses {@link com.azure.ai.agents.AdaptiveEnergyVoiceActivityDetector} by default.
         *
         * @param detectorFactory Factory producing a voice activity detector for each session.
         * @return This builder.
         */
        public Builder voiceActivityDetector(Supplier<LocalVoiceActivityDetector> detectorFactory) {
            this.vadFactory = Objects.requireNonNull(detectorFactory, "'detectorFactory' cannot be null.");
            this.sharedVad = null;
            return this;
        }

        /**
         * Registers a client-side tool once for both online and offline turns.
         *
         * @param tool Tool schema definition.
         * @param handler Local execution handler enforcing vehicle safety policy.
         * @return This builder.
         */
        public Builder registerTool(VoiceAgentFunctionTool tool, Function<BinaryData, ToolResult> handler) {
            Objects.requireNonNull(tool, "'tool' cannot be null.");
            Objects.requireNonNull(handler, "'handler' cannot be null.");
            this.tools.add(new RegisteredTool(tool, handler));
            return this;
        }

        /**
         * Enables automatic Android {@link android.net.ConnectivityManager} monitoring with a custom loss debounce.
         *
         * @param lossDebounce Non-negative delay before propagating connectivity loss.
         * @return This builder.
         */
        public Builder autoMonitorConnectivity(Duration lossDebounce) {
            Objects.requireNonNull(lossDebounce, "'lossDebounce' cannot be null.");
            if (lossDebounce.isNegative()) {
                throw new IllegalArgumentException("'lossDebounce' cannot be negative.");
            }
            this.monitorConnectivity = true;
            this.connectivityDebounce = lossDebounce;
            return this;
        }

        /**
         * Disables automatic Android connectivity monitoring (the app can still call
         * {@link HybridVoiceAgentSession#setNetworkAvailable(boolean)} manually).
         *
         * @return This builder.
         */
        public Builder disableConnectivityMonitor() {
            this.monitorConnectivity = false;
            return this;
        }

        /**
         * Sets the offline warmup policy (defaults to {@link WarmupPolicy#EAGER}).
         *
         * @param policy Warmup policy.
         * @return This builder.
         */
        public Builder offlineWarmup(WarmupPolicy policy) {
            this.warmupPolicy = Objects.requireNonNull(policy, "'policy' cannot be null.");
            return this;
        }

        /**
         * Configures a custom background executor for off-UI-thread model loading.
         *
         * @param executor Executor for warmup work.
         * @return This builder.
         */
        public Builder warmupExecutor(Executor executor) {
            this.warmupExecutor = Objects.requireNonNull(executor, "'executor' cannot be null.");
            return this;
        }

        /**
         * Initializes the agent asynchronously off the Android UI thread.
         *
         * @return Future resolving to the configured {@link AndroidHybridVoiceAgent}.
         * @throws IllegalStateException If neither an online client nor an offline engine/model directory was configured.
         */
        public CompletableFuture<AndroidHybridVoiceAgent> buildAsync() {
            if (onlineClient == null && customOfflineEngine == null && offlineModelsDirectory == null) {
                throw new IllegalStateException(
                    "Configure at least an online client, a custom OfflineEngine, or offlineModelsFromDirectory.");
            }

            ExecutorService ownedExecutor = null;
            Executor executor = this.warmupExecutor;
            if (executor == null) {
                ownedExecutor = Executors.newSingleThreadExecutor(runnable -> {
                    Thread thread = new Thread(runnable, "azure-hybrid-voice-warmup");
                    thread.setDaemon(true);
                    return thread;
                });
                executor = ownedExecutor;
            }

            final AndroidConnectivityMonitor monitor = monitorConnectivity
                ? new AndroidConnectivityMonitor(appContext, connectivityDebounce)
                : null;
            final List<RegisteredTool> toolsCopy = new ArrayList<>(tools);
            final VoiceAgentsWebSocketClient onlineRef = onlineClient;
            final String agentNameRef = onlineAgentName;
            final OfflineEngine customOfflineRef = customOfflineEngine;
            final File modelsDirRef = offlineModelsDirectory;
            final ModelKeyProvider keysRef = modelKeyProvider;
            final LocalIntentModel explicitIntentRef = explicitIntentModel;
            final Function<LocalModelManifest, LocalIntentModel> intentFactoryRef = intentModelFactory;
            final LocalReplyFormatter formatterRef = replyFormatter;
            final Function<String, String> localeSelectorRef = ttsLocaleSelector;
            final LocalVoiceActivityDetector sharedVadRef = sharedVad;
            final Supplier<LocalVoiceActivityDetector> vadFactoryRef = vadFactory;
            final ExecutorService ownedRef = ownedExecutor;

            CompletableFuture<HybridVoiceAgentClient> clientFuture = CompletableFuture.supplyAsync(() -> {
                HybridVoiceAgentClient.Builder clientBuilder = new HybridVoiceAgentClient.Builder();
                if (onlineRef != null) {
                    clientBuilder.online(onlineRef, agentNameRef);
                }
                if (customOfflineRef != null) {
                    clientBuilder.offline(customOfflineRef);
                } else if (modelsDirRef != null) {
                    OfflineEngine engine = buildManifestOfflineEngine(modelsDirRef, keysRef, explicitIntentRef,
                        intentFactoryRef, formatterRef, localeSelectorRef);
                    clientBuilder.offline(engine);
                }
                if (sharedVadRef != null) {
                    clientBuilder.voiceActivityDetector(sharedVadRef);
                } else if (vadFactoryRef != null) {
                    clientBuilder.voiceActivityDetector(vadFactoryRef);
                }
                for (RegisteredTool tool : toolsCopy) {
                    clientBuilder.registerTool(tool.definition, tool.handler);
                }
                return clientBuilder.buildClient();
            }, executor);

            AndroidHybridVoiceAgent agent = new AndroidHybridVoiceAgent(clientFuture, monitor, ownedRef);
            if (warmupPolicy == WarmupPolicy.BACKGROUND) {
                return CompletableFuture.completedFuture(agent);
            }
            return clientFuture.handle((client, error) -> {
                if (error != null) {
                    agent.close();
                    if (error instanceof CompletionException && error.getCause() instanceof RuntimeException) {
                        throw (RuntimeException) error.getCause();
                    }
                    if (error instanceof RuntimeException) {
                        throw (RuntimeException) error;
                    }
                    throw new CompletionException(error);
                }
                return agent;
            });
        }

        private static OfflineEngine buildManifestOfflineEngine(File modelsDirectory, ModelKeyProvider keyProvider,
            LocalIntentModel explicitIntent, Function<LocalModelManifest, LocalIntentModel> intentFactory,
            LocalReplyFormatter replyFormatter, Function<String, String> localeSelector) {
            LocalModelManifest manifest = LocalModelManifest.fromDirectory(modelsDirectory);
            AndroidEmbeddedRecognizer recognizer = null;
            LocalIntentModel intentModel = null;
            AndroidEmbeddedSynthesizer synthesizer = null;
            try {
                recognizer = AndroidEmbeddedRecognizer.fromManifest(manifest, keyProvider);
                intentModel = resolveIntentModel(manifest, explicitIntent, intentFactory);
                synthesizer = AndroidEmbeddedSynthesizer.fromManifest(manifest, keyProvider, localeSelector,
                    Duration.ofSeconds(15));
                CascadedOfflineEngine.Builder engineBuilder = new CascadedOfflineEngine.Builder()
                    .recognizer(recognizer)
                    .intentModel(intentModel)
                    .synthesizer(synthesizer);
                if (replyFormatter != null) {
                    engineBuilder.replyFormatter(replyFormatter);
                }
                return engineBuilder.build();
            } catch (RuntimeException error) {
                closeQuietly(synthesizer);
                if (explicitIntent == null) {
                    closeQuietly(intentModel);
                }
                closeQuietly(recognizer);
                throw error;
            }
        }

        private static LocalIntentModel resolveIntentModel(LocalModelManifest manifest,
            LocalIntentModel explicitIntent, Function<LocalModelManifest, LocalIntentModel> intentFactory) {
            if (explicitIntent != null) {
                return explicitIntent;
            }
            if (intentFactory != null) {
                return Objects.requireNonNull(intentFactory.apply(manifest),
                    "intentModelFactory returned null.");
            }
            LocalModelManifest.IntentModelEntry entry = manifest.getIntentModel();
            if (entry != null && entry.getEndpoint() != null && entry.getModel() != null) {
                return new OpenAiCompatibleLocalIntentModel.Builder()
                    .endpoint(entry.getEndpoint())
                    .model(entry.getModel())
                    .build();
            }
            throw new IllegalStateException(
                "No LocalIntentModel configured. Supply .intentModel(...), .intentModelFactory(...), or declare "
                    + "'intent.endpoint' and 'intent.model' in models.json.");
        }

        private static void closeQuietly(AutoCloseable resource) {
            if (resource == null) {
                return;
            }
            try {
                resource.close();
            } catch (Exception ignored) {
                // Suppress cleanup error while propagating the primary failure.
            }
        }
    }

    private static final class RegisteredTool {
        private final VoiceAgentFunctionTool definition;
        private final Function<BinaryData, ToolResult> handler;

        private RegisteredTool(VoiceAgentFunctionTool definition, Function<BinaryData, ToolResult> handler) {
            this.definition = definition;
            this.handler = handler;
        }
    }
}

