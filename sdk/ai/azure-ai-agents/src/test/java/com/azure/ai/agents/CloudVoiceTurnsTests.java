// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

package com.azure.ai.agents;

import com.azure.ai.agents.HybridVoiceAgentClient.TurnListener;
import com.azure.core.credential.AccessToken;
import com.azure.core.util.BinaryData;
import com.azure.core.util.Configuration;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.api.parallel.ResourceLock;
import reactor.core.publisher.Flux;
import reactor.core.publisher.Mono;
import reactor.core.publisher.Sinks;
import reactor.netty.DisposableServer;
import reactor.netty.http.Http11SslContextSpec;
import reactor.netty.http.server.HttpServer;
import reactor.netty.http.server.WebsocketServerSpec;

import javax.net.ssl.KeyManagerFactory;
import javax.net.ssl.SSLContext;
import javax.net.ssl.TrustManagerFactory;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.security.KeyStore;
import java.time.Duration;
import java.time.OffsetDateTime;
import java.util.ArrayList;
import java.util.Base64;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

@ResourceLock("voice-agent-websocket-tls")
@Isolated("Changes the JVM-wide TLS context for localhost WebSocket tests")
class CloudVoiceTurnsTests {
    private static final String TRUST_STORE_PROPERTY = "javax.net.ssl.trustStore";
    private static final String TRUST_STORE_PASSWORD_PROPERTY = "javax.net.ssl.trustStorePassword";
    private static final String TRUST_STORE_TYPE_PROPERTY = "javax.net.ssl.trustStoreType";
    private static final String ORIGINAL_TRUST_STORE = System.getProperty(TRUST_STORE_PROPERTY);
    private static final String ORIGINAL_TRUST_STORE_PASSWORD = System.getProperty(TRUST_STORE_PASSWORD_PROPERTY);
    private static final String ORIGINAL_TRUST_STORE_TYPE = System.getProperty(TRUST_STORE_TYPE_PROPERTY);
    private static final SSLContext ORIGINAL_SSL_CONTEXT = getDefaultSslContext();
    private static final TestCertificate TLS_CERTIFICATE = TestCertificate.create();
    private static final byte[] REPLY_PCM = new byte[] { 11, 22, 33, 44 };

    private DisposableServer server;

    @BeforeAll
    static void installTlsCertificate() {
        TLS_CERTIFICATE.installTrustStore();
    }

    @AfterAll
    static void restoreTlsDefaults() {
        restoreProperty(TRUST_STORE_PROPERTY, ORIGINAL_TRUST_STORE);
        restoreProperty(TRUST_STORE_PASSWORD_PROPERTY, ORIGINAL_TRUST_STORE_PASSWORD);
        restoreProperty(TRUST_STORE_TYPE_PROPERTY, ORIGINAL_TRUST_STORE_TYPE);
        SSLContext.setDefault(ORIGINAL_SSL_CONTEXT);
    }

    @AfterEach
    void stopServer() {
        if (server != null) {
            server.disposeNow();
            server = null;
        }
    }

    @Test
    void serverVadCreateResponseFalseSupportsConsecutiveTurnsWithoutManualCommit() {
        List<String> clientTypes = new CopyOnWriteArrayList<>();
        String sessionUpdated = sessionUpdatedJson("{\"type\":\"server_vad\",\"create_response\":false,"
            + "\"interrupt_response\":false,\"silence_duration_ms\":2000}");
        server = startSimulatedFoundryServer(sessionUpdated, true, 2000, false, true, clientTypes);

        List<String> assistantTranscripts = new ArrayList<>();
        try (VoiceAgentsWebSocketSessionClient ws = openSession();
            CloudVoiceTurns turns = new CloudVoiceTurns(ws, (call, listener) -> null)) {
            TurnListener listener = new TurnListener() {
                @Override
                public void onTranscript(boolean user, String text) {
                    if (!user) {
                        assistantTranscripts.add(text);
                    }
                }
            };
            BinaryData turn1 = turns.process(speechPcm(4800), listener, null);
            BinaryData turn2 = turns.process(speechPcm(4800), listener, null);

            assertArrayEquals(REPLY_PCM, turn1.toBytes());
            assertArrayEquals(REPLY_PCM, turn2.toBytes());
            assertEquals(2, assistantTranscripts.size());
            assertEquals("Reply 1", assistantTranscripts.get(0));
            assertEquals("Reply 2", assistantTranscripts.get(1));
        }
        assertFalse(clientTypes.contains("input_audio_buffer.commit"),
            "Must not send manual commit under active server_vad: " + clientTypes);
        assertEquals(2, countOf(clientTypes, "response.create"));
    }

    @Test
    void serverVadCreateResponseTrueDoesNotSendDuplicateResponseCreate() {
        List<String> clientTypes = new CopyOnWriteArrayList<>();
        String sessionUpdated
            = sessionUpdatedJson("{\"type\":\"server_vad\",\"create_response\":true,\"silence_duration_ms\":500}");
        server = startSimulatedFoundryServer(sessionUpdated, true, 500, true, true, clientTypes);

        List<String> assistantTranscripts = new ArrayList<>();
        try (VoiceAgentsWebSocketSessionClient ws = openSession();
            CloudVoiceTurns turns = new CloudVoiceTurns(ws, (call, listener) -> null)) {
            TurnListener listener = new TurnListener() {
                @Override
                public void onTranscript(boolean user, String text) {
                    if (!user) {
                        assistantTranscripts.add(text);
                    }
                }
            };
            assertArrayEquals(REPLY_PCM, turns.process(speechPcm(4800), listener, null).toBytes());
            assertArrayEquals(REPLY_PCM, turns.process(speechPcm(4800), listener, null).toBytes());
            assertEquals(2, assistantTranscripts.size());
        }
        assertFalse(clientTypes.contains("input_audio_buffer.commit"));
        assertEquals(0, countOf(clientTypes, "response.create"),
            "Must not send manual response.create when server_vad create_response=true");
    }

    @Test
    void manualTurnDetectionNullUsesExplicitCommitForConsecutiveTurns() {
        List<String> clientTypes = new CopyOnWriteArrayList<>();
        String sessionUpdated = sessionUpdatedJson("null");
        server = startSimulatedFoundryServer(sessionUpdated, false, 0, false, false, clientTypes);

        try (VoiceAgentsWebSocketSessionClient ws = openSession();
            CloudVoiceTurns turns = new CloudVoiceTurns(ws, (call, listener) -> null)) {
            TurnListener noop = new TurnListener() {
            };
            assertArrayEquals(REPLY_PCM, turns.process(speechPcm(4800), noop, null).toBytes());
            assertArrayEquals(REPLY_PCM, turns.process(speechPcm(4800), noop, null).toBytes());
        }
        assertEquals(2, countOf(clientTypes, "input_audio_buffer.append"),
            "Manual turn_detection=null should not append extra silence chunks");
        assertEquals(2, countOf(clientTypes, "input_audio_buffer.commit"));
        assertEquals(2, countOf(clientTypes, "response.create"));
    }

    @Test
    void serverVadQuietAudioFallsBackToManualCommitWhenNoSpeechStarted() {
        List<String> clientTypes = new CopyOnWriteArrayList<>();
        String sessionUpdated
            = sessionUpdatedJson("{\"type\":\"server_vad\",\"create_response\":false,\"silence_duration_ms\":500}");
        // detectSpeech=false simulates quiet speech that never triggers AOAI server_vad speech_started.
        server = startSimulatedFoundryServer(sessionUpdated, true, 500, false, false, clientTypes);

        try (VoiceAgentsWebSocketSessionClient ws = openSession();
            CloudVoiceTurns turns
                = new CloudVoiceTurns(ws, (call, listener) -> null, Duration.ofMillis(100), Duration.ofMillis(250))) {
            TurnListener noop = new TurnListener() {
            };
            assertArrayEquals(REPLY_PCM, turns.process(new byte[4800], noop, null).toBytes());
        }
        assertEquals(1, countOf(clientTypes, "input_audio_buffer.commit"));
        assertEquals(1, countOf(clientTypes, "response.create"));
    }

    private VoiceAgentsWebSocketSessionClient openSession() {
        AgentsClientBuilder builder
            = new AgentsClientBuilder().endpoint("https://localhost:" + server.port() + "/api/projects/project/")
                .credential(request -> Mono.just(new AccessToken("test-token", OffsetDateTime.now().plusHours(1))))
                .configuration(Configuration.NONE)
                .allowPreview(true);
        return builder.buildVoiceAgentsWebSocketClient().openWebSocketSession("test-agent");
    }

    private DisposableServer startSimulatedFoundryServer(String sessionUpdatedJson, boolean rejectCommitAfterSpeech,
        int silenceDurationMs, boolean autoCreateResponse, boolean detectSpeech, List<String> clientTypes) {
        WebsocketServerSpec spec = WebsocketServerSpec.builder().protocols("realtime").build();
        return tlsServer().host("localhost")
            .port(0)
            .handle((request, response) -> response.sendWebsocket((inbound, outbound) -> {
                Sinks.Many<String> sink = Sinks.many().unicast().onBackpressureBuffer();
                AtomicInteger turnCounter = new AtomicInteger();
                AtomicBoolean inSpeech = new AtomicBoolean();
                AtomicInteger trailingZeroBytes = new AtomicInteger();
                int requiredSilenceBytes = silenceDurationMs * 48;

                sink.tryEmitNext("{\"type\":\"session.created\",\"event_id\":\"ev-created\",\"session\":{"
                    + "\"id\":\"sess-1\",\"type\":\"realtime\",\"object\":\"realtime.session\"}}");
                sink.tryEmitNext(sessionUpdatedJson);

                Mono<Void> receive = inbound.receive().asString(StandardCharsets.UTF_8).doOnNext(frame -> {
                    Map<?, ?> parsed = BinaryData.fromString(frame).toObject(Map.class);
                    String type = String.valueOf(parsed.get("type"));
                    clientTypes.add(type);
                    if ("input_audio_buffer.append".equals(type) && detectSpeech) {
                        byte[] pcm = Base64.getDecoder().decode(String.valueOf(parsed.get("audio")));
                        if (hasNonZero(pcm)) {
                            trailingZeroBytes.set(0);
                            if (inSpeech.compareAndSet(false, true)) {
                                int id = turnCounter.incrementAndGet();
                                sink.tryEmitNext(
                                    "{\"type\":\"input_audio_buffer.speech_started\"," + "\"event_id\":\"ev-ss-" + id
                                        + "\",\"item_id\":\"item-" + id + "\",\"audio_start_ms\":0}");
                            }
                        } else if (inSpeech.get()) {
                            int zeros = trailingZeroBytes.addAndGet(pcm.length);
                            if (zeros >= requiredSilenceBytes && inSpeech.compareAndSet(true, false)) {
                                trailingZeroBytes.set(0);
                                int id = turnCounter.get();
                                sink.tryEmitNext(
                                    "{\"type\":\"input_audio_buffer.speech_stopped\"," + "\"event_id\":\"ev-se-" + id
                                        + "\",\"item_id\":\"item-" + id + "\",\"audio_end_ms\":1000}");
                                sink.tryEmitNext("{\"type\":\"input_audio_buffer.committed\"," + "\"event_id\":\"ev-cm-"
                                    + id + "\",\"item_id\":\"item-" + id + "\"}");
                                if (autoCreateResponse) {
                                    emitReply(sink, id);
                                }
                            }
                        }
                    } else if ("input_audio_buffer.commit".equals(type)) {
                        if (rejectCommitAfterSpeech && detectSpeech) {
                            sink.tryEmitNext("{\"type\":\"error\",\"event_id\":\"ev-err\",\"error\":{"
                                + "\"type\":\"server_error\",\"code\":\"server_error\","
                                + "\"message\":\"Timed out committing input audio buffer.\"}}");
                            return;
                        }
                        int id = turnCounter.incrementAndGet();
                        sink.tryEmitNext("{\"type\":\"input_audio_buffer.committed\"," + "\"event_id\":\"ev-cm-" + id
                            + "\",\"item_id\":\"item-" + id + "\"}");
                    } else if ("response.create".equals(type)) {
                        if (autoCreateResponse) {
                            sink.tryEmitNext("{\"type\":\"error\",\"event_id\":\"ev-dup\",\"error\":{"
                                + "\"type\":\"invalid_request_error\","
                                + "\"code\":\"conversation_already_has_active_response\","
                                + "\"message\":\"Conversation already has an active response.\"}}");
                            return;
                        }
                        emitReply(sink, Math.max(1, turnCounter.get()));
                    }
                }).doFinally(sig -> sink.tryEmitComplete()).then();

                Mono<Void> send = outbound.sendString(sink.asFlux(), StandardCharsets.UTF_8).then();
                return Mono.when(receive, send);
            }, spec))
            .bindNow();
    }

    private static void emitReply(Sinks.Many<String> sink, int turnId) {
        String audioB64 = Base64.getEncoder().encodeToString(REPLY_PCM);
        sink.tryEmitNext("{\"type\":\"response.created\",\"event_id\":\"ev-rc-" + turnId + "\","
            + "\"response\":{\"id\":\"resp-" + turnId + "\",\"status\":\"in_progress\"}}");
        sink.tryEmitNext("{\"type\":\"response.output_audio.delta\",\"event_id\":\"ev-ad-" + turnId + "\",\"delta\":\""
            + audioB64 + "\"}");
        sink.tryEmitNext("{\"type\":\"response.output_audio_transcript.done\",\"event_id\":\"ev-td-" + turnId
            + "\",\"transcript\":\"Reply " + turnId + "\"}");
        sink.tryEmitNext("{\"type\":\"response.done\",\"event_id\":\"ev-rd-" + turnId + "\","
            + "\"response\":{\"id\":\"resp-" + turnId + "\",\"status\":\"completed\",\"output\":[]}}");
    }

    private static String sessionUpdatedJson(String turnDetectionJson) {
        return "{\"type\":\"session.updated\",\"event_id\":\"ev-updated\",\"session\":{"
            + "\"id\":\"sess-1\",\"type\":\"realtime\",\"object\":\"realtime.session\","
            + "\"audio\":{\"input\":{\"turn_detection\":" + turnDetectionJson + "}}}}";
    }

    private static byte[] speechPcm(int bytes) {
        byte[] pcm = new byte[bytes];
        for (int i = 0; i < bytes; i += 2) {
            pcm[i] = 0x10;
            pcm[i + 1] = 0x20;
        }
        return pcm;
    }

    private static boolean hasNonZero(byte[] bytes) {
        for (byte b : bytes) {
            if (b != 0) {
                return true;
            }
        }
        return false;
    }

    private static int countOf(List<String> items, String target) {
        int count = 0;
        for (String item : items) {
            if (target.equals(item)) {
                count++;
            }
        }
        return count;
    }

    private static HttpServer tlsServer() {
        return HttpServer.create()
            .secure(spec -> spec.sslContext(Http11SslContextSpec.forServer(TLS_CERTIFICATE.keyManagerFactory)));
    }

    private static SSLContext getDefaultSslContext() {
        try {
            return SSLContext.getDefault();
        } catch (Exception error) {
            throw new IllegalStateException(error);
        }
    }

    private static void restoreProperty(String name, String value) {
        if (value == null) {
            System.clearProperty(name);
        } else {
            System.setProperty(name, value);
        }
    }

    private static final class TestCertificate {
        private final Path path;
        private final String password;
        private final KeyStore keyStore;
        private final KeyManagerFactory keyManagerFactory;

        private TestCertificate(Path path, String password, KeyStore keyStore, KeyManagerFactory keyManagerFactory) {
            this.path = path;
            this.password = password;
            this.keyStore = keyStore;
            this.keyManagerFactory = keyManagerFactory;
        }

        private static TestCertificate create() {
            try {
                Path path = Files.createTempFile("cloud-voice-turns-", ".p12");
                Files.delete(path);
                path.toFile().deleteOnExit();
                String password = UUID.randomUUID().toString();
                String executable
                    = Paths
                        .get(System.getProperty("java.home"), "bin",
                            System.getProperty("os.name").startsWith("Windows") ? "keytool.exe" : "keytool")
                        .toString();
                Process process = new ProcessBuilder(executable, "-genkeypair", "-alias", "localhost", "-keyalg", "RSA",
                    "-keysize", "2048", "-validity", "1", "-dname", "CN=localhost", "-ext", "SAN=dns:localhost",
                    "-storetype", "PKCS12", "-keystore", path.toString(), "-storepass", password, "-keypass", password,
                    "-noprompt").redirectErrorStream(true).start();
                if (process.waitFor() != 0) {
                    throw new IllegalStateException("keytool failed to generate the test certificate.");
                }
                KeyStore store = KeyStore.getInstance("PKCS12");
                try (InputStream input = Files.newInputStream(path)) {
                    store.load(input, password.toCharArray());
                }
                KeyManagerFactory keyManagerFactory
                    = KeyManagerFactory.getInstance(KeyManagerFactory.getDefaultAlgorithm());
                keyManagerFactory.init(store, password.toCharArray());
                return new TestCertificate(path, password, store, keyManagerFactory);
            } catch (Exception error) {
                throw new IllegalStateException(error);
            }
        }

        private void installTrustStore() {
            try {
                System.setProperty(TRUST_STORE_PROPERTY, path.toString());
                System.setProperty(TRUST_STORE_PASSWORD_PROPERTY, password);
                System.setProperty(TRUST_STORE_TYPE_PROPERTY, "PKCS12");
                TrustManagerFactory trustManagerFactory
                    = TrustManagerFactory.getInstance(TrustManagerFactory.getDefaultAlgorithm());
                trustManagerFactory.init(keyStore);
                SSLContext sslContext = SSLContext.getInstance("TLS");
                sslContext.init(null, trustManagerFactory.getTrustManagers(), null);
                SSLContext.setDefault(sslContext);
            } catch (Exception error) {
                throw new IllegalStateException(error);
            }
        }
    }
}
