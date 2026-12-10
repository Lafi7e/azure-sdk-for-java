// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

package com.azure.ai.agents;

import com.azure.ai.agents.HybridVoiceAgentClient.Mode;
import com.azure.ai.agents.HybridVoiceAgentClient.ToolCall;
import com.azure.ai.agents.HybridVoiceAgentClient.ToolResult;
import com.azure.ai.agents.HybridVoiceAgentClient.TurnListener;
import com.azure.ai.agents.models.VoiceAgentFunctionTool;
import com.azure.core.util.BinaryData;
import okhttp3.MediaType;
import okhttp3.OkHttpClient;
import okhttp3.Protocol;
import okhttp3.Request;
import okhttp3.Response;
import okhttp3.ResponseBody;
import okio.Buffer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class CascadedOfflineEngineTests {
    private static final BinaryData INPUT_PCM = BinaryData.fromBytes(new byte[] { 10, 0, 20, 0, 30, 0, 40, 0 });
    private static final BinaryData REPLY_PCM = BinaryData.fromBytes(new byte[] { 1, 2, 3, 4 });

    @Test
    void cascadedEnginePropagatesStructuredHandoffContextAndIgnoresRejections() {
        AtomicReference<HandoffContext> observedHandoff = new AtomicReference<>();
        List<String> spoken = new ArrayList<>();
        AtomicInteger offlineTurn = new AtomicInteger();

        CascadedOfflineEngine offlineEngine = new CascadedOfflineEngine.Builder()
            .recognizer(audio -> offlineTurn.incrementAndGet() == 1 ? "有点冷，把空调调高两度。" : "把空调调到50度。")
            .intentModel((transcript, tools, handoff) -> {
                observedHandoff.set(handoff);
                if (transcript.contains("50")) {
                    return new ToolCall("set_cabin_temperature", BinaryData.fromString("{\"temperature_c\":50}"));
                }
                return new ToolCall("set_cabin_temperature", BinaryData.fromString("{\"temperature_c\":24}"));
            })
            .synthesizer(text -> {
                spoken.add(text);
                return REPLY_PCM;
            })
            .replyFormatter(
                (transcript, toolName, result) -> result == null ? "Unsupported" : "LOCAL: " + result.getReply())
            .build();

        HybridVoiceAgentClient client
            = new HybridVoiceAgentClient.Builder().onlineFactory(dispatch -> new CloudTurnChannel() {
                @Override
                public BinaryData process(byte[] audio, TurnListener listener, String seedContext) {
                    listener.onTranscript(true, "Set temperature to 22.");
                    dispatch.apply(
                        new ToolCall("set_cabin_temperature", BinaryData.fromString("{\"temperature_c\":22}")),
                        listener);
                    listener.onTranscript(false, "Cabin set to 22.");
                    return REPLY_PCM;
                }

                @Override
                public void close() {
                }
            }).offline(offlineEngine).registerTool(new VoiceAgentFunctionTool("set_cabin_temperature"), arguments -> {
                String json = arguments.toString();
                if (json.contains("50")) {
                    return new ToolResult(
                        BinaryData.fromString("{\"ok\":false,\"error\":\"Temperature must be 16 to 30.\"}"),
                        "Rejected 50.");
                }
                if (json.contains("24")) {
                    return new ToolResult(BinaryData.fromString("{\"ok\":true,\"state\":{\"temperature_c\":24}}"),
                        "Cabin set to 24.");
                }
                return new ToolResult(BinaryData.fromString("{\"ok\":true,\"state\":{\"temperature_c\":22}}"),
                    "Cabin set to 22.");
            }).buildClient();

        try (HybridVoiceAgentClient managedClient = client;
            HybridVoiceAgentSession session = managedClient.openSession(Mode.HYBRID)) {
            session.processAudio(INPUT_PCM, new TurnListener() {
            });
            session.setNetworkAvailable(false);

            session.processAudio(INPUT_PCM, new TurnListener() {
            });
            assertNotNull(observedHandoff.get());
            assertTrue(observedHandoff.get().hasContext());
            assertEquals("set_cabin_temperature", observedHandoff.get().getLatestVerifiedToolName());
            assertTrue(observedHandoff.get().getLatestVerifiedToolOutput().contains("\"temperature_c\":22"));

            session.processAudio(INPUT_PCM, new TurnListener() {
            });
            HandoffContext afterRejection = session.getHandoffContext();
            assertEquals("set_cabin_temperature", afterRejection.getLatestVerifiedToolName());
            assertTrue(afterRejection.getLatestVerifiedToolOutput().contains("\"temperature_c\":24"));
            assertFalse(afterRejection.getLatestVerifiedToolOutput().contains("\"ok\":false"));
        }

        assertEquals(2, spoken.size());
        assertEquals("LOCAL: Cabin set to 24.", spoken.get(0));
        assertEquals("LOCAL: Rejected 50.", spoken.get(1));
    }

    @Test
    void cascadedEngineCloseReleasesAllComponentsEvenWhenOneFails() {
        AtomicInteger closed = new AtomicInteger();
        CascadedOfflineEngine engine = new CascadedOfflineEngine.Builder().recognizer(new LocalSpeechRecognizer() {
            @Override
            public String transcribe(BinaryData audio) {
                return "hi";
            }

            @Override
            public void close() {
                closed.incrementAndGet();
                throw new IllegalStateException("stt close boom");
            }
        }).intentModel(new LocalIntentModel() {
            @Override
            public ToolCall selectTool(String transcript, List<VoiceAgentFunctionTool> tools, HandoffContext handoff) {
                return null;
            }

            @Override
            public void close() {
                closed.incrementAndGet();
            }
        }).synthesizer(new LocalSpeechSynthesizer() {
            @Override
            public BinaryData synthesize(String text) {
                return REPLY_PCM;
            }

            @Override
            public void close() {
                closed.incrementAndGet();
                throw new IllegalStateException("tts close boom");
            }
        }).build();

        HybridVoiceAgentClient client = new HybridVoiceAgentClient.Builder().offline(engine).buildClient();
        IllegalStateException thrown = assertThrows(IllegalStateException.class, client::close);
        assertEquals(3, closed.get());
        assertEquals("stt close boom", thrown.getMessage());
        assertEquals(1, thrown.getSuppressed().length);
        assertEquals("tts close boom", thrown.getSuppressed()[0].getMessage());
    }

    @Test
    void hybridAudioUtilsRoundTripsWavAndResamples() {
        byte[] pcm24k = new byte[240 * 2];
        for (int i = 0; i < 240; i++) {
            short sample = (short) (i * 100);
            pcm24k[i * 2] = (byte) (sample & 0xFF);
            pcm24k[i * 2 + 1] = (byte) ((sample >>> 8) & 0xFF);
        }

        byte[] wav = HybridAudioUtils.encodePcm16MonoToWav(pcm24k, HybridAudioUtils.SAMPLE_RATE_24KHZ);
        byte[] decoded = HybridAudioUtils.decodeWavToPcm16Mono(wav, HybridAudioUtils.SAMPLE_RATE_24KHZ, 4096);
        assertArrayEquals(pcm24k, decoded);

        assertThrows(IllegalArgumentException.class,
            () -> HybridAudioUtils.decodeWavToPcm16Mono(wav, HybridAudioUtils.SAMPLE_RATE_16KHZ, 4096));

        byte[] pcm16k = HybridAudioUtils.resamplePcm16Mono(pcm24k, HybridAudioUtils.SAMPLE_RATE_24KHZ,
            HybridAudioUtils.SAMPLE_RATE_16KHZ);
        assertEquals(160 * 2, pcm16k.length);

        byte[] backTo24k = HybridAudioUtils.resamplePcm16Mono(pcm16k, HybridAudioUtils.SAMPLE_RATE_16KHZ,
            HybridAudioUtils.SAMPLE_RATE_24KHZ);
        assertEquals(240 * 2, backTo24k.length);
    }

    @Test
    void localModelManifestParsesDirectoryAndBlocksPathTraversal(@TempDir Path tempDir) throws Exception {
        String manifestJson = "{" + "\"version\": 1," + "\"stt\": ["
            + "  {\"id\": \"stt-en\", \"locale\": \"en-US\", \"name\": \"en-US-car\", \"path\": \"stt/en-US\"},"
            + "  {\"id\": \"stt-zh\", \"locale\": \"zh-CN\", \"path\": \"stt/zh-CN\"}" + "]," + "\"tts\": ["
            + "  {\"id\": \"tts-en\", \"locale\": \"en-US\", \"voiceName\": \"en-US-JennyNeural\", \"path\": \"tts/en-US\"},"
            + "  {\"id\": \"tts-zh\", \"locale\": \"zh-CN\", \"voice_name\": \"zh-CN-HiphiNeural\", \"path\": \"tts/zh-CN\"}"
            + "]," + "\"intent\": {\"type\": \"openai-http\", \"model\": \"qwen3-0.6b\", "
            + "  \"endpoint\": \"http://127.0.0.1:8080/v1/chat/completions\", \"path\": \"llm/qwen3.gguf\"}" + "}";
        Files.write(tempDir.resolve("models.json"), manifestJson.getBytes(StandardCharsets.UTF_8));

        LocalModelManifest manifest = LocalModelManifest.fromDirectory(tempDir.toFile());
        assertEquals(1, manifest.getVersion());
        assertEquals(2, manifest.getSttModels().size());
        assertEquals("en-US", manifest.getSttModels().get(0).getLocale());
        assertEquals("en-US-car", manifest.getSttModels().get(0).getName());
        assertEquals(new File(tempDir.toFile().getCanonicalFile(), "stt/zh-CN"),
            manifest.resolvePath(manifest.getSttModels().get(1)));

        assertEquals(2, manifest.getTtsModels().size());
        assertEquals("zh-CN-HiphiNeural", manifest.getTtsModels().get(1).getVoiceName());
        assertNotNull(manifest.getIntentModel());
        assertEquals("qwen3-0.6b", manifest.getIntentModel().getModel());
        assertEquals(new File(tempDir.toFile().getCanonicalFile(), "llm/qwen3.gguf"), manifest.resolveIntentPath());

        LocalModelManifest escaping
            = LocalModelManifest.fromJson("{\"stt\":[{\"path\":\"../../etc/passwd\"}]}", tempDir.toFile());
        assertThrows(IllegalArgumentException.class, () -> escaping.resolvePath(escaping.getSttModels().get(0)));
    }

    @Test
    void openAiCompatibleIntentModelBuildsStrictSchemaAndParsesDecisions() {
        AtomicReference<String> capturedBody = new AtomicReference<>();
        AtomicReference<String> mockDecisionJson
            = new AtomicReference<>("{\"name\":\"set_cabin_temperature\",\"arguments\":{\"temperature_c\":24}}");
        AtomicReference<String> mockFinishReason = new AtomicReference<>("stop");

        OkHttpClient mockHttp = new OkHttpClient.Builder().addInterceptor(chain -> {
            Request request = chain.request();
            Buffer sink = new Buffer();
            if (request.body() != null) {
                request.body().writeTo(sink);
            }
            capturedBody.set(sink.readUtf8());
            String escaped = mockDecisionJson.get().replace("\\", "\\\\").replace("\"", "\\\"");
            String responseJson = "{\"choices\":[{\"finish_reason\":\"" + mockFinishReason.get()
                + "\",\"message\":{\"content\":\"" + escaped + "\"}}]}";
            return new Response.Builder().request(request)
                .protocol(Protocol.HTTP_1_1)
                .code(200)
                .message("OK")
                .body(ResponseBody.create(responseJson, MediaType.get("application/json")))
                .build();
        }).build();

        VoiceAgentFunctionTool tempTool
            = new VoiceAgentFunctionTool("set_cabin_temperature").setDescription("Sets cabin temperature.")
                .setParameters(BinaryData
                    .fromString("{\"type\":\"object\",\"properties\":{\"temperature_c\":{\"type\":\"number\"}},"
                        + "\"required\":[\"temperature_c\"],\"additionalProperties\":false}"));

        OpenAiCompatibleLocalIntentModel intentModel = new OpenAiCompatibleLocalIntentModel.Builder().localServer(8080)
            .model("qwen3-0.6b")
            .schemaName("vehicle_decision")
            .requestOption("chat_template_kwargs", Collections.singletonMap("enable_thinking", Boolean.FALSE))
            .addFewShot("State: temp=20\nUser: warmer by 2",
                "{\"name\":\"set_cabin_temperature\",\"arguments\":{\"temperature_c\":22}}")
            .stateFormatter(ctx -> ctx.getLatestVerifiedToolOutput() == null
                ? "State: unknown"
                : "State: " + ctx.getLatestVerifiedToolOutput())
            .httpClient(mockHttp)
            .build();

        HandoffContext handoff
            = new HandoffContext("set_cabin_temperature", "{\"ok\":true,\"state\":{\"temperature_c\":22}}",
                Collections.<String>emptyList(), Collections.<String>emptyList(), "summary");

        ToolCall call = intentModel.selectTool("把空调调高两度。", Collections.singletonList(tempTool), handoff);
        assertNotNull(call);
        assertEquals("set_cabin_temperature", call.getName());
        assertEquals("{\"temperature_c\":24}", call.getArguments().toString());

        String sent = capturedBody.get();
        assertNotNull(sent);
        assertTrue(sent.contains("\"model\":\"qwen3-0.6b\""));
        assertTrue(sent.contains("\"chat_template_kwargs\":{\"enable_thinking\":false}"));
        assertTrue(sent.contains("\"name\":\"vehicle_decision\""));
        assertTrue(sent.contains("\"const\":\"set_cabin_temperature\""));
        assertTrue(sent.contains("\"const\":\"unsupported\""));
        assertTrue(sent.contains("\\\"temperature_c\\\":22"));

        mockDecisionJson.set("{\"name\":\"unsupported\",\"arguments\":{}}");
        assertNull(intentModel.selectTool("导航去机场", Collections.singletonList(tempTool), handoff));

        mockFinishReason.set("length");
        assertThrows(IllegalStateException.class,
            () -> intentModel.selectTool("把空调调高两度。", Collections.singletonList(tempTool), handoff));
    }
}
