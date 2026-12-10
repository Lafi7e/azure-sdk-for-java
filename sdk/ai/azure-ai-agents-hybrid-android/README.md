# Azure AI Agents Hybrid Voice Android SDK

Companion Android library (`.aar`) for `com.azure:azure-ai-agents` targeting Android Automotive OS (AAOS) and Android in-vehicle infotainment (IVI) apps.

## What this module provides

- **`AndroidHybridVoiceAgent`**: Android-safe entry point that retains `ApplicationContext`, runs heavy on-device model initialization off the UI thread (`buildAsync()`), and delegates runtime execution to the pure-Java `HybridVoiceAgentClient`.
- **`AndroidConnectivityMonitor`**: Monitors `ConnectivityManager` (`NET_CAPABILITY_INTERNET` + `NET_CAPABILITY_VALIDATED`), debounces transient signal drops (for example tunnel edges), restores online routing immediately once validated connectivity returns, and updates active `Mode.HYBRID` sessions automatically.
- **`AndroidEmbeddedRecognizer` & `AndroidEmbeddedSynthesizer`**: Ready-to-use `LocalSpeechRecognizer` and `LocalSpeechSynthesizer` adapters for Microsoft Embedded Speech (`client-sdk-embedded`), handling 24 kHz -> 16 kHz resampling for STT, native 24 kHz PCM16 output for TTS, multi-locale model discovery via `models.json`, and pluggable decryption keys via `ModelKeyProvider`.

## Quick start (manifest-based on-device models)

```java
File modelsDir = new File(context.getNoBackupFilesDir(), "voice-models");

CompletableFuture<AndroidHybridVoiceAgent> agentFuture = new AndroidHybridVoiceAgent.Builder(context)
    .online(voiceWebSocketClient, "car-voice-agent")
    .offlineModelsFromDirectory(modelsDir, ModelKeyProvider.NONE)
    .intentModelFactory(manifest -> new OpenAiCompatibleLocalIntentModel.Builder()
        .endpoint(manifest.getIntentModel().getEndpoint())
        .model(manifest.getIntentModel().getModel())
        .build())
    .registerTool(setTemperatureTool, this::handleSetTemperature)
    .autoMonitorConnectivity(Duration.ofMillis(1500))
    .offlineWarmup(WarmupPolicy.EAGER)
    .buildAsync();

agentFuture.thenAccept(agent -> {
    try (HybridVoiceAgentSession session = agent.openSession(Mode.HYBRID)) {
        // Push-to-talk or hardware-DSP segmented utterance:
        BinaryData replyPcm = session.processAudio(recorded24kPcm, listener);
        playPcm24k(replyPcm);

        // Or hands-free streaming (uses built-in AdaptiveEnergyVoiceActivityDetector by default,
        // or override with .voiceActivityDetector(oemNeuralVad) on the builder):
        BinaryData handsFreeReply = session.appendAudio(micChunk20ms, listener);
        if (handsFreeReply != null) {
            playPcm24k(handsFreeReply);
        }
    }
});
```

## Custom `OfflineEngine` mode

If your vehicle platform uses custom on-device speech or NPU runtimes, pass any `OfflineEngine` directly while still keeping Android lifecycle and connectivity monitoring:

```java
CompletableFuture<AndroidHybridVoiceAgent> agentFuture = new AndroidHybridVoiceAgent.Builder(context)
    .online(voiceWebSocketClient, "car-voice-agent")
    .offline(myCustomOfflineEngine)
    .registerTool(setTemperatureTool, this::handleSetTemperature)
    .autoMonitorConnectivity(Duration.ofSeconds(2))
    .buildAsync();
```

## `models.json` layout

```json
{
  "version": 1,
  "stt": [
    { "id": "stt-en", "locale": "en-US", "path": "stt/en-US" },
    { "id": "stt-zh", "locale": "zh-CN", "path": "stt/zh-CN" }
  ],
  "tts": [
    { "id": "tts-en", "locale": "en-US", "voiceName": "en-US-JennyNeural", "path": "tts/en-US" },
    { "id": "tts-zh", "locale": "zh-CN", "voiceName": "zh-CN-HiphiNeural", "path": "tts/zh-CN" }
  ],
  "intent": {
    "type": "openai-http",
    "model": "qwen3-0.6b",
    "endpoint": "http://127.0.0.1:8080/v1/chat/completions",
    "path": "llm/Qwen3-0.6B-Q8_0.gguf"
  }
}
```

Language support is determined by the models installed in the directory and configured in `models.json`; no languages are hardcoded in the SDK. Current demo models validate the runtime pipeline and can be swapped for newly trained production STT, SLM, and TTS models without changing application code.
