// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

package com.azure.ai.agents.hybrid.android;

import com.azure.ai.agents.LocalModelManifest;
import com.azure.ai.agents.LocalSpeechSynthesizer;
import com.azure.core.util.BinaryData;
import com.microsoft.cognitiveservices.speech.EmbeddedSpeechConfig;
import com.microsoft.cognitiveservices.speech.ResultReason;
import com.microsoft.cognitiveservices.speech.SpeechSynthesisCancellationDetails;
import com.microsoft.cognitiveservices.speech.SpeechSynthesisOutputFormat;
import com.microsoft.cognitiveservices.speech.SpeechSynthesisResult;
import com.microsoft.cognitiveservices.speech.SpeechSynthesizer;
import com.microsoft.cognitiveservices.speech.SynthesisVoicesResult;
import com.microsoft.cognitiveservices.speech.VoiceInfo;

import java.io.File;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.function.Function;

/**
 * {@link LocalSpeechSynthesizer} backed by Microsoft Embedded Speech ({@code client-sdk-embedded}).
 * Synthesizes directly into in-memory 24 kHz mono PCM16 audio ({@link SpeechSynthesisOutputFormat#Raw24Khz16BitMonoPcm})
 * matching cloud Foundry output, supporting one or more installed locale voices from {@link LocalModelManifest}.
 */
public final class AndroidEmbeddedSynthesizer implements LocalSpeechSynthesizer {
    private static final Duration DEFAULT_TIMEOUT = Duration.ofSeconds(15);

    private final List<PreparedVoice> voices;
    private final Function<String, String> localeSelector;
    private final long timeoutMillis;
    private volatile boolean closed;

    private AndroidEmbeddedSynthesizer(List<PreparedVoice> voices, Function<String, String> localeSelector,
        Duration timeout) {
        this.voices = Collections.unmodifiableList(new ArrayList<>(voices));
        this.localeSelector = localeSelector == null ? AndroidEmbeddedSynthesizer::detectLocaleByScript
            : localeSelector;
        this.timeoutMillis = timeout.toMillis();
    }

    /**
     * Loads and warms up all TTS voices declared in the manifest.
     *
     * @param manifest Parsed local model manifest containing at least one {@code tts} entry.
     * @param keyProvider Key provider returning decryption keys (or {@link ModelKeyProvider#NONE} for unencrypted).
     * @return Ready {@link AndroidEmbeddedSynthesizer}.
     */
    public static AndroidEmbeddedSynthesizer fromManifest(LocalModelManifest manifest, ModelKeyProvider keyProvider) {
        return fromManifest(manifest, keyProvider, null, DEFAULT_TIMEOUT);
    }

    /**
     * Loads and warms up all TTS voices declared in the manifest with optional locale routing and timeout.
     *
     * @param manifest Parsed local model manifest containing at least one {@code tts} entry.
     * @param keyProvider Key provider returning decryption keys (or {@link ModelKeyProvider#NONE} for unencrypted).
     * @param localeSelector Optional function mapping reply text to a BCP-47 locale or language prefix (for example
     * {@code zh-CN} or {@code en}) when multiple voices are installed.
     * @param timeout Positive timeout per synthesis call.
     * @return Ready {@link AndroidEmbeddedSynthesizer}.
     */
    public static AndroidEmbeddedSynthesizer fromManifest(LocalModelManifest manifest, ModelKeyProvider keyProvider,
        Function<String, String> localeSelector, Duration timeout) {
        Objects.requireNonNull(manifest, "'manifest' cannot be null.");
        Objects.requireNonNull(timeout, "'timeout' cannot be null.");
        if (timeout.isZero() || timeout.isNegative()) {
            throw new IllegalArgumentException("'timeout' must be positive.");
        }
        ModelKeyProvider effectiveKeys = keyProvider == null ? ModelKeyProvider.NONE : keyProvider;
        List<LocalModelManifest.VoiceModelEntry> entries = manifest.getTtsModels();
        if (entries.isEmpty()) {
            throw new IllegalArgumentException("Model manifest does not declare any 'tts' voices.");
        }
        List<PreparedVoice> prepared = new ArrayList<>(entries.size());
        try {
            for (LocalModelManifest.VoiceModelEntry entry : entries) {
                File voiceDir = manifest.resolvePath(entry);
                prepared.add(prepareVoice(entry, voiceDir, effectiveKeys, timeout.toMillis()));
            }
            return new AndroidEmbeddedSynthesizer(prepared, localeSelector, timeout);
        } catch (RuntimeException error) {
            closeQuietly(prepared);
            throw error;
        }
    }

    /**
     * Loads a single embedded TTS voice directory directly without a manifest file.
     *
     * @param voiceDirectory Directory containing the embedded voice files.
     * @param voiceName Optional explicit voice name, or {@code null} to auto-discover the first voice in directory.
     * @param decryptionKey Optional decryption key, or empty string/{@code null} for unencrypted voices.
     * @return Ready {@link AndroidEmbeddedSynthesizer}.
     */
    public static AndroidEmbeddedSynthesizer fromDirectory(File voiceDirectory, String voiceName,
        String decryptionKey) {
        Objects.requireNonNull(voiceDirectory, "'voiceDirectory' cannot be null.");
        LocalModelManifest.VoiceModelEntry entry = new LocalModelManifest.VoiceModelEntry(
            voiceName != null ? voiceName : voiceDirectory.getName(), null, voiceName,
            voiceDirectory.getAbsolutePath());
        ModelKeyProvider provider = id -> decryptionKey == null ? "" : decryptionKey;
        return new AndroidEmbeddedSynthesizer(
            Collections.singletonList(prepareVoice(entry, voiceDirectory, provider, DEFAULT_TIMEOUT.toMillis())),
            null, DEFAULT_TIMEOUT);
    }

    @Override
    public BinaryData synthesize(String text) {
        Objects.requireNonNull(text, "'text' cannot be null.");
        if (closed) {
            throw new IllegalStateException("AndroidEmbeddedSynthesizer is closed.");
        }
        String trimmed = text.trim();
        if (trimmed.isEmpty()) {
            throw new IllegalArgumentException("Text to synthesize cannot be empty.");
        }
        PreparedVoice voice = selectVoice(trimmed);
        synchronized (voice) {
            try (SpeechSynthesisResult result
                = voice.synthesizer.SpeakTextAsync(trimmed).get(timeoutMillis, TimeUnit.MILLISECONDS)) {
                if (result.getReason() == ResultReason.SynthesizingAudioCompleted) {
                    byte[] pcm = result.getAudioData();
                    if (pcm == null || pcm.length == 0) {
                        throw new IllegalStateException("Embedded speech synthesizer returned empty audio.");
                    }
                    return BinaryData.fromBytes(pcm);
                }
                if (result.getReason() == ResultReason.Canceled) {
                    SpeechSynthesisCancellationDetails details = SpeechSynthesisCancellationDetails.fromResult(result);
                    try {
                        throw new IllegalStateException("Embedded speech synthesis canceled ("
                            + details.getErrorCode() + "): " + details.getErrorDetails());
                    } finally {
                        details.close();
                    }
                }
                throw new IllegalStateException(
                    "Embedded speech synthesis did not complete: " + result.getReason());
            } catch (InterruptedException error) {
                Thread.currentThread().interrupt();
                throw new IllegalStateException("Embedded speech synthesis was interrupted.", error);
            } catch (ExecutionException | TimeoutException error) {
                throw new IllegalStateException("Embedded speech synthesis failed or timed out.", error);
            }
        }
    }

    @Override
    public void close() {
        if (closed) {
            return;
        }
        closed = true;
        closeQuietly(voices);
    }

    private PreparedVoice selectVoice(String text) {
        if (voices.size() == 1) {
            return voices.get(0);
        }
        String desiredLocale = localeSelector.apply(text);
        if (desiredLocale != null && !desiredLocale.trim().isEmpty()) {
            String normalized = desiredLocale.trim().toLowerCase(Locale.ROOT);
            for (PreparedVoice voice : voices) {
                if (voice.locale != null && voice.locale.toLowerCase(Locale.ROOT).equals(normalized)) {
                    return voice;
                }
            }
            String prefix = languagePrefix(normalized);
            for (PreparedVoice voice : voices) {
                if (voice.locale != null
                    && languagePrefix(voice.locale.toLowerCase(Locale.ROOT)).equals(prefix)) {
                    return voice;
                }
            }
        }
        return voices.get(0);
    }

    private static PreparedVoice prepareVoice(LocalModelManifest.VoiceModelEntry entry, File voiceDir,
        ModelKeyProvider keyProvider, long timeoutMillis) {
        if (!voiceDir.exists()) {
            throw new IllegalArgumentException(
                "Embedded TTS voice path does not exist: " + voiceDir.getAbsolutePath());
        }
        EmbeddedSpeechConfig config = EmbeddedSpeechConfig.fromPath(voiceDir.getAbsolutePath());
        SpeechSynthesizer synthesizer = null;
        try {
            config.setSpeechSynthesisOutputFormat(SpeechSynthesisOutputFormat.Raw24Khz16BitMonoPcm);
            String voiceName = entry.getVoiceName();
            String locale = entry.getLocale();
            if (voiceName == null) {
                DiscoveredVoice discovered = discoverFirstVoice(config, timeoutMillis);
                voiceName = discovered.name;
                if (locale == null) {
                    locale = discovered.locale;
                }
            }
            if (voiceName == null || voiceName.trim().isEmpty()) {
                throw new IllegalArgumentException(
                    "No embedded TTS voice could be discovered in: " + voiceDir.getAbsolutePath());
            }
            String key = keyProvider.getKey(entry.getId());
            config.setSpeechSynthesisVoice(voiceName, key == null ? "" : key);
            synthesizer = new SpeechSynthesizer(config, null);
            return new PreparedVoice(locale, config, synthesizer);
        } catch (RuntimeException error) {
            if (synthesizer != null) {
                synthesizer.close();
            }
            config.close();
            throw error;
        }
    }

    private static DiscoveredVoice discoverFirstVoice(EmbeddedSpeechConfig config, long timeoutMillis) {
        try (SpeechSynthesizer probe = new SpeechSynthesizer(config, null);
            SynthesisVoicesResult result = probe.getVoicesAsync().get(timeoutMillis, TimeUnit.MILLISECONDS)) {
            List<VoiceInfo> available = result.getVoices();
            if (available == null || available.isEmpty()) {
                return new DiscoveredVoice(null, null);
            }
            try {
                VoiceInfo first = available.get(0);
                return new DiscoveredVoice(first.getName(), first.getLocale());
            } finally {
                for (VoiceInfo info : available) {
                    info.close();
                }
            }
        } catch (InterruptedException error) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("Embedded voice discovery was interrupted.", error);
        } catch (ExecutionException | TimeoutException error) {
            throw new IllegalStateException("Failed to discover embedded TTS voices.", error);
        }
    }

    private static String detectLocaleByScript(String text) {
        for (int i = 0; i < text.length();) {
            int cp = text.codePointAt(i);
            i += Character.charCount(cp);
            Character.UnicodeScript script = Character.UnicodeScript.of(cp);
            if (script == Character.UnicodeScript.HAN) {
                return "zh";
            }
            if (script == Character.UnicodeScript.HIRAGANA || script == Character.UnicodeScript.KATAKANA) {
                return "ja";
            }
            if (script == Character.UnicodeScript.HANGUL) {
                return "ko";
            }
            if (script == Character.UnicodeScript.ARABIC) {
                return "ar";
            }
            if (script == Character.UnicodeScript.CYRILLIC) {
                return "ru";
            }
        }
        return "en";
    }

    private static String languagePrefix(String locale) {
        int dash = locale.indexOf('-');
        return dash > 0 ? locale.substring(0, dash) : locale;
    }

    private static void closeQuietly(List<PreparedVoice> list) {
        for (PreparedVoice voice : list) {
            try {
                voice.synthesizer.close();
            } catch (RuntimeException ignored) {
                // Continue closing remaining native handles.
            }
            try {
                voice.config.close();
            } catch (RuntimeException ignored) {
                // Continue closing remaining native handles.
            }
        }
    }

    private static final class DiscoveredVoice {
        private final String name;
        private final String locale;

        private DiscoveredVoice(String name, String locale) {
            this.name = name;
            this.locale = locale;
        }
    }

    private static final class PreparedVoice {
        private final String locale;
        private final EmbeddedSpeechConfig config;
        private final SpeechSynthesizer synthesizer;

        private PreparedVoice(String locale, EmbeddedSpeechConfig config, SpeechSynthesizer synthesizer) {
            this.locale = locale;
            this.config = config;
            this.synthesizer = synthesizer;
        }
    }
}

