// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

package com.azure.ai.agents.hybrid.android;

import com.azure.ai.agents.HybridAudioUtils;
import com.azure.ai.agents.LocalModelManifest;
import com.azure.ai.agents.LocalSpeechRecognizer;
import com.azure.core.util.BinaryData;
import com.azure.json.JsonProviders;
import com.azure.json.JsonReader;
import com.azure.json.JsonToken;
import com.microsoft.cognitiveservices.speech.AutoDetectSourceLanguageConfig;
import com.microsoft.cognitiveservices.speech.CancellationDetails;
import com.microsoft.cognitiveservices.speech.CancellationReason;
import com.microsoft.cognitiveservices.speech.EmbeddedSpeechConfig;
import com.microsoft.cognitiveservices.speech.OutputFormat;
import com.microsoft.cognitiveservices.speech.PropertyId;
import com.microsoft.cognitiveservices.speech.ResultReason;
import com.microsoft.cognitiveservices.speech.SpeechRecognitionModel;
import com.microsoft.cognitiveservices.speech.SpeechRecognitionResult;
import com.microsoft.cognitiveservices.speech.SpeechRecognizer;
import com.microsoft.cognitiveservices.speech.audio.AudioConfig;
import com.microsoft.cognitiveservices.speech.audio.AudioInputStream;
import com.microsoft.cognitiveservices.speech.audio.AudioStreamFormat;
import com.microsoft.cognitiveservices.speech.audio.PushAudioInputStream;

import java.io.File;
import java.io.IOException;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;

/**
 * {@link LocalSpeechRecognizer} backed by Microsoft Embedded Speech ({@code client-sdk-embedded}).
 * Resamples standard 24 kHz mono PCM16 voice turns to 16 kHz mono PCM16 and runs one-shot offline recognition
 * across one or more installed locale models declared in {@link LocalModelManifest}. When multiple single-locale
 * models are installed, uses {@link OutputFormat#Detailed} word confidence and script affinity to select the
 * highest-scoring transcript across installed locales.
 */
public final class AndroidEmbeddedRecognizer implements LocalSpeechRecognizer {
    private static final Duration DEFAULT_TIMEOUT = Duration.ofSeconds(15);

    private final List<PreparedRecognitionModel> models;
    private final long timeoutMillis;
    private volatile String preferredLocale;
    private volatile boolean closed;

    private AndroidEmbeddedRecognizer(List<PreparedRecognitionModel> models, Duration timeout) {
        this.models = Collections.unmodifiableList(new ArrayList<>(models));
        this.timeoutMillis = timeout.toMillis();
    }

    /**
     * Loads and warms up all STT models declared in the manifest.
     *
     * @param manifest Parsed local model manifest containing at least one {@code stt} entry.
     * @param keyProvider Key provider returning decryption keys (or {@link ModelKeyProvider#NONE} for unencrypted).
     * @return Ready {@link AndroidEmbeddedRecognizer}.
     * @throws IllegalArgumentException If the manifest has no STT models or a model directory cannot be loaded.
     */
    public static AndroidEmbeddedRecognizer fromManifest(LocalModelManifest manifest, ModelKeyProvider keyProvider) {
        return fromManifest(manifest, keyProvider, DEFAULT_TIMEOUT);
    }

    /**
     * Loads and warms up all STT models declared in the manifest with a custom recognition timeout.
     *
     * @param manifest Parsed local model manifest containing at least one {@code stt} entry.
     * @param keyProvider Key provider returning decryption keys (or {@link ModelKeyProvider#NONE} for unencrypted).
     * @param timeout Positive timeout per recognition call.
     * @return Ready {@link AndroidEmbeddedRecognizer}.
     * @throws IllegalArgumentException If arguments are invalid or no STT models are found.
     */
    public static AndroidEmbeddedRecognizer fromManifest(LocalModelManifest manifest, ModelKeyProvider keyProvider,
        Duration timeout) {
        Objects.requireNonNull(manifest, "'manifest' cannot be null.");
        Objects.requireNonNull(timeout, "'timeout' cannot be null.");
        if (timeout.isZero() || timeout.isNegative()) {
            throw new IllegalArgumentException("'timeout' must be positive.");
        }
        ModelKeyProvider effectiveKeys = keyProvider == null ? ModelKeyProvider.NONE : keyProvider;
        List<LocalModelManifest.SpeechModelEntry> entries = manifest.getSttModels();
        if (entries.isEmpty()) {
            throw new IllegalArgumentException("Model manifest does not declare any 'stt' models.");
        }
        List<PreparedRecognitionModel> prepared = new ArrayList<>(entries.size());
        try {
            for (LocalModelManifest.SpeechModelEntry entry : entries) {
                File modelDir = manifest.resolvePath(entry);
                prepared.add(prepareModel(entry, modelDir, effectiveKeys));
            }
            return new AndroidEmbeddedRecognizer(prepared, timeout);
        } catch (RuntimeException error) {
            closeQuietly(prepared);
            throw error;
        }
    }

    /**
     * Loads a single embedded STT model directory directly without a manifest file.
     *
     * @param modelDirectory Directory containing the embedded speech recognition model files.
     * @param modelName Optional explicit model name, or {@code null} to auto-discover the first model in directory.
     * @param decryptionKey Optional decryption key, or empty string/{@code null} for unencrypted models.
     * @return Ready {@link AndroidEmbeddedRecognizer}.
     */
    public static AndroidEmbeddedRecognizer fromDirectory(File modelDirectory, String modelName, String decryptionKey) {
        Objects.requireNonNull(modelDirectory, "'modelDirectory' cannot be null.");
        LocalModelManifest.SpeechModelEntry entry = new LocalModelManifest.SpeechModelEntry(
            modelName != null ? modelName : modelDirectory.getName(), null, modelName, modelDirectory.getAbsolutePath());
        ModelKeyProvider provider = id -> decryptionKey == null ? "" : decryptionKey;
        return new AndroidEmbeddedRecognizer(
            Collections.singletonList(prepareModel(entry, modelDirectory, provider)), DEFAULT_TIMEOUT);
    }

    /**
     * Sets an optional preferred BCP-47 locale tag (for example {@code zh-CN} or {@code en-US}) favored as a
     * tiebreaker when multiple single-locale STT models are installed.
     *
     * @param locale Preferred locale tag, or {@code null} for neutral scoring.
     */
    public void setPreferredLocale(String locale) {
        this.preferredLocale = locale == null || locale.trim().isEmpty() ? null : locale.trim();
    }

    @Override
    public String transcribe(BinaryData audio) {
        Objects.requireNonNull(audio, "'audio' cannot be null.");
        if (closed) {
            throw new IllegalStateException("AndroidEmbeddedRecognizer is closed.");
        }
        byte[] pcm24k = audio.toBytes();
        if (pcm24k.length == 0 || pcm24k.length % HybridAudioUtils.PCM_FRAME_BYTES != 0) {
            throw new IllegalArgumentException("Expected non-empty 24 kHz mono PCM16 audio.");
        }
        byte[] pcm16k = HybridAudioUtils.resamplePcm16Mono(pcm24k, HybridAudioUtils.SAMPLE_RATE_24KHZ,
            HybridAudioUtils.SAMPLE_RATE_16KHZ);

        if (models.size() == 1) {
            RecognitionCandidate single = recognizeWithModel(models.get(0), pcm16k);
            return single == null ? "" : single.text;
        }

        RecognitionCandidate best = null;
        double bestScore = Double.NEGATIVE_INFINITY;
        RuntimeException lastError = null;
        String preferred = preferredLocale;
        for (PreparedRecognitionModel candidateModel : models) {
            try {
                RecognitionCandidate result = recognizeWithModel(candidateModel, pcm16k);
                if (result == null || result.text.isEmpty()) {
                    continue;
                }
                double score = scoreCandidate(candidateModel, result, preferred);
                if (best == null || score > bestScore) {
                    best = result;
                    bestScore = score;
                }
            } catch (RuntimeException error) {
                lastError = error;
            }
        }
        if (best != null) {
            return best.text;
        }
        if (lastError != null) {
            throw lastError;
        }
        return "";
    }

    @Override
    public void close() {
        if (closed) {
            return;
        }
        closed = true;
        closeQuietly(models);
    }

    private RecognitionCandidate recognizeWithModel(PreparedRecognitionModel candidate, byte[] pcm16k) {
        AudioStreamFormat format = AudioStreamFormat.getWaveFormatPCM(
            HybridAudioUtils.SAMPLE_RATE_16KHZ, (short) HybridAudioUtils.BITS_PER_SAMPLE,
            (short) HybridAudioUtils.CHANNELS_MONO);
        PushAudioInputStream pushStream = AudioInputStream.createPushStream(format);
        boolean streamClosed = false;
        try (AudioConfig audioConfig = AudioConfig.fromStreamInput(pushStream);
            AutoDetectSourceLanguageConfig autoDetect = candidate.locales.size() > 1
                ? AutoDetectSourceLanguageConfig.fromLanguages(candidate.locales) : null;
            SpeechRecognizer recognizer = autoDetect != null
                ? new SpeechRecognizer(candidate.config, autoDetect, audioConfig)
                : new SpeechRecognizer(candidate.config, audioConfig)) {
            pushStream.write(pcm16k);
            pushStream.close();
            streamClosed = true;
            try (SpeechRecognitionResult result
                = recognizer.recognizeOnceAsync().get(timeoutMillis, TimeUnit.MILLISECONDS)) {
                ResultReason reason = result.getReason();
                if (reason == ResultReason.RecognizedSpeech) {
                    String text = result.getText() == null ? "" : result.getText().replaceAll("##[A-Z0-9_]+##", "").trim();
                    if (text.isEmpty()) {
                        return null;
                    }
                    String detailedJson = result.getProperties().getProperty(PropertyId.SpeechServiceResponse_JsonResult);
                    return parseConfidence(text, detailedJson);
                }
                if (reason == ResultReason.NoMatch) {
                    return null;
                }
                if (reason == ResultReason.Canceled) {
                    CancellationDetails details = CancellationDetails.fromResult(result);
                    try {
                        if (details.getReason() == CancellationReason.Error) {
                            throw new IllegalStateException("Embedded speech recognition canceled ("
                                + details.getErrorCode() + "): " + details.getErrorDetails());
                        }
                        return null;
                    } finally {
                        details.close();
                    }
                }
                return null;
            }
        } catch (InterruptedException error) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("Embedded speech recognition was interrupted.", error);
        } catch (ExecutionException | TimeoutException error) {
            throw new IllegalStateException("Embedded speech recognition failed or timed out.", error);
        } finally {
            if (!streamClosed) {
                pushStream.close();
            }
            format.close();
        }
    }

    private static double scoreCandidate(PreparedRecognitionModel model, RecognitionCandidate candidate,
        String preferredLocale) {
        double base = candidate.avgWordConfidence >= 0.0 ? candidate.avgWordConfidence : candidate.nBestConfidence;
        if (base < 0.0) {
            base = 0.5;
        }
        String primaryLang = model.primaryLanguage();
        if (requiresNonLatinScript(primaryLang) && !containsExpectedScript(candidate.text, primaryLang)) {
            base *= 0.15;
        }
        if (candidate.nBestConfidence > 0.0) {
            base += 0.05 * candidate.nBestConfidence;
        }
        if (preferredLocale != null && model.matchesLocale(preferredLocale)) {
            base += 0.02;
        }
        return base;
    }

    private static boolean requiresNonLatinScript(String lang) {
        return "zh".equals(lang) || "ja".equals(lang) || "ko".equals(lang) || "ar".equals(lang) || "ru".equals(lang)
            || "he".equals(lang) || "th".equals(lang) || "uk".equals(lang);
    }

    private static boolean containsExpectedScript(String text, String lang) {
        for (int i = 0; i < text.length();) {
            int cp = text.codePointAt(i);
            i += Character.charCount(cp);
            Character.UnicodeScript script = Character.UnicodeScript.of(cp);
            if ("zh".equals(lang) && script == Character.UnicodeScript.HAN) {
                return true;
            }
            if ("ja".equals(lang)
                && (script == Character.UnicodeScript.HIRAGANA || script == Character.UnicodeScript.KATAKANA
                    || script == Character.UnicodeScript.HAN)) {
                return true;
            }
            if ("ko".equals(lang) && script == Character.UnicodeScript.HANGUL) {
                return true;
            }
            if ("ar".equals(lang) && script == Character.UnicodeScript.ARABIC) {
                return true;
            }
            if (("ru".equals(lang) || "uk".equals(lang)) && script == Character.UnicodeScript.CYRILLIC) {
                return true;
            }
            if ("he".equals(lang) && script == Character.UnicodeScript.HEBREW) {
                return true;
            }
            if ("th".equals(lang) && script == Character.UnicodeScript.THAI) {
                return true;
            }
        }
        return false;
    }

    private static RecognitionCandidate parseConfidence(String text, String detailedJson) {
        if (detailedJson == null || detailedJson.trim().isEmpty()) {
            return new RecognitionCandidate(text, -1.0, -1.0);
        }
        double nBestConfidence = -1.0;
        double wordConfidenceSum = 0.0;
        int wordCount = 0;
        try (JsonReader reader = JsonProviders.createReader(detailedJson)) {
            if (reader.nextToken() == JsonToken.START_OBJECT) {
                while (reader.nextToken() != JsonToken.END_OBJECT) {
                    String field = reader.getFieldName();
                    reader.nextToken();
                    if ("NBest".equals(field) && reader.currentToken() == JsonToken.START_ARRAY) {
                        boolean readFirst = false;
                        while (reader.nextToken() != JsonToken.END_ARRAY) {
                            if (!readFirst && reader.currentToken() == JsonToken.START_OBJECT) {
                                readFirst = true;
                                while (reader.nextToken() != JsonToken.END_OBJECT) {
                                    String nbField = reader.getFieldName();
                                    reader.nextToken();
                                    if ("Confidence".equals(nbField) && reader.currentToken() == JsonToken.NUMBER) {
                                        nBestConfidence = reader.getDouble();
                                    } else if ("Words".equals(nbField) && reader.currentToken() == JsonToken.START_ARRAY) {
                                        while (reader.nextToken() != JsonToken.END_ARRAY) {
                                            if (reader.currentToken() == JsonToken.START_OBJECT) {
                                                while (reader.nextToken() != JsonToken.END_OBJECT) {
                                                    String wField = reader.getFieldName();
                                                    reader.nextToken();
                                                    if ("Confidence".equals(wField)
                                                        && reader.currentToken() == JsonToken.NUMBER) {
                                                        wordConfidenceSum += reader.getDouble();
                                                        wordCount++;
                                                    } else {
                                                        reader.skipChildren();
                                                    }
                                                }
                                            } else {
                                                reader.skipChildren();
                                            }
                                        }
                                    } else {
                                        reader.skipChildren();
                                    }
                                }
                            } else {
                                reader.skipChildren();
                            }
                        }
                    } else {
                        reader.skipChildren();
                    }
                }
            }
        } catch (IOException ignored) {
            // Fall back to neutral confidence if detailed JSON cannot be parsed.
        }
        double avgWord = wordCount > 0 ? wordConfidenceSum / wordCount : -1.0;
        return new RecognitionCandidate(text, nBestConfidence, avgWord);
    }

    private static PreparedRecognitionModel prepareModel(LocalModelManifest.SpeechModelEntry entry, File modelDir,
        ModelKeyProvider keyProvider) {
        if (!modelDir.exists()) {
            throw new IllegalArgumentException(
                "Embedded STT model path does not exist: " + modelDir.getAbsolutePath());
        }
        EmbeddedSpeechConfig config = EmbeddedSpeechConfig.fromPath(modelDir.getAbsolutePath());
        try {
            List<SpeechRecognitionModel> discovered = config.getSpeechRecognitionModels();
            String resolvedName = entry.getName();
            List<String> locales = new ArrayList<>();
            if (discovered != null) {
                try {
                    for (SpeechRecognitionModel model : discovered) {
                        if (resolvedName == null || resolvedName.equals(model.getName())) {
                            resolvedName = model.getName();
                            if (model.getLocales() != null) {
                                locales.addAll(model.getLocales());
                            }
                            break;
                        }
                    }
                } finally {
                    for (SpeechRecognitionModel model : discovered) {
                        model.close();
                    }
                }
            }
            if (resolvedName == null || resolvedName.trim().isEmpty()) {
                throw new IllegalArgumentException(
                    "No embedded STT model could be discovered in: " + modelDir.getAbsolutePath());
            }
            if (locales.isEmpty() && entry.getLocale() != null) {
                locales.add(entry.getLocale());
            }
            String key = keyProvider.getKey(entry.getId());
            config.setSpeechRecognitionModel(resolvedName, key == null ? "" : key);
            config.setSpeechRecognitionOutputFormat(OutputFormat.Detailed);
            return new PreparedRecognitionModel(entry.getLocale(), locales, config);
        } catch (RuntimeException error) {
            config.close();
            throw error;
        }
    }

    private static void closeQuietly(List<PreparedRecognitionModel> list) {
        for (PreparedRecognitionModel model : list) {
            try {
                model.config.close();
            } catch (RuntimeException ignored) {
                // Continue closing remaining native configs.
            }
        }
    }

    private static final class RecognitionCandidate {
        private final String text;
        private final double nBestConfidence;
        private final double avgWordConfidence;

        private RecognitionCandidate(String text, double nBestConfidence, double avgWordConfidence) {
            this.text = text;
            this.nBestConfidence = nBestConfidence;
            this.avgWordConfidence = avgWordConfidence;
        }
    }

    private static final class PreparedRecognitionModel {
        private final String declaredLocale;
        private final List<String> locales;
        private final EmbeddedSpeechConfig config;

        private PreparedRecognitionModel(String declaredLocale, List<String> locales, EmbeddedSpeechConfig config) {
            this.declaredLocale = declaredLocale;
            this.locales = Collections.unmodifiableList(new ArrayList<>(locales));
            this.config = config;
        }

        private String primaryLanguage() {
            String loc = declaredLocale != null ? declaredLocale : (locales.isEmpty() ? null : locales.get(0));
            return loc == null ? "" : languagePrefix(loc).toLowerCase(Locale.ROOT);
        }

        private boolean matchesLocale(String target) {
            if (declaredLocale != null && declaredLocale.equalsIgnoreCase(target)) {
                return true;
            }
            String targetLang = languagePrefix(target);
            for (String loc : locales) {
                if (loc.equalsIgnoreCase(target) || languagePrefix(loc).equalsIgnoreCase(targetLang)) {
                    return true;
                }
            }
            return declaredLocale != null && languagePrefix(declaredLocale).equalsIgnoreCase(targetLang);
        }

        private static String languagePrefix(String locale) {
            int dash = locale.indexOf('-');
            return dash > 0 ? locale.substring(0, dash) : locale;
        }
    }
}
