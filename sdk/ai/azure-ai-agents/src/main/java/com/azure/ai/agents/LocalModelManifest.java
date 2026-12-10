// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

package com.azure.ai.agents;

import com.azure.core.util.logging.ClientLogger;
import com.azure.json.JsonProviders;
import com.azure.json.JsonReader;
import com.azure.json.JsonToken;

import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;

/**
 * Pure-Java parser for an on-device {@code models.json} manifest declaring local STT models, TTS voices,
 * and an optional intent model configuration. Shared across desktop JVM and Android deployments.
 */
public final class LocalModelManifest {
    /** Default manifest filename inside a model bundle directory. */
    public static final String DEFAULT_MANIFEST_FILENAME = "models.json";

    private static final ClientLogger LOGGER = new ClientLogger(LocalModelManifest.class);

    private final File baseDirectory;
    private final int version;
    private final List<SpeechModelEntry> sttModels;
    private final List<VoiceModelEntry> ttsModels;
    private final IntentModelEntry intentModel;

    private LocalModelManifest(File baseDirectory, int version, List<SpeechModelEntry> sttModels,
        List<VoiceModelEntry> ttsModels, IntentModelEntry intentModel) {
        this.baseDirectory = baseDirectory;
        this.version = version;
        this.sttModels = Collections.unmodifiableList(new ArrayList<>(sttModels));
        this.ttsModels = Collections.unmodifiableList(new ArrayList<>(ttsModels));
        this.intentModel = intentModel;
    }

    /**
     * Loads {@code models.json} from the given model bundle directory.
     *
     * @param directory Directory containing {@code models.json} and relative model paths.
     * @return Parsed {@link LocalModelManifest}.
     * @throws IllegalArgumentException If the directory or manifest file does not exist or is invalid.
     */
    public static LocalModelManifest fromDirectory(File directory) {
        Objects.requireNonNull(directory, "'directory' cannot be null.");
        File manifestFile = new File(directory, DEFAULT_MANIFEST_FILENAME);
        return fromFile(manifestFile);
    }

    /**
     * Loads a model manifest from a specific JSON file and resolves relative paths against its parent directory.
     *
     * @param manifestFile Manifest JSON file.
     * @return Parsed {@link LocalModelManifest}.
     * @throws IllegalArgumentException If the file cannot be read or contains invalid JSON.
     */
    public static LocalModelManifest fromFile(File manifestFile) {
        Objects.requireNonNull(manifestFile, "'manifestFile' cannot be null.");
        if (!manifestFile.isFile()) {
            throw LOGGER.logExceptionAsError(
                new IllegalArgumentException("Model manifest file does not exist: " + manifestFile.getAbsolutePath()));
        }
        try (InputStream input = new FileInputStream(manifestFile)) {
            return parse(JsonProviders.createReader(input), manifestFile.getParentFile());
        } catch (IOException error) {
            throw LOGGER.logExceptionAsError(new IllegalArgumentException(
                "Failed to read model manifest: " + manifestFile.getAbsolutePath(), error));
        }
    }

    /**
     * Parses a model manifest from a JSON string.
     *
     * @param json Manifest JSON content.
     * @param baseDirectory Base directory used to resolve relative model paths, or {@code null}.
     * @return Parsed {@link LocalModelManifest}.
     * @throws IllegalArgumentException If the JSON is invalid.
     */
    public static LocalModelManifest fromJson(String json, File baseDirectory) {
        Objects.requireNonNull(json, "'json' cannot be null.");
        try (JsonReader reader = JsonProviders.createReader(json)) {
            return parse(reader, baseDirectory);
        } catch (IOException error) {
            throw LOGGER
                .logExceptionAsError(new IllegalArgumentException("Failed to parse model manifest JSON.", error));
        }
    }

    /**
     * Gets the base directory used to resolve relative model paths, or {@code null} if not backed by a directory.
     *
     * @return Base directory or {@code null}.
     */
    public File getBaseDirectory() {
        return baseDirectory;
    }

    /**
     * Gets the manifest schema version (defaults to 1).
     *
     * @return Schema version.
     */
    public int getVersion() {
        return version;
    }

    /**
     * Gets the declared local STT models in manifest order.
     *
     * @return Unmodifiable list of STT model entries.
     */
    public List<SpeechModelEntry> getSttModels() {
        return sttModels;
    }

    /**
     * Gets the declared local TTS voices in manifest order.
     *
     * @return Unmodifiable list of TTS voice entries.
     */
    public List<VoiceModelEntry> getTtsModels() {
        return ttsModels;
    }

    /**
     * Gets the optional local intent model declaration, or {@code null} if omitted.
     *
     * @return Intent model entry or {@code null}.
     */
    public IntentModelEntry getIntentModel() {
        return intentModel;
    }

    /**
     * Resolves an STT model entry's filesystem path against this manifest's base directory.
     *
     * @param entry STT model entry.
     * @return Resolved model file or directory.
     */
    public File resolvePath(SpeechModelEntry entry) {
        Objects.requireNonNull(entry, "'entry' cannot be null.");
        return resolveRelativeSafe(baseDirectory, entry.getPath());
    }

    /**
     * Resolves a TTS voice entry's filesystem path against this manifest's base directory.
     *
     * @param entry TTS voice entry.
     * @return Resolved voice file or directory.
     */
    public File resolvePath(VoiceModelEntry entry) {
        Objects.requireNonNull(entry, "'entry' cannot be null.");
        return resolveRelativeSafe(baseDirectory, entry.getPath());
    }

    /**
     * Resolves the intent model's filesystem path against this manifest's base directory, or returns {@code null}
     * if no intent model or path is declared.
     *
     * @return Resolved intent model file, or {@code null}.
     */
    public File resolveIntentPath() {
        if (intentModel == null || intentModel.getPath() == null || intentModel.getPath().isEmpty()) {
            return null;
        }
        return resolveRelativeSafe(baseDirectory, intentModel.getPath());
    }

    private static LocalModelManifest parse(JsonReader reader, File baseDirectory) throws IOException {
        if (reader.nextToken() != JsonToken.START_OBJECT) {
            throw new IllegalArgumentException("Model manifest root must be a JSON object.");
        }
        int version = 1;
        List<SpeechModelEntry> sttModels = new ArrayList<>();
        List<VoiceModelEntry> ttsModels = new ArrayList<>();
        IntentModelEntry intentModel = null;

        while (reader.nextToken() != JsonToken.END_OBJECT) {
            String fieldName = reader.getFieldName();
            reader.nextToken();
            if ("version".equals(fieldName) && reader.currentToken() == JsonToken.NUMBER) {
                version = reader.getInt();
            } else if ("stt".equals(fieldName) && reader.currentToken() == JsonToken.START_ARRAY) {
                while (reader.nextToken() != JsonToken.END_ARRAY) {
                    sttModels.add(readSpeechModelEntry(reader));
                }
            } else if ("tts".equals(fieldName) && reader.currentToken() == JsonToken.START_ARRAY) {
                while (reader.nextToken() != JsonToken.END_ARRAY) {
                    ttsModels.add(readVoiceModelEntry(reader));
                }
            } else if ("intent".equals(fieldName) && reader.currentToken() == JsonToken.START_OBJECT) {
                intentModel = readIntentModelEntry(reader);
            } else {
                reader.skipChildren();
            }
        }
        return new LocalModelManifest(baseDirectory, version, sttModels, ttsModels, intentModel);
    }

    private static SpeechModelEntry readSpeechModelEntry(JsonReader reader) throws IOException {
        if (reader.currentToken() != JsonToken.START_OBJECT) {
            throw new IllegalArgumentException("Each 'stt' entry must be a JSON object.");
        }
        String id = null;
        String locale = null;
        String name = null;
        String path = null;
        while (reader.nextToken() != JsonToken.END_OBJECT) {
            String field = reader.getFieldName();
            reader.nextToken();
            if ("id".equals(field) && reader.currentToken() == JsonToken.STRING) {
                id = reader.getString();
            } else if ("locale".equals(field) && reader.currentToken() == JsonToken.STRING) {
                locale = reader.getString();
            } else if ("name".equals(field) && reader.currentToken() == JsonToken.STRING) {
                name = reader.getString();
            } else if ("path".equals(field) && reader.currentToken() == JsonToken.STRING) {
                path = reader.getString();
            } else {
                reader.skipChildren();
            }
        }
        if (path == null || path.trim().isEmpty()) {
            throw new IllegalArgumentException("Each 'stt' manifest entry must declare a non-empty 'path'.");
        }
        String effectiveId = id != null && !id.trim().isEmpty()
            ? id.trim()
            : (name != null && !name.trim().isEmpty() ? name.trim() : path.trim());
        return new SpeechModelEntry(effectiveId, trimToNull(locale), trimToNull(name), path.trim());
    }

    private static VoiceModelEntry readVoiceModelEntry(JsonReader reader) throws IOException {
        if (reader.currentToken() != JsonToken.START_OBJECT) {
            throw new IllegalArgumentException("Each 'tts' entry must be a JSON object.");
        }
        String id = null;
        String locale = null;
        String voiceName = null;
        String path = null;
        while (reader.nextToken() != JsonToken.END_OBJECT) {
            String field = reader.getFieldName();
            reader.nextToken();
            if ("id".equals(field) && reader.currentToken() == JsonToken.STRING) {
                id = reader.getString();
            } else if ("locale".equals(field) && reader.currentToken() == JsonToken.STRING) {
                locale = reader.getString();
            } else if (("voiceName".equals(field) || "voice_name".equals(field) || "name".equals(field))
                && reader.currentToken() == JsonToken.STRING) {
                voiceName = reader.getString();
            } else if ("path".equals(field) && reader.currentToken() == JsonToken.STRING) {
                path = reader.getString();
            } else {
                reader.skipChildren();
            }
        }
        if (path == null || path.trim().isEmpty()) {
            throw new IllegalArgumentException("Each 'tts' manifest entry must declare a non-empty 'path'.");
        }
        String effectiveId = id != null && !id.trim().isEmpty()
            ? id.trim()
            : (voiceName != null && !voiceName.trim().isEmpty() ? voiceName.trim() : path.trim());
        return new VoiceModelEntry(effectiveId, trimToNull(locale), trimToNull(voiceName), path.trim());
    }

    private static IntentModelEntry readIntentModelEntry(JsonReader reader) throws IOException {
        String id = null;
        String type = null;
        String model = null;
        String endpoint = null;
        String path = null;
        while (reader.nextToken() != JsonToken.END_OBJECT) {
            String field = reader.getFieldName();
            reader.nextToken();
            if ("id".equals(field) && reader.currentToken() == JsonToken.STRING) {
                id = reader.getString();
            } else if ("type".equals(field) && reader.currentToken() == JsonToken.STRING) {
                type = reader.getString();
            } else if ("model".equals(field) && reader.currentToken() == JsonToken.STRING) {
                model = reader.getString();
            } else if ("endpoint".equals(field) && reader.currentToken() == JsonToken.STRING) {
                endpoint = reader.getString();
            } else if ("path".equals(field) && reader.currentToken() == JsonToken.STRING) {
                path = reader.getString();
            } else {
                reader.skipChildren();
            }
        }
        return new IntentModelEntry(trimToNull(id), trimToNull(type), trimToNull(model), trimToNull(endpoint),
            trimToNull(path));
    }

    static File resolveRelativeSafe(File baseDirectory, String declaredPath) {
        if (declaredPath == null || declaredPath.trim().isEmpty()) {
            throw LOGGER.logExceptionAsError(new IllegalArgumentException("Declared model path cannot be empty."));
        }
        File candidate = new File(declaredPath);
        if (candidate.isAbsolute() || baseDirectory == null) {
            return candidate;
        }
        try {
            File canonicalBase = baseDirectory.getCanonicalFile();
            File canonicalTarget = new File(canonicalBase, declaredPath).getCanonicalFile();
            String basePrefix = canonicalBase.getPath();
            String targetPath = canonicalTarget.getPath();
            if (!targetPath.equals(basePrefix) && !targetPath.startsWith(basePrefix + File.separator)) {
                throw LOGGER.logExceptionAsError(new IllegalArgumentException(
                    "Relative model path escapes the manifest base directory: " + declaredPath));
            }
            return canonicalTarget;
        } catch (IOException error) {
            throw LOGGER.logExceptionAsError(
                new IllegalArgumentException("Failed to resolve model path: " + declaredPath, error));
        }
    }

    private static String trimToNull(String value) {
        if (value == null) {
            return null;
        }
        String trimmed = value.trim();
        return trimmed.isEmpty() ? null : trimmed;
    }

    /** Manifest entry describing one local speech recognition model. */
    public static final class SpeechModelEntry {
        private final String id;
        private final String locale;
        private final String name;
        private final String path;

        /**
         * Creates a speech model entry.
         *
         * @param id Logical model identifier (also used for decryption key lookup).
         * @param locale Optional BCP-47 locale tag (for example {@code en-US} or {@code zh-CN}).
         * @param name Optional explicit Embedded Speech model name.
         * @param path Model directory path relative to the manifest directory or absolute.
         */
        public SpeechModelEntry(String id, String locale, String name, String path) {
            this.id = Objects.requireNonNull(id, "'id' cannot be null.");
            this.locale = locale;
            this.name = name;
            this.path = Objects.requireNonNull(path, "'path' cannot be null.");
        }

        /**
         * Gets the logical model identifier.
         *
         * @return Model identifier.
         */
        public String getId() {
            return id;
        }

        /**
         * Gets the optional BCP-47 locale tag.
         *
         * @return Locale tag or {@code null}.
         */
        public String getLocale() {
            return locale;
        }

        /**
         * Gets the optional explicit speech model name.
         *
         * @return Model name or {@code null}.
         */
        public String getName() {
            return name;
        }

        /**
         * Gets the declared model directory path.
         *
         * @return Model path.
         */
        public String getPath() {
            return path;
        }
    }

    /** Manifest entry describing one local text-to-speech voice model. */
    public static final class VoiceModelEntry {
        private final String id;
        private final String locale;
        private final String voiceName;
        private final String path;

        /**
         * Creates a voice model entry.
         *
         * @param id Logical voice identifier (also used for decryption key lookup).
         * @param locale Optional BCP-47 locale tag (for example {@code en-US} or {@code zh-CN}).
         * @param voiceName Optional explicit Embedded Speech voice name.
         * @param path Voice directory path relative to the manifest directory or absolute.
         */
        public VoiceModelEntry(String id, String locale, String voiceName, String path) {
            this.id = Objects.requireNonNull(id, "'id' cannot be null.");
            this.locale = locale;
            this.voiceName = voiceName;
            this.path = Objects.requireNonNull(path, "'path' cannot be null.");
        }

        /**
         * Gets the logical voice identifier.
         *
         * @return Voice identifier.
         */
        public String getId() {
            return id;
        }

        /**
         * Gets the optional BCP-47 locale tag.
         *
         * @return Locale tag or {@code null}.
         */
        public String getLocale() {
            return locale;
        }

        /**
         * Gets the optional explicit speech synthesis voice name.
         *
         * @return Voice name or {@code null}.
         */
        public String getVoiceName() {
            return voiceName;
        }

        /**
         * Gets the declared voice directory path.
         *
         * @return Voice path.
         */
        public String getPath() {
            return path;
        }
    }

    /** Manifest entry describing an optional local intent / small language model configuration. */
    public static final class IntentModelEntry {
        private final String id;
        private final String type;
        private final String model;
        private final String endpoint;
        private final String path;

        /**
         * Creates an intent model entry.
         *
         * @param id Optional logical identifier.
         * @param type Optional runtime type (for example {@code openai-http} or {@code llamacpp}).
         * @param model Optional model name (for example {@code qwen3-0.6b}).
         * @param endpoint Optional HTTP endpoint URL.
         * @param path Optional model weights path relative to the manifest directory or absolute.
         */
        public IntentModelEntry(String id, String type, String model, String endpoint, String path) {
            this.id = id;
            this.type = type;
            this.model = model;
            this.endpoint = endpoint;
            this.path = path;
        }

        /**
         * Gets the optional logical identifier.
         *
         * @return Identifier or {@code null}.
         */
        public String getId() {
            return id;
        }

        /**
         * Gets the optional intent runtime type.
         *
         * @return Runtime type or {@code null}.
         */
        public String getType() {
            return type;
        }

        /**
         * Gets the optional model name.
         *
         * @return Model name or {@code null}.
         */
        public String getModel() {
            return model;
        }

        /**
         * Gets the optional HTTP endpoint URL.
         *
         * @return Endpoint URL or {@code null}.
         */
        public String getEndpoint() {
            return endpoint;
        }

        /**
         * Gets the optional model file path.
         *
         * @return Model path or {@code null}.
         */
        public String getPath() {
            return path;
        }
    }
}
