// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

package com.azure.ai.agents;

import com.azure.ai.agents.HybridVoiceAgentClient.ToolCall;
import com.azure.ai.agents.models.VoiceAgentFunctionTool;
import com.azure.core.util.BinaryData;
import com.azure.core.util.logging.ClientLogger;
import com.azure.json.JsonProviders;
import com.azure.json.JsonReader;
import com.azure.json.JsonToken;
import com.azure.json.JsonWriter;
import okhttp3.HttpUrl;
import okhttp3.MediaType;
import okhttp3.OkHttpClient;
import okhttp3.Request;
import okhttp3.RequestBody;
import okhttp3.Response;
import okhttp3.ResponseBody;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.TimeUnit;
import java.util.function.Function;

/**
 * {@link LocalIntentModel} implementation calling any local OpenAI-compatible {@code /v1/chat/completions}
 * endpoint (such as {@code llama-server}, Ollama, or an on-device HTTP model host) with strict JSON-schema
 * tool selection derived from the registered {@link VoiceAgentFunctionTool} definitions.
 */
public final class OpenAiCompatibleLocalIntentModel implements LocalIntentModel {
    private static final ClientLogger LOGGER = new ClientLogger(OpenAiCompatibleLocalIntentModel.class);
    private static final MediaType JSON_MEDIA_TYPE = MediaType.get("application/json; charset=utf-8");
    private static final String DEFAULT_SCHEMA_NAME = "tool_decision";
    private static final String DEFAULT_UNSUPPORTED_NAME = "unsupported";
    private static final int DEFAULT_MAX_TOKENS = 96;
    private static final int DEFAULT_MAX_RESPONSE_BYTES = 64 * 1024;
    private static final Duration DEFAULT_TIMEOUT = Duration.ofSeconds(20);
    private static final String EMPTY_OBJECT_SCHEMA = "{\"type\":\"object\",\"additionalProperties\":false}";
    private static final String DEFAULT_SYSTEM_PROMPT
        = "Choose the single action matching ONLY the user's latest message using the provided tool schemas. "
            + "Use any provided state or handoff context to resolve relative requests, and choose \""
            + DEFAULT_UNSUPPORTED_NAME + "\" if the request is unsupported, ambiguous, or missing required context.";
    private static final Set<String> RESERVED_REQUEST_FIELDS = Collections.unmodifiableSet(
        new HashSet<>(Arrays.asList("model", "messages", "response_format", "temperature", "max_tokens")));

    private final HttpUrl endpoint;
    private final String model;
    private final String systemPrompt;
    private final List<FewShotExample> fewShots;
    private final Function<HandoffContext, String> stateFormatter;
    private final Map<String, Object> requestOptions;
    private final String schemaName;
    private final String unsupportedToolName;
    private final int maxTokens;
    private final double temperature;
    private final int maxResponseBytes;
    private final String apiKey;
    private final OkHttpClient httpClient;
    private final boolean ownsHttpClient;

    private OpenAiCompatibleLocalIntentModel(Builder builder) {
        this.endpoint = Objects.requireNonNull(builder.endpoint, "'endpoint' cannot be null.");
        this.model = requireNonBlank(builder.model, "'model' cannot be null or empty.");
        this.systemPrompt = builder.systemPrompt == null ? DEFAULT_SYSTEM_PROMPT : builder.systemPrompt;
        this.fewShots = Collections.unmodifiableList(new ArrayList<>(builder.fewShots));
        this.stateFormatter = builder.stateFormatter == null
            ? OpenAiCompatibleLocalIntentModel::defaultStateFormat
            : builder.stateFormatter;
        this.requestOptions = Collections.unmodifiableMap(new LinkedHashMap<>(builder.requestOptions));
        this.schemaName = builder.schemaName;
        this.unsupportedToolName = builder.unsupportedToolName;
        this.maxTokens = builder.maxTokens;
        this.temperature = builder.temperature;
        this.maxResponseBytes = builder.maxResponseBytes;
        this.apiKey = builder.apiKey;
        if (builder.httpClient != null) {
            this.httpClient = builder.httpClient;
            this.ownsHttpClient = false;
        } else {
            long timeoutMs = builder.timeout.toMillis();
            this.httpClient = new OkHttpClient.Builder().connectTimeout(timeoutMs, TimeUnit.MILLISECONDS)
                .readTimeout(timeoutMs, TimeUnit.MILLISECONDS)
                .writeTimeout(timeoutMs, TimeUnit.MILLISECONDS)
                .callTimeout(timeoutMs, TimeUnit.MILLISECONDS)
                .build();
            this.ownsHttpClient = true;
        }
    }

    @Override
    public ToolCall selectTool(String transcript, List<VoiceAgentFunctionTool> tools, HandoffContext handoff) {
        Objects.requireNonNull(transcript, "'transcript' cannot be null.");
        Objects.requireNonNull(tools, "'tools' cannot be null.");
        HandoffContext context = handoff == null ? HandoffContext.empty() : handoff;
        byte[] payload = buildRequestPayload(transcript, tools, context);
        byte[] responseBytes = executeRequest(payload);
        CompletionContent completion = parseCompletion(responseBytes);
        if (!"stop".equals(completion.finishReason)) {
            throw LOGGER.logExceptionAsError(
                new IllegalStateException("The local intent model returned an incomplete decision."));
        }
        return parseDecision(completion.content);
    }

    @Override
    public void close() {
        if (ownsHttpClient) {
            httpClient.dispatcher().executorService().shutdown();
            httpClient.connectionPool().evictAll();
        }
    }

    byte[] buildRequestPayload(String transcript, List<VoiceAgentFunctionTool> tools, HandoffContext handoff) {
        ByteArrayOutputStream output = new ByteArrayOutputStream(1024);
        try (JsonWriter writer = JsonProviders.createWriter(output)) {
            writer.writeStartObject();
            writer.writeStringField("model", model);
            writer.writeDoubleField("temperature", temperature);
            writer.writeIntField("max_tokens", maxTokens);
            for (Map.Entry<String, Object> option : requestOptions.entrySet()) {
                writer.writeFieldName(option.getKey());
                writeJsonValue(writer, option.getValue());
            }
            writer.writeStartArray("messages");
            writeMessage(writer, "system", systemPrompt);
            for (FewShotExample example : fewShots) {
                writeMessage(writer, "user", example.userMessage);
                writeMessage(writer, "assistant", example.assistantJson);
            }
            String statePrefix = stateFormatter.apply(handoff);
            String userContent = (statePrefix == null || statePrefix.trim().isEmpty())
                ? transcript
                : statePrefix + "\nUser: " + transcript;
            writeMessage(writer, "user", userContent);
            writer.writeEndArray();

            writer.writeStartObject("response_format");
            writer.writeStringField("type", "json_schema");
            writer.writeStartObject("json_schema");
            writer.writeStringField("name", schemaName);
            writer.writeBooleanField("strict", true);
            writer.writeStartObject("schema");
            writer.writeStartArray("oneOf");
            for (VoiceAgentFunctionTool tool : tools) {
                writeVariant(writer, tool.getName(), extractParametersSchema(tool));
            }
            writeVariant(writer, unsupportedToolName, EMPTY_OBJECT_SCHEMA);
            writer.writeEndArray();
            writer.writeEndObject();
            writer.writeEndObject();
            writer.writeEndObject();
            writer.writeEndObject();
            writer.flush();
            return output.toByteArray();
        } catch (IOException error) {
            throw LOGGER
                .logExceptionAsError(new IllegalStateException("Failed to serialize local intent request.", error));
        }
    }

    private byte[] executeRequest(byte[] payload) {
        Request.Builder requestBuilder = new Request.Builder().url(endpoint)
            .header("Content-Type", "application/json")
            .post(RequestBody.create(payload, JSON_MEDIA_TYPE));
        if (apiKey != null && !apiKey.isEmpty()) {
            requestBuilder.header("Authorization", "Bearer " + apiKey);
        }
        try (Response response = httpClient.newCall(requestBuilder.build()).execute()) {
            ResponseBody body = response.body();
            if (!response.isSuccessful() || body == null) {
                throw LOGGER.logExceptionAsError(
                    new IllegalStateException("Local intent endpoint returned HTTP " + response.code() + "."));
            }
            return readBounded(body.byteStream(), maxResponseBytes);
        } catch (IOException error) {
            throw LOGGER.logExceptionAsError(new IllegalStateException("Local intent endpoint is unavailable.", error));
        }
    }

    private CompletionContent parseCompletion(byte[] responseBytes) {
        try (JsonReader reader = JsonProviders.createReader(responseBytes)) {
            if (reader.nextToken() != JsonToken.START_OBJECT) {
                throw LOGGER
                    .logExceptionAsError(new IllegalStateException("Local intent response was not a JSON object."));
            }
            CompletionContent firstChoice = null;
            while (reader.nextToken() != JsonToken.END_OBJECT) {
                String fieldName = reader.getFieldName();
                reader.nextToken();
                if ("choices".equals(fieldName) && reader.currentToken() == JsonToken.START_ARRAY) {
                    while (reader.nextToken() != JsonToken.END_ARRAY) {
                        if (firstChoice == null && reader.currentToken() == JsonToken.START_OBJECT) {
                            firstChoice = readChoice(reader);
                        } else {
                            reader.skipChildren();
                        }
                    }
                } else {
                    reader.skipChildren();
                }
            }
            if (firstChoice == null) {
                throw LOGGER.logExceptionAsError(
                    new IllegalStateException("Local intent response did not contain any choices."));
            }
            return firstChoice;
        } catch (IOException error) {
            throw LOGGER
                .logExceptionAsError(new IllegalStateException("Local intent endpoint returned invalid JSON.", error));
        }
    }

    private static CompletionContent readChoice(JsonReader reader) throws IOException {
        String finishReason = null;
        String content = null;
        while (reader.nextToken() != JsonToken.END_OBJECT) {
            String fieldName = reader.getFieldName();
            reader.nextToken();
            if ("finish_reason".equals(fieldName) && reader.currentToken() == JsonToken.STRING) {
                finishReason = reader.getString();
            } else if ("message".equals(fieldName) && reader.currentToken() == JsonToken.START_OBJECT) {
                while (reader.nextToken() != JsonToken.END_OBJECT) {
                    String messageField = reader.getFieldName();
                    reader.nextToken();
                    if ("content".equals(messageField) && reader.currentToken() == JsonToken.STRING) {
                        content = reader.getString();
                    } else {
                        reader.skipChildren();
                    }
                }
            } else {
                reader.skipChildren();
            }
        }
        return new CompletionContent(finishReason, content);
    }

    private ToolCall parseDecision(String content) {
        if (content == null || content.trim().isEmpty()) {
            throw LOGGER
                .logExceptionAsError(new IllegalStateException("The local intent model returned an empty decision."));
        }
        try (JsonReader reader = JsonProviders.createReader(content)) {
            if (reader.nextToken() != JsonToken.START_OBJECT) {
                throw LOGGER.logExceptionAsError(
                    new IllegalStateException("The local intent model returned a non-object decision."));
            }
            String name = null;
            String argumentsJson = null;
            while (reader.nextToken() != JsonToken.END_OBJECT) {
                String fieldName = reader.getFieldName();
                reader.nextToken();
                if ("name".equals(fieldName) && reader.currentToken() == JsonToken.STRING) {
                    name = reader.getString();
                } else if ("arguments".equals(fieldName) && reader.currentToken() == JsonToken.START_OBJECT) {
                    argumentsJson = reader.readChildren();
                } else {
                    reader.skipChildren();
                }
            }
            if (name == null || argumentsJson == null) {
                throw LOGGER.logExceptionAsError(
                    new IllegalStateException("The local intent model returned an invalid decision."));
            }
            return unsupportedToolName.equals(name) ? null : new ToolCall(name, BinaryData.fromString(argumentsJson));
        } catch (IOException error) {
            throw LOGGER.logExceptionAsError(
                new IllegalStateException("The local intent model returned invalid decision JSON.", error));
        }
    }

    private static String extractParametersSchema(VoiceAgentFunctionTool tool) {
        BinaryData parameters = tool.getParameters();
        if (parameters == null) {
            return EMPTY_OBJECT_SCHEMA;
        }
        String raw = new String(parameters.toBytes(), StandardCharsets.UTF_8).trim();
        if (raw.isEmpty()) {
            return EMPTY_OBJECT_SCHEMA;
        }
        try (JsonReader reader = JsonProviders.createReader(raw)) {
            if (reader.nextToken() != JsonToken.START_OBJECT) {
                throw LOGGER.logExceptionAsError(new IllegalArgumentException(
                    "Tool '" + tool.getName() + "' parameters schema must be a JSON object."));
            }
            return reader.readChildren();
        } catch (IOException error) {
            throw LOGGER.logExceptionAsError(new IllegalArgumentException(
                "Tool '" + tool.getName() + "' parameters schema is not valid JSON.", error));
        }
    }

    private static void writeMessage(JsonWriter writer, String role, String content) throws IOException {
        writer.writeStartObject();
        writer.writeStringField("role", role);
        writer.writeStringField("content", content);
        writer.writeEndObject();
    }

    private static void writeVariant(JsonWriter writer, String name, String argumentsSchemaJson) throws IOException {
        writer.writeStartObject();
        writer.writeStringField("type", "object");
        writer.writeBooleanField("additionalProperties", false);
        writer.writeStartObject("properties");
        writer.writeStartObject("name");
        writer.writeStringField("const", name);
        writer.writeEndObject();
        writer.writeRawField("arguments", argumentsSchemaJson);
        writer.writeEndObject();
        writer.writeStartArray("required");
        writer.writeString("name");
        writer.writeString("arguments");
        writer.writeEndArray();
        writer.writeEndObject();
    }

    private static void writeJsonValue(JsonWriter writer, Object value) throws IOException {
        if (value == null) {
            writer.writeNull();
        } else if (value instanceof String) {
            writer.writeString((String) value);
        } else if (value instanceof Boolean) {
            writer.writeBoolean((Boolean) value);
        } else if (value instanceof Integer) {
            writer.writeInt((Integer) value);
        } else if (value instanceof Long) {
            writer.writeLong((Long) value);
        } else if (value instanceof Double) {
            writer.writeDouble((Double) value);
        } else if (value instanceof Float) {
            writer.writeFloat((Float) value);
        } else if (value instanceof Number) {
            writer.writeNumber((Number) value);
        } else if (value instanceof Map<?, ?>) {
            writer.writeStartObject();
            for (Map.Entry<?, ?> entry : ((Map<?, ?>) value).entrySet()) {
                writer.writeFieldName(String.valueOf(entry.getKey()));
                writeJsonValue(writer, entry.getValue());
            }
            writer.writeEndObject();
        } else if (value instanceof Iterable<?>) {
            writer.writeStartArray();
            for (Object item : (Iterable<?>) value) {
                writeJsonValue(writer, item);
            }
            writer.writeEndArray();
        } else {
            throw LOGGER.logExceptionAsError(
                new IllegalArgumentException("Unsupported request option value type: " + value.getClass().getName()));
        }
    }

    private static byte[] readBounded(InputStream input, int maxBytes) throws IOException {
        ByteArrayOutputStream buffer = new ByteArrayOutputStream();
        byte[] chunk = new byte[4096];
        int total = 0;
        int read;
        while ((read = input.read(chunk)) != -1) {
            total += read;
            if (total > maxBytes) {
                throw LOGGER.logExceptionAsError(
                    new IllegalStateException("Local intent response exceeded its maximum byte limit."));
            }
            buffer.write(chunk, 0, read);
        }
        return buffer.toByteArray();
    }

    private static String defaultStateFormat(HandoffContext handoff) {
        if (handoff == null || !handoff.hasContext()) {
            return "";
        }
        if (handoff.getLatestVerifiedToolOutput() != null) {
            return "State: " + handoff.getLatestVerifiedToolOutput();
        }
        return "Context:\n" + handoff.getSummary();
    }

    private static String requireNonBlank(String value, String message) {
        if (value == null || value.trim().isEmpty()) {
            throw LOGGER.logExceptionAsError(new IllegalArgumentException(message));
        }
        return value.trim();
    }

    private static final class FewShotExample {
        private final String userMessage;
        private final String assistantJson;

        private FewShotExample(String userMessage, String assistantJson) {
            this.userMessage = userMessage;
            this.assistantJson = assistantJson;
        }
    }

    private static final class CompletionContent {
        private final String finishReason;
        private final String content;

        private CompletionContent(String finishReason, String content) {
            this.finishReason = finishReason;
            this.content = content;
        }
    }

    /** Fluent builder for {@link OpenAiCompatibleLocalIntentModel}. */
    public static final class Builder {
        private HttpUrl endpoint;
        private String model;
        private String systemPrompt;
        private final List<FewShotExample> fewShots = new ArrayList<>();
        private Function<HandoffContext, String> stateFormatter;
        private final Map<String, Object> requestOptions = new LinkedHashMap<>();
        private String schemaName = DEFAULT_SCHEMA_NAME;
        private String unsupportedToolName = DEFAULT_UNSUPPORTED_NAME;
        private int maxTokens = DEFAULT_MAX_TOKENS;
        private double temperature = 0.0;
        private Duration timeout = DEFAULT_TIMEOUT;
        private int maxResponseBytes = DEFAULT_MAX_RESPONSE_BYTES;
        private String apiKey;
        private OkHttpClient httpClient;

        /** Creates a builder. */
        public Builder() {
        }

        /**
         * Configures the full OpenAI-compatible chat completions URL (for example
         * {@code http://127.0.0.1:8080/v1/chat/completions}).
         *
         * @param endpointUrl HTTP or HTTPS endpoint URL.
         * @return This builder.
         */
        public Builder endpoint(String endpointUrl) {
            String trimmed = requireNonBlank(endpointUrl, "'endpointUrl' cannot be null or empty.");
            HttpUrl parsed = HttpUrl.parse(trimmed);
            if (parsed == null) {
                throw LOGGER.logExceptionAsError(
                    new IllegalArgumentException("Invalid local intent endpoint URL: " + endpointUrl));
            }
            this.endpoint = parsed;
            return this;
        }

        /**
         * Convenience helper targeting {@code http://127.0.0.1:<port>/v1/chat/completions}.
         *
         * @param port Local TCP port in range 1..65535.
         * @return This builder.
         */
        public Builder localServer(int port) {
            if (port < 1 || port > 65535) {
                throw LOGGER.logExceptionAsError(
                    new IllegalArgumentException("Local intent server port must be between 1 and 65535."));
            }
            return endpoint("http://127.0.0.1:" + port + "/v1/chat/completions");
        }

        /**
         * Configures the model identifier passed in the {@code model} field.
         *
         * @param model Model identifier (for example {@code qwen3-0.6b}).
         * @return This builder.
         */
        public Builder model(String model) {
            this.model = requireNonBlank(model, "'model' cannot be null or empty.");
            return this;
        }

        /**
         * Overrides the default system prompt used to guide tool selection.
         *
         * @param systemPrompt Custom system prompt text.
         * @return This builder.
         */
        public Builder systemPrompt(String systemPrompt) {
            this.systemPrompt = requireNonBlank(systemPrompt, "'systemPrompt' cannot be null or empty.");
            return this;
        }

        /**
         * Appends a few-shot (user message, assistant JSON decision) pair before the active user turn.
         *
         * @param userMessage Example user message (optionally including a {@code State:} line).
         * @param assistantJson Expected JSON decision string.
         * @return This builder.
         */
        public Builder addFewShot(String userMessage, String assistantJson) {
            this.fewShots.add(new FewShotExample(requireNonBlank(userMessage, "'userMessage' cannot be null or empty."),
                requireNonBlank(assistantJson, "'assistantJson' cannot be null or empty.")));
            return this;
        }

        /**
         * Configures a custom formatter turning {@link HandoffContext} into a concise prefix before the user turn.
         *
         * @param stateFormatter Formatter returning a prefix string, or empty/null to omit state.
         * @return This builder.
         */
        public Builder stateFormatter(Function<HandoffContext, String> stateFormatter) {
            this.stateFormatter = Objects.requireNonNull(stateFormatter, "'stateFormatter' cannot be null.");
            return this;
        }

        /**
         * Adds a runtime- or model-specific top-level JSON field to the chat completion request (for example
         * {@code chat_template_kwargs} for Qwen3 thinking-mode control) without coupling the SDK to any specific model.
         *
         * @param key Top-level JSON property name.
         * @param value JSON-serializable primitive, {@link Map}, or {@link Iterable} value.
         * @return This builder.
         */
        public Builder requestOption(String key, Object value) {
            String trimmed = requireNonBlank(key, "'key' cannot be null or empty.");
            if (RESERVED_REQUEST_FIELDS.contains(trimmed)) {
                throw LOGGER.logExceptionAsError(new IllegalArgumentException(
                    "Cannot override reserved completion field '" + trimmed + "' via requestOption."));
            }
            this.requestOptions.put(trimmed, value);
            return this;
        }

        /**
         * Sets the JSON schema name reported in {@code response_format.json_schema.name}.
         *
         * @param schemaName Schema name (default {@code tool_decision}).
         * @return This builder.
         */
        public Builder schemaName(String schemaName) {
            this.schemaName = requireNonBlank(schemaName, "'schemaName' cannot be null or empty.");
            return this;
        }

        /**
         * Sets the synthetic tool name emitted when no registered tool matches the user's request.
         *
         * @param unsupportedToolName Sentinel name (default {@code unsupported}).
         * @return This builder.
         */
        public Builder unsupportedToolName(String unsupportedToolName) {
            this.unsupportedToolName
                = requireNonBlank(unsupportedToolName, "'unsupportedToolName' cannot be null or empty.");
            return this;
        }

        /**
         * Sets the maximum completion tokens (default 96).
         *
         * @param maxTokens Positive token count.
         * @return This builder.
         */
        public Builder maxTokens(int maxTokens) {
            if (maxTokens <= 0) {
                throw LOGGER.logExceptionAsError(new IllegalArgumentException("'maxTokens' must be positive."));
            }
            this.maxTokens = maxTokens;
            return this;
        }

        /**
         * Sets the sampling temperature (default 0.0 for deterministic tool selection).
         *
         * @param temperature Non-negative sampling temperature.
         * @return This builder.
         */
        public Builder temperature(double temperature) {
            if (temperature < 0.0 || Double.isNaN(temperature) || Double.isInfinite(temperature)) {
                throw LOGGER.logExceptionAsError(
                    new IllegalArgumentException("'temperature' must be a finite non-negative number."));
            }
            this.temperature = temperature;
            return this;
        }

        /**
         * Sets the HTTP request timeout (default 20 seconds).
         *
         * @param timeout Positive duration.
         * @return This builder.
         */
        public Builder timeout(Duration timeout) {
            Objects.requireNonNull(timeout, "'timeout' cannot be null.");
            if (timeout.isZero() || timeout.isNegative()) {
                throw LOGGER.logExceptionAsError(new IllegalArgumentException("'timeout' must be positive."));
            }
            this.timeout = timeout;
            return this;
        }

        /**
         * Sets the maximum accepted HTTP response size in bytes (default 64 KiB).
         *
         * @param maxResponseBytes Positive byte limit.
         * @return This builder.
         */
        public Builder maxResponseBytes(int maxResponseBytes) {
            if (maxResponseBytes <= 0) {
                throw LOGGER.logExceptionAsError(new IllegalArgumentException("'maxResponseBytes' must be positive."));
            }
            this.maxResponseBytes = maxResponseBytes;
            return this;
        }

        /**
         * Configures an optional Bearer API key for authenticated local or LAN runtimes.
         *
         * @param apiKey Optional API key, or {@code null} for unauthenticated loopback servers.
         * @return This builder.
         */
        public Builder apiKey(String apiKey) {
            this.apiKey = apiKey;
            return this;
        }

        Builder httpClient(OkHttpClient httpClient) {
            this.httpClient = Objects.requireNonNull(httpClient, "'httpClient' cannot be null.");
            return this;
        }

        /**
         * Builds the {@link OpenAiCompatibleLocalIntentModel}.
         *
         * @return Configured {@link OpenAiCompatibleLocalIntentModel}.
         */
        public OpenAiCompatibleLocalIntentModel build() {
            return new OpenAiCompatibleLocalIntentModel(this);
        }
    }
}
