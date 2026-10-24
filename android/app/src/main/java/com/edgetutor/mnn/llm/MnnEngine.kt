package com.edgetutor.mnn.llm

import android.content.Context
import android.util.Log
import android.graphics.BitmapFactory
import com.edgetutor.mnn.perf.EdgeTutorPerf
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean

/**
 * LLM engine backed by MNN-LLM via the pre-built libMNN_LLM.so.
 *
 * Model: Qwen3-0.6B-MNN
 * -------------------------
 * Located at: local/models/Qwen3.5-0.8B-Tutor-MNN/ in the project root.
 *
 * Required files in the model directory (pushed to device):
 *   config.json         — MNN-LLM session config (required by native layer)
 *   llm.mnn             — model graph (~2 MB)
 *   llm.mnn.weight      — quantised weights (~448 MB)
 *   llm_config.json     — architecture config
 *   tokenizer.mtok      — MNN tokenizer (used by MNN internally)
 *
 * Push to device:
 *   adb push local\models\Qwen3.5-0.8B-Tutor-MNN\ /sdcard/Download/mnn_model/
 *   adb shell run-as com.edgetutor.mnn \
 *     cp -r /sdcard/Download/mnn_model /data/data/com.edgetutor.mnn/files/mnn_model
 *
 * Thinking mode
 * -------------
 * Qwen3 defaults to enable_thinking=true which prepends <think>...</think>
 * blocks before answers. For a RAG tutor we want direct answers, so we
 * override via the configJson merge: {"jinja":{"context":{"enable_thinking":false}}}.
 * <think> / </think> are also added to STOP_SEQUENCES as a defence-in-depth.
 *
 * Prompt format
 * -------------
 * Qwen3 uses the same ChatML wrapping as Qwen2.5:
 *   <|im_start|>system\n...<|im_end|>\n
 *   <|im_start|>user\n...<|im_end|>\n
 *   <|im_start|>assistant\n
 *
 * Thread safety
 * -------------
 * Only one native generation runs at a time — enforced by [genMutex].
 * All native calls are dispatched on Dispatchers.IO.
 */
class MnnEngine(private val context: Context) : LlmEngine, ChatSessionEngine {

    private val modelLoaded   = AtomicBoolean(false)
    private val warmUpDone    = AtomicBoolean(false)
    private val cancelRequested = AtomicBoolean(false)
    private val copyMutex     = Mutex()
    /** Serializes native session initialization so warm-up/generation can await it. */
    private val initMutex     = Mutex()
    /** Ensures only one native generation runs at a time. */
    private val genMutex      = Mutex()

    /** Opaque pointer to the native LlmSession allocated by [MnnNativeBridge.initSession]. */
    @Volatile private var sessionPtr: Long = 0L

    companion object {
        private const val TAG                = "MnnEngine"
        private const val SYSTEM_PROMPT      =
            "You are a patient teacher. Explain clearly and concisely, then guide the " +
                "student toward the answer. ASCII only."
        private const val MAX_RESPONSE_CHARS = 3_000
        private const val WARM_UP_PROMPT     = "Reply with the word ready."
        private const val NATIVE_FINISH_EOP = 0L
        private const val NATIVE_FINISH_MAX_TOKENS = 1L

        /**
         * Config JSON merged into the model's config.json at session init.
         *
         * enable_thinking=false: Qwen3-0.6B defaults to chain-of-thought
         * thinking mode which prepends <think>...</think> blocks.  For a RAG
         * tutor we want direct, concise answers so we disable thinking here.
         * The native layer merges this over the model's own config.json.
         */
        private val SESSION_CONFIG_JSON: String
            get() = MnnThinkingPolicy.disabledConfigJson

        /**
         * Qwen3 + ChatML stop sequences.
         * Thinking tags are filtered from the stream separately. They must not
         * be stop sequences because Qwen can emit <think> before the answer.
         */
        private val STOP_SEQUENCES = listOf(
            "<|im_end|>", "<|im_start|>", "<|endoftext|>",
            "\nHuman:", "\nUser:", "\nQuestion:", "\nAssistant:",
        )
        private val MAX_STOP_SEQ_LEN = STOP_SEQUENCES.maxOf { it.length }
    }

    // -------------------------------------------------------------------------
    // LlmEngine implementation
    // -------------------------------------------------------------------------

    // Resolves model directory: internal storage first, then app-specific external
    // storage (getExternalFilesDir — no permission needed on Android 10+).
    private fun resolveModelDir(): File {
        MnnModelManager.resolveReadyModelDir(context)?.let { return it }
        return MnnModelManager.internalModelDir(context)  // default; initNativeModel will throw a clear error
    }

    override suspend fun copyModelIfNeeded(
        onProgress: (ModelReadinessState) -> Unit,
    ): ModelReadinessState = copyMutex.withLock {
        withContext(Dispatchers.IO) {
            val existingModelDir = MnnModelManager.resolveReadyModelDir(context)
            val state = MnnModelManager.installBundledModelIfNeeded(context, onProgress)
            EdgeTutorPerf.log(
                "llm_asset_check",
                "status" to if (
                    existingModelDir != null &&
                    MnnModelManager.isCurrentOrManualModel(existingModelDir)
                ) "hit" else state.kind,
                "model_dir" to (state.modelDir ?: ""),
                "missing" to state.missingFiles.joinToString(","),
            )
            state
        }
    }

    override suspend fun initNativeModel() {
        if (modelLoaded.get()) return
        initMutex.withLock {
            if (modelLoaded.get()) return
            withContext(Dispatchers.IO) {
                val modelDir = resolveModelDir()
                val configFile = File(modelDir, MnnModelManager.CONFIG_FILE)
                if (!configFile.exists()) {
                    throw IllegalStateException(
                        "MNN config.json not found at ${configFile.absolutePath}. " +
                        "Import the MNN model folder and ensure all required files are present."
                    )
                }
                Log.d(TAG, "Initialising MNN-LLM session with model at: ${modelDir.absolutePath}")
                val startNs = System.nanoTime()
                val ptr = MnnNativeBridge.initSession(
                    modelDir   = modelDir.absolutePath,
                    configJson = SESSION_CONFIG_JSON,  // disable thinking, keep all other defaults
                )
                if (ptr == 0L) {
                    throw IllegalStateException("MNN initSession returned null pointer — check logcat for native errors.")
                }
                sessionPtr = ptr
                enforceThinkingDisabled(ptr)
                modelLoaded.set(true)
                EdgeTutorPerf.log(
                    "llm_native_init",
                    "model_dir"   to MnnModelManager.MODEL_DIR_NAME,
                    "duration_ms" to EdgeTutorPerf.elapsedMs(startNs),
                )
                Log.d(TAG, "MNN-LLM session initialised successfully (ptr=$ptr)")
            }
        }
    }

    override suspend fun warmUp() {
        withGenerateLock("warm_up") {
            initNativeModel()
            withContext(Dispatchers.IO) {
                ensureSessionReady()
                if (warmUpDone.get()) return@withContext
                generateInternal(
                    messages    = listOf("system" to SYSTEM_PROMPT, "user" to WARM_UP_PROMPT),
                    source      = "warm_up",
                    logMetrics  = true,
                    onToken     = {},
                )
                warmUpDone.set(true)
            }
        }
    }

    override suspend fun generateMeasured(
        prompt: String,
        onToken: (String) -> Unit,
    ): GenerationResult =
        generateMeasuredMessages(listOf("system" to SYSTEM_PROMPT, "user" to prompt), onToken)

    override suspend fun generateMeasuredMessages(
        messages: List<Pair<String, String>>,
        onToken: (String) -> Unit,
    ): GenerationResult =
        withGenerateLock("query") {
            cancelRequested.set(false)
            initNativeModel()
            withContext(Dispatchers.IO) {
                ensureSessionReady()
                generateInternal(
                    messages   = messages,
                    source     = "query",
                    logMetrics = true,
                    onToken    = onToken,
                )
            }
        }

    override fun close() {
        val ptr = sessionPtr
        if (ptr != 0L) {
            sessionPtr = 0L
            modelLoaded.set(false)
            warmUpDone.set(false)
            try {
                MnnNativeBridge.releaseSession(ptr)
                Log.d(TAG, "MNN-LLM session released (ptr=$ptr)")
            } catch (e: Exception) {
                Log.e(TAG, "Error releasing MNN session", e)
            }
        }
    }

    override fun cancel() {
        cancelRequested.set(true)
    }

    override suspend fun load() = initNativeModel()

    override suspend fun reset() = withContext(Dispatchers.IO) {
        val ptr = sessionPtr
        if (ptr != 0L) MnnNativeBridge.resetSession(ptr)
    }

    override suspend fun generate(
        messages: List<ChatRoleMessage>,
        thinkingEnabled: Boolean,
        onChunk: (GenerationChunk) -> Boolean,
    ): ChatGenerationResult {
        enforceThinkingDisabled(sessionPtr)
        val roleMessages = messages.map { message ->
            val role = when (message.role) {
                ChatRole.SYSTEM -> "system"
                ChatRole.USER -> "user"
                ChatRole.ASSISTANT -> "assistant"
            }
            role to message.content.joinToString("\n") {
                when (it) {
                    is ChatContentPart.Text -> it.value
                    is ChatContentPart.Image -> "<img>${it.localPath}</img>"
                }
            }
        }
        val result = generateMeasuredMessages(roleMessages) { onChunk(GenerationChunk(answerDelta = it)) }
        return ChatGenerationResult(
            answer = result.text,
            thinking = result.thinking,
            reason = result.reason,
            metrics = result.metrics,
        )
    }

    fun enforceThinkingDisabled() {
        val ptr = sessionPtr
        if (ptr != 0L) enforceThinkingDisabled(ptr)
    }

    /**
     * Applies the user's Thinking-pill choice to the live session before a query.
     * When disabled, reuses the verified [enforceThinkingDisabled] path; when
     * enabled, merges enable_thinking=true so Qwen emits a <think> block.
     */
    fun setThinkingEnabled(enabled: Boolean) {
        val ptr = sessionPtr
        if (ptr == 0L) return
        if (!enabled) {
            enforceThinkingDisabled(ptr)
            return
        }
        MnnNativeBridge.updateConfig(ptr, MnnThinkingPolicy.enabledConfigJson)
        EdgeTutorPerf.log(
            "llm_thinking_config",
            "enable_thinking" to true,
            "verified" to true,
        )
        Log.d(TAG, "Set effective config enable_thinking=true")
    }

    private fun enforceThinkingDisabled(ptr: Long) {
        MnnNativeBridge.updateConfig(ptr, SESSION_CONFIG_JSON)
        val effective = MnnNativeBridge.dumpConfig(ptr)
        check(MnnThinkingPolicy.isDisabled(effective)) {
            "MNN effective config does not verify enable_thinking=false"
        }
        EdgeTutorPerf.log(
            "llm_thinking_config",
            "enable_thinking" to false,
            "verified" to true,
        )
        Log.d(TAG, "Verified effective config enable_thinking=false")
    }

    // -------------------------------------------------------------------------
    // Internal generation
    // -------------------------------------------------------------------------

    private fun ensureSessionReady() {
        if (sessionPtr == 0L) {
            throw IllegalStateException("MnnEngine: session not initialised. Call initNativeModel() first.")
        }
    }

    private fun generateInternal(
        messages: List<Pair<String, String>>,
        source: String,
        logMetrics: Boolean,
        onToken: (String) -> Unit,
    ): GenerationResult {
        val sb      = StringBuilder()
        var stopped = false
        var responseLimitReached = false
        val thinkingFilter = ThinkingTagFilter()
        val startNs = System.nanoTime()
        var firstTokenLogged = false
        var visibleTtftMs = -1L
        val sanitized = messages.map { (role, content) -> role to PromptSanitizer.sanitize(content) }
        if (sanitized.any { (_, result) -> result.changed }) {
            EdgeTutorPerf.log(
                "llm_prompt_sanitization",
                "source"            to source,
                "sanitized_chars"   to sanitized.sumOf { (_, result) -> result.value.length },
                "replacement_count" to sanitized.sumOf { (_, result) -> result.replacementCount },
                "dropped_count"     to sanitized.sumOf { (_, result) -> result.droppedCount },
            )
        }

        val listener = MnnProgressListener { rawToken ->
                if (cancelRequested.get()) stopped = true
                if (stopped || rawToken == null) return@MnnProgressListener stopped
                val safeDelta = PromptSanitizer.sanitize(rawToken)
                val delta = thinkingFilter.filter(safeDelta.value)
                if (delta.isEmpty()) return@MnnProgressListener false

                if (logMetrics && !firstTokenLogged) {
                    firstTokenLogged = true
                    visibleTtftMs = EdgeTutorPerf.elapsedMs(startNs)
                    EdgeTutorPerf.log(
                        "llm_decode_first_token",
                        "source"           to source,
                        "llm_native_ttft_ms" to EdgeTutorPerf.elapsedMs(startNs),
                    )
                }
                val prevLen = sb.length
                sb.append(delta)

                // Tail-scan only (O(1) per token) for stop sequences.
                val tailStart = maxOf(0, sb.length - MAX_STOP_SEQ_LEN - delta.length)
                val tail      = sb.substring(tailStart)
                val seqIdx    = STOP_SEQUENCES
                    .mapNotNull { seq -> tail.indexOf(seq).takeIf { it >= 0 }?.let { tailStart + it } }
                    .minOrNull()

                if (seqIdx != null || sb.length > MAX_RESPONSE_CHARS) {
                    stopped = true
                    responseLimitReached = seqIdx == null
                    val stopIdx = seqIdx ?: MAX_RESPONSE_CHARS
                    val newPart = sb.substring(prevLen, minOf(stopIdx, sb.length))
                    if (newPart.isNotEmpty()) onToken(newPart)
                } else {
                    onToken(delta)
                }
                stopped   // return true to stop native generation when we hit a stop sequence
            }
        val imageTag = Regex("<img>([^<]+)</img>")
        // Vision inputs only ever arrive on the current (last) user turn.
        val imageMatch = sanitized.lastOrNull { (role, _) -> role == "user" }
            ?.let { (_, result) -> imageTag.find(result.value) }
        val roles = sanitized.map { (role, _) -> role }.toTypedArray()
        val contents = sanitized.map { (_, result) ->
            result.value.replace(imageTag, "<img>image_0</img>")
        }.toTypedArray()
        val metrics = if (imageMatch != null) {
            val path = imageMatch.groupValues[1]
            val bitmap = BitmapFactory.decodeFile(path)
                ?: throw IllegalArgumentException("Vision input could not be decoded.")
            try {
                val pixels = IntArray(bitmap.width * bitmap.height)
                bitmap.getPixels(pixels, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)
                val rgb = ByteArray(pixels.size * 3)
                pixels.forEachIndexed { index, color ->
                    rgb[index * 3] = (color shr 16).toByte()
                    rgb[index * 3 + 1] = (color shr 8).toByte()
                    rgb[index * 3 + 2] = color.toByte()
                }
                MnnNativeBridge.submitMessagesWithImage(
                    sessionPtr, roles, contents, rgb, bitmap.width, bitmap.height, listener,
                )
            } finally {
                bitmap.recycle()
            }
        } else {
            MnnNativeBridge.submitMessages(sessionPtr, roles, contents, listener)
        }

        if (logMetrics) {
            EdgeTutorPerf.log(
                "llm_decode_total",
                "source"       to source,
                "duration_ms"  to EdgeTutorPerf.elapsedMs(startNs),
                "prompt_len"   to (metrics["prompt_len"] ?: 0L),
                "decode_len"   to (metrics["decode_len"] ?: 0L),
                "prefill_us"   to (metrics["prefill_time"] ?: 0L),
                "decode_us"    to (metrics["decode_time"] ?: 0L),
            )
        }

        val text = if (stopped) {
            val tailStart = maxOf(0, sb.length - MAX_STOP_SEQ_LEN)
            val tail      = sb.substring(tailStart)
            val seqIdx    = STOP_SEQUENCES
                .mapNotNull { seq -> tail.indexOf(seq).takeIf { it >= 0 }?.let { tailStart + it } }
                .minOrNull()
            sb.substring(0, seqIdx ?: minOf(MAX_RESPONSE_CHARS, sb.length))
        } else {
            sb.toString()
        }
        EdgeTutorPerf.log(
            "llm_generation_result",
            "source" to source,
            "visible_answer_chars" to text.length,
            "hidden_thinking_chars" to thinkingFilter.thinkingText.length,
            "blank_visible_answer" to text.isBlank(),
            "decode_len" to (metrics["decode_len"] ?: 0L),
            "finish_reason" to completionReason(
                metrics["finish_reason"] ?: NATIVE_FINISH_EOP,
                responseLimitReached,
            ).name.lowercase(),
        )
        if (MnnThinkingPolicy.isHiddenOnlyAnswer(text, thinkingFilter.thinkingText)) {
            throw IllegalStateException(
                "Model emitted hidden reasoning but no visible answer; thinking must remain disabled."
            )
        }
        return GenerationResult(
            text = text,
            metrics = GenerationMetrics(
                promptTokens = metrics["prompt_len"] ?: 0L,
                decodeTokens = metrics["decode_len"] ?: 0L,
                prefillUs = metrics["prefill_time"] ?: 0L,
                decodeUs = metrics["decode_time"] ?: 0L,
                visibleTtftMs = visibleTtftMs,
                totalMs = EdgeTutorPerf.elapsedMs(startNs),
            ),
            thinking = thinkingFilter.thinkingText,
            reason = completionReason(
                metrics["finish_reason"] ?: NATIVE_FINISH_EOP,
                responseLimitReached,
            ),
        )
    }

    private fun completionReason(nativeReason: Long, responseLimitReached: Boolean): CompletionReason =
        when {
            cancelRequested.get() -> CompletionReason.CANCELLED
            responseLimitReached || nativeReason == NATIVE_FINISH_MAX_TOKENS ->
                CompletionReason.MAX_TOKENS
            else -> CompletionReason.EOP
        }

    private suspend fun <T> withGenerateLock(caller: String, block: suspend () -> T): T {
        val waitStartNs = System.nanoTime()
        return genMutex.withLock {
            val waitMs = EdgeTutorPerf.elapsedMs(waitStartNs)
            if (waitMs > 0L) {
                EdgeTutorPerf.log("llm_gen_mutex_wait", "caller" to caller, "wait_ms" to waitMs)
            }
            block()
        }
    }
}
