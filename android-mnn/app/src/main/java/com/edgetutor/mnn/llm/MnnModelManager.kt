package com.edgetutor.mnn.llm

import android.content.Context
import android.net.Uri
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File

enum class ModelReadinessKind {
    MISSING,
    IMPORTING,
    READY,
    INCOMPLETE,
    ERROR,
}

data class ModelReadinessState(
    val kind: ModelReadinessKind,
    val modelDir: String? = null,
    val missingFiles: List<String> = emptyList(),
    val message: String? = null,
    val progressCurrent: Int = 0,
    val progressTotal: Int = 0,
) {
    val isReady: Boolean get() = kind == ModelReadinessKind.READY

    companion object {
        val Missing = ModelReadinessState(ModelReadinessKind.MISSING)
        val Importing = ModelReadinessState(ModelReadinessKind.IMPORTING)
    }
}

object MnnModelManager {
    const val MODEL_DIR_NAME = "mnn_model"
    const val BUNDLED_ASSET_DIR = "mnn_model"
    const val CONFIG_FILE = "config.json"
    internal const val MODEL_ID_FILE = ".edgetutor-model-id"
    internal const val BUNDLED_MODEL_ID = "qwen3.5-0.8b-tutor-mnn-v1"
    private const val MANUAL_MODEL_PREFIX = "manual:"

    val REQUIRED_FILES = listOf(
        "config.json",
        "llm_config.json",
        "tokenizer.mtok",
        "llm.mnn",
        "llm.mnn.weight",
        "visual.mnn",
        "visual.mnn.weight",
    )

    fun internalModelDir(context: Context): File =
        File(context.filesDir, MODEL_DIR_NAME)

    fun appExternalModelDir(context: Context): File? =
        context.getExternalFilesDir(null)?.let { File(it, MODEL_DIR_NAME) }

    fun resolveReadyModelDir(context: Context): File? {
        val internal = internalModelDir(context)
        if (validateModelDir(internal).isReady) return internal
        val external = appExternalModelDir(context)
        if (external != null && validateModelDir(external).isReady) return external
        return null
    }

    fun validate(context: Context): ModelReadinessState {
        val internal = internalModelDir(context)
        val internalState = validateModelDir(internal)
        if (internalState.isReady) return internalState

        val external = appExternalModelDir(context)
        if (external != null) {
            val externalState = validateModelDir(external)
            if (externalState.isReady) return externalState
        }

        return if (internal.exists() || external?.exists() == true) {
            internalState.copy(
                kind = ModelReadinessKind.INCOMPLETE,
                message = "Model files are incomplete.",
            )
        } else {
            ModelReadinessState.Missing
        }
    }

    fun validateModelDir(modelDir: File): ModelReadinessState {
        if (!modelDir.exists()) {
            return ModelReadinessState(
                kind = ModelReadinessKind.MISSING,
                modelDir = modelDir.absolutePath,
                missingFiles = REQUIRED_FILES,
            )
        }
        val missing = REQUIRED_FILES.filterNot { File(modelDir, it).isFile }
        return if (missing.isEmpty()) {
            ModelReadinessState(
                kind = ModelReadinessKind.READY,
                modelDir = modelDir.absolutePath,
            )
        } else {
            ModelReadinessState(
                kind = ModelReadinessKind.INCOMPLETE,
                modelDir = modelDir.absolutePath,
                missingFiles = missing,
                message = "Missing ${missing.size} required model file(s).",
            )
        }
    }

    suspend fun installBundledModelIfNeeded(
        context: Context,
        onProgress: (ModelReadinessState) -> Unit = {},
    ): ModelReadinessState = withContext(Dispatchers.IO) {
        val internal = internalModelDir(context)
        if (isCurrentOrManualModel(internal)) return@withContext validateModelDir(internal)
        val external = appExternalModelDir(context)
        if (external != null && isCurrentOrManualModel(external)) {
            return@withContext validateModelDir(external)
        }

        installModelFiles(
            targetDir = internal,
            openSource = { name ->
                context.assets.open("$BUNDLED_ASSET_DIR/$name")
            },
            onProgress = onProgress,
        )
    }

    /**
     * Installs a complete model through a sibling staging directory so an
     * interrupted first launch never exposes a partial model as ready.
     */
    internal fun installModelFiles(
        targetDir: File,
        openSource: (String) -> java.io.InputStream,
        onProgress: (ModelReadinessState) -> Unit = {},
    ): ModelReadinessState {
        if (isCurrentOrManualModel(targetDir)) return validateModelDir(targetDir)

        val parentDir = targetDir.parentFile
            ?: return ModelReadinessState(
                kind = ModelReadinessKind.ERROR,
                modelDir = targetDir.absolutePath,
                message = "Model directory has no parent.",
            )
        val stagingDir = File(parentDir, "$MODEL_DIR_NAME.installing")
        val backupDir = File(parentDir, "$MODEL_DIR_NAME.backup")

        return try {
            if (stagingDir.exists() && !stagingDir.deleteRecursively()) {
                error("Cannot clear an incomplete bundled-model installation.")
            }
            if (!stagingDir.mkdirs() && !stagingDir.isDirectory) {
                error("Cannot create the bundled-model staging directory.")
            }
            if (backupDir.exists() && !backupDir.deleteRecursively()) {
                error("Cannot clear a previous bundled-model backup.")
            }

            REQUIRED_FILES.forEachIndexed { index, name ->
                onProgress(
                    ModelReadinessState(
                        kind = ModelReadinessKind.IMPORTING,
                        modelDir = targetDir.absolutePath,
                        message = "Installing bundled model: $name",
                        progressCurrent = index + 1,
                        progressTotal = REQUIRED_FILES.size,
                    ),
                )
                openSource(name).buffered().use { input ->
                    File(stagingDir, name).outputStream().buffered().use { output ->
                        input.copyTo(output, bufferSize = 1024 * 1024)
                    }
                }
            }

            File(stagingDir, MODEL_ID_FILE).writeText(BUNDLED_MODEL_ID)

            val stagedState = validateModelDir(stagingDir)
            check(stagedState.isReady) {
                stagedState.message ?: "Bundled model validation failed."
            }
            if (targetDir.exists() && !targetDir.renameTo(backupDir)) {
                error("Cannot preserve the existing model before replacement.")
            }
            if (!stagingDir.renameTo(targetDir)) {
                if (backupDir.exists() && !backupDir.renameTo(targetDir)) {
                    error("Cannot activate the bundled model or restore the previous model.")
                }
                error("Cannot activate the bundled model after copying it; the previous model was restored.")
            }
            backupDir.deleteRecursively()

            validateModelDir(targetDir).also(onProgress)
        } catch (e: Exception) {
            stagingDir.deleteRecursively()
            if (!targetDir.exists() && backupDir.exists()) backupDir.renameTo(targetDir)
            ModelReadinessState(
                kind = ModelReadinessKind.ERROR,
                modelDir = targetDir.absolutePath,
                message = e.message ?: e.javaClass.simpleName,
            ).also(onProgress)
        }
    }

    suspend fun importFromTreeUri(
        context: Context,
        treeUri: Uri,
        onProgress: (ModelReadinessState) -> Unit,
    ): ModelReadinessState = withContext(Dispatchers.IO) {
        try {
            onProgress(ModelReadinessState.Importing)
            val root = requireNotNull(
                androidx.documentfile.provider.DocumentFile.fromTreeUri(context, treeUri),
            ) { "Cannot open selected model folder." }
            val targetDir = internalModelDir(context)
            targetDir.mkdirs()

            REQUIRED_FILES.forEachIndexed { index, name ->
                val source = root.findFile(name)
                    ?: return@withContext ModelReadinessState(
                        kind = ModelReadinessKind.INCOMPLETE,
                        modelDir = targetDir.absolutePath,
                        missingFiles = REQUIRED_FILES.drop(index),
                        message = "Selected folder is missing $name.",
                    )
                val target = File(targetDir, name)
                onProgress(
                    ModelReadinessState(
                        kind = ModelReadinessKind.IMPORTING,
                        modelDir = targetDir.absolutePath,
                        message = "Copying $name",
                        progressCurrent = index,
                        progressTotal = REQUIRED_FILES.size,
                    ),
                )
                context.contentResolver.openInputStream(source.uri)?.use { input ->
                    target.outputStream().use { output -> input.copyTo(output) }
                } ?: return@withContext ModelReadinessState(
                    kind = ModelReadinessKind.ERROR,
                    modelDir = targetDir.absolutePath,
                    message = "Cannot read $name.",
                )
            }

            File(targetDir, MODEL_ID_FILE).writeText(
                "$MANUAL_MODEL_PREFIX${System.currentTimeMillis()}",
            )

            val state = validateModelDir(targetDir)
            onProgress(state)
            state
        } catch (e: Exception) {
            ModelReadinessState(
                kind = ModelReadinessKind.ERROR,
                message = e.message ?: e.javaClass.simpleName,
            )
        }
    }

    internal fun isCurrentOrManualModel(modelDir: File): Boolean {
        if (!validateModelDir(modelDir).isReady) return false
        val modelId = File(modelDir, MODEL_ID_FILE)
            .takeIf(File::isFile)
            ?.readText()
            ?.trim()
            .orEmpty()
        return modelId == BUNDLED_MODEL_ID || modelId.startsWith(MANUAL_MODEL_PREFIX)
    }
}
