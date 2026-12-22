package com.gabeakasia.dental_caries_benchmark

import android.app.Activity
import android.content.Intent
import android.database.Cursor
import android.net.Uri
import android.provider.DocumentsContract
import android.provider.OpenableColumns
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel
import org.opencv.android.OpenCVLoader
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc
import java.io.File
import java.io.FileOutputStream
import kotlin.math.roundToInt

class MainActivity : FlutterActivity() {
    private val CHANNEL = "com.gabeakasia.dental_caries_benchmark/opencv"
    private val IMAGE_SIZE = 640
    private val REQUEST_PICK_FOLDER = 7301
    private val REQUEST_SAVE_JSON = 7302
    private var pendingFolderResult: MethodChannel.Result? = null
    private var pendingSaveResult: MethodChannel.Result? = null
    private var pendingJsonContent: String? = null

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, CHANNEL)
            .setMethodCallHandler { call, result ->
                when (call.method) {
                    "initializeOpenCV" -> try {
                        result.success(OpenCVLoader.initLocal())
                    } catch (e: Exception) {
                        result.error("OPENCV_INIT_ERROR", e.message, null)
                    }
                    "pickDatasetFolder" -> {
                        if (pendingFolderResult != null) {
                            result.error("PICKER_BUSY", "Pemilih folder sedang aktif", null)
                        } else {
                            pendingFolderResult = result
                            val intent = Intent(Intent.ACTION_OPEN_DOCUMENT_TREE).apply {
                                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION or
                                    Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION)
                            }
                            startActivityForResult(intent, REQUEST_PICK_FOLDER)
                        }
                    }
                    "saveJsonDocument" -> {
                        val fileName = call.argument<String>("fileName") ?: "predictions.json"
                        val content = call.argument<String>("content")
                        if (content.isNullOrEmpty()) {
                            result.error("EMPTY_JSON", "Konten JSON kosong", null)
                        } else if (pendingSaveResult != null) {
                            result.error("SAVE_BUSY", "Penyimpanan file sedang aktif", null)
                        } else {
                            pendingJsonContent = content
                            pendingSaveResult = result
                            val intent = Intent(Intent.ACTION_CREATE_DOCUMENT).apply {
                                addCategory(Intent.CATEGORY_OPENABLE)
                                type = "application/json"
                                putExtra(Intent.EXTRA_TITLE, fileName)
                            }
                            startActivityForResult(intent, REQUEST_SAVE_JSON)
                        }
                    }
                    "preprocessImage" -> {
                        val imagePath = call.argument<String>("imagePath")
                        val imageUri = call.argument<String>("imageUri")
                        if (imagePath.isNullOrBlank() && imageUri.isNullOrBlank()) {
                            result.error("INVALID_PATH", "Path/URI gambar tidak ditemukan", null)
                        } else try {
                            result.success(preprocessImage(imagePath, imageUri))
                        } catch (e: Exception) {
                            result.error("PREPROCESS_ERROR", e.message, null)
                        }
                    }
                    else -> result.notImplemented()
                }
            }
    }

    @Deprecated("Deprecated in Android API; retained for FlutterActivity compatibility")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        when (requestCode) {
            REQUEST_PICK_FOLDER -> {
                val callback = pendingFolderResult
                pendingFolderResult = null
                if (resultCode != Activity.RESULT_OK || data?.data == null) {
                    callback?.success(emptyList<Map<String, String>>())
                    return
                }
                val treeUri = data.data!!
                try {
                    val flags = data.flags and (Intent.FLAG_GRANT_READ_URI_PERMISSION or
                        Intent.FLAG_GRANT_WRITE_URI_PERMISSION)
                    contentResolver.takePersistableUriPermission(treeUri, flags)
                    callback?.success(listImagesInTree(treeUri))
                } catch (e: Exception) {
                    callback?.error("LIST_FOLDER_ERROR", e.message, null)
                }
            }
            REQUEST_SAVE_JSON -> {
                val callback = pendingSaveResult
                pendingSaveResult = null
                val content = pendingJsonContent
                pendingJsonContent = null
                if (resultCode != Activity.RESULT_OK || data?.data == null) {
                    callback?.success(null)
                    return
                }
                try {
                    contentResolver.openOutputStream(data.data!!, "wt")!!.bufferedWriter(Charsets.UTF_8).use {
                        it.write(content ?: "")
                    }
                    callback?.success(data.data.toString())
                } catch (e: Exception) {
                    callback?.error("SAVE_JSON_ERROR", e.message, null)
                }
            }
        }
    }

    private fun listImagesInTree(treeUri: Uri): List<Map<String, String>> {
        val documentId = DocumentsContract.getTreeDocumentId(treeUri)
        val childrenUri = DocumentsContract.buildChildDocumentsUriUsingTree(treeUri, documentId)
        val projection = arrayOf(
            DocumentsContract.Document.COLUMN_DOCUMENT_ID,
            DocumentsContract.Document.COLUMN_DISPLAY_NAME,
            DocumentsContract.Document.COLUMN_MIME_TYPE
        )
        val images = mutableListOf<Map<String, String>>()
        contentResolver.query(childrenUri, projection, null, null, null)?.use { cursor: Cursor ->
            val idIndex = cursor.getColumnIndexOrThrow(DocumentsContract.Document.COLUMN_DOCUMENT_ID)
            val nameIndex = cursor.getColumnIndexOrThrow(DocumentsContract.Document.COLUMN_DISPLAY_NAME)
            val mimeIndex = cursor.getColumnIndexOrThrow(DocumentsContract.Document.COLUMN_MIME_TYPE)
            while (cursor.moveToNext()) {
                val mime = cursor.getString(mimeIndex) ?: ""
                val name = cursor.getString(nameIndex) ?: "image"
                val lower = name.lowercase()
                if (mime.startsWith("image/") || lower.endsWith(".jpg") ||
                    lower.endsWith(".jpeg") || lower.endsWith(".png") ||
                    lower.endsWith(".webp")) {
                    val childUri = DocumentsContract.buildDocumentUriUsingTree(
                        treeUri, cursor.getString(idIndex)
                    )
                    images.add(mapOf("name" to name, "uri" to childUri.toString()))
                }
            }
        }
        return images.sortedBy { it["name"]?.lowercase() }
    }

    private fun preprocessImage(imagePath: String?, imageUri: String?): Map<String, Any> {
        val startTime = System.nanoTime()
        var temporaryFile: File? = null
        val resolvedPath = if (!imageUri.isNullOrBlank()) {
            val uri = Uri.parse(imageUri)
            val displayName = queryDisplayName(uri) ?: "dataset_image"
            val safeName = displayName.replace(Regex("[^A-Za-z0-9._-]"), "_")
            temporaryFile = File(cacheDir, "batch_${System.nanoTime()}_$safeName")
            contentResolver.openInputStream(uri).use { input ->
                requireNotNull(input) { "Tidak dapat membuka URI gambar: $displayName" }
                FileOutputStream(temporaryFile!!).use { output -> input.copyTo(output) }
            }
            temporaryFile!!.absolutePath
        } else imagePath!!

        val original = Imgcodecs.imread(resolvedPath, Imgcodecs.IMREAD_COLOR)
        if (original.empty()) {
            original.release()
            temporaryFile?.delete()
            throw IllegalArgumentException("Gagal membaca gambar: $resolvedPath")
        }

        var resized: Mat? = null
        var letterboxed: Mat? = null
        var rgb: Mat? = null
        try {
            val originalWidth = original.cols()
            val originalHeight = original.rows()
            val gain = minOf(IMAGE_SIZE.toDouble() / originalHeight,
                IMAGE_SIZE.toDouble() / originalWidth)
            val resizedWidth = (originalWidth * gain).roundToInt()
            val resizedHeight = (originalHeight * gain).roundToInt()
            resized = Mat()
            Imgproc.resize(original, resized,
                Size(resizedWidth.toDouble(), resizedHeight.toDouble()), 0.0, 0.0,
                Imgproc.INTER_LINEAR)
            val dw = (IMAGE_SIZE - resizedWidth) / 2.0
            val dh = (IMAGE_SIZE - resizedHeight) / 2.0
            val top = kotlin.math.round(dh - 0.1).toInt()
            val bottom = kotlin.math.round(dh + 0.1).toInt()
            val left = kotlin.math.round(dw - 0.1).toInt()
            val right = kotlin.math.round(dw + 0.1).toInt()
            letterboxed = Mat()
            Core.copyMakeBorder(resized, letterboxed, top, bottom, left, right,
                Core.BORDER_CONSTANT, Scalar(114.0, 114.0, 114.0))
            rgb = Mat()
            Imgproc.cvtColor(letterboxed, rgb, Imgproc.COLOR_BGR2RGB)
            val pixelCount = IMAGE_SIZE * IMAGE_SIZE
            val bytePixels = ByteArray(pixelCount * 3)
            rgb.get(0, 0, bytePixels)
            val tensor = FloatArray(pixelCount * 3)
            var minValue = Float.POSITIVE_INFINITY
            var maxValue = Float.NEGATIVE_INFINITY
            for (i in 0 until pixelCount) {
                val red = (bytePixels[i * 3].toInt() and 0xFF) / 255.0f
                val green = (bytePixels[i * 3 + 1].toInt() and 0xFF) / 255.0f
                val blue = (bytePixels[i * 3 + 2].toInt() and 0xFF) / 255.0f
                tensor[i] = red
                tensor[pixelCount + i] = green
                tensor[2 * pixelCount + i] = blue
                minValue = minOf(minValue, red, green, blue)
                maxValue = maxOf(maxValue, red, green, blue)
            }
            val durationMs = (System.nanoTime() - startTime) / 1_000_000.0
            return mapOf(
                "success" to true, "width" to originalWidth, "height" to originalHeight,
                "resizedWidth" to resizedWidth, "resizedHeight" to resizedHeight,
                "inputSize" to IMAGE_SIZE, "shape" to listOf(1, 3, IMAGE_SIZE, IMAGE_SIZE),
                "dataType" to "Float32", "layout" to "CHW",
                "minValue" to minValue.toDouble(), "maxValue" to maxValue.toDouble(),
                "tensorElements" to tensor.size, "preprocessingTimeMs" to durationMs,
                "tensor" to tensor
            )
        } finally {
            original.release()
            resized?.release()
            letterboxed?.release()
            rgb?.release()
            temporaryFile?.delete()
        }
    }

    private fun queryDisplayName(uri: Uri): String? {
        contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
            ?.use { cursor ->
                if (cursor.moveToFirst()) {
                    val index = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                    if (index >= 0) return cursor.getString(index)
                }
            }
        return null
    }
}
