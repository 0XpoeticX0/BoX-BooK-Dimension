package com.boxdim.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min

data class Detection2D(
    val boxNorm: RectF,       // normalized [0, 1] in original image frame
    val category: String,     // "Book" or "Cereal Box"
    val classId: Int,         // 0 = Book, 1 = Cereal Box
    val confidence: Float
)

/**
 * On-device Stage 1 multi-object detector running trained 2-class (Book, Cereal Box)
 * YOLO11n ONNX model via ONNX Runtime Android.
 */
class MultiObjectDetector(context: Context, private val env: OrtEnvironment) {
    private val session: OrtSession
    private val inputName: String
    private val inputSize = 320

    init {
        val bytes = context.assets.open("models/detector_book_cereal.onnx").use { it.readBytes() }
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(2)
        }
        session = env.createSession(bytes, opts)
        inputName = session.inputNames.first()
    }

    fun detect(bitmap: Bitmap, confThreshold: Float = 0.22f, iouThreshold: Float = 0.45f): List<Detection2D> {
        val resized = Bitmap.createScaledBitmap(bitmap, inputSize, inputSize, true)
        val pixels = IntArray(inputSize * inputSize)
        resized.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize)
        if (resized !== bitmap) resized.recycle()

        val stride = inputSize * inputSize
        val floats = FloatArray(3 * stride)
        for (i in 0 until stride) {
            val c = pixels[i]
            floats[i] = ((c shr 16) and 0xFF) / 255.0f
            floats[stride + i] = ((c shr 8) and 0xFF) / 255.0f
            floats[2 * stride + i] = (c and 0xFF) / 255.0f
        }

        val tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(floats), longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong()))
        val rawDetections = mutableListOf<Detection2D>()
        tensor.use { inp ->
            session.run(mapOf(inputName to inp)).use { results ->
                // Output shape: [1, 6, 2100] => (cx, cy, w, h, score_book, score_cereal)
                @Suppress("UNCHECKED_CAST")
                val out = (results[0].value as Array<Array<FloatArray>>)[0]
                val numAnchors = out[0].size
                for (a in 0 until numAnchors) {
                    val sBook = out[4][a]
                    val sCereal = out[5][a]
                    val bestScore = max(sBook, sCereal)
                    if (bestScore < confThreshold) continue

                    val clsId = if (sCereal > sBook) 1 else 0
                    val cat = if (clsId == 1) "Cereal Box" else "Book"
                    val cx = out[0][a] / inputSize.toFloat()
                    val cy = out[1][a] / inputSize.toFloat()
                    val bw = out[2][a] / inputSize.toFloat()
                    val bh = out[3][a] / inputSize.toFloat()

                    val x1 = max(0f, cx - 0.5f * bw)
                    val y1 = max(0f, cy - 0.5f * bh)
                    val x2 = min(1f, cx + 0.5f * bw)
                    val y2 = min(1f, cy + 0.5f * bh)
                    if ((x2 - x1) < 0.04f || (y2 - y1) < 0.04f) continue

                    rawDetections.add(Detection2D(RectF(x1, y1, x2, y2), cat, clsId, bestScore))
                }
            }
        }
        return nms(rawDetections, iouThreshold)
    }

    private fun nms(dets: List<Detection2D>, iouThr: Float): List<Detection2D> {
        val sorted = dets.sortedByDescending { it.confidence }
        val kept = mutableListOf<Detection2D>()
        for (d in sorted) {
            if (kept.all { iou(it.boxNorm, d.boxNorm) < iouThr }) {
                kept.add(d)
                if (kept.size >= 8) break
            }
        }
        return kept
    }

    companion object {
        fun iou(a: RectF, b: RectF): Float {
            val ix1 = max(a.left, b.left)
            val iy1 = max(a.top, b.top)
            val ix2 = min(a.right, b.right)
            val iy2 = min(a.bottom, b.bottom)
            val inter = max(0f, ix2 - ix1) * max(0f, iy2 - iy1)
            val areaA = max(0f, a.width()) * max(0f, a.height())
            val areaB = max(0f, b.width()) * max(0f, b.height())
            return inter / max(1e-6f, areaA + areaB - inter)
        }
    }
}
