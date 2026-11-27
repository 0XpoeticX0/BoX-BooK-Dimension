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

data class SpatialCornerPrediction(
    val cornersFullNorm: Array<FloatArray>, // [8][2] normalized in full original image frame
    val visProbs: FloatArray,               // [8] per-corner in-frame probability
    val category: String,                   // "Book" or "Cereal Box"
    val boxProb: Float,
    val isBorderTruncated: Boolean
)

/**
 * Complete Session 6 Spatial DSNT ONNX inference executed locally on-device.
 * Crops candidate bounding box with padding, runs Session 6 Spatial DSNT,
 * and maps 8 corners back to full-frame normalized coordinates so calibrated
 * camera intrinsics remain exact.
 */
class SpatialCornerModel(context: Context, private val env: OrtEnvironment) {
    private val session: OrtSession
    private val inputSize = 224

    init {
        val bytes = context.assets.open("models/boxcornernet_session6_spatial.onnx").use { it.readBytes() }
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(2)
        }
        session = env.createSession(bytes, opts)
    }

    fun predictOnCrop(bitmap: Bitmap, boxNorm: RectF, padFrac: Float = 0.12f): SpatialCornerPrediction {
        val w = bitmap.width
        val h = bitmap.height
        val bw = boxNorm.width()
        val bh = boxNorm.height()
        val x1 = max(0, ((boxNorm.left - padFrac * bw) * w).toInt())
        val y1 = max(0, ((boxNorm.top - padFrac * bh) * h).toInt())
        val x2 = min(w, ((boxNorm.right + padFrac * bw) * w).toInt())
        val y2 = min(h, ((boxNorm.bottom + padFrac * bh) * h).toInt())
        val cw = max(16, x2 - x1)
        val ch = max(16, y2 - y1)

        val crop = Bitmap.createBitmap(bitmap, x1, y1, min(cw, w - x1), min(ch, h - y1))
        val resized = Bitmap.createScaledBitmap(crop, inputSize, inputSize, true)
        if (crop !== bitmap) crop.recycle()

        val pixels = IntArray(inputSize * inputSize)
        resized.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize)
        resized.recycle()

        val stride = inputSize * inputSize
        val floats = FloatArray(3 * stride)
        val meanR = 0.485f; val meanG = 0.456f; val meanB = 0.406f
        val stdR = 0.229f; val stdG = 0.224f; val stdB = 0.225f
        for (i in 0 until stride) {
            val c = pixels[i]
            floats[i] = (((c shr 16) and 0xFF) / 255.0f - meanR) / stdR
            floats[stride + i] = (((c shr 8) and 0xFF) / 255.0f - meanG) / stdG
            floats[2 * stride + i] = ((c and 0xFF) / 255.0f - meanB) / stdB
        }

        val tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(floats), longArrayOf(1, 3, 224, 224))
        tensor.use { inp ->
            session.run(mapOf("image" to inp)).use { res ->
                @Suppress("UNCHECKED_CAST")
                val cornersCrop = (res.get("corners").get().value as Array<Array<FloatArray>>)[0]
                @Suppress("UNCHECKED_CAST")
                val visProbs = (res.get("vis_probs").get().value as Array<FloatArray>)[0]
                @Suppress("UNCHECKED_CAST")
                val catLogits = (res.get("cat_logits").get().value as Array<FloatArray>)[0]
                @Suppress("UNCHECKED_CAST")
                val boxProb = (res.get("box_prob").get().value as Array<FloatArray>)[0][0]

                val cornersFull = Array(8) { FloatArray(2) }
                var trunc = false
                for (i in 0 until 8) {
                    val ux = (x1 + cornersCrop[i][0] * cw) / w.toFloat()
                    val vy = (y1 + cornersCrop[i][1] * ch) / h.toFloat()
                    cornersFull[i][0] = ux
                    cornersFull[i][1] = vy
                    if (ux < 0.015f || ux > 0.985f || vy < 0.015f || vy > 0.985f) {
                        trunc = true
                    }
                }
                val category = if (catLogits[1] > catLogits[0]) "Cereal Box" else "Book"
                return SpatialCornerPrediction(cornersFull, visProbs, category, boxProb, trunc)
            }
        }
    }
}
