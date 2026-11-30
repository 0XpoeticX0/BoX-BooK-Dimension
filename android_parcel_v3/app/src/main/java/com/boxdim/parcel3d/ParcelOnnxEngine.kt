package com.boxdim.parcel3d

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Rect
import android.graphics.RectF
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

data class ParcelDetection(
    val boxPx: RectF,
    val confidence: Float
)

data class CornerPrediction(
    val cornersPx: Array<FloatArray>, // 8 x [x, y] in upright bitmap space
    val visProb: FloatArray,          // 8
    val objectnessLogit: Float,
    val visMean: Float,
    val latencyMs: Float,
    val cropRect: Rect,
    val cropBitmap224: Bitmap? = null
)

class ParcelOnnxEngine(context: Context) : AutoCloseable {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val yoloSession: OrtSession
    private val v1Session: OrtSession
    private val yoloInputName: String
    private val v1InputName: String

    private val yoloSz = 320
    private val yoloPixels = IntArray(yoloSz * yoloSz)
    private val yoloBuf = FloatArray(3 * yoloSz * yoloSz)

    private val v1Sz = 224
    private val v1Pixels = IntArray(v1Sz * v1Sz)
    private val v1Buf = FloatArray(3 * v1Sz * v1Sz)

    @Volatile
    var lastMaxRawYoloConf: Float = 0f
        private set

    init {
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(4)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        val yoloBytes = context.assets.open("models/yolo11n_parcel_320.onnx").use { it.readBytes() }
        val v1Bytes = context.assets.open("models/v1_class_agnostic_224.onnx").use { it.readBytes() }
        yoloSession = env.createSession(yoloBytes, opts)
        v1Session = env.createSession(v1Bytes, opts)
        yoloInputName = yoloSession.inputNames.first()
        v1InputName = v1Session.inputNames.first()
    }

    fun detectParcels(uprightBitmap: Bitmap, confThresh: Float = 0.25f): Pair<List<ParcelDetection>, Float> {
        val t0 = System.nanoTime()
        val bw = uprightBitmap.width.toFloat()
        val bh = uprightBitmap.height.toFloat()
        val sz = yoloSz
        val scaled = Bitmap.createScaledBitmap(uprightBitmap, sz, sz, true)
        val pixels = yoloPixels
        scaled.getPixels(pixels, 0, sz, 0, 0, sz, sz)
        if (scaled !== uprightBitmap) scaled.recycle()

        val n = sz * sz
        val buf = yoloBuf
        for (i in 0 until n) {
            val p = pixels[i]
            buf[i] = ((p shr 16) and 0xFF) / 255.0f
            buf[n + i] = ((p shr 8) and 0xFF) / 255.0f
            buf[2 * n + i] = (p and 0xFF) / 255.0f
        }

        val cands = mutableListOf<ParcelDetection>()
        var maxRawConf = 0f
        OnnxTensor.createTensor(env, FloatBuffer.wrap(buf), longArrayOf(1, 3, sz.toLong(), sz.toLong())).use { tensor ->
            yoloSession.run(mapOf(yoloInputName to tensor)).use { res ->
                @Suppress("UNCHECKED_CAST")
                val out = res[0].value as Array<Array<FloatArray>> // [1, 5, 2100]
                val cxArr = out[0][0]
                val cyArr = out[0][1]
                val wArr = out[0][2]
                val hArr = out[0][3]
                val cfArr = out[0][4]
                val sx = bw / sz.toFloat()
                val sy = bh / sz.toFloat()

                for (i in cfArr.indices) {
                    val cf = cfArr[i]
                    if (cf > maxRawConf) maxRawConf = cf
                    if (cf < confThresh) continue
                    val cx = cxArr[i] * sx
                    val cy = cyArr[i] * sy
                    val w = wArr[i] * sx
                    val h = hArr[i] * sy
                    val x1 = max(0f, cx - w * 0.5f)
                    val y1 = max(0f, cy - h * 0.5f)
                    val x2 = min(bw, cx + w * 0.5f)
                    val y2 = min(bh, cy + h * 0.5f)
                    if (x2 - x1 >= 12f && y2 - y1 >= 12f) {
                        cands.add(ParcelDetection(RectF(x1, y1, x2, y2), cf))
                    }
                }
            }
        }
        lastMaxRawYoloConf = maxRawConf
        val nms = applyNms(cands, 0.45f)
        val ms = (System.nanoTime() - t0) / 1e6f
        return nms to ms
    }

    fun predictCorners(uprightBitmap: Bitmap, box: RectF, keepCropBitmap: Boolean = false): CornerPrediction {
        val t0 = System.nanoTime()
        val iw = uprightBitmap.width
        val ih = uprightBitmap.height
        val bw = max(8f, box.width())
        val bh = max(8f, box.height())
        val pad = 0.18f
        val cx1 = max(0, (box.left - pad * bw).roundToInt())
        val cy1 = max(0, (box.top - pad * bh).roundToInt())
        val cx2 = min(iw, (box.right + pad * bw).roundToInt())
        val cy2 = min(ih, (box.bottom + pad * bh).roundToInt())
        val cw = max(8, cx2 - cx1)
        val ch = max(8, cy2 - cy1)

        val crop = Bitmap.createBitmap(uprightBitmap, cx1, cy1, cw, ch)
        val sz = v1Sz
        val scaled = Bitmap.createScaledBitmap(crop, sz, sz, true)
        if (crop !== uprightBitmap) crop.recycle()

        val pixels = v1Pixels
        scaled.getPixels(pixels, 0, sz, 0, 0, sz, sz)
        val diagCrop = if (keepCropBitmap) scaled.copy(Bitmap.Config.ARGB_8888, false) else null
        if (scaled !== uprightBitmap) scaled.recycle()

        val meanR = 0.485f; val meanG = 0.456f; val meanB = 0.406f
        val stdR = 0.229f; val stdG = 0.224f; val stdB = 0.225f
        val n = sz * sz
        val buf = v1Buf
        for (i in 0 until n) {
            val p = pixels[i]
            buf[i] = (((p shr 16) and 0xFF) / 255.0f - meanR) / stdR
            buf[n + i] = (((p shr 8) and 0xFF) / 255.0f - meanG) / stdG
            buf[2 * n + i] = ((p and 0xFF) / 255.0f - meanB) / stdB
        }

        val cornersPx = Array(8) { FloatArray(2) }
        val visProb = FloatArray(8)
        var objLogit = 0f

        OnnxTensor.createTensor(env, FloatBuffer.wrap(buf), longArrayOf(1, 3, sz.toLong(), sz.toLong())).use { tensor ->
            v1Session.run(mapOf(v1InputName to tensor)).use { res ->
                @Suppress("UNCHECKED_CAST")
                val cArr = (res[0].value as Array<Array<FloatArray>>)[0] // [8, 2]
                @Suppress("UNCHECKED_CAST")
                val vArr = (res[1].value as Array<FloatArray>)[0]        // [8]
                @Suppress("UNCHECKED_CAST")
                val oArr = (res[2].value as Array<FloatArray>)[0]        // [1]

                for (k in 0 until 8) {
                    cornersPx[k][0] = cArr[k][0] * cw.toFloat() + cx1.toFloat()
                    cornersPx[k][1] = cArr[k][1] * ch.toFloat() + cy1.toFloat()
                    visProb[k] = vArr[k]
                }
                objLogit = oArr[0]
            }
        }
        val visMean = visProb.average().toFloat()
        val ms = (System.nanoTime() - t0) / 1e6f
        return CornerPrediction(
            cornersPx, visProb, objLogit, visMean, ms,
            Rect(cx1, cy1, cx2, cy2), diagCrop
        )
    }

    private fun applyNms(boxes: List<ParcelDetection>, iouThresh: Float): List<ParcelDetection> {
        val sorted = boxes.sortedByDescending { it.confidence }.toMutableList()
        val keep = mutableListOf<ParcelDetection>()
        while (sorted.isNotEmpty()) {
            val best = sorted.removeAt(0)
            keep.add(best)
            sorted.removeAll { iou(best.boxPx, it.boxPx) > iouThresh }
        }
        return keep
    }

    private fun iou(a: RectF, b: RectF): Float {
        val ix1 = max(a.left, b.left)
        val iy1 = max(a.top, b.top)
        val ix2 = min(a.right, b.right)
        val iy2 = min(a.bottom, b.bottom)
        val inter = max(0f, ix2 - ix1) * max(0f, iy2 - iy1)
        val union = max(0f, a.width()) * max(0f, a.height()) + max(0f, b.width()) * max(0f, b.height()) - inter
        return if (union > 1e-6f) inter / union else 0f
    }

    override fun close() {
        yoloSession.close()
        v1Session.close()
    }
}
