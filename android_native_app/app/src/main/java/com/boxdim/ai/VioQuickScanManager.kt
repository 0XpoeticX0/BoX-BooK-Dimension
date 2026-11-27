package com.boxdim.ai

import android.graphics.*
import android.util.Log
import kotlin.math.hypot
import kotlin.math.max

/**
 * Quick 3D Scan Manager for the Redmi Note 12 (`com.boxdim.ai` VIO flavor).
 *
 * Implements single-image F4 2D-to-3D reconstruction completely on-device:
 *   1. Receives ONE upright Camera2-calibrated Bitmap + matching CalibratedIntrinsics K
 *   2. Runs existing YOLO11n detector (`MultiObjectDetector`) on the captured frame
 *   3. Matches user-selected target box (if pre-selected) or returns candidate detections
 *   4. Runs complete Session 6 Spatial DSNT (`SpatialCornerModel`) on selected crop -> 8 corners
 *   5. Runs `SingleViewSolver3D.reconstructFromSingleView()` -> orthogonal SO(3) cuboid
 *
 * Runs serialized on the caller's analysis executor to avoid ONNX Runtime thread contention.
 * Redmi Note 12 has NO ARCore Depth API, so metric scale requires user reference input or VIO refinement.
 */
class VioQuickScanManager(
    private val detector: MultiObjectDetector,
    private val spatialModel: SpatialCornerModel
) {

    private val TAG = "VioQuickScan"

    data class QuickScanState(
        val capturedBitmap: Bitmap,
        val detections: List<Detection2D>,
        val K: CalibratedIntrinsics,
        val selectedDetection: Detection2D? = null,
        val cornerPrediction: SpatialCornerPrediction? = null,
        val reprojectedCornersNorm: Array<FloatArray>? = null,
        val annotatedBitmap: Bitmap? = null,
        val result: SingleViewResult3D? = null,
        val inferenceMs: Float = 0f,
        val errorMessage: String? = null
    )

    /**
     * Step 1 on ONE captured camera image: runs YOLO11n detector.
     * If `preferredBoxNorm` is non-null (user already tapped an object on preview), picks the matching
     * detection automatically; otherwise, if 1 detection exists, selects it; if 2+, leaves
     * `selectedDetection = null` so caller can ask the user which object to reconstruct.
     */
    fun detectInCapturedFrame(
        uprightBitmap: Bitmap,
        K: CalibratedIntrinsics,
        preferredBoxNorm: RectF?
    ): QuickScanState {
        val t0 = System.nanoTime()
        var detections = detector.detect(uprightBitmap, confThreshold = 0.22f)
        if (detections.isEmpty() && preferredBoxNorm != null) {
            detections = detector.detect(uprightBitmap, confThreshold = 0.16f)
        }
        if (detections.isEmpty()) {
            return QuickScanState(
                capturedBitmap = uprightBitmap,
                detections = emptyList(),
                K = K,
                inferenceMs = (System.nanoTime() - t0) / 1e6f,
                errorMessage = "No book or cereal box detected in captured frame"
            )
        }

        val chosen: Detection2D? = when {
            preferredBoxNorm != null -> matchPreferredDetection(detections, preferredBoxNorm)
            detections.size == 1 -> detections[0]
            else -> null
        }

        if (preferredBoxNorm != null && chosen == null) {
            return QuickScanState(
                capturedBitmap = uprightBitmap,
                detections = detections,
                K = K,
                inferenceMs = (System.nanoTime() - t0) / 1e6f,
                errorMessage = "Selected object moved out of frame — tap to select again"
            )
        }

        return QuickScanState(
            capturedBitmap = uprightBitmap,
            detections = detections,
            K = K,
            selectedDetection = chosen,
            inferenceMs = (System.nanoTime() - t0) / 1e6f
        )
    }

    /**
     * Step 2 on ONE captured camera image: runs Session 6 Spatial DSNT on the chosen detection's crop
     * -> 8 projected 2D corners -> SingleViewSolver3D cuboid reconstruction -> annotated debug preview.
     */
    fun reconstructSelectedDetection(state: QuickScanState, det: Detection2D): QuickScanState {
        val t0 = System.nanoTime()
        val bitmap = state.capturedBitmap
        val K = state.K

        val pred = spatialModel.predictOnCrop(bitmap, det.boxNorm)
        val meanVis = pred.visProbs.average().toFloat()
        Log.i(
            TAG,
            "Session6 Spatial DSNT [${det.category}]: 8 corners predicted, meanVis=${"%.2f".format(meanVis)}, boxProb=${"%.2f".format(pred.boxProb)}"
        )

        val recon = SingleViewSolver3D.reconstructFromSingleView(
            cornersNorm = pred.cornersFullNorm,
            visProbs = pred.visProbs,
            K = K,
            category = det.category,
            rotCamFromWorld = null,
            transCamMeters = null,
            arDepthMeters = null
        ) ?: return state.copy(
            selectedDetection = det,
            cornerPrediction = pred,
            inferenceMs = state.inferenceMs + (System.nanoTime() - t0) / 1e6f,
            errorMessage = "Could not fit 3D cuboid from this angle — try showing 2 or 3 visible faces"
        )

        val reprojNorm = projectCameraVerticesToNorm(recon.verticesCameraMeters, K)
        val annotated = renderAnnotatedCornersBitmap(bitmap, det, pred, reprojNorm)
        val totalMs = state.inferenceMs + (System.nanoTime() - t0) / 1e6f

        Log.i(
            TAG,
            "SingleViewSolver3D OK: cat=${det.category} ratio=1.00:${"%.2f".format(recon.aspectRatios[1])}:${"%.2f".format(recon.aspectRatios[2])} reproj=${"%.2f".format(recon.reprojectionErrorPx)}px time=${"%.1f".format(totalMs)}ms"
        )

        return state.copy(
            selectedDetection = det,
            cornerPrediction = pred,
            reprojectedCornersNorm = reprojNorm,
            annotatedBitmap = annotated,
            result = recon,
            inferenceMs = totalMs,
            errorMessage = null
        )
    }

    private fun matchPreferredDetection(detections: List<Detection2D>, preferred: RectF): Detection2D? {
        var bestByIou: Detection2D? = null
        var bestIou = 0.14f
        for (d in detections) {
            val iou = MultiObjectDetector.iou(d.boxNorm, preferred)
            if (iou > bestIou) {
                bestIou = iou
                bestByIou = d
            }
        }
        if (bestByIou != null) return bestByIou

        var bestByCenter: Detection2D? = null
        var bestDist = 0.18f
        for (d in detections) {
            val dist = hypot(d.boxNorm.centerX() - preferred.centerX(), d.boxNorm.centerY() - preferred.centerY())
            if (dist < bestDist) {
                bestDist = dist
                bestByCenter = d
            }
        }
        return bestByCenter
    }

    private fun projectCameraVerticesToNorm(vertsCam: Array<FloatArray>, K: CalibratedIntrinsics): Array<FloatArray>? {
        if (vertsCam.size != 8 || K.imgW <= 0 || K.imgH <= 0) return null
        val out = Array(8) { FloatArray(2) }
        for (i in 0 until 8) {
            val z = max(0.05f, vertsCam[i][2])
            out[i][0] = ((K.fx * (vertsCam[i][0] / z) + K.cx) / K.imgW.toFloat()).coerceIn(-0.2f, 1.2f)
            out[i][1] = ((K.fy * (vertsCam[i][1] / z) + K.cy) / K.imgH.toFloat()).coerceIn(-0.2f, 1.2f)
        }
        return out
    }

    private fun renderAnnotatedCornersBitmap(
        src: Bitmap,
        det: Detection2D,
        pred: SpatialCornerPrediction,
        reprojNorm: Array<FloatArray>?
    ): Bitmap {
        val out = src.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(out)
        val w = out.width.toFloat()
        val h = out.height.toFloat()

        val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = max(3f, w * 0.005f)
            color = Color.argb(170, 56, 189, 248)
            pathEffect = DashPathEffect(floatArrayOf(12f, 8f), 0f)
        }
        val rect = RectF(det.boxNorm.left * w, det.boxNorm.top * h, det.boxNorm.right * w, det.boxNorm.bottom * h)
        canvas.drawRoundRect(rect, 14f, 14f, boxPaint)

        // Draw fitted 3D reprojection edges in translucent emerald
        if (reprojNorm != null) {
            val reprojPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                style = Paint.Style.STROKE
                strokeWidth = max(3.5f, w * 0.0055f)
                color = Color.argb(215, 52, 211, 153)
            }
            for (edge in GeometrySolver3D.EDGES_12) {
                val a = reprojNorm[edge[0]]
                val b = reprojNorm[edge[1]]
                canvas.drawLine(a[0] * w, a[1] * h, b[0] * w, b[1] * h, reprojPaint)
            }
        }

        // Draw predicted Session 6 Spatial DSNT 12 edges + 8 labeled corner points in cyan/amber
        val edgePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = max(3f, w * 0.0045f)
            color = Color.argb(220, 34, 211, 238)
        }
        for (edge in GeometrySolver3D.EDGES_12) {
            val a = pred.cornersFullNorm[edge[0]]
            val b = pred.cornersFullNorm[edge[1]]
            canvas.drawLine(a[0] * w, a[1] * h, b[0] * w, b[1] * h, edgePaint)
        }

        val dotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
        val textBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            color = Color.argb(200, 9, 13, 22)
        }
        val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.WHITE
            textSize = max(20f, w * 0.028f)
            typeface = Typeface.DEFAULT_BOLD
        }
        val r = max(7f, w * 0.011f)
        for (i in 0 until 8) {
            val px = pred.cornersFullNorm[i][0] * w
            val py = pred.cornersFullNorm[i][1] * h
            dotPaint.color = if (pred.visProbs[i] >= 0.5f) Color.rgb(34, 211, 238) else Color.rgb(251, 191, 36)
            canvas.drawCircle(px, py, r, dotPaint)
            canvas.drawCircle(px + r * 1.4f, py - r * 1.1f, r * 1.1f, textBgPaint)
            canvas.drawText(i.toString(), px + r * 0.9f, py - r * 0.6f, textPaint)
        }
        return out
    }
}
