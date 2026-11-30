package com.boxdim.parcel3d

import android.graphics.RectF
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

data class TrackedParcelState(
    val trackId: String,
    val boxPx: RectF,
    val confidence: Float,
    val cornersPx: Array<FloatArray>?,
    val visProb: FloatArray?,
    val missedFrames: Int,
    val isDetectorFrame: Boolean
)

/**
 * Persistent single-parcel tracker:
 *  - Assigns stable trackId (e.g. PKG-01)
 *  - Bridges brief 1-5 frame YOLO confidence dips using last valid box & VIO/optical-flow shift
 *  - Stabilizes 8 corners with SO(3) alignment + confidence-weighted EMA + outlier jump rejection
 *  - Clears overlay cleanly once object is genuinely lost (> maxMissedFrames)
 */
class PersistentPackageTracker(
    private val maxMissedFrames: Int = 5,
    private val maxCornerJumpPx: Float = 48f
) {
    private var seqCounter = 0
    private var activeId: String? = null
    private var lastBox: RectF? = null
    private var lastConf: Float = 0f
    private var lastCorners: Array<FloatArray>? = null
    private var lastVis: FloatArray? = null
    private var missed = 0
    var justLostTrack: Boolean = false
        private set

    fun reset() {
        activeId = null
        lastBox = null
        lastConf = 0f
        lastCorners = null
        lastVis = null
        missed = 0
        justLostTrack = false
    }

    fun updateDetection(
        dets: List<ParcelDetection>,
        flowShiftX: Float = 0f,
        flowShiftY: Float = 0f,
        frameW: Int = 480,
        frameH: Int = 640
    ): TrackedParcelState? {
        justLostTrack = false
        val curBox = lastBox
        val chosen = if (curBox != null && dets.isNotEmpty()) {
            // Prefer highest-IoU detection with active track to maintain same package identity
            dets.maxByOrNull { iou(curBox, it.boxPx) * 0.7f + it.confidence * 0.3f }
        } else {
            dets.firstOrNull()
        }

        if (chosen != null) {
            if (activeId == null) {
                seqCounter++
                activeId = "PKG-%02d".format(seqCounter)
            } else if (curBox != null && iou(curBox, chosen.boxPx) < 0.15f) {
                // New distinct object entered
                seqCounter++
                activeId = "PKG-%02d".format(seqCounter)
                lastCorners = null
            }
            val smoothedBox = if (curBox != null && iou(curBox, chosen.boxPx) >= 0.15f) {
                RectF(
                    0.35f * curBox.left + 0.65f * chosen.boxPx.left,
                    0.35f * curBox.top + 0.65f * chosen.boxPx.top,
                    0.35f * curBox.right + 0.65f * chosen.boxPx.right,
                    0.35f * curBox.bottom + 0.65f * chosen.boxPx.bottom
                )
            } else chosen.boxPx

            lastBox = smoothedBox
            lastConf = chosen.confidence
            missed = 0
            return TrackedParcelState(activeId!!, smoothedBox, lastConf, lastCorners, lastVis, 0, true)
        }

        // No detection this frame: shift via optical flow and hold briefly up to maxMissedFrames, then clear
        missed++
        if (activeId != null && lastBox != null && missed <= maxMissedFrames) {
            val b = lastBox!!
            val shiftedBox = RectF(
                (b.left + flowShiftX).coerceIn(0f, max(0f, frameW - 8f)),
                (b.top + flowShiftY).coerceIn(0f, max(0f, frameH - 8f)),
                (b.right + flowShiftX).coerceIn(8f, frameW.toFloat()),
                (b.bottom + flowShiftY).coerceIn(8f, frameH.toFloat())
            )
            lastBox = shiftedBox
            lastCorners = lastCorners?.let { lc ->
                Array(8) { k -> floatArrayOf(lc[k][0] + flowShiftX, lc[k][1] + flowShiftY) }
            }
            return TrackedParcelState(activeId!!, shiftedBox, lastConf * 0.85f, lastCorners, lastVis, missed, false)
        }
        val hadActive = activeId != null
        reset()
        justLostTrack = hadActive
        return null
    }

    fun updateCorners(
        rawCorners: Array<FloatArray>,
        visProb: FloatArray,
        topoOk: Boolean
    ): Array<FloatArray>? {
        if (!topoOk) {
            // Do not smooth invalid predictions into valid measurements
            return lastCorners
        }
        val prev = lastCorners
        if (prev == null) {
            lastCorners = Array(8) { k -> rawCorners[k].copyOf() }
            lastVis = visProb.copyOf()
            return lastCorners
        }
        val aligned = CuboidTopology.stabilizeTemporalIdentity(rawCorners, prev)
        var maxJump = 0f
        for (k in 0 until 8) {
            val d = hypot(aligned[k][0] - prev[k][0], aligned[k][1] - prev[k][1])
            if (d > maxJump) maxJump = d
        }
        // Outlier rejection on sudden single-frame corner jumps
        if (maxJump > maxCornerJumpPx * 2.5f) {
            return prev
        }
        val smoothed = Array(8) { k ->
            val alpha = (0.30f + 0.50f * visProb[k]).coerceIn(0.25f, 0.80f)
            floatArrayOf(
                (1f - alpha) * prev[k][0] + alpha * aligned[k][0],
                (1f - alpha) * prev[k][1] + alpha * aligned[k][1]
            )
        }
        lastCorners = smoothed
        lastVis = visProb.copyOf()
        return smoothed
    }

    private fun iou(a: RectF, b: RectF): Float {
        val ix1 = max(a.left, b.left); val iy1 = max(a.top, b.top)
        val ix2 = min(a.right, b.right); val iy2 = min(a.bottom, b.bottom)
        val inter = max(0f, ix2 - ix1) * max(0f, iy2 - iy1)
        val union = max(0f, a.width()) * max(0f, a.height()) + max(0f, b.width()) * max(0f, b.height()) - inter
        return if (union > 1e-6f) inter / union else 0f
    }
}
