package com.boxdim.ai

import android.graphics.Bitmap
import android.graphics.RectF
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max

enum class MeasureState { IDLE, SCANNING, MEASURING, LOCKED }

data class TrackedBox(
    val trackId: Int,
    var boxNorm: RectF,
    var category: String,
    var confidence: Float,
    var missedFrames: Int = 0,
    var cornersFullNorm: Array<FloatArray>? = null,
    var visProbs: FloatArray? = null,
    val views: MutableList<ViewObservation> = mutableListOf(),
    var dimsEmaCm: FloatArray? = null,
    var lockedDimsCm: FloatArray? = null,
    var reconstruction3D: ReconstructionResult3D? = null,
    var state: MeasureState = MeasureState.IDLE
)

data class TrackerFrameOutput(
    val tracks: List<TrackedBox>,
    val selectedTrack: TrackedBox?,
    val lostMessage: String?,
    val objectMovedWarning: Boolean,
    val worldProjJitterPx: Float,
    val blurVariance: Float,
    val isBlurry: Boolean,
    val inferenceMs: Float
)

/**
 * Stages 6 & 7: Persistent IoU Multi-Object Tracker integrated with Visual-Inertial Odometry
 * and World-Space Object Attachment.
 *   - Uses synchronized VIO keyframes (never creates false baselines during pure rotation).
 *   - Projects world-space reconstructed cuboid vertices into live frames to keep the 3D wireframe attached.
 *   - Separates physical object movement from camera motion.
 */
class PersistentTracker(
    private val minViews: Int = 2,
    var blurThreshold: Float = 85f
) {
    private var nextId = 1
    private val tracks = linkedMapOf<Int, TrackedBox>()
    var selectedTrackId: Int? = null
        private set
    private var lostMessage: String? = null
    private var lastGeomTsMs = 0L

    @Synchronized
    fun reset() {
        tracks.clear()
        selectedTrackId = null
        lostMessage = null
    }

    @Synchronized
    fun deselect() {
        selectedTrackId?.let { tracks[it]?.state = MeasureState.IDLE }
        selectedTrackId = null
        lostMessage = null
    }

    @Synchronized
    fun selectAt(normX: Float, normY: Float): Int? {
        lostMessage = null
        var bestId: Int? = null
        var bestDist = Float.MAX_VALUE
        for ((tid, tr) in tracks) {
            val inside = tr.boxNorm.contains(normX, normY)
            val d = hypot(normX - tr.boxNorm.centerX(), normY - tr.boxNorm.centerY())
            if (inside && d < bestDist) {
                bestDist = d
                bestId = tid
            }
        }
        if (bestId == null) {
            for ((tid, tr) in tracks) {
                val d = hypot(normX - tr.boxNorm.centerX(), normY - tr.boxNorm.centerY())
                if (d < 0.22f && d < bestDist) {
                    bestDist = d
                    bestId = tid
                }
            }
        }

        if (bestId != null && bestId == selectedTrackId) {
            deselect()
            return null
        }
        if (bestId != null) {
            selectedTrackId = bestId
            tracks[bestId]?.apply {
                views.clear()
                dimsEmaCm = null
                lockedDimsCm = null
                reconstruction3D = null
                state = MeasureState.SCANNING
            }
        }
        return selectedTrackId
    }

    @Synchronized
    fun getSelectedBoxNorm(): RectF? = selectedTrackId?.let { tracks[it]?.boxNorm }

    @Synchronized
    fun update(
        bitmap: Bitmap,
        frameTsNs: Long,
        detections: List<Detection2D>,
        spatialModel: SpatialCornerModel,
        K: CalibratedIntrinsics,
        vio: VioFrameResult
    ): TrackerFrameOutput {
        val t0 = System.nanoTime()
        val blurVar = GeometrySolver3D.computeBlurVariance(bitmap)
        val isBlurry = blurVar < blurThreshold

        // Associate detections with existing tracks by IoU (never silently switch selectedId)
        val matchedTracks = mutableSetOf<Int>()
        val matchedDets = mutableSetOf<Int>()
        val pairs = mutableListOf<Triple<Float, Int, Int>>()
        for ((tid, tr) in tracks) {
            for (di in detections.indices) {
                val iou = MultiObjectDetector.iou(tr.boxNorm, detections[di].boxNorm)
                if (iou >= 0.22f) pairs.add(Triple(iou, tid, di))
            }
        }
        pairs.sortByDescending { it.first }
        for ((_, tid, di) in pairs) {
            if (tid in matchedTracks || di in matchedDets) continue
            matchedTracks.add(tid)
            matchedDets.add(di)
            val d = detections[di]
            val tr = tracks[tid] ?: continue
            tr.boxNorm = RectF(
                0.65f * d.boxNorm.left + 0.35f * tr.boxNorm.left,
                0.65f * d.boxNorm.top + 0.35f * tr.boxNorm.top,
                0.65f * d.boxNorm.right + 0.35f * tr.boxNorm.right,
                0.65f * d.boxNorm.bottom + 0.35f * tr.boxNorm.bottom
            )
            tr.category = d.category
            tr.confidence = d.confidence
            tr.missedFrames = 0
        }

        val toRemove = mutableListOf<Int>()
        for ((tid, tr) in tracks) {
            if (tid !in matchedTracks) {
                tr.missedFrames++
                if (tid == selectedTrackId && tr.missedFrames >= 14) {
                    lostMessage = "Object lost — tap to select again"
                    selectedTrackId = null
                    toRemove.add(tid)
                } else if (tid != selectedTrackId && tr.missedFrames >= 4) {
                    toRemove.add(tid)
                }
            }
        }
        for (tid in toRemove) tracks.remove(tid)

        for (di in detections.indices) {
            if (di in matchedDets) continue
            val d = detections[di]
            val tid = nextId++
            tracks[tid] = TrackedBox(tid, RectF(d.boxNorm), d.category, d.confidence)
        }

        var objMovedWarning = false
        var projJitterPx = 0f
        val sel = selectedTrackId?.let { tracks[it] }
        if (sel != null) {
            // Project existing world-space cuboid into live VIO camera frame
            val worldProj = sel.reconstruction3D?.let { recon ->
                GeometrySolver3D.projectWorldVerticesToNorm(
                    recon.vertices3dMeters,
                    vio.rotCamFromWorld,
                    vio.transCamMeters,
                    K
                )
            }

            if (sel.missedFrames == 0) {
                val pred = spatialModel.predictOnCrop(bitmap, sel.boxNorm)
                sel.visProbs = pred.visProbs
                if (pred.boxProb >= 0.40f) sel.category = pred.category

                // Check physical object movement vs camera movement (Experiment F)
                if (worldProj != null) {
                    var errSum = 0f
                    for (c in 0 until 8) {
                        val dx = (worldProj[c][0] - pred.cornersFullNorm[c][0]) * K.imgW
                        val dy = (worldProj[c][1] - pred.cornersFullNorm[c][1]) * K.imgH
                        errSum += hypot(dx, dy)
                    }
                    projJitterPx = errSum / 8f
                }

                if (vio.objectMovedIndependently || (vio.isStationaryZupt && worldProj != null && projJitterPx > 45f)) {
                    objMovedWarning = true
                    sel.views.clear()
                    sel.reconstruction3D = null
                    sel.dimsEmaCm = null
                    sel.lockedDimsCm = null
                    sel.state = MeasureState.SCANNING
                }

                // Fuse world-projected 3D wireframe with live Session 6 corners for rock-solid attachment
                if (worldProj != null && !objMovedWarning && projJitterPx < 60f) {
                    sel.cornersFullNorm = Array(8) { c ->
                        val alpha = if (isBlurry) 0.85f else 0.45f
                        floatArrayOf(
                            alpha * worldProj[c][0] + (1f - alpha) * pred.cornersFullNorm[c][0],
                            alpha * worldProj[c][1] + (1f - alpha) * pred.cornersFullNorm[c][1]
                        )
                    }
                } else {
                    sel.cornersFullNorm = pred.cornersFullNorm
                }

                // Keyframe observation collection strictly gated by VIO baseline (never pure rotation!)
                if (!isBlurry && !pred.isBorderTruncated && !vio.falseBaselineRejected) {
                    val shouldAdd = sel.views.isEmpty() || vio.keyframeAccepted
                    if (shouldAdd) {
                        sel.views.add(
                            ViewObservation(
                                cornersNorm = pred.cornersFullNorm,
                                visProbs = pred.visProbs,
                                rotMat = vio.rotCamFromWorld.copyOf(),
                                transVec = vio.transCamMeters.copyOf(),
                                timestampNs = frameTsNs
                            )
                        )
                        if (sel.views.size > 6) sel.views.removeAt(0)
                    }
                }

                val nowMs = System.currentTimeMillis()
                if (sel.views.size >= minViews && (nowMs - lastGeomTsMs) >= 280L) {
                    lastGeomTsMs = nowMs
                    val recon = GeometrySolver3D.reconstructWithVioPoses(sel.views, K, vio.scaleIsUncertain)
                    if (recon != null) {
                        sel.reconstruction3D = recon
                        val dims = recon.dimsCm
                        val prev = sel.dimsEmaCm
                        if (prev == null) {
                            sel.dimsEmaCm = dims
                        } else {
                            val maxRel = max(
                                abs(dims[0] - prev[0]) / max(prev[0], 1f),
                                max(abs(dims[1] - prev[1]) / max(prev[1], 1f), abs(dims[2] - prev[2]) / max(prev[2], 1f))
                            )
                            if (maxRel < 0.40f) {
                                sel.dimsEmaCm = floatArrayOf(
                                    0.65f * prev[0] + 0.35f * dims[0],
                                    0.65f * prev[1] + 0.35f * dims[1],
                                    0.65f * prev[2] + 0.35f * dims[2]
                                )
                            }
                        }
                        if (sel.views.size >= 4) {
                            sel.state = MeasureState.LOCKED
                            sel.lockedDimsCm = sel.dimsEmaCm?.copyOf()
                        } else {
                            sel.state = MeasureState.MEASURING
                        }
                    } else {
                        sel.state = MeasureState.SCANNING
                    }
                } else if (sel.views.size < minViews) {
                    sel.state = MeasureState.SCANNING
                }
            } else if (worldProj != null) {
                // During temporary occlusion/shake, hold world-projected wireframe!
                sel.cornersFullNorm = worldProj
            }
        }

        val ms = (System.nanoTime() - t0) / 1_000_000f
        return TrackerFrameOutput(
            tracks = tracks.values.map { it.copy() },
            selectedTrack = sel?.copy(),
            lostMessage = lostMessage,
            objectMovedWarning = objMovedWarning,
            worldProjJitterPx = projJitterPx,
            blurVariance = blurVar,
            isBlurry = isBlurry,
            inferenceMs = ms
        )
    }
}
