package com.boxdim.ar

import android.graphics.Bitmap
import android.graphics.RectF
import com.boxdim.ai.CalibratedIntrinsics
import com.boxdim.ai.Detection2D
import com.boxdim.ai.GeometrySolver3D
import com.boxdim.ai.MeasureState
import com.boxdim.ai.MultiObjectDetector
import com.boxdim.ai.ReconstructionMode
import com.boxdim.ai.ReconstructionResult3D
import com.boxdim.ai.ScaleSource
import com.boxdim.ai.SingleViewResult3D
import com.boxdim.ai.SingleViewSolver3D
import com.boxdim.ai.SpatialCornerModel
import com.boxdim.ai.ViewObservation
import com.google.ar.core.TrackingState
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.sqrt

data class ArTrackedObject(
    val trackId: Int,
    var boxViewNorm: RectF,
    var category: String,
    var confidence: Float,
    var missedFrames: Int = 0,
    var cornersViewNorm: Array<FloatArray>? = null,
    var visProbs: FloatArray? = null,
    val views: MutableList<ViewObservation> = mutableListOf(),
    val keyframeCamPositions: MutableList<FloatArray> = mutableListOf(),
    var dimsEmaCm: FloatArray? = null,
    var lockedDimsCm: FloatArray? = null,
    var singleViewRecon: SingleViewResult3D? = null,
    var reconstruction3D: ReconstructionResult3D? = null,
    var activeMode: ReconstructionMode = ReconstructionMode.SINGLE_VIEW_F4,
    var state: MeasureState = MeasureState.IDLE,
    var categoryVotesBook: Int = 0,
    var categoryVotesCereal: Int = 0,
    var movedStrikeCount: Int = 0
)

data class ArFrameRenderState(
    val tracks: List<ArTrackedObject>,
    val selectedTrack: ArTrackedObject?,
    val statusPrompt: String?,
    val objectMovedWarning: Boolean,
    val isBlurry: Boolean,
    val trackingState: TrackingState,
    val planeCount: Int,
    val inferenceMs: Float
)

/**
 * Combined Mode A (F4 Single-View Quick 3D) + Mode B (F3 ARCore Multi-View Refinement) Tracker:
 *   - Frame 1: Immediately runs SingleViewSolver3D using Session 6 8-corners + intrinsics K
 *     (+ ARCore Depth API when available) to produce a genuine rotatable 3D cuboid from 1 image.
 *   - Multi-View Refinement: As the user moves around the object (>= 5 cm ARCore baseline, minViews=2),
 *     seamlessly upgrades to Candidate 3 multi-view triangulation & rigid-cuboid metric fitting.
 */
class ArBoxTracker(
    private val minViews: Int = 2,
    var blurThreshold: Float = 75f
) {
    private var nextId = 1
    private val tracks = linkedMapOf<Int, ArTrackedObject>()

    @Volatile
    var selectedTrackId: Int? = null
        private set

    @Volatile
    var latestSelectedRecon: ReconstructionResult3D? = null
        private set

    private var lostPrompt: String? = null
    private var lastGeomTsMs = 0L

    @Synchronized
    fun reset() {
        tracks.clear()
        selectedTrackId = null
        latestSelectedRecon = null
        lostPrompt = null
    }

    @Synchronized
    fun deselect() {
        selectedTrackId?.let { tracks[it]?.state = MeasureState.IDLE }
        selectedTrackId = null
        latestSelectedRecon = null
        lostPrompt = null
    }

    @Synchronized
    fun selectBestForQuickCapture(): Int? {
        if (selectedTrackId != null && tracks.containsKey(selectedTrackId)) return selectedTrackId
        val best = tracks.values.minByOrNull { tr ->
            hypot(tr.boxViewNorm.centerX() - 0.5f, tr.boxViewNorm.centerY() - 0.5f) - tr.confidence * 0.1f
        } ?: return null
        selectedTrackId = best.trackId
        latestSelectedRecon = null
        best.apply {
            views.clear()
            keyframeCamPositions.clear()
            dimsEmaCm = null
            lockedDimsCm = null
            singleViewRecon = null
            reconstruction3D = null
            activeMode = ReconstructionMode.SINGLE_VIEW_F4
            state = MeasureState.SCANNING
        }
        return best.trackId
    }

    @Synchronized
    fun selectAtViewNorm(nx: Float, ny: Float): Int? {
        lostPrompt = null
        var bestId: Int? = null
        var bestDist = Float.MAX_VALUE
        for ((tid, tr) in tracks) {
            val inside = tr.boxViewNorm.contains(nx, ny)
            val d = hypot(nx - tr.boxViewNorm.centerX(), ny - tr.boxViewNorm.centerY())
            if (inside && d < bestDist) {
                bestDist = d
                bestId = tid
            }
        }
        if (bestId == null) {
            for ((tid, tr) in tracks) {
                val d = hypot(nx - tr.boxViewNorm.centerX(), ny - tr.boxViewNorm.centerY())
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
            latestSelectedRecon = null
            tracks[bestId]?.apply {
                views.clear()
                keyframeCamPositions.clear()
                dimsEmaCm = null
                lockedDimsCm = null
                singleViewRecon = null
                reconstruction3D = null
                activeMode = ReconstructionMode.SINGLE_VIEW_F4
                state = MeasureState.SCANNING
            }
        }
        return selectedTrackId
    }

    @Synchronized
    fun getSelectedBoxViewCenter(): Pair<Float, Float>? {
        val sel = selectedTrackId?.let { tracks[it] } ?: tracks.values.minByOrNull { tr ->
            hypot(tr.boxViewNorm.centerX() - 0.5f, tr.boxViewNorm.centerY() - 0.5f) - tr.confidence * 0.1f
        } ?: return null
        return Pair(sel.boxViewNorm.centerX(), sel.boxViewNorm.centerY())
    }

    @Synchronized
    fun applyUserReferenceToSelected(refLongestCm: Float): SingleViewResult3D? {
        val sel = selectedTrackId?.let { tracks[it] } ?: return null
        val sv = sel.singleViewRecon ?: return null
        val updated = SingleViewSolver3D.applyUserReferenceLength(sv, refLongestCm)
        sel.singleViewRecon = updated
        if (sel.activeMode == ReconstructionMode.SINGLE_VIEW_F4) {
            sel.dimsEmaCm = updated.dimsCm
        }
        return updated
    }

    @Synchronized
    fun applyUserReferenceOnAxisToSelected(edgeCm: Float, axisIndex: Int): SingleViewResult3D? {
        val sel = selectedTrackId?.let { tracks[it] } ?: return null
        val sv = sel.singleViewRecon ?: return null
        val updated = SingleViewSolver3D.applyUserReferenceOnAxis(sv, edgeCm, axisIndex)
        sel.singleViewRecon = updated
        if (sel.activeMode == ReconstructionMode.SINGLE_VIEW_F4) {
            sel.dimsEmaCm = updated.dimsCm
        }
        return updated
    }

    @Synchronized
    fun applyCategoryPriorToSelected(): SingleViewResult3D? {
        val sel = selectedTrackId?.let { tracks[it] } ?: return null
        val sv = sel.singleViewRecon ?: return null
        val updated = SingleViewSolver3D.applyCategoryPriorEstimate(sv)
        sel.singleViewRecon = updated
        if (sel.activeMode == ReconstructionMode.SINGLE_VIEW_F4) {
            sel.dimsEmaCm = updated.dimsCm
        }
        return updated
    }

    @Synchronized
    fun getSelectedTrackSnapshot(): ArTrackedObject? {
        return selectedTrackId?.let { tracks[it]?.copy() }
    }

    @Synchronized
    fun projectSelectedLive(rotCamFromWorld: FloatArray, transCamMeters: FloatArray, K: CalibratedIntrinsics): Array<FloatArray>? {
        val sel = selectedTrackId?.let { tracks[it] } ?: return null
        val vertsWorld = sel.reconstruction3D?.vertices3dMeters
            ?: sel.singleViewRecon?.takeIf { !it.scaleIsUncertain }?.vertices3dMeters
            ?: return null
        return GeometrySolver3D.projectWorldVerticesToNorm(vertsWorld, rotCamFromWorld, transCamMeters, K)
    }

    @Synchronized
    fun update(
        uprightBitmap: Bitmap,
        pkt: ArFramePacket,
        detectionsBmp: List<Detection2D>,
        spatialModel: SpatialCornerModel
    ): ArFrameRenderState {
        val t0 = System.nanoTime()
        val blurVar = GeometrySolver3D.computeBlurVariance(uprightBitmap)
        val isBlurry = blurVar < blurThreshold
        val isArTracking = pkt.trackingState == TrackingState.TRACKING

        val detsView = detectionsBmp.map { d ->
            Pair(d, ArImageUtils.uprightRectToViewRect(d.boxNorm, pkt.cwRotToUprightDeg, pkt.imgToViewBasis))
        }

        val matchedTracks = mutableSetOf<Int>()
        val matchedDets = mutableSetOf<Int>()
        val pairs = mutableListOf<Triple<Float, Int, Int>>()
        for ((tid, tr) in tracks) {
            for (di in detsView.indices) {
                val iou = MultiObjectDetector.iou(tr.boxViewNorm, detsView[di].second)
                if (iou >= 0.20f) pairs.add(Triple(iou, tid, di))
            }
        }
        pairs.sortByDescending { it.first }
        for ((_, tid, di) in pairs) {
            if (tid in matchedTracks || di in matchedDets) continue
            matchedTracks.add(tid)
            matchedDets.add(di)
            val (rawDet, viewRect) = detsView[di]
            val tr = tracks[tid] ?: continue
            tr.boxViewNorm = RectF(
                0.65f * viewRect.left + 0.35f * tr.boxViewNorm.left,
                0.65f * viewRect.top + 0.35f * tr.boxViewNorm.top,
                0.65f * viewRect.right + 0.35f * tr.boxViewNorm.right,
                0.65f * viewRect.bottom + 0.35f * tr.boxViewNorm.bottom
            )
            tr.category = rawDet.category
            tr.confidence = rawDet.confidence
            tr.missedFrames = 0
        }

        val toRemove = mutableListOf<Int>()
        for ((tid, tr) in tracks) {
            if (tid !in matchedTracks) {
                tr.missedFrames++
                if (tid == selectedTrackId && tr.missedFrames >= 18) {
                    lostPrompt = "Object out of view — tap to measure again"
                    selectedTrackId = null
                    latestSelectedRecon = null
                    toRemove.add(tid)
                } else if (tid != selectedTrackId && tr.missedFrames >= 4) {
                    toRemove.add(tid)
                }
            }
        }
        for (tid in toRemove) tracks.remove(tid)

        for (di in detsView.indices) {
            if (di in matchedDets) continue
            val (rawDet, viewRect) = detsView[di]
            val tid = nextId++
            tracks[tid] = ArTrackedObject(tid, viewRect, rawDet.category, rawDet.confidence)
        }

        var objMovedWarning = false
        val sel = selectedTrackId?.let { tracks[it] }
        if (sel != null) {
            val matchedDetIdx = matchedDets.firstOrNull { di ->
                MultiObjectDetector.iou(sel.boxViewNorm, detsView[di].second) >= 0.20f
            }

            val worldProj = if (isArTracking) {
                sel.reconstruction3D?.let { recon ->
                    GeometrySolver3D.projectWorldVerticesToNorm(
                        recon.vertices3dMeters,
                        pkt.rotCamFromWorld,
                        pkt.transCamMeters,
                        pkt.intrinsicsView
                    )
                }
            } else null

            if (sel.missedFrames == 0) {
                val bmpBox = if (matchedDetIdx != null) {
                    detsView[matchedDetIdx].first.boxNorm
                } else {
                    detectionsBmp.maxByOrNull { MultiObjectDetector.iou(sel.boxViewNorm, ArImageUtils.uprightRectToViewRect(it.boxNorm, pkt.cwRotToUprightDeg, pkt.imgToViewBasis)) }?.boxNorm
                }

                if (bmpBox != null) {
                    val pred = spatialModel.predictOnCrop(uprightBitmap, bmpBox)
                    sel.visProbs = pred.visProbs
                    if (pred.boxProb >= 0.45f) {
                        if (pred.category == "Cereal Box") sel.categoryVotesCereal++ else sel.categoryVotesBook++
                    }
                    if (sel.categoryVotesCereal + sel.categoryVotesBook >= 2) {
                        sel.category = if (sel.categoryVotesCereal > sel.categoryVotesBook) "Cereal Box" else "Book"
                    }

                    val cornersView = Array(8) { c ->
                        ArImageUtils.uprightBmpToViewNorm(
                            pred.cornersFullNorm[c][0],
                            pred.cornersFullNorm[c][1],
                            pkt.cwRotToUprightDeg,
                            pkt.imgToViewBasis
                        )
                    }

                    // Independent physical object movement detection vs ARCore 6-DoF world projection
                    if (worldProj != null && isArTracking && !isBlurry && sel.views.size >= 3) {
                        var errNormSum = 0f
                        for (c in 0 until 8) {
                            errNormSum += hypot(worldProj[c][0] - cornersView[c][0], worldProj[c][1] - cornersView[c][1])
                        }
                        val meanErrNorm = errNormSum / 8f
                        if (meanErrNorm > 0.16f) sel.movedStrikeCount++ else sel.movedStrikeCount = 0
                        if (sel.movedStrikeCount >= 2) {
                            objMovedWarning = true
                            sel.movedStrikeCount = 0
                            sel.views.clear()
                            sel.keyframeCamPositions.clear()
                            sel.reconstruction3D = null
                            latestSelectedRecon = null
                            sel.dimsEmaCm = null
                            sel.lockedDimsCm = null
                            sel.activeMode = ReconstructionMode.SINGLE_VIEW_F4
                            sel.state = MeasureState.SCANNING
                        }
                    } else {
                        sel.movedStrikeCount = 0
                    }

                    if (worldProj != null && !objMovedWarning) {
                        val alpha = if (isBlurry) 0.85f else 0.55f
                        sel.cornersViewNorm = Array(8) { c ->
                            floatArrayOf(
                                alpha * worldProj[c][0] + (1f - alpha) * cornersView[c][0],
                                alpha * worldProj[c][1] + (1f - alpha) * cornersView[c][1]
                            )
                        }
                    } else {
                        sel.cornersViewNorm = cornersView
                    }

                    // MODE A (F4 Mandatory Single-View 2D-to-3D):
                    // Run immediately on Frame 1 (and refresh smoothly while waiting for multi-view)
                    if (sel.reconstruction3D == null && (!isBlurry || sel.singleViewRecon == null)) {
                        val depthM = ArImageUtils.sampleDepthMetersForUprightBox(pkt, bmpBox) ?: pkt.hitTestDistanceMeters
                        val prevRefCm = sel.singleViewRecon?.userRefLongestCm
                        val sv = SingleViewSolver3D.reconstructFromSingleView(
                            cornersNorm = cornersView,
                            visProbs = pred.visProbs,
                            K = pkt.intrinsicsView,
                            category = sel.category,
                            rotCamFromWorld = if (isArTracking) pkt.rotCamFromWorld else null,
                            transCamMeters = if (isArTracking) pkt.transCamMeters else null,
                            arDepthMeters = depthM,
                            userRefLongestCm = prevRefCm
                        )
                        if (sv != null) {
                            val resolvedSv = if (prevRefCm == null && sv.dimsCm == null &&
                                sel.singleViewRecon?.scaleSource == ScaleSource.CATEGORY_PRIOR_ESTIMATE
                            ) {
                                SingleViewSolver3D.applyCategoryPriorEstimate(sv)
                            } else {
                                sv
                            }
                            sel.singleViewRecon = resolvedSv
                            sel.activeMode = ReconstructionMode.SINGLE_VIEW_F4
                            if (resolvedSv.dimsCm != null) sel.dimsEmaCm = resolvedSv.dimsCm
                            if (sel.state == MeasureState.IDLE) sel.state = MeasureState.SCANNING
                        }
                    }

                    // MODE B (F3 Multi-View ARCore Keyframe Collection)
                    if (isArTracking && !isBlurry && !pred.isBorderTruncated) {
                        val camPos = pkt.camWorldPosMeters
                        var minBaselineM = Float.MAX_VALUE
                        for (prevPos in sel.keyframeCamPositions) {
                            val d = sqrt(
                                (camPos[0] - prevPos[0]) * (camPos[0] - prevPos[0]) +
                                (camPos[1] - prevPos[1]) * (camPos[1] - prevPos[1]) +
                                (camPos[2] - prevPos[2]) * (camPos[2] - prevPos[2])
                            )
                            if (d < minBaselineM) minBaselineM = d
                        }
                        if (sel.views.isEmpty() || minBaselineM >= 0.050f) {
                            sel.views.add(
                                ViewObservation(
                                    cornersNorm = cornersView,
                                    visProbs = pred.visProbs,
                                    rotMat = pkt.rotCamFromWorld.copyOf(),
                                    transVec = pkt.transCamMeters.copyOf(),
                                    timestampNs = pkt.timestampNs
                                )
                            )
                            sel.keyframeCamPositions.add(camPos.copyOf())
                            if (sel.views.size > 6) {
                                sel.views.removeAt(0)
                                sel.keyframeCamPositions.removeAt(0)
                            }
                        }
                    }

                    val nowMs = System.currentTimeMillis()
                    if (sel.views.size >= minViews && (nowMs - lastGeomTsMs) >= 240L) {
                        lastGeomTsMs = nowMs
                        val recon = GeometrySolver3D.reconstructWithVioPoses(
                            sel.views,
                            pkt.intrinsicsView,
                            scaleIsUncertain = false
                        )
                        val maxRmsePx = max(pkt.intrinsicsView.imgW, pkt.intrinsicsView.imgH) * 0.09f
                        if (recon != null && recon.reprojectionErrorPx < maxRmsePx) {
                            sel.reconstruction3D = recon
                            sel.activeMode = ReconstructionMode.ARCORE_MULTIVIEW_F3
                            latestSelectedRecon = recon
                            val dims = recon.dimsCm
                            val prev = sel.dimsEmaCm
                            if (prev == null || sel.views.size == minViews) {
                                sel.dimsEmaCm = dims
                            } else {
                                val maxRel = max(
                                    abs(dims[0] - prev[0]) / max(prev[0], 1f),
                                    max(abs(dims[1] - prev[1]) / max(prev[1], 1f), abs(dims[2] - prev[2]) / max(prev[2], 1f))
                                )
                                if (maxRel < 0.45f) {
                                    sel.dimsEmaCm = floatArrayOf(
                                        0.60f * prev[0] + 0.40f * dims[0],
                                        0.60f * prev[1] + 0.40f * dims[1],
                                        0.60f * prev[2] + 0.40f * dims[2]
                                    )
                                }
                            }
                            if (sel.views.size >= 4) {
                                sel.state = MeasureState.LOCKED
                                sel.lockedDimsCm = sel.dimsEmaCm?.copyOf()
                            } else {
                                sel.state = MeasureState.MEASURING
                            }
                        }
                    }
                }
            } else if (worldProj != null) {
                sel.cornersViewNorm = worldProj
            }
        }

        val ms = (System.nanoTime() - t0) / 1_000_000f
        return ArFrameRenderState(
            tracks = tracks.values.map { it.copy() },
            selectedTrack = sel?.copy(),
            statusPrompt = lostPrompt,
            objectMovedWarning = objMovedWarning,
            isBlurry = isBlurry,
            trackingState = pkt.trackingState,
            planeCount = pkt.planeCount,
            inferenceMs = ms
        )
    }
}
