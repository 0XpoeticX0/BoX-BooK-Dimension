package com.boxdim.parcel3d

import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.RectF
import kotlin.math.*

data class VioKeyframe(
    val K: CalibratedIntrinsics,
    val rotCamFromWorld: FloatArray, // 3x3 R_cw
    val transCamMeters: FloatArray,  // 3-vector t_cw so X_cam = R_cw * X_world + t_cw
    val timestampNs: Long,
    val inlierRatio: Float,
    val poseConfidence: Float,
    val derotatedParallaxPx: Float
)

data class VioFrameResult(
    val rotCamFromWorld: FloatArray,     // current synced 3x3 R_cw
    val transCamMeters: FloatArray,      // current VIO 3-vector t_cw
    val isStationaryZupt: Boolean,
    val rawFlowPx: Float,
    val derotatedFlowPx: Float,          // near 0 under pure rotation!
    val inlierCount: Int,
    val inlierRatio: Float,
    val trackedCount: Int,
    val syncDeltaMs: Float,
    val gyroNormRadS: Float,
    val keyframeAccepted: Boolean,
    val falseBaselineRejected: Boolean,  // true when rotation occurred without translation
    val scaleIsUncertain: Boolean,
    val objectMovedIndependently: Boolean,
    val camCenterWorldMeters: FloatArray,
    val vioLatencyMs: Float
)

/**
 * Stages 3, 4 & 5:
 *   - Rotation-aware Shi-Tomasi + 2-level Pyramidal Lucas-Kanade KLT (derotated via IMU SLERP)
 *   - Known-rotation 2-point RANSAC Essential-Matrix solver for full 3D [tx, ty, tz]
 *   - IMU pre-integration scale alignment & uncertainty reporting
 *   - Sliding-window keyframe management rejecting pure rotational shake
 */
class VisualInertialOdometry(
    private val maxKeyframes: Int = 6
) {
    private val workW = 180
    private val workH = 320

    private data class Pyramid(val w0: Int, val h0: Int, val l0: FloatArray, val gx0: FloatArray, val gy0: FloatArray,
                               val w1: Int, val h1: Int, val l1: FloatArray, val gx1: FloatArray, val gy1: FloatArray)

    private var prevPyr: Pyramid? = null
    private var prevPts: MutableList<FloatArray> = mutableListOf() // [u, v] in workW x workH
    private var prevRotCw: FloatArray? = null

    // Accumulated Camera-from-World pose: X_cam = R_cw * X_world + t_cw
    private var curRotCw = floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f)
    private var curTransCw = floatArrayOf(0f, 0f, 0f)
    private var lastKeyframePosWorld = floatArrayOf(0f, 0f, 0f)
    private var accumDerotFlowSinceKf = 0f

    val keyframes = ArrayDeque<VioKeyframe>(maxKeyframes + 1)
    private var metricScaleConfirmedCount = 0

    fun reset(initialRotCw: FloatArray? = null) {
        prevPyr = null
        prevPts.clear()
        prevRotCw = initialRotCw?.copyOf()
        curRotCw = initialRotCw?.copyOf() ?: floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f)
        curTransCw = floatArrayOf(0f, 0f, 0f)
        lastKeyframePosWorld = floatArrayOf(0f, 0f, 0f)
        accumDerotFlowSinceKf = 0f
        metricScaleConfirmedCount = 0
        keyframes.clear()
    }

    fun processFrame(
        uprightBitmap: Bitmap,
        frameTsNs: Long,
        KFull: CalibratedIntrinsics,
        imuPose: ImuSyncedPose,
        isBlurry: Boolean,
        selectedBoxNorm: RectF?
    ): VioFrameResult {
        val t0 = System.nanoTime()
        val pyr = buildPyramid(uprightBitmap)
        val KSmall = KFull.scaled(workW, workH)
        val RCurr = imuPose.rotCamFromWorld.copyOf()
        curRotCw = RCurr

        val RPrev = prevRotCw
        val pPyr = prevPyr
        if (RPrev == null || pPyr == null || prevPts.size < 10) {
            prevPyr = pyr
            prevRotCw = RCurr.copyOf()
            prevPts = detectFeatures(pyr, selectedBoxNorm)
            val camWorld = camCenterFromRt(curRotCw, curTransCw)
            if (!isBlurry && keyframes.isEmpty()) {
                keyframes.addLast(VioKeyframe(KFull, curRotCw.copyOf(), curTransCw.copyOf(), frameTsNs, 1f, 1f, 0f))
                lastKeyframePosWorld = camWorld.copyOf()
            }
            return VioFrameResult(
                rotCamFromWorld = curRotCw.copyOf(),
                transCamMeters = curTransCw.copyOf(),
                isStationaryZupt = imuPose.isStationaryZupt,
                rawFlowPx = 0f,
                derotatedFlowPx = 0f,
                inlierCount = 0,
                inlierRatio = 0f,
                trackedCount = prevPts.size,
                syncDeltaMs = imuPose.syncDeltaMs,
                gyroNormRadS = imuPose.gyroNormRadS,
                keyframeAccepted = keyframes.size == 1 && !isBlurry,
                falseBaselineRejected = false,
                scaleIsUncertain = true,
                objectMovedIndependently = false,
                camCenterWorldMeters = camWorld,
                vioLatencyMs = (System.nanoTime() - t0) * 1e-6f
            )
        }

        // R_rel = R_curr * R_prev^T rotates rays from prev camera frame into curr camera frame
        val RRel = mul3x3(RCurr, transpose3x3(RPrev))
        val HRot = computeRotationalHomography(KSmall, RRel)

        val bgSrc = mutableListOf<FloatArray>()
        val bgDst = mutableListOf<FloatArray>()
        val bgPred = mutableListOf<FloatArray>()
        val objFlows = mutableListOf<Float>()
        val rawFlows = mutableListOf<Float>()
        val derotFlows = mutableListOf<Float>()

        val keptNextPts = mutableListOf<FloatArray>()
        for (pt in prevPts) {
            val u0 = pt[0]; val v0 = pt[1]
            // Predict rotated location in current frame via calibrated rotational homography HRot
            val pred = applyHomography(HRot, u0, v0)
            val tracked = trackPointLK(pPyr, pyr, u0, v0, pred[0], pred[1]) ?: continue
            // Forward-backward check
            val backPred = applyHomography(invert3x3(HRot) ?: floatArrayOf(1f,0f,0f,0f,1f,0f,0f,0f,1f), tracked[0], tracked[1])
            val back = trackPointLK(pyr, pPyr, tracked[0], tracked[1], backPred[0], backPred[1]) ?: continue
            val fbErr = hypot(back[0] - u0, back[1] - v0)
            if (fbErr > 2.0f) continue

            val rawF = hypot(tracked[0] - u0, tracked[1] - v0)
            val derotF = hypot(tracked[0] - pred[0], tracked[1] - pred[1])
            keptNextPts.add(tracked)

            val nx = tracked[0] / workW.toFloat()
            val ny = tracked[1] / workH.toFloat()
            val insideSelectedObj = selectedBoxNorm?.contains(nx, ny) == true
            if (insideSelectedObj) {
                objFlows.add(derotF)
            } else {
                bgSrc.add(floatArrayOf(u0, v0))
                bgDst.add(tracked)
                bgPred.add(pred)
                rawFlows.add(rawF)
                derotFlows.add(derotF)
            }
        }

        val medRaw = if (rawFlows.isNotEmpty()) median(rawFlows) else 0f
        val medDerot = if (derotFlows.isNotEmpty()) median(derotFlows) else 0f
        val medObjDerot = if (objFlows.isNotEmpty()) median(objFlows) else 0f

        // Solve full 3D relative translation direction [tx, ty, tz] with known-rotation 2-point RANSAC
        var inlierCount = 0
        var inlierRatio = 0f
        var falseBaselineRejected = false
        var keyframeAccepted = false

        if (bgSrc.size >= 8 && !imuPose.isStationaryZupt && !isBlurry) {
            val ransac = solveTranslationKnownRotationRansac(bgSrc, bgDst, KSmall, RRel)
            if (ransac != null) {
                val (tUnit, inliers) = ransac
                inlierCount = inliers
                inlierRatio = inliers.toFloat() / bgSrc.size.toFloat()

                // Reject pure rotational motion mistaken for translation!
                if (medDerot < 0.35f && medRaw > 2.5f) {
                    falseBaselineRejected = true
                } else if (inlierCount >= 6 && inlierRatio >= 0.40f && medDerot >= 0.35f) {
                    // Combine with IMU pre-integrated displacement for metric scale when SNR suffices
                    val dpCamImu = floatArrayOf(
                        RCurr[0] * imuPose.deltaPosWorldM[0] + RCurr[1] * imuPose.deltaPosWorldM[1] + RCurr[2] * imuPose.deltaPosWorldM[2],
                        RCurr[3] * imuPose.deltaPosWorldM[0] + RCurr[4] * imuPose.deltaPosWorldM[1] + RCurr[5] * imuPose.deltaPosWorldM[2],
                        RCurr[6] * imuPose.deltaPosWorldM[0] + RCurr[7] * imuPose.deltaPosWorldM[1] + RCurr[8] * imuPose.deltaPosWorldM[2]
                    )
                    val imuNorm = sqrt(dpCamImu[0] * dpCamImu[0] + dpCamImu[1] * dpCamImu[1] + dpCamImu[2] * dpCamImu[2])
                    val cosAlign = if (imuNorm > 1e-4f) {
                        abs((tUnit[0] * dpCamImu[0] + tUnit[1] * dpCamImu[1] + tUnit[2] * dpCamImu[2]) / imuNorm)
                    } else 0f

                    val stepMeters: Float
                    if (imuNorm > 0.012f && cosAlign > 0.45f) {
                        stepMeters = (imuNorm * cosAlign).coerceIn(0.005f, 0.20f)
                        metricScaleConfirmedCount++
                    } else {
                        // Conservative visual parallax displacement proportional to focal-normalized flow
                        stepMeters = (medDerot / KSmall.fx * 0.65f).coerceIn(0.003f, 0.08f)
                    }

                    // Propagate camera pose: t_curr = R_rel * t_prev + step * t_unit
                    val tPrevRot = floatArrayOf(
                        RRel[0] * curTransCw[0] + RRel[1] * curTransCw[1] + RRel[2] * curTransCw[2],
                        RRel[3] * curTransCw[0] + RRel[4] * curTransCw[1] + RRel[5] * curTransCw[2],
                        RRel[6] * curTransCw[0] + RRel[7] * curTransCw[1] + RRel[8] * curTransCw[2]
                    )
                    curTransCw[0] = tPrevRot[0] + stepMeters * tUnit[0]
                    curTransCw[1] = tPrevRot[1] + stepMeters * tUnit[1]
                    curTransCw[2] = tPrevRot[2] + stepMeters * tUnit[2]
                    accumDerotFlowSinceKf += medDerot
                }
            }
        } else if (imuPose.isStationaryZupt && medRaw > 2.0f) {
            falseBaselineRejected = true
        }

        val camWorld = camCenterFromRt(curRotCw, curTransCw)
        val distSinceKf = sqrt(
            (camWorld[0] - lastKeyframePosWorld[0]).pow(2) +
            (camWorld[1] - lastKeyframePosWorld[1]).pow(2) +
            (camWorld[2] - lastKeyframePosWorld[2]).pow(2)
        )

        // Stage 5: Keyframe acceptance (strictly requires real derotated parallax + inliers, never pure rotation)
        if (!isBlurry && !imuPose.isStationaryZupt && !falseBaselineRejected &&
            inlierCount >= 6 && inlierRatio >= 0.40f && (accumDerotFlowSinceKf >= 2.2f || distSinceKf >= 0.025f)
        ) {
            keyframeAccepted = true
            keyframes.addLast(
                VioKeyframe(
                    K = KFull,
                    rotCamFromWorld = curRotCw.copyOf(),
                    transCamMeters = curTransCw.copyOf(),
                    timestampNs = frameTsNs,
                    inlierRatio = inlierRatio,
                    poseConfidence = (inlierRatio * min(1f, accumDerotFlowSinceKf / 6f)).coerceIn(0.1f, 1f),
                    derotatedParallaxPx = accumDerotFlowSinceKf
                )
            )
            if (keyframes.size > maxKeyframes) keyframes.removeFirst()
            lastKeyframePosWorld = camWorld.copyOf()
            accumDerotFlowSinceKf = 0f
        }

        // Experiment F distinction: object moving significantly while background is stationary
        val objectMovedIndep = (imuPose.isStationaryZupt || medDerot < 1.8f) && medObjDerot > 4.5f && objFlows.size >= 2

        // Top up features cleanly if count dropped
        if (keptNextPts.size < 22) {
            val fresh = detectFeatures(pyr, null)
            for (fp in fresh) {
                if (keptNextPts.none { hypot(it[0] - fp[0], it[1] - fp[1]) < 12f }) {
                    keptNextPts.add(fp)
                    if (keptNextPts.size >= 42) break
                }
            }
        }
        prevPyr = pyr
        prevRotCw = RCurr.copyOf()
        prevPts = keptNextPts

        return VioFrameResult(
            rotCamFromWorld = curRotCw.copyOf(),
            transCamMeters = curTransCw.copyOf(),
            isStationaryZupt = imuPose.isStationaryZupt,
            rawFlowPx = medRaw,
            derotatedFlowPx = medDerot,
            inlierCount = inlierCount,
            inlierRatio = inlierRatio,
            trackedCount = bgSrc.size,
            syncDeltaMs = imuPose.syncDeltaMs,
            gyroNormRadS = imuPose.gyroNormRadS,
            keyframeAccepted = keyframeAccepted,
            falseBaselineRejected = falseBaselineRejected,
            scaleIsUncertain = metricScaleConfirmedCount < 2,
            objectMovedIndependently = objectMovedIndep,
            camCenterWorldMeters = camWorld,
            vioLatencyMs = (System.nanoTime() - t0) * 1e-6f
        )
    }

    /** Known-rotation 2-point RANSAC Essential-Matrix solver: (b2 x (R_rel * b1))^T t = 0 */
    private fun solveTranslationKnownRotationRansac(
        src: List<FloatArray>,
        dst: List<FloatArray>,
        K: CalibratedIntrinsics,
        RRel: FloatArray
    ): Pair<FloatArray, Int>? {
        val n = src.size
        if (n < 4) return null
        val aVecs = Array(n) { i ->
            val b1 = normRay(src[i][0], src[i][1], K)
            val b2 = normRay(dst[i][0], dst[i][1], K)
            val rb1 = floatArrayOf(
                RRel[0] * b1[0] + RRel[1] * b1[1] + RRel[2] * b1[2],
                RRel[3] * b1[0] + RRel[4] * b1[1] + RRel[5] * b1[2],
                RRel[6] * b1[0] + RRel[7] * b1[1] + RRel[8] * b1[2]
            )
            // a = normalize(b2 x (R * b1))
            val cr = floatArrayOf(
                b2[1] * rb1[2] - b2[2] * rb1[1],
                b2[2] * rb1[0] - b2[0] * rb1[2],
                b2[0] * rb1[1] - b2[1] * rb1[0]
            )
            val nm = sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).coerceAtLeast(1e-6f)
            floatArrayOf(cr[0] / nm, cr[1] / nm, cr[2] / nm)
        }

        var bestInliers = 0
        var bestT: FloatArray? = null
        val step = max(1, n / 8)
        for (i in 0 until n step step) {
            for (j in i + 1 until n step step) {
                val ai = aVecs[i]; val aj = aVecs[j]
                val cand = floatArrayOf(
                    ai[1] * aj[2] - ai[2] * aj[1],
                    ai[2] * aj[0] - ai[0] * aj[2],
                    ai[0] * aj[1] - ai[1] * aj[0]
                )
                val nm = sqrt(cand[0] * cand[0] + cand[1] * cand[1] + cand[2] * cand[2])
                if (nm < 1e-4f) continue
                cand[0] /= nm; cand[1] /= nm; cand[2] /= nm

                var cnt = 0
                for (m in 0 until n) {
                    val err = abs(aVecs[m][0] * cand[0] + aVecs[m][1] * cand[1] + aVecs[m][2] * cand[2])
                    if (err < 0.03f) cnt++
                }
                if (cnt > bestInliers) {
                    bestInliers = cnt
                    bestT = cand
                }
            }
        }
        val t = bestT ?: return null

        // Enforce positive depth cheirality (camera moves opposite to observed scene flow)
        var posScore = 0
        for (i in 0 until n) {
            val b1 = normRay(src[i][0], src[i][1], K)
            val b2 = normRay(dst[i][0], dst[i][1], K)
            val rb1 = floatArrayOf(
                RRel[0] * b1[0] + RRel[1] * b1[1] + RRel[2] * b1[2],
                RRel[3] * b1[0] + RRel[4] * b1[1] + RRel[5] * b1[2],
                RRel[6] * b1[0] + RRel[7] * b1[1] + RRel[8] * b1[2]
            )
            // Flow (b2 - R*b1) should oppose t for positive depth
            val d = (b2[0] - rb1[0]) * t[0] + (b2[1] - rb1[1]) * t[1] + (b2[2] - rb1[2]) * t[2]
            if (d < 0f) posScore++ else posScore--
        }
        if (posScore < 0) {
            t[0] = -t[0]; t[1] = -t[1]; t[2] = -t[2]
        }
        return t to bestInliers
    }

    private fun normRay(u: Float, v: Float, K: CalibratedIntrinsics): FloatArray {
        val x = (u - K.cx) / K.fx
        val y = (v - K.cy) / K.fy
        val n = sqrt(x * x + y * y + 1f)
        return floatArrayOf(x / n, y / n, 1f / n)
    }

    private fun buildPyramid(bmp: Bitmap): Pyramid {
        val small = Bitmap.createScaledBitmap(bmp, workW, workH, true)
        val px = IntArray(workW * workH)
        small.getPixels(px, 0, workW, 0, 0, workW, workH)
        if (small !== bmp) small.recycle()

        val l0 = FloatArray(workW * workH)
        for (i in px.indices) {
            val c = px[i]
            l0[i] = 0.299f * Color.red(c) + 0.587f * Color.green(c) + 0.114f * Color.blue(c)
        }
        val (gx0, gy0) = computeGrads(l0, workW, workH)

        val w1 = workW / 2; val h1 = workH / 2
        val l1 = FloatArray(w1 * h1)
        for (y in 0 until h1) {
            for (x in 0 until w1) {
                val i0 = (2 * y) * workW + (2 * x)
                l1[y * w1 + x] = 0.25f * (l0[i0] + l0[i0 + 1] + l0[i0 + workW] + l0[i0 + workW + 1])
            }
        }
        val (gx1, gy1) = computeGrads(l1, w1, h1)
        return Pyramid(workW, workH, l0, gx0, gy0, w1, h1, l1, gx1, gy1)
    }

    private fun computeGrads(img: FloatArray, w: Int, h: Int): Pair<FloatArray, FloatArray> {
        val gx = FloatArray(w * h)
        val gy = FloatArray(w * h)
        for (y in 1 until h - 1) {
            val row = y * w
            for (x in 1 until w - 1) {
                gx[row + x] = 0.5f * (img[row + x + 1] - img[row + x - 1])
                gy[row + x] = 0.5f * (img[row + w + x] - img[row - w + x])
            }
        }
        return gx to gy
    }

    private fun detectFeatures(pyr: Pyramid, excludeBoxNorm: RectF?): MutableList<FloatArray> {
        val pts = mutableListOf<FloatArray>()
        val gridCols = 5; val gridRows = 8
        val cellW = pyr.w0 / gridCols; val cellH = pyr.h0 / gridRows
        for (gr in 0 until gridRows) {
            for (gc in 0 until gridCols) {
                var bestScore = 800f
                var bestX = -1f; var bestY = -1f
                val xStart = max(4, gc * cellW); val xEnd = min(pyr.w0 - 4, (gc + 1) * cellW)
                val yStart = max(4, gr * cellH); val yEnd = min(pyr.h0 - 4, (gr + 1) * cellH)
                for (y in yStart until yEnd step 2) {
                    for (x in xStart until xEnd step 2) {
                        var sxx = 0f; var syy = 0f; var sxy = 0f
                        for (dy in -1..1) {
                            val r = (y + dy) * pyr.w0
                            for (dx in -1..1) {
                                val gx = pyr.gx0[r + x + dx]; val gy = pyr.gy0[r + x + dx]
                                sxx += gx * gx; syy += gy * gy; sxy += gx * gy
                            }
                        }
                        val tr = sxx + syy
                        val disc = sqrt(((sxx - syy) * (sxx - syy) + 4f * sxy * sxy).coerceAtLeast(0f))
                        val lamMin = 0.5f * (tr - disc)
                        if (lamMin > bestScore) {
                            bestScore = lamMin
                            bestX = x.toFloat(); bestY = y.toFloat()
                        }
                    }
                }
                if (bestX > 0f) pts.add(floatArrayOf(bestX, bestY))
            }
        }
        return pts
    }

    private fun trackPointLK(p0: Pyramid, p1: Pyramid, u0: Float, v0: Float, uInit: Float, vInit: Float): FloatArray? {
        var ux = uInit * 0.5f; var uy = vInit * 0.5f
        val ok1 = lkSingleLevel(p0.l1, p0.gx1, p0.gy1, p0.w1, p0.h1, u0 * 0.5f, v0 * 0.5f, ux, uy)?.also {
            ux = it[0] * 2f; uy = it[1] * 2f
        }
        if (ok1 == null) { ux = uInit; uy = vInit }
        return lkSingleLevel(p0.l0, p0.gx0, p0.gy0, p0.w0, p0.h0, u0, v0, ux, uy)
    }

    private fun lkSingleLevel(
        I0: FloatArray, gx0: FloatArray, gy0: FloatArray, w: Int, h: Int,
        x0: Float, y0: Float, x1Init: Float, y1Init: Float
    ): FloatArray? {
        if (x0 < 3f || x0 > w - 4f || y0 < 3f || y0 > h - 4f) return null
        var sxx = 0f; var syy = 0f; var sxy = 0f
        val tmpl = FloatArray(25)
        val tgx = FloatArray(25)
        val tgy = FloatArray(25)
        var k = 0
        for (dy in -2..2) {
            for (dx in -2..2) {
                val valI = sampleBilinear(I0, w, h, x0 + dx, y0 + dy)
                val vx = sampleBilinear(gx0, w, h, x0 + dx, y0 + dy)
                val vy = sampleBilinear(gy0, w, h, x0 + dx, y0 + dy)
                tmpl[k] = valI; tgx[k] = vx; tgy[k] = vy
                sxx += vx * vx; syy += vy * vy; sxy += vx * vy
                k++
            }
        }
        val det = sxx * syy - sxy * sxy
        if (det < 1e-3f) return null

        var x = x1Init; var y = y1Init
        for (iter in 0 until 5) {
            if (x < 3f || x > w - 4f || y < 3f || y > h - 4f) return null
            var bx = 0f; var by = 0f
            k = 0
            for (dy in -2..2) {
                for (dx in -2..2) {
                    val diff = tmpl[k] - sampleBilinear(I0, w, h, x + dx, y + dy)
                    bx += tgx[k] * diff; by += tgy[k] * diff
                    k++
                }
            }
            val du = (syy * bx - sxy * by) / det
            val dv = (sxx * by - sxy * bx) / det
            x += du; y += dv
            if (du * du + dv * dv < 0.01f) break
        }
        return if (x in 3f..(w - 4f) && y in 3f..(h - 4f)) floatArrayOf(x, y) else null
    }

    private fun sampleBilinear(img: FloatArray, w: Int, h: Int, x: Float, y: Float): Float {
        val ix = x.toInt().coerceIn(0, w - 2)
        val iy = y.toInt().coerceIn(0, h - 2)
        val fx = x - ix; val fy = y - iy
        val r0 = iy * w + ix; val r1 = r0 + w
        return (1f - fx) * (1f - fy) * img[r0] + fx * (1f - fy) * img[r0 + 1] +
            (1f - fx) * fy * img[r1] + fx * fy * img[r1 + 1]
    }

    private fun median(vals: List<Float>): Float {
        val s = vals.sorted()
        return s[s.size / 2]
    }

    private fun camCenterFromRt(R: FloatArray, t: FloatArray): FloatArray = floatArrayOf(
        -(R[0] * t[0] + R[3] * t[1] + R[6] * t[2]),
        -(R[1] * t[0] + R[4] * t[1] + R[7] * t[2]),
        -(R[2] * t[0] + R[5] * t[1] + R[8] * t[2])
    )

    private fun computeRotationalHomography(K: CalibratedIntrinsics, R: FloatArray): FloatArray {
        val invFx = 1f / K.fx; val invFy = 1f / K.fy
        val Kinv = floatArrayOf(invFx, 0f, -K.cx * invFx, 0f, invFy, -K.cy * invFy, 0f, 0f, 1f)
        val Km = floatArrayOf(K.fx, 0f, K.cx, 0f, K.fy, K.cy, 0f, 0f, 1f)
        return mul3x3(Km, mul3x3(R, Kinv))
    }

    private fun applyHomography(H: FloatArray, x: Float, y: Float): FloatArray {
        val w = (H[6] * x + H[7] * y + H[8]).coerceAtLeast(1e-5f)
        return floatArrayOf((H[0] * x + H[1] * y + H[2]) / w, (H[3] * x + H[4] * y + H[5]) / w)
    }

    private fun transpose3x3(m: FloatArray): FloatArray = floatArrayOf(
        m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]
    )

    private fun mul3x3(a: FloatArray, b: FloatArray): FloatArray = floatArrayOf(
        a[0]*b[0]+a[1]*b[3]+a[2]*b[6], a[0]*b[1]+a[1]*b[4]+a[2]*b[7], a[0]*b[2]+a[1]*b[5]+a[2]*b[8],
        a[3]*b[0]+a[4]*b[3]+a[5]*b[6], a[3]*b[1]+a[4]*b[4]+a[5]*b[7], a[3]*b[2]+a[4]*b[5]+a[5]*b[8],
        a[6]*b[0]+a[7]*b[3]+a[8]*b[6], a[6]*b[1]+a[7]*b[4]+a[8]*b[7], a[6]*b[2]+a[7]*b[5]+a[8]*b[8]
    )

    private fun invert3x3(m: FloatArray): FloatArray? {
        val c00 = m[4]*m[8]-m[5]*m[7]; val c01 = m[5]*m[6]-m[3]*m[8]; val c02 = m[3]*m[7]-m[4]*m[6]
        val det = m[0]*c00 + m[1]*c01 + m[2]*c02
        if (abs(det) < 1e-7f) return null
        val id = 1f / det
        return floatArrayOf(
            c00*id, (m[2]*m[7]-m[1]*m[8])*id, (m[1]*m[5]-m[2]*m[4])*id,
            c01*id, (m[0]*m[8]-m[2]*m[6])*id, (m[2]*m[3]-m[0]*m[5])*id,
            c02*id, (m[1]*m[6]-m[0]*m[7])*id, (m[0]*m[4]-m[1]*m[3])*id
        )
    }
}

