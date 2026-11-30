package com.boxdim.parcel3d

import kotlin.math.*

enum class ReconstructionMode {
    SINGLE_VIEW_F4,
    ARCORE_MULTIVIEW_F3,
    VIO_MULTIVIEW
}

enum class ScaleSource {
    ARCORE_MULTIVIEW_METRIC,
    VIO_MULTIVIEW_METRIC,
    ARCORE_DEPTH_API,
    USER_REFERENCE_DIM,
    CATEGORY_PRIOR_ESTIMATE,
    CATEGORY_PRIOR_UNCERTAIN
}

data class VolumetricMetrics(
    val lengthCm: Float,
    val widthCm: Float,
    val heightCm: Float,
    val volumeCm3: Float,
    val volWeightKg: Float,
    val divisor: Float
)

data class SingleViewResult3D(
    val aspectRatios: FloatArray,            // normalized [1.0, W/L, H/L]
    val dimsCm: FloatArray?,                 // non-null ONLY when metric scale exists (Depth / User Ref)
    val priorRefDimsCm: FloatArray,          // explicitly labeled unverified category prior preview
    val vertices3dMeters: Array<FloatArray>, // [8][3] in camera/world frame (orthogonal cuboid)
    val verticesCameraMeters: Array<FloatArray>,
    val center3dMeters: FloatArray,
    val rotationObj3x3: FloatArray,          // [9] orthogonal SO(3) orientation in camera space
    val reprojectionErrorPx: Float,
    val meanVisProb: Float,
    val scaleSource: ScaleSource,
    val scaleIsUncertain: Boolean,
    val depthApiMeters: Float? = null,
    val userRefLongestCm: Float? = null
)

/**
 * Original F4 Mandatory Module:
 * Genuine Single-View 2D-to-3D Cuboid Reconstruction from ONE camera image using:
 *   - 8 predicted 2D corners (Session 6 Spatial DSNT) + per-corner visibilities
 *   - Calibrated camera intrinsics K
 *   - Projective vanishing directions from 3 parallel cuboid edge sets + SO(3) orthogonalization
 *   - Closed-form 5-DoF center/extent solve across all valid right-handed orientations
 *   - Damped Gauss-Newton (Levenberg-Marquardt) nonlinear reprojection refinement
 *   - Explicit scale handling (ARCore Depth API / User Reference / Uncertain Monocular Shape)
 */
object SingleViewSolver3D {

    private val L_PAIRS = arrayOf(intArrayOf(0, 4), intArrayOf(1, 5), intArrayOf(2, 6), intArrayOf(3, 7))
    private val W_PAIRS = arrayOf(intArrayOf(0, 2), intArrayOf(1, 3), intArrayOf(4, 6), intArrayOf(5, 7))
    private val H_PAIRS = arrayOf(intArrayOf(0, 1), intArrayOf(2, 3), intArrayOf(4, 5), intArrayOf(6, 7))

    private val UNIT_8 = arrayOf(
        doubleArrayOf(-0.5, -0.5, -0.5),
        doubleArrayOf(-0.5, -0.5,  0.5),
        doubleArrayOf(-0.5,  0.5, -0.5),
        doubleArrayOf(-0.5,  0.5,  0.5),
        doubleArrayOf( 0.5, -0.5, -0.5),
        doubleArrayOf( 0.5, -0.5,  0.5),
        doubleArrayOf( 0.5,  0.5, -0.5),
        doubleArrayOf( 0.5,  0.5,  0.5)
    )

    // 4 right-handed sign configurations of (sx, sy, sz) such that sx * sy * sz == +1
    private val RH_SIGNS = arrayOf(
        doubleArrayOf( 1.0,  1.0,  1.0),
        doubleArrayOf( 1.0, -1.0, -1.0),
        doubleArrayOf(-1.0,  1.0, -1.0),
        doubleArrayOf(-1.0, -1.0,  1.0)
    )

    fun reconstructFromSingleView(
        cornersNorm: Array<FloatArray>,
        visProbs: FloatArray,
        K: CalibratedIntrinsics,
        category: String,
        rotCamFromWorld: FloatArray? = null,
        transCamMeters: FloatArray? = null,
        arDepthMeters: Float? = null,
        userRefLongestCm: Float? = null
    ): SingleViewResult3D? {
        if (cornersNorm.size != 8 || visProbs.size != 8) return null
        if (K.fx < 10f || K.fy < 10f || K.imgW <= 0 || K.imgH <= 0) return null

        val u = DoubleArray(8)
        val v = DoubleArray(8)
        val rx = DoubleArray(8)
        val ry = DoubleArray(8)
        val wPt = DoubleArray(8)
        var visSum = 0.0
        for (i in 0 until 8) {
            u[i] = cornersNorm[i][0].toDouble() * K.imgW
            v[i] = cornersNorm[i][1].toDouble() * K.imgH
            rx[i] = (u[i] - K.cx) / K.fx
            ry[i] = (v[i] - K.cy) / K.fy
            val vp = visProbs[i].toDouble().coerceIn(0.05, 1.0)
            wPt[i] = sqrt(vp)
            visSum += visProbs[i].toDouble()
        }
        val meanVis = (visSum / 8.0).toFloat()

        // 1. Estimate 3 vanishing directions + observability confidence
        val vpX = estimateVanishingDir(rx, ry, visProbs, L_PAIRS)
        val vpY = estimateVanishingDir(rx, ry, visProbs, W_PAIRS)
        val vpZ = estimateVanishingDir(rx, ry, visProbs, H_PAIRS)

        // 2. Build orthogonal SO(3) triad prioritizing the 2 strongest vanishing directions
        val baseR = buildOrthogonalTriad(vpX.first, vpX.second, vpY.first, vpY.second, vpZ.first, vpZ.second)

        // 3. Evaluate all 4 right-handed sign flips and solve closed-form 5-DoF linear system
        var bestErr = Double.MAX_VALUE
        var bestR = baseR
        var bestTx = 0.0
        var bestTy = 0.0
        var bestL = 0.25
        var bestW = 0.18
        var bestH = 0.06

        for (signs in RH_SIGNS) {
            val Rtry = arrayOf(
                doubleArrayOf(baseR[0][0] * signs[0], baseR[0][1] * signs[1], baseR[0][2] * signs[2]),
                doubleArrayOf(baseR[1][0] * signs[0], baseR[1][1] * signs[1], baseR[1][2] * signs[2]),
                doubleArrayOf(baseR[2][0] * signs[0], baseR[2][1] * signs[1], baseR[2][2] * signs[2])
            )
            val lin = solveLinearExtents(Rtry, rx, ry, wPt) ?: continue
            val (tx, ty, lx, wy, hz) = lin
            if (lx <= 0.015 || wy <= 0.015 || hz <= 0.015) continue
            val err = evalReprojSq(Rtry, tx, ty, 1.0, lx, wy, hz, u, v, K, wPt)
            if (err < bestErr) {
                bestErr = err
                bestR = Rtry
                bestTx = tx
                bestTy = ty
                bestL = lx
                bestW = wy
                bestH = hz
            }
        }

        // Fallback robust extent seed if degenerate perspective caused negative axis
        if (bestErr == Double.MAX_VALUE) {
            bestR = baseR
            bestTx = rx.average()
            bestTy = ry.average()
            val spanU = (rx.max() - rx.min()).coerceAtLeast(0.08)
            val spanV = (ry.max() - ry.min()).coerceAtLeast(0.08)
            bestL = max(0.08, spanU * 0.85)
            bestW = max(0.06, spanV * 0.70)
            bestH = max(0.04, min(spanU, spanV) * 0.35)
        }

        // 4. Nonlinear Damped Gauss-Newton (Levenberg-Marquardt) reprojection refinement (12 iters)
        val refined = refineReprojectionLM(
            bestR, bestTx, bestTy, bestL, bestW, bestH, u, v, K, wPt
        )
        val optR = refined.first
        var tx = refined.second[0]
        var ty = refined.second[1]
        var tz = 1.0
        var lx = refined.second[2]
        var wy = refined.second[3]
        var hz = refined.second[4]

        val rawSorted = doubleArrayOf(lx, wy, hz).sortedArrayDescending()
        val maxSide = max(1e-6, rawSorted[0])
        // Enforce bounded aspect ratio sanity (prevent collapsed pancake spikes on single-view edge noise)
        val arMid = (rawSorted[1] / maxSide).coerceIn(0.18, 1.0)
        val arMin = (rawSorted[2] / maxSide).coerceIn(0.06, arMid)
        val aspectRatios = floatArrayOf(1.0f, arMid.toFloat(), arMin.toFloat())

        // Compute reprojection RMSE at optimized geometry
        val finalSq = evalReprojSq(optR, tx, ty, tz, lx, wy, hz, u, v, K, DoubleArray(8) { 1.0 })
        val rmsePx = sqrt(finalSq / 8.0).toFloat()

        // 5. Explicit Scale Resolution (NO invented cm presented as ground truth)
        val priorLongestCm = if (category.contains("Cereal", ignoreCase = true)) 28.5f else 22.5f
        val priorRefDimsCm = floatArrayOf(
            priorLongestCm,
            priorLongestCm * aspectRatios[1],
            priorLongestCm * aspectRatios[2]
        )

        val unitVerts = buildVerts(optR, tx, ty, tz, lx, wy, hz)
        var minFrontZ = Double.MAX_VALUE
        for (p in unitVerts) {
            if (p[2] > 0.05 && p[2] < minFrontZ) minFrontZ = p[2]
        }
        val frontDepthUnit = if (minFrontZ < Double.MAX_VALUE) {
            minFrontZ + 0.12 * max(0.0, tz - minFrontZ)
        } else 1.0

        val scaleFactor: Double
        val scaleSource: ScaleSource
        val scaleUncertain: Boolean
        val resolvedDimsCm: FloatArray?

        if (userRefLongestCm != null && userRefLongestCm > 1.0f) {
            scaleFactor = (userRefLongestCm / 100.0) / maxSide
            scaleSource = ScaleSource.USER_REFERENCE_DIM
            scaleUncertain = false
            resolvedDimsCm = floatArrayOf(
                userRefLongestCm,
                userRefLongestCm * aspectRatios[1],
                userRefLongestCm * aspectRatios[2]
            )
        } else if (arDepthMeters != null && arDepthMeters in 0.14f..3.20f) {
            scaleFactor = arDepthMeters.toDouble() / max(0.1, frontDepthUnit)
            scaleSource = ScaleSource.ARCORE_DEPTH_API
            scaleUncertain = false
            val lCm = (maxSide * scaleFactor * 100.0).toFloat().coerceIn(4.0f, 160.0f)
            resolvedDimsCm = floatArrayOf(lCm, lCm * aspectRatios[1], lCm * aspectRatios[2])
        } else {
            // Uncalibrated monocular shape: normalize longest edge = 0.25m visual scale while preserving exact proportions
            scaleFactor = 0.25 / maxSide
            scaleSource = ScaleSource.CATEGORY_PRIOR_UNCERTAIN
            scaleUncertain = true
            resolvedDimsCm = null
        }

        val vertsCam = Array(8) { i ->
            floatArrayOf(
                (unitVerts[i][0] * scaleFactor).toFloat(),
                (unitVerts[i][1] * scaleFactor).toFloat(),
                (unitVerts[i][2] * scaleFactor).toFloat()
            )
        }

        // Convert camera-space cuboid to ARCore world space if ARCore R_cw, t_cw provided
        val vertsWorld = if (rotCamFromWorld != null && transCamMeters != null &&
            rotCamFromWorld.size == 9 && transCamMeters.size == 3
        ) {
            val R = rotCamFromWorld
            val t = transCamMeters
            Array(8) { i ->
                val dx = vertsCam[i][0] - t[0]
                val dy = vertsCam[i][1] - t[1]
                val dz = vertsCam[i][2] - t[2]
                floatArrayOf(
                    R[0] * dx + R[3] * dy + R[6] * dz,
                    R[1] * dx + R[4] * dy + R[7] * dz,
                    R[2] * dx + R[5] * dy + R[8] * dz
                )
            }
        } else {
            Array(8) { i -> vertsCam[i].copyOf() }
        }

        val centerWorld = floatArrayOf(0f, 0f, 0f)
        for (i in 0 until 8) {
            centerWorld[0] += vertsWorld[i][0]
            centerWorld[1] += vertsWorld[i][1]
            centerWorld[2] += vertsWorld[i][2]
        }
        centerWorld[0] /= 8f; centerWorld[1] /= 8f; centerWorld[2] /= 8f

        val rotFlat = floatArrayOf(
            optR[0][0].toFloat(), optR[0][1].toFloat(), optR[0][2].toFloat(),
            optR[1][0].toFloat(), optR[1][1].toFloat(), optR[1][2].toFloat(),
            optR[2][0].toFloat(), optR[2][1].toFloat(), optR[2][2].toFloat()
        )

        return SingleViewResult3D(
            aspectRatios = aspectRatios,
            dimsCm = resolvedDimsCm,
            priorRefDimsCm = priorRefDimsCm,
            vertices3dMeters = vertsWorld,
            verticesCameraMeters = vertsCam,
            center3dMeters = centerWorld,
            rotationObj3x3 = rotFlat,
            reprojectionErrorPx = rmsePx,
            meanVisProb = meanVis,
            scaleSource = scaleSource,
            scaleIsUncertain = scaleUncertain,
            depthApiMeters = arDepthMeters,
            userRefLongestCm = userRefLongestCm
        )
    }

    /** Re-scale an existing SingleViewResult3D by a user-supplied reference longest edge in cm. */
    fun applyUserReferenceLength(res: SingleViewResult3D, refLongestCm: Float): SingleViewResult3D {
        val ratio = res.aspectRatios
        val curDims = res.dimsCm
        val curLongCm = curDims?.get(0) ?: 25.0f
        val mult = refLongestCm / max(1f, curLongCm)

        // Compute current center in world and scale vertices around center (and adjust distance cleanly if depth unknown)
        val cx = res.center3dMeters[0]; val cy = res.center3dMeters[1]; val cz = res.center3dMeters[2]
        val newWorld = Array(8) { i ->
            floatArrayOf(
                cx + (res.vertices3dMeters[i][0] - cx) * mult,
                cy + (res.vertices3dMeters[i][1] - cy) * mult,
                cz + (res.vertices3dMeters[i][2] - cz) * mult
            )
        }
        val newCam = Array(8) { i ->
            floatArrayOf(
                res.verticesCameraMeters[i][0] * mult,
                res.verticesCameraMeters[i][1] * mult,
                res.verticesCameraMeters[i][2] * mult
            )
        }
        return res.copy(
            dimsCm = floatArrayOf(refLongestCm, refLongestCm * ratio[1], refLongestCm * ratio[2]),
            vertices3dMeters = newWorld,
            verticesCameraMeters = newCam,
            scaleSource = ScaleSource.USER_REFERENCE_DIM,
            scaleIsUncertain = false,
            userRefLongestCm = refLongestCm
        )
    }

    /**
     * Scales an existing reconstruction from ANY known edge axis:
     *   axisIndex = 0 (Length / longest), 1 (Width / middle), 2 (Height / shortest).
     */
    fun applyUserReferenceOnAxis(
        res: SingleViewResult3D,
        edgeCm: Float,
        axisIndex: Int
    ): SingleViewResult3D {
        val ratio = res.aspectRatios.getOrElse(axisIndex.coerceIn(0, 2)) { 1.0f }.coerceAtLeast(0.05f)
        val longestCm = edgeCm / ratio
        return applyUserReferenceLength(res, longestCm)
    }

    /**
     * Explicitly adopts the category-based longest-edge prior (e.g. Book ~22.5 cm, Cereal Box ~28.5 cm)
     * as a `CATEGORY_PRIOR_ESTIMATE` when neither depth nor user reference is available.
     * Kept separate from `CATEGORY_PRIOR_UNCERTAIN` so verified cm vs estimates are never conflated.
     */
    fun applyCategoryPriorEstimate(res: SingleViewResult3D): SingleViewResult3D {
        val longestPriorCm = res.priorRefDimsCm.getOrElse(0) { 22.5f }.coerceAtLeast(5f)
        val scaled = applyUserReferenceLength(res, longestPriorCm)
        return scaled.copy(
            scaleSource = ScaleSource.CATEGORY_PRIOR_ESTIMATE,
            scaleIsUncertain = true,
            userRefLongestCm = null
        )
    }

    /** Computes Volume (cmÂ³) = L*W*H and Volumetric Weight (kg) = Volume / divisor cleanly. */
    fun computeVolumetricMetrics(dimsCm: FloatArray?, divisor: Float = 5000f): VolumetricMetrics? {
        if (dimsCm == null || dimsCm.size < 3) return null
        val l = dimsCm[0]
        val w = dimsCm[1]
        val h = dimsCm[2]
        if (l <= 0f || w <= 0f || h <= 0f) return null
        val safeDiv = divisor.coerceAtLeast(100f)
        val vol = l * w * h
        return VolumetricMetrics(
            lengthCm = l,
            widthCm = w,
            heightCm = h,
            volumeCm3 = vol,
            volWeightKg = vol / safeDiv,
            divisor = safeDiv
        )
    }

    private fun estimateVanishingDir(
        rx: DoubleArray,
        ry: DoubleArray,
        vis: FloatArray,
        pairs: Array<IntArray>
    ): Pair<DoubleArray, Double> {
        val M = Array(3) { DoubleArray(3) }
        val deltaAvg = DoubleArray(3)
        var wTotal = 0.0

        for (p in pairs) {
            val a = p[0]; val b = p[1]
            val ra = doubleArrayOf(rx[a], ry[a], 1.0)
            val rb = doubleArrayOf(rx[b], ry[b], 1.0)
            val l = cross(rb, ra)
            val ln = norm(l)
            if (ln < 1e-7) continue
            l[0] /= ln; l[1] /= ln; l[2] /= ln

            val len2d = hypot(rx[b] - rx[a], ry[b] - ry[a])
            val w = sqrt(max(0.05, vis[a].toDouble()) * max(0.05, vis[b].toDouble())) * max(0.01, len2d)
            for (i in 0 until 3) for (j in 0 until 3) M[i][j] += w * l[i] * l[j]
            deltaAvg[0] += w * (rx[b] - rx[a])
            deltaAvg[1] += w * (ry[b] - ry[a])
            wTotal += w
        }

        if (wTotal < 1e-7) return Pair(doubleArrayOf(1.0, 0.0, 0.0), 0.0)
        val (evals, evecs) = jacobiSymmetricEigen(M)
        // Pick eigenvector of smallest eigenvalue
        var minIdx = 0
        for (i in 1 until 3) if (evals[i] < evals[minIdx]) minIdx = i
        val dir = doubleArrayOf(evecs[0][minIdx], evecs[1][minIdx], evecs[2][minIdx])
        val maxEv = max(1e-8, evals.max())
        val sortedEv = evals.sorted()
        val obs = ((sortedEv[1] - sortedEv[0]) / maxEv).coerceIn(0.0, 1.0)

        // Align sign with 2D edge delta
        if (dir[0] * deltaAvg[0] + dir[1] * deltaAvg[1] < 0.0) {
            dir[0] = -dir[0]; dir[1] = -dir[1]; dir[2] = -dir[2]
        }
        return Pair(normalize(dir), obs)
    }

    private fun buildOrthogonalTriad(
        dx: DoubleArray, cx: Double,
        dy: DoubleArray, cy: Double,
        dz: DoubleArray, cz: Double
    ): Array<DoubleArray> {
        val axes = arrayOf(dx, dy, dz)
        val confs = doubleArrayOf(cx, cy, cz)
        val order = listOf(0, 1, 2).sortedByDescending { confs[it] }
        val i0 = order[0]; val i1 = order[1]; val i2 = order[2]

        val out = Array(3) { DoubleArray(3) }
        val v0 = normalize(axes[i0])
        val dot01 = dot(axes[i1], v0)
        var v1 = normalize(doubleArrayOf(axes[i1][0] - dot01 * v0[0], axes[i1][1] - dot01 * v0[1], axes[i1][2] - dot01 * v0[2]))
        if (norm(v1) < 0.5) {
            v1 = normalize(cross(v0, if (abs(v0[0]) < 0.8) doubleArrayOf(1.0, 0.0, 0.0) else doubleArrayOf(0.0, 1.0, 0.0)))
        }
        var v2 = normalize(cross(v0, v1))
        if (dot(v2, axes[i2]) < 0.0) {
            v2 = doubleArrayOf(-v2[0], -v2[1], -v2[2])
        }

        // Put columns back into slots (0=X, 1=Y, 2=Z) and guarantee det(R) == +1
        val cols = Array(3) { DoubleArray(3) }
        cols[i0] = v0; cols[i1] = v1; cols[i2] = v2
        val det = cols[0][0] * (cols[1][1] * cols[2][2] - cols[1][2] * cols[2][1]) -
                  cols[1][0] * (cols[0][1] * cols[2][2] - cols[0][2] * cols[2][1]) +
                  cols[2][0] * (cols[0][1] * cols[1][2] - cols[0][2] * cols[1][1])
        if (det < 0.0) {
            cols[i2] = doubleArrayOf(-cols[i2][0], -cols[i2][1], -cols[i2][2])
        }

        for (r in 0 until 3) {
            out[r][0] = cols[0][r]
            out[r][1] = cols[1][r]
            out[r][2] = cols[2][r]
        }
        return out
    }

    /**
     * Solves 16 ray equations in 5 unknowns [tx, ty, L, W, H] with tz = 1.0m gauge.
     */
    private fun solveLinearExtents(
        R: Array<DoubleArray>,
        rx: DoubleArray,
        ry: DoubleArray,
        wPt: DoubleArray
    ): DoubleArray? {
        val ata = Array(5) { DoubleArray(5) }
        val atb = DoubleArray(5)
        for (i in 0 until 8) {
            val uVec = UNIT_8[i]
            val wx = doubleArrayOf(
                R[0][0] * uVec[0] - rx[i] * R[2][0] * uVec[0],
                R[0][1] * uVec[1] - rx[i] * R[2][1] * uVec[1],
                R[0][2] * uVec[2] - rx[i] * R[2][2] * uVec[2]
            )
            val wy = doubleArrayOf(
                R[1][0] * uVec[0] - ry[i] * R[2][0] * uVec[0],
                R[1][1] * uVec[1] - ry[i] * R[2][1] * uVec[1],
                R[1][2] * uVec[2] - ry[i] * R[2][2] * uVec[2]
            )
            val row1 = doubleArrayOf(1.0, 0.0, wx[0], wx[1], wx[2])
            val rhs1 = rx[i]
            val row2 = doubleArrayOf(0.0, 1.0, wy[0], wy[1], wy[2])
            val rhs2 = ry[i]
            val w = wPt[i] * wPt[i]
            for (r in 0 until 5) {
                atb[r] += w * (row1[r] * rhs1 + row2[r] * rhs2)
                for (c in 0 until 5) ata[r][c] += w * (row1[r] * row1[c] + row2[r] * row2[c])
            }
        }
        return solveNxN(ata, atb, 1e-6)
    }

    private fun refineReprojectionLM(
        initR: Array<DoubleArray>,
        initTx: Double,
        initTy: Double,
        initL: Double,
        initW: Double,
        initH: Double,
        uObs: DoubleArray,
        vObs: DoubleArray,
        K: CalibratedIntrinsics,
        wPt: DoubleArray
    ): Pair<Array<DoubleArray>, DoubleArray> {
        var R = Array(3) { r -> initR[r].copyOf() }
        var tx = initTx
        var ty = initTy
        var logL = ln(initL.coerceIn(0.02, 2.0))
        var logW = ln(initW.coerceIn(0.02, 2.0))
        var logH = ln(initH.coerceIn(0.02, 2.0))
        var lambda = 1e-2

        var curCost = evalReprojSq(R, tx, ty, 1.0, exp(logL), exp(logW), exp(logH), uObs, vObs, K, wPt)

        val eps = 1e-4
        val params = doubleArrayOf(0.0, 0.0, 0.0, tx, ty, logL, logW, logH)
        for (iter in 0 until 12) {
            val baseVec = evalWeightedResiduals(R, tx, ty, exp(logL), exp(logW), exp(logH), uObs, vObs, K, wPt)
            val J = Array(16) { DoubleArray(8) }
            for (p in 0 until 8) {
                val pVec = params.copyOf()
                pVec[p] += eps
                val Rp = if (p < 3) {
                    val dW = doubleArrayOf(if (p == 0) eps else 0.0, if (p == 1) eps else 0.0, if (p == 2) eps else 0.0)
                    mulSO3(so3Exp(dW), R)
                } else R
                val pert = evalWeightedResiduals(
                    Rp,
                    pVec[3], pVec[4],
                    exp(pVec[5]), exp(pVec[6]), exp(pVec[7]),
                    uObs, vObs, K, wPt
                )
                for (r in 0 until 16) J[r][p] = (pert[r] - baseVec[r]) / eps
            }

            val jtj = Array(8) { DoubleArray(8) }
            val jtr = DoubleArray(8)
            for (r in 0 until 16) {
                for (a in 0 until 8) {
                    jtr[a] -= J[r][a] * baseVec[r]
                    for (b in 0 until 8) jtj[a][b] += J[r][a] * J[r][b]
                }
            }
            val step = solveNxN(jtj, jtr, lambda) ?: break
            val dR = so3Exp(doubleArrayOf(step[0], step[1], step[2]))
            val Rnew = mulSO3(dR, R)
            val txNew = tx + step[3]
            val tyNew = ty + step[4]
            val lNew = (logL + step[5]).coerceIn(-4.2, 0.9)
            val wNew = (logW + step[6]).coerceIn(-4.2, 0.9)
            val hNew = (logH + step[7]).coerceIn(-4.2, 0.9)

            val nextCost = evalReprojSq(Rnew, txNew, tyNew, 1.0, exp(lNew), exp(wNew), exp(hNew), uObs, vObs, K, wPt)
            if (nextCost < curCost) {
                R = Rnew
                tx = txNew; ty = tyNew
                logL = lNew; logW = wNew; logH = hNew
                params[3] = tx; params[4] = ty; params[5] = logL; params[6] = logW; params[7] = logH
                curCost = nextCost
                lambda = max(1e-4, lambda * 0.5)
            } else {
                lambda = min(100.0, lambda * 3.0)
            }
        }
        return Pair(R, doubleArrayOf(tx, ty, exp(logL), exp(logW), exp(logH)))
    }

    private fun buildVerts(
        R: Array<DoubleArray>,
        tx: Double,
        ty: Double,
        tz: Double,
        L: Double,
        W: Double,
        H: Double
    ): Array<DoubleArray> {
        return Array(8) { i ->
            val sx = UNIT_8[i][0] * L
            val sy = UNIT_8[i][1] * W
            val sz = UNIT_8[i][2] * H
            doubleArrayOf(
                tx + R[0][0] * sx + R[0][1] * sy + R[0][2] * sz,
                ty + R[1][0] * sx + R[1][1] * sy + R[1][2] * sz,
                tz + R[2][0] * sx + R[2][1] * sy + R[2][2] * sz
            )
        }
    }

    private fun evalWeightedResiduals(
        R: Array<DoubleArray>,
        tx: Double,
        ty: Double,
        L: Double,
        W: Double,
        H: Double,
        uObs: DoubleArray,
        vObs: DoubleArray,
        K: CalibratedIntrinsics,
        wPt: DoubleArray
    ): DoubleArray {
        val out = DoubleArray(16)
        val verts = buildVerts(R, tx, ty, 1.0, L, W, H)
        for (i in 0 until 8) {
            val z = max(0.05, verts[i][2])
            val pu = K.fx * (verts[i][0] / z) + K.cx
            val pv = K.fy * (verts[i][1] / z) + K.cy
            out[2 * i] = wPt[i] * (pu - uObs[i])
            out[2 * i + 1] = wPt[i] * (pv - vObs[i])
        }
        return out
    }

    private fun evalReprojSq(
        R: Array<DoubleArray>,
        tx: Double,
        ty: Double,
        tz: Double,
        L: Double,
        W: Double,
        H: Double,
        uObs: DoubleArray,
        vObs: DoubleArray,
        K: CalibratedIntrinsics,
        wPt: DoubleArray
    ): Double {
        val verts = buildVerts(R, tx, ty, tz, L, W, H)
        var s = 0.0
        for (i in 0 until 8) {
            val z = max(0.05, verts[i][2])
            val pu = K.fx * (verts[i][0] / z) + K.cx
            val pv = K.fy * (verts[i][1] / z) + K.cy
            val du = wPt[i] * (pu - uObs[i])
            val dv = wPt[i] * (pv - vObs[i])
            s += du * du + dv * dv
        }
        return s
    }

    private fun so3Exp(w: DoubleArray): Array<DoubleArray> {
        val theta = norm(w)
        if (theta < 1e-8) {
            return arrayOf(
                doubleArrayOf(1.0, -w[2], w[1]),
                doubleArrayOf(w[2], 1.0, -w[0]),
                doubleArrayOf(-w[1], w[0], 1.0)
            )
        }
        val k = doubleArrayOf(w[0] / theta, w[1] / theta, w[2] / theta)
        val s = sin(theta)
        val c = 1.0 - cos(theta)
        val K = arrayOf(
            doubleArrayOf(0.0, -k[2], k[1]),
            doubleArrayOf(k[2], 0.0, -k[0]),
            doubleArrayOf(-k[1], k[0], 0.0)
        )
        val K2 = mul3x3(K, K)
        return Array(3) { r ->
            DoubleArray(3) { col ->
                (if (r == col) 1.0 else 0.0) + s * K[r][col] + c * K2[r][col]
            }
        }
    }

    private fun mulSO3(A: Array<DoubleArray>, B: Array<DoubleArray>): Array<DoubleArray> = mul3x3(A, B)

    private fun mul3x3(A: Array<DoubleArray>, B: Array<DoubleArray>): Array<DoubleArray> {
        return Array(3) { r ->
            DoubleArray(3) { c ->
                A[r][0] * B[0][c] + A[r][1] * B[1][c] + A[r][2] * B[2][c]
            }
        }
    }

    private fun jacobiSymmetricEigen(mat: Array<DoubleArray>): Pair<DoubleArray, Array<DoubleArray>> {
        val A = Array(3) { r -> mat[r].copyOf() }
        val V = arrayOf(
            doubleArrayOf(1.0, 0.0, 0.0),
            doubleArrayOf(0.0, 1.0, 0.0),
            doubleArrayOf(0.0, 0.0, 1.0)
        )
        for (sweep in 0 until 20) {
            for (p in 0 until 2) {
                for (q in p + 1 until 3) {
                    val apq = A[p][q]
                    if (abs(apq) < 1e-12) continue
                    val tau = (A[q][q] - A[p][p]) / (2.0 * apq)
                    val t = if (tau >= 0.0) 1.0 / (tau + sqrt(1.0 + tau * tau)) else -1.0 / (-tau + sqrt(1.0 + tau * tau))
                    val c = 1.0 / sqrt(1.0 + t * t)
                    val s = t * c
                    val app = A[p][p] - t * apq
                    val aqq = A[q][q] + t * apq
                    A[p][p] = app; A[q][q] = aqq; A[p][q] = 0.0; A[q][p] = 0.0
                    for (r in 0 until 3) {
                        if (r != p && r != q) {
                            val arp = A[r][p]; val arq = A[r][q]
                            A[r][p] = c * arp - s * arq; A[p][r] = A[r][p]
                            A[r][q] = s * arp + c * arq; A[q][r] = A[r][q]
                        }
                        val vrp = V[r][p]; val vrq = V[r][q]
                        V[r][p] = c * vrp - s * vrq
                        V[r][q] = s * vrp + c * vrq
                    }
                }
            }
        }
        return Pair(doubleArrayOf(A[0][0], A[1][1], A[2][2]), V)
    }

    private fun solveNxN(A: Array<DoubleArray>, b: DoubleArray, damp: Double): DoubleArray? {
        val n = b.size
        val M = Array(n) { r ->
            DoubleArray(n + 1) { c ->
                if (c < n) A[r][c] + (if (r == c) damp else 0.0) else b[r]
            }
        }
        for (i in 0 until n) {
            var piv = i
            for (r in i + 1 until n) if (abs(M[r][i]) > abs(M[piv][i])) piv = r
            val tmp = M[i]; M[i] = M[piv]; M[piv] = tmp
            if (abs(M[i][i]) < 1e-10) return null
            val div = M[i][i]
            for (c in i..n) M[i][c] /= div
            for (r in 0 until n) {
                if (r == i) continue
                val f = M[r][i]
                for (c in i..n) M[r][c] -= f * M[i][c]
            }
        }
        return DoubleArray(n) { r -> M[r][n] }
    }

    private fun dot(a: DoubleArray, b: DoubleArray): Double = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    private fun norm(a: DoubleArray): Double = sqrt(dot(a, a))
    private fun normalize(a: DoubleArray): DoubleArray {
        val n = norm(a)
        return if (n > 1e-8) doubleArrayOf(a[0] / n, a[1] / n, a[2] / n) else doubleArrayOf(1.0, 0.0, 0.0)
    }
    private fun cross(a: DoubleArray, b: DoubleArray): DoubleArray = doubleArrayOf(
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0]
    )
}

