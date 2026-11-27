package com.boxdim.ar

import android.graphics.Bitmap
import android.graphics.RectF
import android.media.Image
import com.boxdim.ai.CalibratedIntrinsics
import com.google.ar.core.TrackingState
import java.nio.ByteOrder
import kotlin.math.max
import kotlin.math.min

/**
 * Snapshot copied quickly on the GL thread so ARCore's Image pool never stalls,
 * carrying exact ARCore 6-DoF camera pose, OpenGL projection->K intrinsics, and
 * image-to-view linear coordinate mapping for offline AI inference.
 */
data class ArFramePacket(
    val width: Int,
    val height: Int,
    val cwRotToUprightDeg: Int,
    val yBytes: ByteArray,
    val uBytes: ByteArray,
    val vBytes: ByteArray,
    val yRowStride: Int,
    val uvRowStride: Int,
    val uvPixelStride: Int,
    val rotCamFromWorld: FloatArray, // [9] OpenCV Right-Down-Forward
    val transCamMeters: FloatArray,  // [3] OpenCV Right-Down-Forward
    val camWorldPosMeters: FloatArray,// [3] ARCore world position of camera
    val intrinsicsView: CalibratedIntrinsics,
    val imgToViewBasis: FloatArray,  // [6]: p00x, p00y, p10x, p10y, p01x, p01y
    val timestampNs: Long,
    val trackingState: TrackingState,
    val planeCount: Int,
    val depthMm: ShortArray? = null,
    val depthW: Int = 0,
    val depthH: Int = 0,
    val hitTestDistanceMeters: Float? = null
)

object ArImageUtils {

    fun copyDepth16(depthImage: Image): Triple<ShortArray, Int, Int>? {
        return try {
            val w = depthImage.width
            val h = depthImage.height
            val plane = depthImage.planes[0]
            val buf = plane.buffer.order(ByteOrder.LITTLE_ENDIAN)
            val rowStrideShorts = plane.rowStride / 2
            val out = ShortArray(w * h)
            val sBuf = buf.asShortBuffer()
            if (rowStrideShorts == w && sBuf.remaining() >= out.size) {
                sBuf.get(out)
            } else {
                for (y in 0 until h) {
                    sBuf.position(y * rowStrideShorts)
                    sBuf.get(out, y * w, w)
                }
            }
            Triple(out, w, h)
        } catch (_: Exception) {
            null
        }
    }

    /** Samples median ARCore Depth16 distance (meters) over the central patch of an upright box. */
    fun sampleDepthMetersForUprightBox(pkt: ArFramePacket, bmpBoxNorm: RectF): Float? {
        val dm = pkt.depthMm ?: return null
        if (pkt.depthW <= 0 || pkt.depthH <= 0) return null
        val rot = ((pkt.cwRotToUprightDeg % 360) + 360) % 360
        val cxB = bmpBoxNorm.centerX()
        val cyB = bmpBoxNorm.centerY()
        val hw = bmpBoxNorm.width() * 0.16f
        val hh = bmpBoxNorm.height() * 0.16f

        val validMm = mutableListOf<Int>()
        for (iy in -2..2) {
            for (ix in -2..2) {
                val uBmp = (cxB + ix * hw * 0.5f).coerceIn(0f, 1f)
                val vBmp = (cyB + iy * hh * 0.5f).coerceIn(0f, 1f)
                val uImg: Float
                val vImg: Float
                when (rot) {
                    90 -> { uImg = vBmp; vImg = 1f - uBmp }
                    180 -> { uImg = 1f - uBmp; vImg = 1f - vBmp }
                    270 -> { uImg = 1f - vBmp; vImg = uBmp }
                    else -> { uImg = uBmp; vImg = vBmp }
                }
                val dx = (uImg * (pkt.depthW - 1)).toInt().coerceIn(0, pkt.depthW - 1)
                val dy = (vImg * (pkt.depthH - 1)).toInt().coerceIn(0, pkt.depthH - 1)
                val mm = dm[dy * pkt.depthW + dx].toInt() and 0xFFFF
                if (mm in 140..3200) validMm.add(mm)
            }
        }
        if (validMm.size < 3) return null
        validMm.sort()
        return validMm[validMm.size / 2] / 1000.0f
    }

    fun copyYuvPlanes(
        image: Image,
        cwRotToUprightDeg: Int,
        rotCamFromWorld: FloatArray,
        transCamMeters: FloatArray,
        camWorldPosMeters: FloatArray,
        intrinsicsView: CalibratedIntrinsics,
        imgToViewBasis: FloatArray,
        timestampNs: Long,
        trackingState: TrackingState,
        planeCount: Int,
        depthMm: ShortArray? = null,
        depthW: Int = 0,
        depthH: Int = 0,
        hitTestDistanceMeters: Float? = null
    ): ArFramePacket {
        val planes = image.planes
        val yBuf = planes[0].buffer
        val uBuf = planes[1].buffer
        val vBuf = planes[2].buffer

        val yArr = ByteArray(yBuf.remaining()).also { yBuf.get(it) }
        val uArr = ByteArray(uBuf.remaining()).also { uBuf.get(it) }
        val vArr = ByteArray(vBuf.remaining()).also { vBuf.get(it) }

        return ArFramePacket(
            width = image.width,
            height = image.height,
            cwRotToUprightDeg = cwRotToUprightDeg,
            yBytes = yArr,
            uBytes = uArr,
            vBytes = vArr,
            yRowStride = planes[0].rowStride,
            uvRowStride = planes[1].rowStride,
            uvPixelStride = planes[1].pixelStride,
            rotCamFromWorld = rotCamFromWorld,
            transCamMeters = transCamMeters,
            camWorldPosMeters = camWorldPosMeters,
            intrinsicsView = intrinsicsView,
            imgToViewBasis = imgToViewBasis,
            timestampNs = timestampNs,
            trackingState = trackingState,
            planeCount = planeCount,
            depthMm = depthMm,
            depthW = depthW,
            depthH = depthH,
            hitTestDistanceMeters = hitTestDistanceMeters
        )
    }

    /** Lossless BT.601 YUV_420_888 to rotated upright Bitmap without JPEG compression artifacts. */
    fun toUprightBitmap(pkt: ArFramePacket): Bitmap {
        val w = pkt.width
        val h = pkt.height
        val rot = ((pkt.cwRotToUprightDeg % 360) + 360) % 360
        val outW = if (rot == 90 || rot == 270) h else w
        val outH = if (rot == 90 || rot == 270) w else h
        val outPixels = IntArray(outW * outH)

        val yArr = pkt.yBytes
        val uArr = pkt.uBytes
        val vArr = pkt.vBytes
        val yRs = pkt.yRowStride
        val uvRs = pkt.uvRowStride
        val uvPs = pkt.uvPixelStride

        for (y in 0 until h) {
            val yRow = y * yRs
            val uvRow = (y shr 1) * uvRs
            for (x in 0 until w) {
                val yIdx = yRow + x
                if (yIdx >= yArr.size) continue
                val yv = yArr[yIdx].toInt() and 0xFF
                val uvIdx = uvRow + (x shr 1) * uvPs
                val uv = if (uvIdx < uArr.size) (uArr[uvIdx].toInt() and 0xFF) - 128 else 0
                val vv = if (uvIdx < vArr.size) (vArr[uvIdx].toInt() and 0xFF) - 128 else 0

                val r = (yv + ((1436 * vv) shr 10)).coerceIn(0, 255)
                val g = (yv - ((352 * uv + 731 * vv) shr 10)).coerceIn(0, 255)
                val b = (yv + ((1815 * uv) shr 10)).coerceIn(0, 255)
                val argb = (0xFF shl 24) or (r shl 16) or (g shl 8) or b

                val ox: Int
                val oy: Int
                when (rot) {
                    90 -> {
                        ox = h - 1 - y
                        oy = x
                    }
                    180 -> {
                        ox = w - 1 - x
                        oy = h - 1 - y
                    }
                    270 -> {
                        ox = y
                        oy = w - 1 - x
                    }
                    else -> {
                        ox = x
                        oy = y
                    }
                }
                outPixels[oy * outW + ox] = argb
            }
        }
        return Bitmap.createBitmap(outPixels, outW, outH, Bitmap.Config.ARGB_8888)
    }

    /** Maps a normalized point (uBmp, vBmp) in upright Bitmap to ARCore VIEW_NORMALIZED screen [0,1]x[0,1]. */
    fun uprightBmpToViewNorm(uBmp: Float, vBmp: Float, cwRotDeg: Int, basis: FloatArray): FloatArray {
        val rot = ((cwRotDeg % 360) + 360) % 360
        val uImg: Float
        val vImg: Float
        when (rot) {
            90 -> {
                uImg = vBmp
                vImg = 1f - uBmp
            }
            180 -> {
                uImg = 1f - uBmp
                vImg = 1f - vBmp
            }
            270 -> {
                uImg = 1f - vBmp
                vImg = uBmp
            }
            else -> {
                uImg = uBmp
                vImg = vBmp
            }
        }
        // P_view = P00 + uImg * (P10 - P00) + vImg * (P01 - P00)
        val p00x = basis[0]; val p00y = basis[1]
        val p10x = basis[2]; val p10y = basis[3]
        val p01x = basis[4]; val p01y = basis[5]
        return floatArrayOf(
            p00x + uImg * (p10x - p00x) + vImg * (p01x - p00x),
            p00y + uImg * (p10y - p00y) + vImg * (p01y - p00y)
        )
    }

    /** Maps a RectF in upright Bitmap coordinates into ARCore VIEW_NORMALIZED screen coordinates. */
    fun uprightRectToViewRect(r: RectF, cwRotDeg: Int, basis: FloatArray): RectF {
        val c1 = uprightBmpToViewNorm(r.left, r.top, cwRotDeg, basis)
        val c2 = uprightBmpToViewNorm(r.right, r.top, cwRotDeg, basis)
        val c3 = uprightBmpToViewNorm(r.left, r.bottom, cwRotDeg, basis)
        val c4 = uprightBmpToViewNorm(r.right, r.bottom, cwRotDeg, basis)
        val minX = min(min(c1[0], c2[0]), min(c3[0], c4[0])).coerceIn(0f, 1f)
        val maxX = max(max(c1[0], c2[0]), max(c3[0], c4[0])).coerceIn(0f, 1f)
        val minY = min(min(c1[1], c2[1]), min(c3[1], c4[1])).coerceIn(0f, 1f)
        val maxY = max(max(c1[1], c2[1]), max(c3[1], c4[1])).coerceIn(0f, 1f)
        return RectF(minX, minY, maxX, maxY)
    }

    /** Converts ARCore OpenGL column-major 4x4 ViewMatrix to OpenCV row-major [R_cw | t_cw]. */
    fun glViewMatrixToOpenCvRt(viewMat4x4: FloatArray): Pair<FloatArray, FloatArray> {
        val R = floatArrayOf(
            viewMat4x4[0], viewMat4x4[4], viewMat4x4[8],
            -viewMat4x4[1], -viewMat4x4[5], -viewMat4x4[9],
            -viewMat4x4[2], -viewMat4x4[6], -viewMat4x4[10]
        )
        val t = floatArrayOf(
            viewMat4x4[12],
            -viewMat4x4[13],
            -viewMat4x4[14]
        )
        return Pair(R, t)
    }

    /** Extracts exact VIEW_NORMALIZED pixel pinhole intrinsics from ARCore ProjectionMatrix. */
    fun glProjMatrixToIntrinsics(projMat4x4: FloatArray, viewW: Int, viewH: Int): CalibratedIntrinsics {
        val fx = 0.5f * projMat4x4[0] * viewW.toFloat()
        val fy = 0.5f * projMat4x4[5] * viewH.toFloat()
        val cx = 0.5f * (1f - projMat4x4[8]) * viewW.toFloat()
        val cy = 0.5f * (1f + projMat4x4[9]) * viewH.toFloat()
        return CalibratedIntrinsics(
            fx = fx,
            fy = fy,
            cx = cx,
            cy = cy,
            distortion = FloatArray(5),
            imgW = viewW,
            imgH = viewH,
            sensorOrientationDeg = 90,
            timestampSourceRealtime = true,
            principalPointNominalFallback = false,
            sourceDescription = "ARCore ProjectionMatrix"
        )
    }
}
