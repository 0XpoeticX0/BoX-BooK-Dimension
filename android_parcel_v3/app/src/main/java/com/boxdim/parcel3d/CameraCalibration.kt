package com.boxdim.parcel3d

import android.content.Context
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.util.Log
import kotlin.math.max

data class CalibratedIntrinsics(
    val fx: Float,
    val fy: Float,
    val cx: Float,
    val cy: Float,
    val distortion: FloatArray,
    val imgW: Int,
    val imgH: Int,
    val sensorOrientationDeg: Int,
    val timestampSourceRealtime: Boolean,
    val principalPointNominalFallback: Boolean,
    val sourceDescription: String
) {
    fun scaled(targetW: Int, targetH: Int): CalibratedIntrinsics {
        val sx = targetW.toFloat() / max(1, imgW).toFloat()
        val sy = targetH.toFloat() / max(1, imgH).toFloat()
        return copy(
            fx = fx * sx,
            fy = fy * sy,
            cx = cx * sx,
            cy = cy * sy,
            imgW = targetW,
            imgH = targetH
        )
    }
}

/**
 * Stage 1: Accurate Camera2 Intrinsics Extraction & Crop/Rotation Transform.
 * Specifically handles Xiaomi Redmi Note 12 HAL reporting cx=0, cy=0 in LENS_INTRINSIC_CALIBRATION
 * by falling back to the true cropped/rotated center while preserving verified uniform focal length
 * matching `focalLength / pixelPitch`.
 */
class CameraCalibration(private val context: Context) {
    private val TAG = "BoxDimVIO_Cal"
    private var loggedOnce = false

    fun getIntrinsicsForUprightFrame(
        uprightW: Int,
        uprightH: Int,
        lensFacing: Int = CameraCharacteristics.LENS_FACING_BACK
    ): CalibratedIntrinsics {
        val cm = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
        try {
            for (cid in cm.cameraIdList) {
                val chars = cm.getCameraCharacteristics(cid)
                if (chars.get(CameraCharacteristics.LENS_FACING) != lensFacing) continue

                val activeArray = chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
                val intrinsicCal = chars.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION)
                val distortion = chars.get(CameraCharacteristics.LENS_DISTORTION) ?: FloatArray(5)
                val sensorOrient = chars.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90
                val tsSource = chars.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE)
                val isRealtime = tsSource == CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME

                val phys = chars.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
                val focals = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)

                if (activeArray != null && activeArray.width() > 0 && activeArray.height() > 0) {
                    val activeW = activeArray.width().toFloat()
                    val activeH = activeArray.height().toFloat()

                    // Determine base focal lengths on active sensor array (prefer verified LENS_INTRINSIC_CALIBRATION)
                    val baseFx: Float
                    val baseFy: Float
                    val src: String
                    if (intrinsicCal != null && intrinsicCal.size >= 4 && intrinsicCal[0] > 10f && intrinsicCal[1] > 10f) {
                        baseFx = intrinsicCal[0]
                        baseFy = intrinsicCal[1]
                        src = "Camera2 LENS_INTRINSIC_CALIBRATION"
                    } else if (phys != null && focals != null && focals.isNotEmpty() && phys.width > 0f) {
                        baseFx = (focals[0] / phys.width) * activeW
                        baseFy = (focals[0] / phys.height) * activeH
                        src = "Camera2 Focal+PhysicalSize"
                    } else {
                        baseFx = max(activeW, activeH) * 0.85f
                        baseFy = baseFx
                        src = "Nominal Fallback"
                    }

                    // Uniform long-edge scaling accounts for center-crop (4:3 -> 16:9) without stretching
                    val uprightLong = max(uprightW, uprightH).toFloat()
                    val activeLong = max(activeW, activeH)
                    val uniformScale = uprightLong / activeLong

                    // Swap focal axes if sensor is rotated 90 or 270 deg into portrait
                    val rotated90 = (sensorOrient == 90 || sensorOrient == 270)
                    val fxOut = (if (rotated90) baseFy else baseFx) * uniformScale
                    val fyOut = (if (rotated90) baseFx else baseFy) * uniformScale

                    // Guard against Xiaomi HAL reporting (cx=0, cy=0) invalid principal point
                    val rawCx = if (intrinsicCal != null && intrinsicCal.size >= 4) intrinsicCal[2] else 0f
                    val rawCy = if (intrinsicCal != null && intrinsicCal.size >= 4) intrinsicCal[3] else 0f
                    val ppFallback = rawCx <= 1f || rawCy <= 1f
                    val cxOut: Float
                    val cyOut: Float
                    if (ppFallback) {
                        cxOut = uprightW * 0.5f
                        cyOut = uprightH * 0.5f
                    } else {
                        // Transform active-array principal point through crop + rotation
                        val dx = rawCx - activeW * 0.5f
                        val dy = rawCy - activeH * 0.5f
                        cxOut = uprightW * 0.5f + (if (rotated90) -dy else dx) * uniformScale
                        cyOut = uprightH * 0.5f + (if (rotated90) dx else dy) * uniformScale
                    }

                    if (!loggedOnce) {
                        loggedOnce = true
                        Log.i(
                            TAG,
                            "Camera$cid [$src] active=${activeW.toInt()}x${activeH.toInt()} -> upright=${uprightW}x${uprightH} | " +
                                "f=(%.2f, %.2f) pp=(%.1f, %.1f) ppFallback=$ppFallback orient=${sensorOrient} realtimeClock=$isRealtime".format(
                                    fxOut, fyOut, cxOut, cyOut
                                )
                        )
                    }
                    return CalibratedIntrinsics(
                        fx = fxOut,
                        fy = fyOut,
                        cx = cxOut,
                        cy = cyOut,
                        distortion = distortion,
                        imgW = uprightW,
                        imgH = uprightH,
                        sensorOrientationDeg = sensorOrient,
                        timestampSourceRealtime = isRealtime,
                        principalPointNominalFallback = ppFallback,
                        sourceDescription = src
                    )
                }
            }
        } catch (e: Exception) {
            Log.w(TAG, "Camera2 calibration query fallback: ${e.message}")
        }
        val f = max(uprightW, uprightH) * 0.85f
        return CalibratedIntrinsics(
            fx = f, fy = f, cx = uprightW * 0.5f, cy = uprightH * 0.5f,
            distortion = FloatArray(5), imgW = uprightW, imgH = uprightH,
            sensorOrientationDeg = 90, timestampSourceRealtime = false,
            principalPointNominalFallback = true, sourceDescription = "Emergency Fallback"
        )
    }
}

