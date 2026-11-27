package com.boxdim.ai

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import com.google.ar.core.ArCoreApk
import kotlin.math.abs

data class CameraIntrinsics(
    val fx: Float,
    val fy: Float,
    val cx: Float,
    val cy: Float,
    val imgW: Int,
    val imgH: Int,
    val source: String
)

/**
 * Reads genuine factory Camera2 intrinsics (`LENS_INTRINSIC_CALIBRATION` or `SENSOR_INFO_PHYSICAL_SIZE`)
 * and maintains synchronized IMU Rotation Vector + ARCore availability status.
 */
class CameraIntrinsicsAndPose(private val context: Context) : SensorEventListener {
    private val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val rotSensor: Sensor? = sensorManager.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR)
        ?: sensorManager.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)

    @Volatile
    var latestRotationMatrix = floatArrayOf(
        1f, 0f, 0f,
        0f, 1f, 0f,
        0f, 0f, 1f
    )
        private set

    @Volatile
    var latestSensorTimestampNs: Long = 0L
        private set

    var arCoreSupported: Boolean = false
        private set

    init {
        arCoreSupported = try {
            val avail = ArCoreApk.getInstance().checkAvailability(context)
            avail.isSupported
        } catch (_: Exception) {
            false
        }
    }

    fun startSensors() {
        rotSensor?.let {
            sensorManager.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME)
        }
    }

    fun stopSensors() {
        sensorManager.unregisterListener(this)
    }

    override fun onSensorChanged(event: SensorEvent) {
        if (event.sensor.type == Sensor.TYPE_GAME_ROTATION_VECTOR || event.sensor.type == Sensor.TYPE_ROTATION_VECTOR) {
            val R = FloatArray(9)
            SensorManager.getRotationMatrixFromVector(R, event.values)
            latestRotationMatrix = R
            latestSensorTimestampNs = event.timestamp
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}

    fun getIntrinsicsForSize(imgW: Int, imgH: Int, lensFacing: Int = CameraCharacteristics.LENS_FACING_BACK): CameraIntrinsics {
        val cm = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
        try {
            for (cid in cm.cameraIdList) {
                val chars = cm.getCameraCharacteristics(cid)
                if (chars.get(CameraCharacteristics.LENS_FACING) != lensFacing) continue
                val activeArray = chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
                val cal = chars.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION)
                if (cal != null && cal.size >= 4 && activeArray != null && abs(cal[0]) > 10f) {
                    val sx = imgW.toFloat() / activeArray.width().toFloat()
                    val sy = imgH.toFloat() / activeArray.height().toFloat()
                    return CameraIntrinsics(cal[0] * sx, cal[1] * sy, cal[2] * sx, cal[3] * sy, imgW, imgH, "Camera2 Factory Calibration")
                }
                val phys = chars.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
                val focals = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)
                if (phys != null && focals != null && focals.isNotEmpty() && phys.width > 0f) {
                    val fx = (focals[0] / phys.width) * imgW.toFloat()
                    val fy = (focals[0] / phys.height) * imgH.toFloat()
                    return CameraIntrinsics(fx, fy, imgW * 0.5f, imgH * 0.5f, imgW, imgH, "Camera2 Focal+SensorSize")
                }
            }
        } catch (_: Exception) {
        }
        val f = imgW.coerceAtLeast(imgH) * 1.1f
        return CameraIntrinsics(f, f, imgW * 0.5f, imgH * 0.5f, imgW, imgH, "Nominal Focal Fallback")
    }
}
