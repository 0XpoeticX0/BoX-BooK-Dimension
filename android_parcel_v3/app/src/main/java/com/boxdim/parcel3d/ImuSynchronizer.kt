package com.boxdim.parcel3d

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.util.Log
import kotlin.math.*

data class ImuSyncedPose(
    val rotCamFromWorld: FloatArray, // 3x3 row-major R_cw (Camera OpenCV frame from World ENU)
    val deltaPosWorldM: FloatArray,  // pre-integrated IMU translation delta since previous frame (meters)
    val gyroNormRadS: Float,         // instantaneous angular velocity magnitude (rad/s)
    val isStationaryZupt: Boolean,   // variance-validated stationary flag
    val syncDeltaMs: Float,          // |t_cam - nearest_rot_imu| in ms
    val valid: Boolean
)

/**
 * Stage 2: Timestamp-Synchronized IMU Ring Buffer + Quaternion SLERP + Bias/Gravity-Compensated Pre-Integration.
 * Operates in CLOCK_BOOTTIME nanoseconds matching Camera2 SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME.
 */
class ImuSynchronizer(context: Context) : SensorEventListener {
    private val TAG = "BoxDimVIO_IMU"
    private val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val rotSensor: Sensor? = sensorManager.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR)
        ?: sensorManager.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)
    private val gyroSensor: Sensor? = sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE_UNCALIBRATED)
        ?: sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
    private val accelSensor: Sensor? = sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)

    private data class QuatSample(val tsNs: Long, val q: FloatArray) // [w, x, y, z] world<-device
    private data class VecSample(val tsNs: Long, val x: Float, val y: Float, val z: Float)

    private val lock = Any()
    private val rotBuf = ArrayDeque<QuatSample>(512)
    private val gyroBuf = ArrayDeque<VecSample>(1024)
    private val accBuf = ArrayDeque<VecSample>(1024)

    // Calibrated stationary biases (updated conservatively during confirmed ZUPT)
    private var gyroBias = floatArrayOf(0f, 0f, 0f)
    private var biasSamples = 0
    private var velWorld = floatArrayOf(0f, 0f, 0f)
    private var lastIntegrateTsNs = 0L

    fun start() {
        rotSensor?.let { sensorManager.registerListener(this, it, SensorManager.SENSOR_DELAY_FASTEST) }
        gyroSensor?.let { sensorManager.registerListener(this, it, SensorManager.SENSOR_DELAY_FASTEST) }
        accelSensor?.let { sensorManager.registerListener(this, it, SensorManager.SENSOR_DELAY_FASTEST) }
        Log.i(TAG, "IMU Synchronizer started (rot=${rotSensor != null}, gyro=${gyroSensor != null}, accel=${accelSensor != null})")
    }

    fun stop() {
        sensorManager.unregisterListener(this)
    }

    fun resetOdometryState() {
        synchronized(lock) {
            velWorld = floatArrayOf(0f, 0f, 0f)
            lastIntegrateTsNs = 0L
        }
    }

    override fun onSensorChanged(event: SensorEvent) {
        val ts = event.timestamp
        synchronized(lock) {
            when (event.sensor.type) {
                Sensor.TYPE_GAME_ROTATION_VECTOR, Sensor.TYPE_ROTATION_VECTOR -> {
                    val q = FloatArray(4)
                    SensorManager.getQuaternionFromVector(q, event.values) // [w, x, y, z]
                    if (rotBuf.size >= 500) rotBuf.removeFirst()
                    rotBuf.addLast(QuatSample(ts, q))
                }
                Sensor.TYPE_GYROSCOPE_UNCALIBRATED, Sensor.TYPE_GYROSCOPE -> {
                    val gx = event.values[0]; val gy = event.values[1]; val gz = event.values[2]
                    if (gyroBuf.size >= 1000) gyroBuf.removeFirst()
                    gyroBuf.addLast(VecSample(ts, gx, gy, gz))
                    if (biasSamples < 80) {
                        gyroBias[0] = (gyroBias[0] * biasSamples + gx) / (biasSamples + 1)
                        gyroBias[1] = (gyroBias[1] * biasSamples + gy) / (biasSamples + 1)
                        gyroBias[2] = (gyroBias[2] * biasSamples + gz) / (biasSamples + 1)
                        biasSamples++
                    }
                }
                Sensor.TYPE_ACCELEROMETER -> {
                    if (accBuf.size >= 1000) accBuf.removeFirst()
                    accBuf.addLast(VecSample(ts, event.values[0], event.values[1], event.values[2]))
                }
            }
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}

    /**
     * Synchronize & pre-integrate IMU state up to exact Camera2 timestamp `frameTsNs`.
     */
    fun getSynchronizedPose(frameTsNs: Long): ImuSyncedPose {
        synchronized(lock) {
            if (rotBuf.isEmpty()) {
                return ImuSyncedPose(
                    rotCamFromWorld = floatArrayOf(1f, 0f, 0f, 0f, -1f, 0f, 0f, 0f, -1f),
                    deltaPosWorldM = floatArrayOf(0f, 0f, 0f),
                    gyroNormRadS = 0f,
                    isStationaryZupt = true,
                    syncDeltaMs = -1f,
                    valid = false
                )
            }

            // 1. Find bracketing quaternions around `frameTsNs` and SLERP
            val (qWorldDev, syncMs) = interpolateQuatSlerp(frameTsNs)
            val R_wd = quatToMat3x3(qWorldDev)
            val R_dw = transpose3x3(R_wd)
            // Camera OpenCV (+X right, +Y down, +Z forward) from Android Device (+X right, +Y up, +Z out-screen): diag(1, -1, -1)
            val R_cw = floatArrayOf(
                 R_dw[0],  R_dw[1],  R_dw[2],
                -R_dw[3], -R_dw[4], -R_dw[5],
                -R_dw[6], -R_dw[7], -R_dw[8]
            )

            // 2. Check recent gyro + accel window around `frameTsNs` for ZUPT & angular velocity
            val winStart = frameTsNs - 60_000_000L // last 60 ms
            val recentGyro = gyroBuf.filter { it.tsNs in winStart..frameTsNs + 15_000_000L }
            val recentAcc = accBuf.filter { it.tsNs in winStart..frameTsNs + 15_000_000L }

            var gyroNorm = 0f
            var gyroVar = 0f
            if (recentGyro.isNotEmpty()) {
                val mags = recentGyro.map {
                    sqrt(
                        (it.x - gyroBias[0]).pow(2) +
                        (it.y - gyroBias[1]).pow(2) +
                        (it.z - gyroBias[2]).pow(2)
                    )
                }
                gyroNorm = mags.last()
                val meanG = mags.average().toFloat()
                gyroVar = mags.map { (it - meanG) * (it - meanG) }.average().toFloat()
            }

            var accVar = 0f
            var linAccDev = 0f
            if (recentAcc.size >= 3) {
                val norms = recentAcc.map { sqrt(it.x * it.x + it.y * it.y + it.z * it.z) }
                val meanA = norms.average().toFloat()
                accVar = norms.map { (it - meanA) * (it - meanA) }.average().toFloat()
                linAccDev = abs(meanA - 9.80665f)
            }

            val isZupt = gyroNorm < 0.09f && gyroVar < 0.005f && accVar < 0.08f && linAccDev < 0.25f

            // 3. Pre-integrate gravity-compensated world acceleration between lastIntegrateTsNs and frameTsNs
            val dp = floatArrayOf(0f, 0f, 0f)
            if (isZupt) {
                velWorld[0] = 0f; velWorld[1] = 0f; velWorld[2] = 0f
                // Slowly refine gyro bias when genuinely stationary
                recentGyro.lastOrNull()?.let { g ->
                    gyroBias[0] = 0.98f * gyroBias[0] + 0.02f * g.x
                    gyroBias[1] = 0.98f * gyroBias[1] + 0.02f * g.y
                    gyroBias[2] = 0.98f * gyroBias[2] + 0.02f * g.z
                }
            } else if (lastIntegrateTsNs > 0L && frameTsNs > lastIntegrateTsNs && (frameTsNs - lastIntegrateTsNs) < 350_000_000L) {
                val intervalAcc = accBuf.filter { it.tsNs in lastIntegrateTsNs..frameTsNs }
                var prevT = lastIntegrateTsNs
                for (a in intervalAcc) {
                    val dt = ((a.tsNs - prevT) * 1e-9).toFloat().coerceIn(0f, 0.05f)
                    if (dt > 0f) {
                        // Rotate accelerometer reading into ENU world frame and subtract gravity (+Z up = +9.80665)
                        val (qA, _) = interpolateQuatSlerp(a.tsNs)
                        val R_a = quatToMat3x3(qA)
                        val awx = R_a[0] * a.x + R_a[1] * a.y + R_a[2] * a.z
                        val awy = R_a[3] * a.x + R_a[4] * a.y + R_a[5] * a.z
                        val awz = R_a[6] * a.x + R_a[7] * a.y + R_a[8] * a.z - 9.80665f
                        dp[0] += velWorld[0] * dt + 0.5f * awx * dt * dt
                        dp[1] += velWorld[1] * dt + 0.5f * awy * dt * dt
                        dp[2] += velWorld[2] * dt + 0.5f * awz * dt * dt
                        velWorld[0] = (velWorld[0] + awx * dt).coerceIn(-1.5f, 1.5f)
                        velWorld[1] = (velWorld[1] + awy * dt).coerceIn(-1.5f, 1.5f)
                        velWorld[2] = (velWorld[2] + awz * dt).coerceIn(-1.5f, 1.5f)
                    }
                    prevT = a.tsNs
                }
            }
            lastIntegrateTsNs = frameTsNs

            return ImuSyncedPose(
                rotCamFromWorld = R_cw,
                deltaPosWorldM = dp,
                gyroNormRadS = gyroNorm,
                isStationaryZupt = isZupt,
                syncDeltaMs = syncMs,
                valid = true
            )
        }
    }

    private fun interpolateQuatSlerp(tsNs: Long): Pair<FloatArray, Float> {
        var before: QuatSample? = null
        var after: QuatSample? = null
        for (s in rotBuf) {
            if (s.tsNs <= tsNs) before = s
            else { after = s; break }
        }
        return when {
            before != null && after != null -> {
                val span = (after.tsNs - before.tsNs).toFloat().coerceAtLeast(1f)
                val alpha = ((tsNs - before.tsNs).toFloat() / span).coerceIn(0f, 1f)
                val q = slerp(before.q, after.q, alpha)
                val deltaMs = min(abs(tsNs - before.tsNs), abs(after.tsNs - tsNs)) * 1e-6f
                q to deltaMs
            }
            before != null -> before.q.copyOf() to abs(tsNs - before.tsNs) * 1e-6f
            else -> after!!.q.copyOf() to abs(after.tsNs - tsNs) * 1e-6f
        }
    }

    private fun slerp(q1: FloatArray, q2In: FloatArray, t: Float): FloatArray {
        var dot = q1[0] * q2In[0] + q1[1] * q2In[1] + q1[2] * q2In[2] + q1[3] * q2In[3]
        val q2 = if (dot < 0f) {
            dot = -dot
            floatArrayOf(-q2In[0], -q2In[1], -q2In[2], -q2In[3])
        } else q2In
        val out = FloatArray(4)
        if (dot > 0.9995f) {
            for (i in 0..3) out[i] = q1[i] + t * (q2[i] - q1[i])
        } else {
            val theta0 = acos(dot.coerceIn(-1f, 1f))
            val theta = theta0 * t
            val sinTheta = sin(theta)
            val sinTheta0 = sin(theta0)
            val s1 = cos(theta) - dot * sinTheta / sinTheta0
            val s2 = sinTheta / sinTheta0
            for (i in 0..3) out[i] = s1 * q1[i] + s2 * q2[i]
        }
        val n = sqrt(out[0] * out[0] + out[1] * out[1] + out[2] * out[2] + out[3] * out[3]).coerceAtLeast(1e-6f)
        for (i in 0..3) out[i] /= n
        return out
    }

    private fun quatToMat3x3(q: FloatArray): FloatArray {
        val w = q[0]; val x = q[1]; val y = q[2]; val z = q[3]
        return floatArrayOf(
            1f - 2f * y * y - 2f * z * z, 2f * x * y - 2f * z * w, 2f * x * z + 2f * y * w,
            2f * x * y + 2f * z * w, 1f - 2f * x * x - 2f * z * z, 2f * y * z - 2f * x * w,
            2f * x * z - 2f * y * w, 2f * y * z + 2f * x * w, 1f - 2f * x * x - 2f * y * y
        )
    }

    private fun transpose3x3(m: FloatArray): FloatArray = floatArrayOf(
        m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]
    )
}

