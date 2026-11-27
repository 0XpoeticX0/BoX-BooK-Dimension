package com.boxdim.ai

import android.content.Context
import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/**
 * Stage 8 Evaluation Telemetry Logger:
 * Records VIO frame-by-frame synchronization, raw vs derotated flow, inlier ratio,
 * keyframe acceptance, false rotational baseline rejection, 3D pose, and latency
 * to logcat (`BoxDimVIO_Bench`) and local `vio_benchmark.json` for Experiments A-F.
 */
class VioBenchmarkLogger(private val context: Context) {
    private val TAG = "BoxDimVIO_Bench"
    private val records = ArrayDeque<JSONObject>(300)
    private var frameCount = 0

    fun logFrame(vio: VioFrameResult, recon: ReconstructionResult3D?, worldProjJitterPx: Float) {
        frameCount++
        val obj = JSONObject().apply {
            put("ts_ms", System.currentTimeMillis())
            put("sync_ms", String.format("%.2f", vio.syncDeltaMs).toDouble())
            put("gyro_rad_s", String.format("%.3f", vio.gyroNormRadS).toDouble())
            put("zupt", vio.isStationaryZupt)
            put("raw_flow_px", String.format("%.2f", vio.rawFlowPx).toDouble())
            put("derot_flow_px", String.format("%.2f", vio.derotatedFlowPx).toDouble())
            put("inliers", vio.inlierCount)
            put("inlier_ratio", String.format("%.2f", vio.inlierRatio).toDouble())
            put("kf_acc", vio.keyframeAccepted)
            put("false_rot_rej", vio.falseBaselineRejected)
            put("scale_uncertain", vio.scaleIsUncertain)
            put("obj_moved", vio.objectMovedIndependently)
            put("cam_x", String.format("%.4f", vio.camCenterWorldMeters[0]).toDouble())
            put("cam_y", String.format("%.4f", vio.camCenterWorldMeters[1]).toDouble())
            put("cam_z", String.format("%.4f", vio.camCenterWorldMeters[2]).toDouble())
            put("proj_jitter_px", String.format("%.2f", worldProjJitterPx).toDouble())
            put("vio_ms", String.format("%.2f", vio.vioLatencyMs).toDouble())
            if (recon != null) {
                put("reproj_px", String.format("%.2f", recon.reprojectionErrorPx).toDouble())
            }
        }
        synchronized(records) {
            if (records.size >= 300) records.removeFirst()
            records.addLast(obj)
        }
        if (vio.keyframeAccepted || vio.falseBaselineRejected || vio.objectMovedIndependently || frameCount % 15 == 0) {
            Log.i(TAG, obj.toString())
        }
    }

    fun flushToFile() {
        try {
            val arr = JSONArray()
            synchronized(records) { for (r in records) arr.put(r) }
            File(context.filesDir, "vio_benchmark.json").writeText(arr.toString(2))
        } catch (_: Exception) {
        }
    }
}
