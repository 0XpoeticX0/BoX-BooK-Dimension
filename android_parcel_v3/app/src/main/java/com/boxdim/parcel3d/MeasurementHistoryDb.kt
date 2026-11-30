package com.boxdim.parcel3d

import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import android.content.ContentValues
import org.json.JSONArray
import org.json.JSONObject

data class SavedMeasurement(
    val id: Long,
    val timestamp: Long,
    val category: String,
    val lengthCm: Float?,
    val widthCm: Float?,
    val heightCm: Float?,
    val volumeCm3: Float?,
    val volWeightKg: Float?,
    val usableViews: Int,
    val state: String,
    val scaleSource: String = "UNAVAILABLE",
    val cameraDistanceCm: Float? = null
)

/**
 * Local on-device SQLite persistence for measurement history (zero PC/cloud dependency).
 */
class MeasurementHistoryDb(context: Context) : SQLiteOpenHelper(context, "boxdim_history.db", null, 3) {
    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE measurements (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp INTEGER NOT NULL,
                category TEXT NOT NULL,
                length_cm REAL,
                width_cm REAL,
                height_cm REAL,
                volume_cm3 REAL,
                vol_weight_kg REAL,
                usable_views INTEGER NOT NULL,
                state TEXT NOT NULL,
                scale_source TEXT NOT NULL,
                camera_distance_cm REAL
            )
            """.trimIndent()
        )
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        db.execSQL("DROP TABLE IF EXISTS measurements")
        onCreate(db)
    }

    fun insert(
        category: String,
        lCm: Float?,
        wCm: Float?,
        hCm: Float?,
        volCm3: Float?,
        volKg: Float?,
        usableViews: Int,
        state: String,
        scaleSource: String = "UNAVAILABLE",
        cameraDistanceCm: Float? = null
    ): Long {
        val cv = ContentValues().apply {
            put("timestamp", System.currentTimeMillis())
            put("category", category)
            if (lCm != null) put("length_cm", lCm) else putNull("length_cm")
            if (wCm != null) put("width_cm", wCm) else putNull("width_cm")
            if (hCm != null) put("height_cm", hCm) else putNull("height_cm")
            if (volCm3 != null) put("volume_cm3", volCm3) else putNull("volume_cm3")
            if (volKg != null) put("vol_weight_kg", volKg) else putNull("vol_weight_kg")
            put("usable_views", usableViews)
            put("state", state)
            put("scale_source", scaleSource)
            if (cameraDistanceCm != null) put("camera_distance_cm", cameraDistanceCm) else putNull("camera_distance_cm")
        }
        return writableDatabase.insert("measurements", null, cv)
    }

    fun listRecent(limit: Int = 50): List<SavedMeasurement> {
        val out = mutableListOf<SavedMeasurement>()
        readableDatabase.rawQuery(
            "SELECT id, timestamp, category, length_cm, width_cm, height_cm, volume_cm3, vol_weight_kg, usable_views, state, scale_source, camera_distance_cm FROM measurements ORDER BY timestamp DESC LIMIT ?",
            arrayOf(limit.toString())
        ).use { c ->
            while (c.moveToNext()) {
                out.add(
                    SavedMeasurement(
                        c.getLong(0), c.getLong(1), c.getString(2),
                        if (c.isNull(3)) null else c.getFloat(3),
                        if (c.isNull(4)) null else c.getFloat(4),
                        if (c.isNull(5)) null else c.getFloat(5),
                        if (c.isNull(6)) null else c.getFloat(6),
                        if (c.isNull(7)) null else c.getFloat(7),
                        c.getInt(8), c.getString(9),
                        c.getString(10),
                        if (c.isNull(11)) null else c.getFloat(11)
                    )
                )
            }
        }
        return out
    }

    fun deleteById(id: Long) {
        writableDatabase.delete("measurements", "id = ?", arrayOf(id.toString()))
    }

    fun clearAll() {
        writableDatabase.delete("measurements", null, null)
    }

    companion object {
        fun toJson(m: SavedMeasurement): String {
            return JSONObject().apply {
                put("category", m.category)
                put("timestamp_ms", m.timestamp)
                put("dimensions_cm", JSONObject().apply {
                    put("length", m.lengthCm ?: JSONObject.NULL)
                    put("width", m.widthCm ?: JSONObject.NULL)
                    put("height", m.heightCm ?: JSONObject.NULL)
                })
                put("volume_cm3", m.volumeCm3 ?: JSONObject.NULL)
                put("volumetric_weight_kg", m.volWeightKg ?: JSONObject.NULL)
                put("usable_views", m.usableViews)
                put("state", m.state)
            }.toString(2)
        }
    }
}

