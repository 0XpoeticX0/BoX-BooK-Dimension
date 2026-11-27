package com.boxdim.ai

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
    val lengthCm: Float,
    val widthCm: Float,
    val heightCm: Float,
    val volumeCm3: Float,
    val volWeightKg: Float,
    val usableViews: Int,
    val state: String
)

/**
 * Local on-device SQLite persistence for measurement history (zero PC/cloud dependency).
 */
class MeasurementHistoryDb(context: Context) : SQLiteOpenHelper(context, "boxdim_history.db", null, 1) {
    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE measurements (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp INTEGER NOT NULL,
                category TEXT NOT NULL,
                length_cm REAL NOT NULL,
                width_cm REAL NOT NULL,
                height_cm REAL NOT NULL,
                volume_cm3 REAL NOT NULL,
                vol_weight_kg REAL NOT NULL,
                usable_views INTEGER NOT NULL,
                state TEXT NOT NULL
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
        lCm: Float,
        wCm: Float,
        hCm: Float,
        volCm3: Float,
        volKg: Float,
        usableViews: Int,
        state: String
    ): Long {
        val cv = ContentValues().apply {
            put("timestamp", System.currentTimeMillis())
            put("category", category)
            put("length_cm", lCm)
            put("width_cm", wCm)
            put("height_cm", hCm)
            put("volume_cm3", volCm3)
            put("vol_weight_kg", volKg)
            put("usable_views", usableViews)
            put("state", state)
        }
        return writableDatabase.insert("measurements", null, cv)
    }

    fun listRecent(limit: Int = 50): List<SavedMeasurement> {
        val out = mutableListOf<SavedMeasurement>()
        readableDatabase.rawQuery(
            "SELECT id, timestamp, category, length_cm, width_cm, height_cm, volume_cm3, vol_weight_kg, usable_views, state FROM measurements ORDER BY timestamp DESC LIMIT ?",
            arrayOf(limit.toString())
        ).use { c ->
            while (c.moveToNext()) {
                out.add(
                    SavedMeasurement(
                        c.getLong(0), c.getLong(1), c.getString(2),
                        c.getFloat(3), c.getFloat(4), c.getFloat(5),
                        c.getFloat(6), c.getFloat(7), c.getInt(8), c.getString(9)
                    )
                )
            }
        }
        return out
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
                    put("length", m.lengthCm)
                    put("width", m.widthCm)
                    put("height", m.heightCm)
                })
                put("volume_cm3", m.volumeCm3)
                put("volumetric_weight_kg", m.volWeightKg)
                put("usable_views", m.usableViews)
                put("state", m.state)
            }.toString(2)
        }
    }
}
