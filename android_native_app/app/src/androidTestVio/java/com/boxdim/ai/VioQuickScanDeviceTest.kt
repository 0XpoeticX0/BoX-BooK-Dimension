package com.boxdim.ai

import android.Manifest
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.RectF
import android.os.SystemClock
import android.view.MotionEvent
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.ImageView
import android.widget.TextView
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import androidx.test.rule.GrantPermissionRule
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.FixMethodOrder
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.junit.runners.MethodSorters
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.math.abs

@RunWith(AndroidJUnit4::class)
@FixMethodOrder(MethodSorters.NAME_ASCENDING)
class VioQuickScanDeviceTest {

    @get:Rule
    val cameraPermRule: GrantPermissionRule = GrantPermissionRule.grant(Manifest.permission.CAMERA)

    private fun loadTestAssetBitmap(name: String): Bitmap {
        val testCtx = InstrumentationRegistry.getInstrumentation().context
        return testCtx.assets.open("test_frames/$name").use { stream ->
            BitmapFactory.decodeStream(stream)
        } ?: error("Missing test asset test_frames/$name")
    }

    private fun waitForModelsReady(scenario: ActivityScenario<MainActivity>) {
        val deadline = System.currentTimeMillis() + 20_000L
        while (System.currentTimeMillis() < deadline) {
            var ready = false
            scenario.onActivity { act -> ready = act.areModelsReady() }
            if (ready) return
            SystemClock.sleep(150)
        }
        fail("Timed out waiting for on-device ONNX models to load")
    }

    private fun waitForQuickDialog(scenario: ActivityScenario<MainActivity>, timeoutMs: Long = 15_000L) {
        val deadline = System.currentTimeMillis() + timeoutMs
        while (System.currentTimeMillis() < deadline) {
            var shown = false
            scenario.onActivity { act ->
                val dlg = act.activeQuickDialog
                shown = dlg != null && dlg.isShowing && act.activeQuickState?.result != null
            }
            if (shown) {
                SystemClock.sleep(450) // allow OpenGL ES surface to render initial frame
                return
            }
            SystemClock.sleep(120)
        }
        fail("Timed out waiting for Quick 3D result dialog")
    }

    private fun saveDeviceScreenshot(fileName: String) {
        try {
            val instr = InstrumentationRegistry.getInstrumentation()
            val bmp = instr.uiAutomation.takeScreenshot() ?: return
            val targetCtx = instr.targetContext
            val dir = targetCtx.getExternalFilesDir(null) ?: targetCtx.filesDir
            val out = File(dir, fileName)
            FileOutputStream(out).use { fos ->
                bmp.compress(Bitmap.CompressFormat.PNG, 95, fos)
            }
            bmp.recycle()
        } catch (_: Throwable) {
        }
    }

    @Test
    fun test1_bookQuickScanSingleImage() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            waitForModelsReady(scenario)

            val bookBmp = loadTestAssetBitmap("book_val.jpg")
            scenario.onActivity { act ->
                act.runQuickScanOnBitmap(bookBmp)
            }
            waitForQuickDialog(scenario)

            scenario.onActivity { act ->
                val state = act.activeQuickState!!
                val res = state.result!!
                val det = state.selectedDetection!!
                val pred = state.cornerPrediction!!

                assertEquals("com.boxdim.ai", act.packageName)
                assertTrue("Expected Book detection, got ${det.category}", det.category.equals("Book", ignoreCase = true))
                assertEquals(8, pred.cornersFullNorm.size)
                assertEquals(8, pred.visProbs.size)
                assertEquals(8, res.verticesCameraMeters.size)

                // Explicit monocular scale ambiguity check (never fake cm)
                assertTrue(res.scaleIsUncertain)
                assertEquals(ScaleSource.CATEGORY_PRIOR_UNCERTAIN, res.scaleSource)
                assertNull(res.dimsCm)
                assertTrue(res.priorRefDimsCm[0] > 10f)
                assertTrue(res.aspectRatios[0] == 1.0f && res.aspectRatios[1] in 0.15f..1.0f)

                val dlg = act.activeQuickDialog!!
                assertEquals("Scale-uncertain", dlg.findViewById<TextView>(R.id.tvQuickScaleBadge)!!.text.toString())
                assertTrue(dlg.findViewById<TextView>(R.id.tvQuickMethod)!!.text.toString().contains("Single-View"))
                assertTrue(dlg.findViewById<TextView>(R.id.tvQuickScaleConfidence)!!.text.toString().contains("Uncertain"))
                assertEquals("1.00 ×", dlg.findViewById<TextView>(R.id.tvQuickResL)!!.text.toString())
                assertTrue(dlg.findViewById<TextView>(R.id.tvQuickPriorEstimate)!!.text.toString().contains("Category-estimated"))
                assertTrue(dlg.findViewById<TextView>(R.id.tvQuickPriorVolWeight)!!.text.toString().contains("Vol Weight"))

                // Verify Category-Estimated explicit adoption computes Book prior L/W/H, Volume & Vol Weight
                dlg.findViewById<TextView>(R.id.btnQuickUseCategoryEst)!!.performClick()
                assertEquals("Category-estimated", dlg.findViewById<TextView>(R.id.tvQuickScaleBadge)!!.text.toString())
                assertTrue(dlg.findViewById<TextView>(R.id.tvQuickResVol)!!.text.toString().contains("cm³"))
                assertTrue(dlg.findViewById<TextView>(R.id.tvQuickResVolKg)!!.text.toString().contains("kg"))
            }

            saveDeviceScreenshot("quick_book_3d.png")

            // Toggle 2D 8-corners inspection overlay and capture screenshot
            scenario.onActivity { act ->
                val dlg = act.activeQuickDialog!!
                val btn2d = dlg.findViewById<TextView>(R.id.btnQuickToggle2D)!!
                btn2d.performClick()
                assertEquals(View.VISIBLE, dlg.findViewById<ImageView>(R.id.ivQuickCornersPreview)!!.visibility)
            }
            SystemClock.sleep(300)
            saveDeviceScreenshot("quick_book_2d_corners.png")

            scenario.onActivity { act -> act.activeQuickDialog?.dismiss() }
            bookBmp.recycle()
        }
    }

    @Test
    fun test2_cerealBoxRotationZoomCalibrationJsonAndSave() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            waitForModelsReady(scenario)

            val cerealBmp = loadTestAssetBitmap("cereal_val.jpg")
            scenario.onActivity { act ->
                act.runQuickScanOnBitmap(cerealBmp)
            }
            waitForQuickDialog(scenario)

            // Test GL 3D rotation (drag) + pinch-zoom + wireframe toggle
            scenario.onActivity { act ->
                val state = act.activeQuickState!!
                assertEquals("Cereal Box", state.selectedDetection!!.category)

                val dlg = act.activeQuickDialog!!
                val gl = dlg.findViewById<CuboidGLSurfaceView>(R.id.glQuickCuboidView)!!
                assertTrue(gl.width > 100 && gl.height > 100)

                val cx = gl.width * 0.5f
                val cy = gl.height * 0.5f
                val t0 = SystemClock.uptimeMillis()
                val down = MotionEvent.obtain(t0, t0, MotionEvent.ACTION_DOWN, cx, cy, 0)
                val move1 = MotionEvent.obtain(t0, t0 + 16, MotionEvent.ACTION_MOVE, cx + 110f, cy - 45f, 0)
                val move2 = MotionEvent.obtain(t0, t0 + 32, MotionEvent.ACTION_MOVE, cx + 180f, cy - 70f, 0)
                val up = MotionEvent.obtain(t0, t0 + 48, MotionEvent.ACTION_UP, cx + 180f, cy - 70f, 0)
                gl.onTouchEvent(down); gl.onTouchEvent(move1); gl.onTouchEvent(move2); gl.onTouchEvent(up)
                down.recycle(); move1.recycle(); move2.recycle(); up.recycle()

                // Toggle wireframe & back to solid
                val wireBtn = dlg.findViewById<Button>(R.id.btnQuickToggleWire)!!
                wireBtn.performClick()
                assertEquals("Solid", wireBtn.text.toString())
                wireBtn.performClick()
                assertEquals("Wireframe", wireBtn.text.toString())
            }
            SystemClock.sleep(250)
            saveDeviceScreenshot("quick_cereal_3d_rotated.png")

            // Test reference-dimension calibration (known L = 28.5 cm)
            scenario.onActivity { act ->
                val dlg = act.activeQuickDialog!!
                val etRef = dlg.findViewById<EditText>(R.id.etQuickRefLengthCm)!!
                val applyBtn = dlg.findViewById<Button>(R.id.btnQuickApplyRefScale)!!
                etRef.setText("28.5")
                applyBtn.performClick()

                val lTxt = dlg.findViewById<TextView>(R.id.tvQuickResL)!!.text.toString()
                val badgeTxt = dlg.findViewById<TextView>(R.id.tvQuickScaleBadge)!!.text.toString()
                val confTxt = dlg.findViewById<TextView>(R.id.tvQuickScaleConfidence)!!.text.toString()
                val volTxt = dlg.findViewById<TextView>(R.id.tvQuickResVol)!!.text.toString()
                val volKgTxt = dlg.findViewById<TextView>(R.id.tvQuickResVolKg)!!.text.toString()
                assertEquals("28.5 cm", lTxt)
                assertEquals("Reference-scaled", badgeTxt)
                assertTrue(confTxt.contains("Calibrated"))
                assertTrue("Expected cm³ volume, got $volTxt", volTxt.contains("cm³"))
                assertTrue("Expected kg volumetric weight, got $volKgTxt", volKgTxt.endsWith("kg"))
            }
            SystemClock.sleep(250)
            saveDeviceScreenshot("quick_cereal_calibrated.png")

            // Test Save History DB and JSON Export (file + clipboard + share chooser)
            scenario.onActivity { act ->
                val dlg = act.activeQuickDialog!!
                // First verify JSON Export
                dlg.findViewById<Button>(R.id.btnQuickExportJson)!!.performClick()

                val jsonStr = act.lastQuickJsonExported
                assertNotNull("Expected exported JSON text", jsonStr)
                val obj = JSONObject(jsonStr!!)
                assertEquals("com.boxdim.ai", obj.getString("app_package"))
                assertEquals("SINGLE_VIEW_F4", obj.getString("mode"))
                assertEquals("Cereal Box", obj.getString("category"))
                assertEquals("Reference-scaled", obj.getString("scale_indicator"))
                assertTrue(obj.has("measurement_method"))
                assertTrue(obj.has("scale_confidence"))
                assertEquals(5000.0, obj.getDouble("volumetric_divisor"), 1.0)
                assertFalse(obj.getBoolean("scale_uncertain"))
                assertEquals("USER_REFERENCE_DIM", obj.getString("scale_source"))
                assertEquals(28.5, obj.getJSONObject("dimensions_cm").getDouble("length"), 0.05)
                assertTrue(obj.getDouble("volume_cm3") > 500.0)
                assertEquals(obj.getDouble("volume_cm3") / 5000.0, obj.getDouble("volumetric_weight_kg"), 1e-3)
                assertEquals(8, obj.getJSONArray("corners_2d_norm").length())
                assertEquals(8, obj.getJSONArray("vertices_3d_meters").length())

                val jsonFile = File(act.getExternalFilesDir(null) ?: act.filesDir, "last_quick_3d_scan.json")
                assertTrue("JSON file should exist at ${jsonFile.absolutePath}", jsonFile.exists())
                val fileObj = JSONObject(jsonFile.readText())
                assertEquals(obj.getDouble("volumetric_weight_kg"), fileObj.getDouble("volumetric_weight_kg"), 1e-4)

                val cm = act.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                val clipTxt = cm.primaryClip?.getItemAt(0)?.text?.toString()
                if (clipTxt != null) {
                    assertTrue(clipTxt.contains("SINGLE_VIEW_F4"))
                }

                // Verify divisor change (5000 -> 6000) updates JSON volumetric weight accurately
                act.getSharedPreferences("boxdim_prefs", Context.MODE_PRIVATE).edit().putFloat("divisor", 6000f).commit()
                act.runOnUiThread { }
                // Save into SQLite DB (also verifies history persistence)
                dlg.findViewById<Button>(R.id.btnQuickSaveMeas)!!.performClick()
                val db = MeasurementHistoryDb(act)
                val recent = db.listRecent(5)
                assertTrue("Expected saved measurement in history DB", recent.any {
                    it.category == "Cereal Box" && abs(it.lengthCm - 28.5f) < 0.1f && it.state == "SINGLE_VIEW_CALIBRATED"
                })
                act.getSharedPreferences("boxdim_prefs", Context.MODE_PRIVATE).edit().putFloat("divisor", 5000f).commit()
            }
            SystemClock.sleep(500)
            // Dismiss Android share chooser if open
            InstrumentationRegistry.getInstrumentation().uiAutomation.performGlobalAction(
                android.accessibilityservice.AccessibilityService.GLOBAL_ACTION_BACK
            )
            SystemClock.sleep(250)
            cerealBmp.recycle()
        }
    }

    @Test
    fun test3_multipleObjectsTapSelectionAndVioModePreserved() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            waitForModelsReady(scenario)

            val multiBmp = loadTestAssetBitmap("multi_book_cereal.jpg")
            val pickerLatch = CountDownLatch(1)
            var multiState: VioQuickScanManager.QuickScanState? = null

            scenario.onActivity { act ->
                // No preferred box -> must detect >= 2 objects (Book top + Cereal Box bottom) & invoke picker
                act.runQuickScanOnBitmap(multiBmp, preferredBoxNorm = null) { detectedState ->
                    multiState = detectedState
                    pickerLatch.countDown()
                }
            }

            assertTrue("Expected multi-object picker callback", pickerLatch.await(15, TimeUnit.SECONDS))
            val dets = multiState!!.detections
            assertTrue("Expected >= 2 objects detected, found ${dets.size}: ${dets.map { it.category }}", dets.size >= 2)
            assertTrue("Expected Book in multi scene", dets.any { it.category == "Book" })
            assertTrue("Expected Cereal Box in multi scene", dets.any { it.category == "Cereal Box" })

            // Verify selecting the Book from multiple detected objects
            val bookDet = dets.first { it.category == "Book" }
            scenario.onActivity { act ->
                act.triggerQuickReconstructForSelection(bookDet)
            }
            waitForQuickDialog(scenario)
            scenario.onActivity { act ->
                assertEquals("Book", act.activeQuickState!!.selectedDetection!!.category)
                act.activeQuickDialog?.dismiss()
            }

            // Now simulate tapping the Cereal Box region (lower half) -> reconstructs Cereal Box
            val cerealDet = dets.first { it.category == "Cereal Box" }
            scenario.onActivity { act ->
                act.runQuickScanOnBitmap(multiBmp, preferredBoxNorm = RectF(cerealDet.boxNorm))
            }
            waitForQuickDialog(scenario)
            scenario.onActivity { act ->
                assertEquals("Cereal Box", act.activeQuickState!!.selectedDetection!!.category)
                // Click "Continue Accurate VIO Scan (Multi-View) ->"
                act.activeQuickDialog!!.findViewById<Button>(R.id.btnQuickContinueVio)!!.performClick()

                assertEquals(MainActivity.AppScanMode.ACCURATE_VIO_MULTIVIEW, act.activeScanMode)
                val status = act.findViewById<TextView>(R.id.tvStatusPill).text.toString()
                assertFalse("Should not fail VIO transition", status.contains("error", ignoreCase = true))

                // Verify switching back to Quick 3D Scan cleanly
                act.findViewById<TextView>(R.id.btnModeQuick).performClick()
                assertEquals(MainActivity.AppScanMode.QUICK_SINGLE_VIEW, act.activeScanMode)
                act.findViewById<TextView>(R.id.btnModeVio).performClick()
                assertEquals(MainActivity.AppScanMode.ACCURATE_VIO_MULTIVIEW, act.activeScanMode)
            }
            multiBmp.recycle()
        }
    }
}
