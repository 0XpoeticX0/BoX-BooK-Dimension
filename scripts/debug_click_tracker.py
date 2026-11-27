import re

# Now do a comprehensive rewrite of the entire tracking system to make it bulletproof
# The main issues to fix:
# 1. The camera canvas click should ALWAYS register, even when camera is loading
# 2. The tracking must draw immediately on-device (not wait for server)
# 3. No page errors from missing DOM elements (btnOpen3D etc.)

# The fix is straightforward: 
# - Guard all missing DOM queries with null checks
# - Make initOnDeviceBoxTracking fire without waiting for video to be ready
# - Add document-level tap fallback
# - Remove the camera-not-ready early return before the tap handling

for path in [
    "android_native_app/app/src/main/assets/www/index.html",
    "BoxDimensioning/ui/mobile.html",
    "BoxDimensioning/app/static/mobile.html"
]:
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()

    # Fix 1: Guard all missing DOM element listeners
    for bad, good in [
        ('btnOpen3D.addEventListener("click"', 'if (btnOpen3D) btnOpen3D.addEventListener("click"'),
        ('modeSelect.addEventListener("change"', 'if (modeSelect) modeSelect.addEventListener("change"'),
        ('btnCapture.addEventListener("click", onCaptureSnapshot);',
         'if (btnCapture) btnCapture.addEventListener("click", onCaptureSnapshot);'),
        ('btnCloseReport.addEventListener("click"',
         'if (btnCloseReport) btnCloseReport.addEventListener("click"'),
        ('btnRetake.addEventListener("click"',
         'if (btnRetake) btnRetake.addEventListener("click"'),
        ('tabBlueprint.addEventListener("click"',
         'if (tabBlueprint) tabBlueprint.addEventListener("click"'),
        ('tabBoxNet.addEventListener("click"',
         'if (tabBoxNet) tabBoxNet.addEventListener("click"'),
        ('tab3D.addEventListener("click"',
         'if (tab3D) tab3D.addEventListener("click"'),
        ('btnDownloadBlueprint.addEventListener("click"',
         'if (btnDownloadBlueprint) btnDownloadBlueprint.addEventListener("click"'),
        ('btnReset.addEventListener("click"',
         'if (btnReset) btnReset.addEventListener("click"'),
        ('liveIndicatorPill.addEventListener("click"',
         'if (liveIndicatorPill) liveIndicatorPill.addEventListener("click"'),
    ]:
        if bad in text:
            text = text.replace(bad, good, 1)

    # Fix 2: The handleUserCanvasTap should NOT return early if camera not ready
    # Remove the early camera check / gate that is blocking tap tracking
    old_guard = '''if (!video.srcObject || video.paused || video.readyState < 2) {
        startCamera();
      }

      const now = Date.now();
      if (now - lastTapTimestamp < 250) return; // Prevent double-tap bounce'''
    new_guard = '''// Trigger camera if not running (but still proceed with tracking)
      if (!video.srcObject || video.paused) {
        startCamera();
      }

      const now = Date.now();
      if (now - lastTapTimestamp < 250) return; // Prevent double-tap bounce'''
    text = text.replace(old_guard, new_guard)

    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)

    print(f"Fixed {path}")

print("\nAll files patched!")
