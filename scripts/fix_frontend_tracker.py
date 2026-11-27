import re

def fix_html_file(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    orig_len = len(text)

    # 1. Guard btnOpen3D
    text = text.replace(
        'btnOpen3D.addEventListener("click", () => {',
        'if (btnOpen3D) btnOpen3D.addEventListener("click", () => {'
    )

    # 2. Guard modeSelect
    text = text.replace(
        'modeSelect.addEventListener("change", (e) => {',
        'if (modeSelect) modeSelect.addEventListener("change", (e) => {'
    )

    # 3. Guard handleTrackingTelemetry so it doesn't wipe activeBox if locked
    target_idle = '} else if (data.status === "IDLE" || data.status === "REJECTED_NOT_A_BOX") {'
    replacement_idle = '''} else if ((data.status === "IDLE" || data.status === "REJECTED_NOT_A_BOX") && !activeBox.isLocked) {'''
    text = text.replace(target_idle, replacement_idle)

    # 4. Make sure canvas click/tap handler handles pointerdown, click, and touchstart
    # Let's inspect the pointerdown handler on canvas
    target_handler = 'canvas.addEventListener("pointerdown", (e) => {'
    if target_handler in text:
        handler_replacement = '''
    function handleUserCanvasTap(e) {
      if (e.cancelable && e.type === "touchstart") e.preventDefault();
      // Auto-restart camera if it was stopped/black
      if (!video.srcObject || video.paused || video.readyState < 2) {
        startCamera();
      }

      const now = Date.now();
      if (now - lastTapTimestamp < 250) return; // Prevent double-tap bounce
      lastTapTimestamp = now;

      const rect = canvas.getBoundingClientRect();
      const clientX = e.clientX !== undefined ? e.clientX : (e.touches && e.touches[0] ? e.touches[0].clientX : rect.left + rect.width / 2);
      const clientY = e.clientY !== undefined ? e.clientY : (e.touches && e.touches[0] ? e.touches[0].clientY : rect.top + rect.height / 2);

      const normX = Math.max(0.02, Math.min(0.98, (clientX - rect.left) / rect.width));
      const normY = Math.max(0.02, Math.min(0.98, (clientY - rect.top) / rect.height));

      console.log(`[Tap] Registered at (${normX.toFixed(3)}, ${normY.toFixed(3)}) - Screen (${clientX.toFixed(1)}, ${clientY.toFixed(1)})`);

      // Draw instant visual tap ripple
      drawTapRipple(clientX, clientY);

      // IMMEDIATELY FOCUS AND ACTIVELY TRACK THE TAPPED BOX ON-DEVICE!
      initOnDeviceBoxTracking(normX, normY);
      isSendingFrame = false; // Immediately unlock frame sender for instant switch!

      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({
          type: "tap",
          x: normX,
          y: normY
        }));
      } else {
        fetch(getBackendOrigin() + "/api/track/tap", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ x: normX, y: normY })
        }).catch(() => {});
      }
    }

    canvas.addEventListener("pointerdown", handleUserCanvasTap);
    canvas.addEventListener("click", handleUserCanvasTap);
    canvas.addEventListener("touchstart", handleUserCanvasTap, { passive: false });
    // Also bind to viewport in case canvas pointer events are bypassed
    const viewportElem = document.getElementById("viewport");
    if (viewportElem) {
      viewportElem.addEventListener("click", handleUserCanvasTap);
    }
'''
        # Replace the old pointerdown handler block
        pos = text.find('canvas.addEventListener("pointerdown", (e) => {')
        end_pos = text.find('let tapRipple = null;', pos)
        if pos != -1 and end_pos != -1:
            text = text[:pos] + handler_replacement.strip() + "\n\n    " + text[end_pos:]

    with open(file_path, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"Patched {file_path}: length {orig_len} -> {len(text)}")

for p in [
    "android_native_app/app/src/main/assets/www/index.html",
    "BoxDimensioning/ui/mobile.html",
    "BoxDimensioning/app/static/mobile.html"
]:
    fix_html_file(p)
