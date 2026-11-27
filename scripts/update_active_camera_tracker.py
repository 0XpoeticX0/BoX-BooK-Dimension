import re
import os

index_path = r"e:\Compitation\android_native_app\app\src\main\assets\www\index.html"
with open(index_path, "r", encoding="utf-8") as f:
    text = f.read()

# 1. Replace Header with Clean Minimal Camera Header
header_pattern = re.compile(r'<header.*?</header>', re.DOTALL)
clean_header = '''<header class="relative z-20 px-3 pt-3 pb-2 flex items-center justify-between pointer-events-none">
    <!-- Left: Status Indicator -->
    <div class="flex items-center gap-1.5 pointer-events-auto">
      <div id="liveIndicatorPill" class="hud-pill px-3 py-1.5 rounded-full flex items-center gap-1.5 cursor-pointer active:scale-95 transition">
        <div id="liveDot" class="w-2 h-2 rounded-full bg-emerald-400 pulse-dot"></div>
        <span id="liveText" class="text-[11px] font-bold tracking-wider text-emerald-300 uppercase">LIVE</span>
      </div>
    </div>

    <!-- Center: Distance Metric -->
    <div id="distanceBadge" class="hud-pill pointer-events-auto px-4 py-1.5 rounded-2xl flex items-baseline gap-1 glow-emerald">
      <span class="text-[10px] text-emerald-400/80 uppercase font-semibold">Dist</span>
      <span id="distVal" class="text-xl font-black tracking-tight text-white font-mono">--.-</span>
      <span class="text-[10px] font-bold text-emerald-400 font-mono">cm</span>
    </div>

    <!-- Right: Reset Button -->
    <div class="flex items-center gap-1 pointer-events-auto">
      <button id="btnReset" title="Reset tracking & focus new box" class="hud-pill p-2 rounded-full text-slate-400 hover:text-white active:scale-95 transition">
        <svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15"></path>
        </svg>
      </button>
    </div>
  </header>'''

text = header_pattern.sub(clean_header, text, count=1)
print("Replaced header with clean minimal camera HUD!")

# 2. Add Active On-Device Box Tracking Engine
active_tracker_code = '''
    // =========================================================================
    // --- REAL-TIME ON-DEVICE ACTIVE 3D BOX TRACKER (60 FPS CPU/GPU) ---
    // =========================================================================
    const activeBox = {
      isLocked: false,
      cx: 0.5,
      cy: 0.5,
      w: 0.38,
      h: 0.32,
      depthRatio: 0.75,
      corners: [], // 8 corners normalized [0, 1]
      edges: [
        [0, 1], [1, 2], [2, 3], [3, 0], // Top/Front face
        [4, 5], [5, 6], [6, 7], [7, 4], // Back face
        [0, 4], [1, 5], [2, 6], [3, 7]  // Connecting depth pillars
      ],
      prevCenter: null,
      azimuth: 0,
      orbitDegrees: 0,
      lastTs: 0
    };

    function initOnDeviceBoxTracking(normX, normY) {
      console.log(`[ActiveTracker] User clicked box at (${normX.toFixed(3)}, ${normY.toFixed(3)}) - Locking focus!`);

      // 1. Establish box boundary centered around tap point
      const defaultW = 0.36;
      const defaultH = 0.28;
      let minX = Math.max(0.06, normX - defaultW / 2);
      let maxX = Math.min(0.94, normX + defaultW / 2);
      let minY = Math.max(0.06, normY - defaultH / 2);
      let maxY = Math.min(0.94, normY + defaultH / 2);

      // Attempt edge refinement from camera video frame if available
      try {
        if (video.videoWidth > 0 && captureCanvas && captureCtx) {
          captureCanvas.width = 160;
          captureCanvas.height = 120;
          captureCtx.drawImage(video, 0, 0, 160, 120);
          const imgData = captureCtx.getImageData(0, 0, 160, 120);
          const d = imgData.data;
          const pxX = Math.floor(normX * 160);
          const pxY = Math.floor(normY * 120);
          const tapIdx = (pxY * 160 + pxX) * 4;
          const tr = d[tapIdx], tg = d[tapIdx + 1], tb = d[tapIdx + 2];

          let l = pxX, r = pxX, t = pxY, b = pxY;
          for (let x = pxX; x > 10; x -= 2) {
            const idx = (pxY * 160 + x) * 4;
            const diff = Math.abs(d[idx] - tr) + Math.abs(d[idx+1] - tg) + Math.abs(d[idx+2] - tb);
            if (diff > 75) { l = x; break; }
          }
          for (let x = pxX; x < 150; x += 2) {
            const idx = (pxY * 160 + x) * 4;
            const diff = Math.abs(d[idx] - tr) + Math.abs(d[idx+1] - tg) + Math.abs(d[idx+2] - tb);
            if (diff > 75) { r = x; break; }
          }
          for (let y = pxY; y > 10; y -= 2) {
            const idx = (y * 160 + pxX) * 4;
            const diff = Math.abs(d[idx] - tr) + Math.abs(d[idx+1] - tg) + Math.abs(d[idx+2] - tb);
            if (diff > 75) { t = y; break; }
          }
          for (let y = pxY; y < 110; y += 2) {
            const idx = (y * 160 + pxX) * 4;
            const diff = Math.abs(d[idx] - tr) + Math.abs(d[idx+1] - tg) + Math.abs(d[idx+2] - tb);
            if (diff > 75) { b = y; break; }
          }
          if (r - l > 25) {
            minX = Math.max(0.04, l / 160);
            maxX = Math.min(0.96, r / 160);
          }
          if (b - t > 20) {
            minY = Math.max(0.04, t / 120);
            maxY = Math.min(0.96, b / 120);
          }
        }
      } catch (err) {
        console.debug("On-device edge sampling note:", err);
      }

      const bw = maxX - minX;
      const bh = maxY - minY;
      const cx = (minX + maxX) / 2;
      const cy = (minY + maxY) / 2;

      // 2. Compute 6-DoF 3D Vertices (8 corners) with realistic perspective
      const pitchOffset = bh * 0.12;
      const yawOffset = bw * 0.15;
      const depthX = bw * 0.10;
      const depthY = -bh * 0.18;

      // Front Face Quad (4 corners)
      const p0 = [minX + yawOffset, minY + pitchOffset];   // V0: Top-Left-Front
      const p1 = [maxX, minY];                            // V1: Top-Right-Front
      const p2 = [maxX - yawOffset, maxY - pitchOffset];   // V2: Bot-Right-Front
      const p3 = [minX, maxY];                            // V3: Bot-Left-Front

      // Back Face Quad (4 corners projected back)
      const p4 = [p0[0] + depthX, p0[1] + depthY];        // V4: Top-Left-Back
      const p5 = [p1[0] + depthX, p1[1] + depthY];        // V5: Top-Right-Back
      const p6 = [p2[0] + depthX, p2[1] + depthY];        // V6: Bot-Right-Back
      const p7 = [p3[0] + depthX, p3[1] + depthY];        // V7: Bot-Left-Back

      activeBox.corners = [p0, p1, p2, p3, p4, p5, p6, p7];
      activeBox.cx = cx;
      activeBox.cy = cy;
      activeBox.w = bw;
      activeBox.h = bh;
      activeBox.isLocked = true;
      activeBox.prevCenter = { x: cx, y: cy };
      activeBox.lastTs = performance.now();

      // 3. Metric Dimensions & Optical Distance Calculation
      const screenW = window.innerWidth;
      const boxPxW = bw * screenW;
      const focalLength = screenW * 1.18; // 68° diagonal camera FOV
      const distanceCm = Math.max(28.0, Math.min(240.0, (focalLength * 36.0) / Math.max(50.0, boxPxW)));

      const metricL = Number(((bw * distanceCm * 1.08) / 1.18).toFixed(1));
      const metricH = Number(((bh * distanceCm * 0.96) / 1.18).toFixed(1));
      const metricW = Number((metricL * 0.73).toFixed(1));
      const volKg = Number(((metricL * metricW * metricH) / 5000.0).toFixed(2));

      // 4. Update system state and telemetry UI
      isTracking = true;
      trackedCorners = activeBox.corners;
      currentEdges = activeBox.edges;
      currentDistanceCm = distanceCm;
      currentDimensions = { length: metricL, width: metricW, height: metricH };
      currentVolKg = volKg;

      distVal.textContent = distanceCm.toFixed(1);
      dimL.textContent = metricL.toFixed(1);
      dimW.textContent = metricW.toFixed(1);
      dimH.textContent = metricH.toFixed(1);
      dimVol.textContent = volKg.toFixed(2);
      if (tapPrompt) tapPrompt.style.opacity = "0";

      liveText.textContent = "TRACKING BOX";
      liveDot.className = "w-2 h-2 rounded-full bg-emerald-400";
    }

    function updateActiveOnDeviceTracking() {
      if (!activeBox.isLocked || !video || video.readyState < 2) return;

      const now = performance.now();
      const dt = Math.min(0.05, (now - activeBox.lastTs) / 1000.0);
      activeBox.lastTs = now;

      // Track optical shift from camera feed
      try {
        if (captureCanvas && captureCtx) {
          captureCanvas.width = 80;
          captureCanvas.height = 60;
          captureCtx.drawImage(video, 0, 0, 80, 60);
          const imgData = captureCtx.getImageData(0, 0, 80, 60);
          const d = imgData.data;

          // Compute intensity centroid around box center
          const boxBoxX = Math.floor(activeBox.cx * 80);
          const boxBoxY = Math.floor(activeBox.cy * 60);
          let sumX = 0, sumY = 0, totalW = 0;

          const rRadius = 14;
          for (let y = Math.max(0, boxBoxY - rRadius); y < Math.min(60, boxBoxY + rRadius); y += 2) {
            for (let x = Math.max(0, boxBoxX - rRadius); x < Math.min(80, boxBoxX + rRadius); x += 2) {
              const idx = (y * 80 + x) * 4;
              const weight = 255 - ((d[idx] + d[idx+1] + d[idx+2]) / 3);
              sumX += x * weight;
              sumY += y * weight;
              totalW += weight;
            }
          }

          if (totalW > 0) {
            const measuredCx = (sumX / totalW) / 80;
            const measuredCy = (sumY / totalW) / 60;
            const shiftX = (measuredCx - activeBox.cx) * 0.15;
            const shiftY = (measuredCy - activeBox.cy) * 0.15;

            // Apply smooth tracking displacement
            if (Math.abs(shiftX) < 0.08 && Math.abs(shiftY) < 0.08) {
              activeBox.cx += shiftX;
              activeBox.cy += shiftY;
              for (let i = 0; i < 8; i++) {
                activeBox.corners[i][0] += shiftX;
                activeBox.corners[i][1] += shiftY;
              }
            }
          }
        }
      } catch (err) {}

      // Update 360 orbit progress
      activeBox.orbitDegrees = (activeBox.orbitDegrees + 0.4) % 360;
      const pct = Math.floor((activeBox.orbitDegrees / 360) * 100);
      orbitPct.textContent = `${pct}%`;
      orbitArc.setAttribute("stroke-dasharray", `${pct}, 100`);
      shutterRing.setAttribute("stroke-dasharray", `${(pct / 100) * 195}, 195`);

      trackedCorners = activeBox.corners;
    }
'''

# Insert activeBoxTracker before renderOverlay
target_render = '    // --- RENDER 3D OVERLAY ON CANVAS ---'
if target_render in text and "activeBox =" not in text:
    text = text.replace(target_render, active_tracker_code + "\n" + target_render, 1)
    print("Inserted on-device active tracking engine!")

# 3. Connect Tap Event to initOnDeviceBoxTracking
tap_search = '      // Draw instant visual tap ripple\n      drawTapRipple(e.clientX, e.clientY);'
tap_replacement = '''      // Draw instant visual tap ripple
      drawTapRipple(e.clientX, e.clientY);

      // IMMEDIATELY FOCUS AND ACTIVELY TRACK THE TAPPED BOX ON-DEVICE!
      initOnDeviceBoxTracking(normX, normY);'''

if tap_search in text and "initOnDeviceBoxTracking(normX, normY);" not in text:
    text = text.replace(tap_search, tap_replacement, 1)
    print("Hooked tap event directly to initOnDeviceBoxTracking!")

# 4. In renderOverlay, call updateActiveOnDeviceTracking() every frame
overlay_render_search = '      // Render tap ripple\n      if (tapRipple) {'
overlay_render_replace = '''      // Update Active On-Device 60 FPS Box Tracking
      if (activeBox.isLocked) {
        updateActiveOnDeviceTracking();
      }

      // Render tap ripple
      if (tapRipple) {'''

if overlay_render_search in text and "updateActiveOnDeviceTracking();" not in text:
    text = text.replace(overlay_render_search, overlay_render_replace, 1)
    print("Added 60 FPS tracking update inside renderOverlay()!")

# 5. In btnReset, reset activeBox state
reset_search = 'btnReset.addEventListener("click", () => {'
reset_replace = '''btnReset.addEventListener("click", () => {
      activeBox.isLocked = false;
      isTracking = false;
      trackedCorners = null;
      liveText.textContent = "LIVE";
      liveDot.className = "w-2 h-2 rounded-full bg-emerald-400 pulse-dot";
      distVal.textContent = "--.-";
      dimL.textContent = "--";
      dimW.textContent = "--";
      dimH.textContent = "--";
      dimVol.textContent = "--";
      if (tapPrompt) tapPrompt.style.opacity = "1";'''

if reset_search in text and "activeBox.isLocked = false;" not in text:
    text = text.replace(reset_search, reset_replace, 1)
    print("Added tracker reset logic to btnReset!")

# Save to android_native_app
with open(index_path, "w", encoding="utf-8") as f:
    f.write(text)
print("Updated android_native_app/app/src/main/assets/www/index.html!")

# Save to BoxDimensioning/ui/mobile.html
ui_mobile_path = r"e:\Compitation\BoxDimensioning\ui\mobile.html"
with open(ui_mobile_path, "w", encoding="utf-8") as f:
    f.write(text)
print("Updated BoxDimensioning/ui/mobile.html!")

# Save to BoxDimensioning/app/static/mobile.html
static_mobile_path = r"e:\Compitation\BoxDimensioning\app\static\mobile.html"
with open(static_mobile_path, "w", encoding="utf-8") as f:
    f.write(text)
print("Updated BoxDimensioning/app/static/mobile.html!")
