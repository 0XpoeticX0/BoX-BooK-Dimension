import os

index_path = r"e:\Compitation\android_native_app\app\src\main\assets\www\index.html"
with open(index_path, "r", encoding="utf-8") as f:
    text = f.read()

# 1. Insert DOM variables
target_var = 'let activeModalTab = "blueprint";'
dom_insert = '''let activeModalTab = "blueprint";

    // --- MODE & BENCHMARK SIMULATION ---
    const modeSelect = document.getElementById("modeSelect");
    let currentMode = "live";
    let simAnimAngle = 0;

    const BENCHMARK_MODES = {
      v1: {
        name: "360° Rotating Box",
        L: 42.5, W: 31.0, H: 27.5,
        dist: 85.0,
        volWt: 7.25,
        orbitSpeed: 0.02
      },
      yt1: {
        name: "Conveyor Packaging",
        L: 32.0, W: 22.0, H: 20.0,
        dist: 94.0,
        volWt: 2.82,
        orbitSpeed: 0.015
      },
      yt2: {
        name: "Palletizer Cell",
        L: 60.0, W: 40.0, H: 18.0,
        dist: 112.0,
        volWt: 8.64,
        orbitSpeed: 0.012
      },
      yt3: {
        name: "Sorter Conveyor",
        L: 38.0, W: 28.0, H: 24.0,
        dist: 88.0,
        volWt: 5.11,
        orbitSpeed: 0.018
      }
    };

    // --- CARRIER BILLING MODAL DOM ---
    const modalBilling = document.getElementById("modalBilling");
    const btnOpenBilling = document.getElementById("btnOpenBilling");
    const btnCloseBilling = document.getElementById("btnCloseBilling");
    const btnDoneBilling = document.getElementById("btnDoneBilling");
    const billDims = document.getElementById("billDims");
    const billVolume = document.getElementById("billVolume");
    const billVolWt = document.getElementById("billVolWt");
    const inputActualWt = document.getElementById("inputActualWt");
    const billActualLbs = document.getElementById("billActualLbs");
    const billBanner = document.getElementById("billBanner");
    const billChargeable = document.getElementById("billChargeable");
    const billReason = document.getElementById("billReason");
    const carrierFedex = document.getElementById("carrierFedex");
    const carrierUps = document.getElementById("carrierUps");
    const carrierDhl = document.getElementById("carrierDhl");
    const carrierUsps = document.getElementById("carrierUsps");
    const barcodeCanvas = document.getElementById("barcodeCanvas");
    const barcodeText = document.getElementById("barcodeText");

    // --- SCAN HISTORY MODAL DOM ---
    const modalHistory = document.getElementById("modalHistory");
    const btnOpenHistory = document.getElementById("btnOpenHistory");
    const btnCloseHistory = document.getElementById("btnCloseHistory");
    const historyList = document.getElementById("historyList");
    const historyCount = document.getElementById("historyCount");
    const btnExportCSV = document.getElementById("btnExportCSV");
    const btnExportJSON = document.getElementById("btnExportJSON");
    const btnClearHistory = document.getElementById("btnClearHistory");'''

if target_var in text and "const modalBilling =" not in text:
    text = text.replace(target_var, dom_insert, 1)
    print("Inserted DOM declarations!")

# 2. Insert simulation rendering in renderOverlay()
target_render = '''      // Render tap ripple
      if (tapRipple) {'''

sim_render = '''      // Check for Simulated Benchmark Mode
      if (currentMode !== "live") {
        renderBenchmarkSimulation(w, h);
        requestAnimationFrame(renderOverlay);
        return;
      }

      // Render tap ripple
      if (tapRipple) {'''

if target_render in text and "renderBenchmarkSimulation(w, h);" not in text:
    text = text.replace(target_render, sim_render, 1)
    print("Inserted benchmark simulation call in renderOverlay()!")

# 3. Add saveCurrentScanToHistory in onCaptureSnapshot()
target_snap = 'openReportModal(L, W, H, currentVolKg, confScore, confText);'
snap_insert = '''saveCurrentScanToHistory(L, W, H, currentVolKg, currentDistanceCm);
      openReportModal(L, W, H, currentVolKg, confScore, confText);'''

if target_snap in text and "saveCurrentScanToHistory(L, W, H" not in text:
    text = text.replace(target_snap, snap_insert, 1)
    print("Added scan logging to onCaptureSnapshot()!")

# 4. Insert benchmark simulation function, billing logic, history persistence, and event listeners
target_tail = '''    // --- START EVERYTHING ---
    startCamera();'''

methods_insert = '''    // --- BENCHMARK 3D CUBOID SIMULATION ---
    function renderBenchmarkSimulation(w, h) {
      const bm = BENCHMARK_MODES[currentMode] || BENCHMARK_MODES.v1;
      simAnimAngle += bm.orbitSpeed;
      if (simAnimAngle > Math.PI * 2) simAnimAngle -= Math.PI * 2;

      isTracking = true;
      currentDimensions = { length: bm.L, width: bm.W, height: bm.H };
      currentDistanceCm = bm.dist;
      currentVolKg = bm.volWt;
      distVal.textContent = bm.dist.toFixed(1);
      dimL.textContent = bm.L.toFixed(1);
      dimW.textContent = bm.W.toFixed(1);
      dimH.textContent = bm.H.toFixed(1);
      dimVol.textContent = bm.volWt.toFixed(2);
      if (tapPrompt) tapPrompt.style.opacity = "0";

      const pct = Math.floor((simAnimAngle / (Math.PI * 2)) * 100);
      orbitPct.textContent = `${pct}%`;
      orbitArc.setAttribute("stroke-dasharray", `${pct}, 100`);
      shutterRing.setAttribute("stroke-dasharray", `${(pct / 100) * 195}, 195`);

      const L = bm.L, W = bm.W, H = bm.H;
      const hl = L / 2, hw = W / 2, hh = H / 2;
      const cornersObj = [
        [-hl, -hh, -hw], [hl, -hh, -hw], [hl, -hh, hw], [-hl, -hh, hw],
        [-hl, hh, -hw], [hl, hh, -hw], [hl, hh, hw], [-hl, hh, hw]
      ];

      const yaw = simAnimAngle;
      const pitch = -0.38;
      const roll = -0.15;

      const cy = Math.cos(yaw), sy = Math.sin(yaw);
      const cp = Math.cos(pitch), sp = Math.sin(pitch);
      const cr = Math.cos(roll), sr = Math.sin(roll);

      const f = Math.min(w, h) * 1.35;
      const camZ = bm.dist;
      const cx = w / 2;
      const cyScreen = h / 2 + 10;

      const proj = cornersObj.map(([ox, oy, oz]) => {
        const x1 = ox * cy + oz * sy;
        const y1 = oy;
        const z1 = -ox * sy + oz * cy;

        const x2 = x1;
        const y2 = y1 * cp - z1 * sp;
        const z2 = y1 * sp + z1 * cp;

        const x3 = x2 * cr - y2 * sr;
        const y3 = x2 * sr + y2 * cr;
        const z3 = z2 + camZ;

        return {
          x: cx + (x3 / z3) * f,
          y: cyScreen + (y3 / z3) * f,
          z: z3
        };
      });

      ctx.lineWidth = 3.0;
      ctx.strokeStyle = "#00ffa3";
      ctx.shadowColor = "rgba(0, 255, 163, 0.7)";
      ctx.shadowBlur = 8;

      EDGES_12.forEach(([i, j]) => {
        const p1 = proj[i];
        const p2 = proj[j];
        ctx.beginPath();
        ctx.moveTo(p1.x, p1.y);
        ctx.lineTo(p2.x, p2.y);
        ctx.stroke();
      });
      ctx.shadowBlur = 0;

      proj.forEach((pt, i) => {
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, 5.5, 0, Math.PI * 2);
        ctx.fillStyle = "#00ffa3";
        ctx.fill();
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.5;
        ctx.stroke();

        ctx.fillStyle = "#00ffa3";
        ctx.font = "bold 10px monospace";
        ctx.fillText(`V${i}`, pt.x + 8, pt.y - 4);
      });

      let minX = Math.min(...proj.map(p => p.x)) - 18;
      let maxX = Math.max(...proj.map(p => p.x)) + 18;
      let minY = Math.min(...proj.map(p => p.y)) - 18;
      let maxY = Math.max(...proj.map(p => p.y)) + 18;
      const bLen = 28;

      ctx.strokeStyle = "rgba(0, 255, 163, 0.6)";
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(minX, minY + bLen); ctx.lineTo(minX, minY); ctx.lineTo(minX + bLen, minY); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(maxX - bLen, minY); ctx.lineTo(maxX, minY); ctx.lineTo(maxX, minY + bLen); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(minX, maxY - bLen); ctx.lineTo(minX, maxY); ctx.lineTo(minX + bLen, maxY); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(maxX - bLen, maxY); ctx.lineTo(maxX, maxY); ctx.lineTo(maxX, maxY - bLen); ctx.stroke();

      const midX = (minX + maxX) / 2;
      const midY = (minY + maxY) / 2;
      ctx.strokeStyle = "rgba(0, 255, 163, 0.75)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(midX, midY, 10, 0, Math.PI * 2);
      ctx.moveTo(midX - 16, midY); ctx.lineTo(midX - 4, midY);
      ctx.moveTo(midX + 4, midY); ctx.lineTo(midX + 16, midY);
      ctx.moveTo(midX, midY - 16); ctx.lineTo(midX, midY - 4);
      ctx.moveTo(midX, midY + 4); ctx.lineTo(midX, midY + 16);
      ctx.stroke();

      const badgeW = 240;
      const badgeH = 44;
      const badgeX = Math.max(16, Math.min(w - badgeW - 16, midX - badgeW / 2));
      const badgeY = Math.max(64, minY - badgeH - 12);

      ctx.fillStyle = "rgba(10, 16, 26, 0.88)";
      ctx.strokeStyle = "rgba(0, 255, 163, 0.4)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(badgeX, badgeY, badgeW, badgeH, 10);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = "#00ffa3";
      ctx.font = "bold 10px monospace";
      ctx.fillText(`3D MEMORY: ACTIVE (${bm.name})`, badgeX + 10, badgeY + 17);
      ctx.fillStyle = "#e2e8f0";
      ctx.font = "10px monospace";
      ctx.fillText(`${L.toFixed(1)} × ${W.toFixed(1)} × ${H.toFixed(1)} cm | ${bm.volWt.toFixed(2)} kg`, badgeX + 10, badgeY + 33);
    }

    // --- MODE SELECTOR HANDLER ---
    if (modeSelect) {
      modeSelect.addEventListener("change", (e) => {
        currentMode = e.target.value;
        if (currentMode === "live") {
          liveText.textContent = "LIVE";
          liveDot.className = "w-2 h-2 rounded-full bg-emerald-400 pulse-dot";
          isTracking = false;
        } else {
          const bm = BENCHMARK_MODES[currentMode];
          liveText.textContent = bm.name.slice(0, 8).toUpperCase();
          liveDot.className = "w-2 h-2 rounded-full bg-cyan-400 pulse-dot";
        }
      });
    }

    // --- CARRIER BILLING CALCULATIONS & BARCODE ---
    function drawBarcode(codeStr) {
      if (!barcodeCanvas) return;
      const bCtx = barcodeCanvas.getContext("2d");
      barcodeCanvas.width = barcodeCanvas.parentElement ? (barcodeCanvas.parentElement.clientWidth - 20) : 280;
      barcodeCanvas.height = 48;
      const bw = barcodeCanvas.width;
      const bh = barcodeCanvas.height;

      bCtx.fillStyle = "#ffffff";
      bCtx.fillRect(0, 0, bw, bh);

      let x = 16;
      bCtx.fillStyle = "#000000";
      bCtx.fillRect(x, 4, 3, bh - 8); x += 5;
      bCtx.fillRect(x, 4, 2, bh - 8); x += 6;

      for (let i = 0; i < codeStr.length && x < bw - 20; i++) {
        const charCode = codeStr.charCodeAt(i);
        const w1 = ((charCode % 3) + 1) * 1.5;
        const s1 = ((charCode % 2) + 1) * 2;
        const w2 = (((charCode >> 2) % 3) + 1) * 1.5;
        const s2 = (((charCode >> 1) % 2) + 1) * 2;

        bCtx.fillRect(x, 4, w1, bh - 8);
        x += w1 + s1;
        if (x >= bw - 20) break;
        bCtx.fillRect(x, 4, w2, bh - 8);
        x += w2 + s2;
      }

      bCtx.fillRect(Math.min(x, bw - 14), 4, 2, bh - 8);
      bCtx.fillRect(Math.min(x + 4, bw - 8), 4, 3, bh - 8);
    }

    function updateBillingCalculations() {
      const L = currentDimensions.length > 0 ? currentDimensions.length : 42.5;
      const W = currentDimensions.width > 0 ? currentDimensions.width : 31.0;
      const H = currentDimensions.height > 0 ? currentDimensions.height : 27.5;
      const volCm3 = L * W * H;
      const volLiters = volCm3 / 1000.0;
      const volWt5000 = volCm3 / 5000.0;
      const volWt6000 = volCm3 / 6000.0;

      const actWt = parseFloat(inputActualWt ? inputActualWt.value : 2.5) || 2.5;
      const actLbs = actWt * 2.20462;

      billDims.textContent = `${L.toFixed(1)} × ${W.toFixed(1)} × ${H.toFixed(1)} cm`;
      billVolume.textContent = `${Math.round(volCm3).toLocaleString()} cm³ (${volLiters.toFixed(1)} L)`;
      billVolWt.textContent = `${volWt5000.toFixed(2)} kg`;
      billActualLbs.textContent = `${actLbs.toFixed(2)} lbs`;

      const billableWt5000 = Math.max(actWt, volWt5000);
      billChargeable.textContent = `${billableWt5000.toFixed(2)} kg`;

      if (volWt5000 > actWt) {
        const diff = volWt5000 - actWt;
        billReason.textContent = `Billed by Volumetric Weight (+${diff.toFixed(2)} kg over actual scale weight)`;
        billBanner.className = "p-3 rounded-xl border border-emerald-500/50 bg-emerald-950/40 text-center";
      } else {
        billReason.textContent = "Billed by Actual Scale Weight (Scale weight exceeds volumetric weight)";
        billBanner.className = "p-3 rounded-xl border border-amber-500/50 bg-amber-950/40 text-center";
      }

      carrierFedex.textContent = `${billableWt5000.toFixed(2)} kg`;
      carrierUps.textContent = `${billableWt5000.toFixed(2)} kg`;
      carrierDhl.textContent = `${billableWt5000.toFixed(2)} kg`;
      carrierUsps.textContent = `${Math.max(actWt, volWt6000).toFixed(2)} kg`;

      const bCode = `BX-${Math.round(L*10)}-${Math.round(W*10)}-${Math.round(H*10)}-VW${Math.round(billableWt5000*100)}`;
      barcodeText.textContent = bCode;
      drawBarcode(bCode);
    }

    function openBillingModal() {
      updateBillingCalculations();
      modalBilling.classList.remove("hidden");
    }

    if (btnOpenBilling) btnOpenBilling.addEventListener("click", openBillingModal);
    if (btnCloseBilling) btnCloseBilling.addEventListener("click", () => modalBilling.classList.add("hidden"));
    if (btnDoneBilling) btnDoneBilling.addEventListener("click", () => modalBilling.classList.add("hidden"));
    if (inputActualWt) inputActualWt.addEventListener("input", updateBillingCalculations);

    // --- SCAN HISTORY PERSISTENCE & EXPORT ---
    function getScanHistory() {
      try {
        const raw = localStorage.getItem("boxdim_scan_history");
        return raw ? JSON.parse(raw) : [];
      } catch (e) {
        return [];
      }
    }

    function saveCurrentScanToHistory(L, W, H, volWt, distCm) {
      try {
        const list = getScanHistory();
        const actWt = parseFloat(inputActualWt ? inputActualWt.value : 2.5) || 2.5;
        const entry = {
          id: "BX-" + Date.now().toString(36).toUpperCase(),
          date: new Date().toLocaleDateString() + " " + new Date().toLocaleTimeString(),
          isoDate: new Date().toISOString(),
          mode: currentMode,
          length: Number(L.toFixed(1)),
          width: Number(W.toFixed(1)),
          height: Number(H.toFixed(1)),
          volume_cm3: Math.round(L * W * H),
          vol_weight_kg: Number(volWt.toFixed(2)),
          actual_weight_kg: Number(actWt.toFixed(2)),
          billable_weight_kg: Number(Math.max(actWt, volWt).toFixed(2)),
          distance_cm: Number(distCm.toFixed(1))
        };
        list.unshift(entry);
        if (list.length > 100) list.pop();
        localStorage.setItem("boxdim_scan_history", JSON.stringify(list));
      } catch (e) {}
    }

    function renderHistory() {
      const list = getScanHistory();
      historyCount.textContent = `${list.length} Packages Recorded`;
      if (list.length === 0) {
        historyList.innerHTML = `
          <div class="text-center py-10 text-slate-500 text-xs">
            <svg class="w-10 h-10 mx-auto mb-2 text-slate-700" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="1.5" d="M20 7l-8-4-8 4m16 0l-8 4m8-4v10l-8 4m0-10L4 7m8 4v10M4 7v10l8 4"></path></svg>
            <span>No scans recorded yet.<br>Tap the capture button to log measurements.</span>
          </div>
        `;
        return;
      }

      historyList.innerHTML = list.map((item, idx) => `
        <div class="p-3 rounded-2xl bg-slate-900/90 border border-slate-800 hover:border-cyan-500/40 transition">
          <div class="flex items-center justify-between mb-1.5">
            <span class="text-[11px] font-mono font-bold text-cyan-400">${item.id}</span>
            <span class="text-[9px] text-slate-500 font-mono">${item.date}</span>
          </div>
          <div class="grid grid-cols-3 gap-1.5 text-center text-[11px] font-mono mb-2">
            <div class="bg-slate-950/80 p-1 rounded-lg">
              <span class="text-[9px] text-slate-500 block">DIMS</span>
              <span class="text-emerald-300 font-bold">${item.length}×${item.width}×${item.height}</span>
            </div>
            <div class="bg-slate-950/80 p-1 rounded-lg">
              <span class="text-[9px] text-slate-500 block">VOL WT</span>
              <span class="text-cyan-300 font-bold">${item.vol_weight_kg} kg</span>
            </div>
            <div class="bg-slate-950/80 p-1 rounded-lg">
              <span class="text-[9px] text-slate-500 block">BILL WT</span>
              <span class="text-amber-300 font-bold">${item.billable_weight_kg} kg</span>
            </div>
          </div>
          <div class="flex gap-2">
            <button onclick="inspectHistory3D(${idx})" class="flex-1 py-1 rounded-lg bg-emerald-950/40 hover:bg-emerald-900/60 border border-emerald-500/40 text-[10px] font-bold text-emerald-300 transition">
              Inspect in 3D
            </button>
            <button onclick="loadHistoryBilling(${idx})" class="flex-1 py-1 rounded-lg bg-amber-950/40 hover:bg-amber-900/60 border border-amber-500/40 text-[10px] font-bold text-amber-300 transition">
              Carrier Rates
            </button>
          </div>
        </div>
      `).join("");
    }

    window.inspectHistory3D = function(idx) {
      const list = getScanHistory();
      if (!list[idx]) return;
      const item = list[idx];
      modalHistory.classList.add("hidden");
      activeModalTab = "3d";
      tab3D.className = "flex-1 py-1.5 rounded-lg bg-emerald-500 text-slate-950 font-bold transition";
      tabBlueprint.className = "flex-1 py-1.5 rounded-lg text-slate-400 hover:text-white transition";
      tabBoxNet.className = "flex-1 py-1.5 rounded-lg text-slate-400 hover:text-white transition";
      openReportModal(item.length, item.width, item.height, item.vol_weight_kg, 95, "Saved History Scan");
    };

    window.loadHistoryBilling = function(idx) {
      const list = getScanHistory();
      if (!list[idx]) return;
      const item = list[idx];
      modalHistory.classList.add("hidden");
      currentDimensions = { length: item.length, width: item.width, height: item.height };
      currentVolKg = item.vol_weight_kg;
      if (inputActualWt) inputActualWt.value = item.actual_weight_kg;
      openBillingModal();
    };

    function exportHistoryCSV() {
      const list = getScanHistory();
      if (list.length === 0) {
        alert("No scans to export!");
        return;
      }
      const headers = ["ID", "Timestamp", "Mode", "Length_cm", "Width_cm", "Height_cm", "Volume_cm3", "Volumetric_Weight_kg", "Actual_Weight_kg", "Billable_Weight_kg", "Distance_cm"];
      const rows = list.map(item => [
        item.id,
        `\"${item.isoDate}\"`,
        item.mode,
        item.length,
        item.width,
        item.height,
        item.volume_cm3,
        item.vol_weight_kg,
        item.actual_weight_kg,
        item.billable_weight_kg,
        item.distance_cm
      ].join(","));
      const csvContent = "data:text/csv;charset=utf-8," + encodeURI([headers.join(","), ...rows].join("\\n"));
      const link = document.createElement("a");
      link.setAttribute("href", csvContent);
      link.setAttribute("download", `boxdim_scans_${new Date().toISOString().slice(0, 10)}.csv`);
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
    }

    function exportHistoryJSON() {
      const list = getScanHistory();
      if (list.length === 0) {
        alert("No scans to export!");
        return;
      }
      const jsonContent = "data:application/json;charset=utf-8," + encodeURIComponent(JSON.stringify(list, null, 2));
      const link = document.createElement("a");
      link.setAttribute("href", jsonContent);
      link.setAttribute("download", `boxdim_scans_${new Date().toISOString().slice(0, 10)}.json`);
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
    }

    function clearHistory() {
      if (confirm("Clear all recorded scan history?")) {
        localStorage.removeItem("boxdim_scan_history");
        renderHistory();
      }
    }

    if (btnOpenHistory) btnOpenHistory.addEventListener("click", () => {
      renderHistory();
      modalHistory.classList.remove("hidden");
    });
    if (btnCloseHistory) btnCloseHistory.addEventListener("click", () => modalHistory.classList.add("hidden"));
    if (btnExportCSV) btnExportCSV.addEventListener("click", exportHistoryCSV);
    if (btnExportJSON) btnExportJSON.addEventListener("click", exportHistoryJSON);
    if (btnClearHistory) btnClearHistory.addEventListener("click", clearHistory);

    // --- START EVERYTHING ---'''

target_tail = '    // --- START EVERYTHING ---'
if target_tail in text and "updateBillingCalculations" not in text:
    text = text.replace(target_tail, methods_insert, 1)
    print("Inserted all helper methods and event handlers!")

with open(index_path, "w", encoding="utf-8") as f:
    f.write(text)

# Also sync to BoxDimensioning/app/static/mobile.html
mobile_path = r"e:\Compitation\BoxDimensioning\app\static\mobile.html"
with open(mobile_path, "w", encoding="utf-8") as f:
    f.write(text)
print("Synced to BoxDimensioning/app/static/mobile.html!")
