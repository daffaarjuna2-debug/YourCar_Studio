(() => {
  const initial = window.INITIAL_STATUS || {};

  const state = {
    sourceMode: initial.source_mode || "video",
    mediaType: initial.media_type || "video",
    paused: Boolean(initial.paused),
    hexColor: (initial.hex_color || "#26B5D8").toUpperCase(),
    finish: initial.finish || "glossy",
    intensity: typeof initial.intensity === "number" ? initial.intensity : 0.92,
    splitRatio: typeof initial.split_ratio === "number" ? initial.split_ratio : 0.5,
    inspector: Boolean(initial.inspector),
    pickBodyMode: false,
    wheelValue: 1.0,
  };

  // DOM References
  const btnModeVideo = document.getElementById("btnModeVideo");
  const btnModeWebcam = document.getElementById("btnModeWebcam");
  const uploadChip = document.getElementById("uploadChip");
  const uploadLabel = document.getElementById("uploadLabel");
  const mediaFileInput = document.getElementById("mediaFileInput");
  const activeFileMeta = document.getElementById("activeFileMeta");

  const btnPlayPause = document.getElementById("btnPlayPause");
  const iconPause = document.getElementById("iconPause");
  const iconPlay = document.getElementById("iconPlay");
  const playPauseLabel = document.getElementById("playPauseLabel");

  const frameShell = document.getElementById("frameShell");
  const splitDivider = document.getElementById("splitDivider");
  const splitHandle = document.getElementById("splitHandle");
  const captureFlash = document.getElementById("captureFlash");

  const btnInspector = document.getElementById("btnInspector");
  const inspectorTools = document.getElementById("inspectorTools");
  const fpsStat = document.getElementById("fpsStat");
  const btnPickBody = document.getElementById("btnPickBody");
  const btnResetBody = document.getElementById("btnResetBody");

  const btnCapture = document.getElementById("btnCapture");
  const tabCatalog = document.getElementById("tabCatalog");
  const tabCustom = document.getElementById("tabCustom");
  const catalogView = document.getElementById("catalogView");
  const customView = document.getElementById("customView");

  const swatchButtons = Array.from(document.querySelectorAll(".swatch-item"));
  const hexInput = document.getElementById("hexInput");
  const hexInputCustom = document.getElementById("hexInputCustom");
  const hexPreviewChip = document.getElementById("hexPreviewChip");

  const compactWheel = document.getElementById("compactWheel");
  const compactCursor = document.getElementById("compactCursor");
  const largeWheel = document.getElementById("largeWheel");
  const largeCursor = document.getElementById("largeCursor");
  const shadeSlider = document.getElementById("shadeSlider");
  const shadeValue = document.getElementById("shadeValue");

  const btnGlossy = document.getElementById("btnGlossy");
  const btnMatte = document.getElementById("btnMatte");
  const intensitySlider = document.getElementById("intensitySlider");
  const intensityValue = document.getElementById("intensityValue");
  const splitSlider = document.getElementById("splitSlider");
  const splitValue = document.getElementById("splitValue");
  const studioToast = document.getElementById("studioToast");

  // ==================== HELPERS: TOAST & THROTTLED API ====================
  let toastTimer = null;
  function showToast(msg) {
    studioToast.textContent = msg;
    studioToast.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => studioToast.classList.remove("show"), 2000);
  }

  let pendingPayload = {};
  let syncScheduled = false;

  function pushConfig(partial) {
    Object.assign(pendingPayload, partial);
    if (syncScheduled) return;
    syncScheduled = true;

    window.setTimeout(async () => {
      const payload = { ...pendingPayload };
      pendingPayload = {};
      syncScheduled = false;
      try {
        await fetch("/api/config", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
      } catch (err) {
        console.error("Config sync failed:", err);
      }
    }, 30);
  }

  // ==================== PLAYBACK & SOURCE UI SYNC ====================
  function syncPlaybackUI() {
    const canPause = state.sourceMode === "video" && state.mediaType === "video";
    btnPlayPause.classList.toggle("hidden", !canPause);
    btnPlayPause.classList.toggle("paused", state.paused);
    iconPause.classList.toggle("hidden", state.paused);
    iconPlay.classList.toggle("hidden", !state.paused);
    playPauseLabel.textContent = state.paused ? "Resume" : "Pause";
  }

  async function togglePlayback() {
    if (state.sourceMode !== "video" || state.mediaType !== "video") return;
    try {
      const res = await fetch("/api/playback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      const data = await res.json();
      state.paused = Boolean(data.paused);
      syncPlaybackUI();
      showToast(state.paused ? "Video paused — change colors freely" : "Video resumed");
    } catch (_) {
      showToast("Failed to toggle playback");
    }
  }

  // ==================== COLOR MATH (HEX <-> RGB <-> HSV) ====================
  function hsvToRgb(h, s, v) {
    const c = v * s;
    const x = c * (1 - Math.abs(((h / 60) % 2) - 1));
    const m = v - c;
    let r = 0, g = 0, b = 0;
    if (h < 60) [r, g, b] = [c, x, 0];
    else if (h < 120) [r, g, b] = [x, c, 0];
    else if (h < 180) [r, g, b] = [0, c, x];
    else if (h < 240) [r, g, b] = [0, x, c];
    else if (h < 300) [r, g, b] = [x, 0, c];
    else [r, g, b] = [c, 0, x];
    return [
      Math.round((r + m) * 255),
      Math.round((g + m) * 255),
      Math.round((b + m) * 255),
    ];
  }

  function rgbToHex(r, g, b) {
    return (
      "#" +
      [r, g, b]
        .map((n) => Math.max(0, Math.min(255, n)).toString(16).padStart(2, "0"))
        .join("")
        .toUpperCase()
    );
  }

  function hexToHsv(hex) {
    const clean = hex.replace("#", "");
    if (!/^[0-9A-Fa-f]{6}$/.test(clean)) return { h: 192, s: 0.82, v: 0.85 };
    const r = parseInt(clean.slice(0, 2), 16) / 255;
    const g = parseInt(clean.slice(2, 4), 16) / 255;
    const b = parseInt(clean.slice(4, 6), 16) / 255;
    const max = Math.max(r, g, b);
    const min = Math.min(r, g, b);
    const d = max - min;

    let h = 0;
    if (d !== 0) {
      if (max === r) h = 60 * (((g - b) / d) % 6);
      else if (max === g) h = 60 * ((b - r) / d + 2);
      else h = 60 * ((r - g) / d + 4);
    }
    if (h < 0) h += 360;
    const s = max === 0 ? 0 : d / max;
    return { h, s, v: max };
  }

  // ==================== INTERACTIVE COLOR WHEEL CANVAS ====================
  function drawColorWheel(canvas, valueFactor = 1.0) {
    const ctx = canvas.getContext("2d");
    const size = canvas.width;
    const radius = size / 2;
    const img = ctx.createImageData(size, size);
    const data = img.data;

    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const dx = x - radius;
        const dy = y - radius;
        const dist = Math.sqrt(dx * dx + dy * dy);
        const idx = (y * size + x) * 4;

        if (dist <= radius) {
          let angle = (Math.atan2(dy, dx) * 180) / Math.PI;
          if (angle < 0) angle += 360;
          const sat = Math.min(1, dist / radius);
          const [r, g, b] = hsvToRgb(angle, sat, valueFactor);
          data[idx] = r;
          data[idx + 1] = g;
          data[idx + 2] = b;
          data[idx + 3] = 255;
        } else {
          data[idx + 3] = 0;
        }
      }
    }
    ctx.putImageData(img, 0, 0);
  }

  function positionWheelCursor(cursorEl, h, s) {
    const rad = (h * Math.PI) / 180;
    const xPct = 50 + Math.cos(rad) * s * 46;
    const yPct = 50 + Math.sin(rad) * s * 46;
    cursorEl.style.left = `${xPct}%`;
    cursorEl.style.top = `${yPct}%`;
  }

  function bindWheelInteraction(canvas, useShadeFactor) {
    let dragging = false;

    const pickFromEvent = (e) => {
      const rect = canvas.getBoundingClientRect();
      const radius = rect.width / 2;
      const dx = e.clientX - (rect.left + radius);
      const dy = e.clientY - (rect.top + radius);
      const dist = Math.min(radius, Math.sqrt(dx * dx + dy * dy));
      let angle = (Math.atan2(dy, dx) * 180) / Math.PI;
      if (angle < 0) angle += 360;
      const sat = dist / radius;
      const v = useShadeFactor ? state.wheelValue : 0.92;
      const [r, g, b] = hsvToRgb(angle, sat, v);
      setActiveColor(rgbToHex(r, g, b), true);
    };

    canvas.parentElement.addEventListener("pointerdown", (e) => {
      dragging = true;
      canvas.parentElement.setPointerCapture(e.pointerId);
      pickFromEvent(e);
    });
    canvas.parentElement.addEventListener("pointermove", (e) => {
      if (dragging) pickFromEvent(e);
    });
    canvas.parentElement.addEventListener("pointerup", () => {
      dragging = false;
    });
  }

  // ==================== SYNC COLOR UI ====================
  function setActiveColor(hex, sendToServer = true) {
    const normalized = hex.toUpperCase();
    state.hexColor = normalized;

    hexInput.value = normalized;
    hexInputCustom.value = normalized;
    hexPreviewChip.style.background = normalized;

    swatchButtons.forEach((btn) => {
      btn.classList.toggle("selected", btn.dataset.hex.toUpperCase() === normalized);
    });

    const hsv = hexToHsv(normalized);
    positionWheelCursor(compactCursor, hsv.h, hsv.s);
    positionWheelCursor(largeCursor, hsv.h, hsv.s);

    if (sendToServer) {
      pushConfig({ hex_color: normalized });
    }
  }

  function handleHexTyping(inputEl) {
    let val = inputEl.value.trim().toUpperCase();
    if (val && !val.startsWith("#")) val = "#" + val;
    if (/^#[0-9A-F]{6}$/.test(val)) {
      const hsv = hexToHsv(val);
      state.wheelValue = Math.max(0.15, hsv.v);
      shadeSlider.value = Math.round(state.wheelValue * 100);
      shadeValue.textContent = `${shadeSlider.value}%`;
      drawColorWheel(largeWheel, state.wheelValue);
      setActiveColor(val, true);
    }
  }

  // ==================== SPLIT SCREEN DRAG & SLIDER ====================
  function updateSplitUI(ratio, sendToServer = true) {
    const clamped = Math.max(0, Math.min(1, ratio));
    state.splitRatio = clamped;

    const pct = Math.round(clamped * 100);
    splitSlider.value = pct;
    splitValue.textContent = `${pct}%`;
    splitDivider.style.left = `${clamped * 100}%`;

    const hideLine = pct === 0 || pct === 100;
    splitDivider.style.opacity = hideLine ? "0" : "1";

    updateSliderTrack(splitSlider);

    if (sendToServer) {
      pushConfig({ split_ratio: clamped });
    }
  }

  function updateSliderTrack(sliderEl) {
    const min = Number(sliderEl.min || 0);
    const max = Number(sliderEl.max || 100);
    const val = Number(sliderEl.value || 0);
    const pct = ((val - min) / (max - min)) * 100;
    sliderEl.style.background = `linear-gradient(to right, #141414 0%, #141414 ${pct}%, #D5D4CE ${pct}%, #D5D4CE 100%)`;
  }

  let isDraggingSplit = false;
  splitHandle.addEventListener("pointerdown", (e) => {
    e.stopPropagation();
    isDraggingSplit = true;
    splitHandle.classList.add("dragging");
    splitHandle.setPointerCapture(e.pointerId);
  });

  window.addEventListener("pointermove", (e) => {
    if (!isDraggingSplit) return;
    const rect = frameShell.getBoundingClientRect();
    if (rect.width <= 0) return;
    const ratio = (e.clientX - rect.left) / rect.width;
    updateSplitUI(ratio, true);
  });

  window.addEventListener("pointerup", () => {
    if (isDraggingSplit) {
      isDraggingSplit = false;
      splitHandle.classList.remove("dragging");
    }
  });

  // ==================== EVENT BINDINGS ====================
  // 1. Source Switch (Photo/Video vs Live Webcam)
  async function switchSource(mode) {
    btnModeVideo.classList.toggle("active", mode === "video");
    btnModeWebcam.classList.toggle("active", mode === "webcam");
    uploadChip.classList.toggle("hidden", mode === "webcam");
    state.sourceMode = mode;

    try {
      const res = await fetch("/api/source", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode }),
      });
      const data = await res.json();
      state.mediaType = data.media_type || "video";
      state.paused = Boolean(data.paused);
      syncPlaybackUI();
      activeFileMeta.textContent = mode === "webcam" ? "Live Portrait 9:16" : data.video_name || "";
      showToast(mode === "webcam" ? "Switched to Live Webcam" : "Switched to Media Mode");
    } catch (_) {
      showToast("Failed to switch input source");
    }
  }

  btnModeVideo.addEventListener("click", () => switchSource("video"));
  btnModeWebcam.addEventListener("click", () => switchSource("webcam"));

  // 2. Upload Photo (.jpg/.png/.webp) atau Video (.mp4/.mov)
  mediaFileInput.addEventListener("change", async () => {
    const file = mediaFileInput.files[0];
    if (!file) return;

    uploadLabel.textContent = "Loading...";
    const formData = new FormData();
    formData.append("media", file);

    try {
      const res = await fetch("/api/upload", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) {
        showToast(data.error || "Upload failed");
      } else {
        state.sourceMode = "video";
        state.mediaType = data.media_type || "video";
        state.paused = false;
        btnModeVideo.classList.add("active");
        btnModeWebcam.classList.remove("active");
        uploadChip.classList.remove("hidden");
        syncPlaybackUI();
        activeFileMeta.textContent = data.video_name || file.name;
        const tag = state.mediaType === "photo" ? "HD Photo loaded" : "Video loaded";
        showToast(`${tag}: ${file.name}`);
      }
    } catch (_) {
      showToast("Error uploading media");
    } finally {
      uploadLabel.textContent = "Upload Media";
      mediaFileInput.value = "";
    }
  });

  // 3. Video Pause / Play Button + Shortcut Spacebar
  btnPlayPause.addEventListener("click", togglePlayback);
  window.addEventListener("keydown", (e) => {
    if (e.code === "Space" && document.activeElement?.tagName !== "INPUT") {
      if (state.sourceMode === "video" && state.mediaType === "video") {
        e.preventDefault();
        togglePlayback();
      }
    }
  });

  // 4. Tabs (Catalog vs Custom)
  tabCatalog.addEventListener("click", () => {
    tabCatalog.classList.add("active");
    tabCustom.classList.remove("active");
    catalogView.classList.remove("hidden");
    customView.classList.add("hidden");
  });

  tabCustom.addEventListener("click", () => {
    tabCustom.classList.add("active");
    tabCatalog.classList.remove("active");
    customView.classList.remove("hidden");
    catalogView.classList.add("hidden");
  });

  // 5. Automotive Swatches
  swatchButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const hex = btn.dataset.hex;
      const hsv = hexToHsv(hex);
      state.wheelValue = Math.max(0.15, hsv.v);
      shadeSlider.value = Math.round(state.wheelValue * 100);
      shadeValue.textContent = `${shadeSlider.value}%`;
      updateSliderTrack(shadeSlider);
      drawColorWheel(largeWheel, state.wheelValue);
      setActiveColor(hex, true);
    });
  });

  // 6. HEX Inputs & Shade Slider
  hexInput.addEventListener("input", () => handleHexTyping(hexInput));
  hexInputCustom.addEventListener("input", () => handleHexTyping(hexInputCustom));

  shadeSlider.addEventListener("input", () => {
    const pct = Number(shadeSlider.value);
    shadeValue.textContent = `${pct}%`;
    updateSliderTrack(shadeSlider);
    state.wheelValue = pct / 100;
    drawColorWheel(largeWheel, state.wheelValue);

    const hsv = hexToHsv(state.hexColor);
    const [r, g, b] = hsvToRgb(hsv.h, hsv.s, state.wheelValue);
    setActiveColor(rgbToHex(r, g, b), true);
  });

  // 7. Surface Finish (Glossy vs Matte)
  function setFinish(mode) {
    state.finish = mode;
    btnGlossy.classList.toggle("active", mode === "glossy");
    btnMatte.classList.toggle("active", mode === "matte");
    pushConfig({ finish: mode });
  }

  btnGlossy.addEventListener("click", () => setFinish("glossy"));
  btnMatte.addEventListener("click", () => setFinish("matte"));

  // 8. Fine Tuning Sliders
  intensitySlider.addEventListener("input", () => {
    const pct = Number(intensitySlider.value);
    intensityValue.textContent = `${pct}%`;
    updateSliderTrack(intensitySlider);
    state.intensity = pct / 100;
    pushConfig({ intensity: state.intensity });
  });

  splitSlider.addEventListener("input", () => {
    updateSplitUI(Number(splitSlider.value) / 100, true);
  });

  // 9. Capture Studio Spec Card PNG
  btnCapture.addEventListener("click", async () => {
    captureFlash.classList.add("flash");
    setTimeout(() => captureFlash.classList.remove("flash"), 140);

    try {
      const res = await fetch("/api/capture");
      if (!res.ok) {
        showToast("No frame available to capture");
        return;
      }
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `yourcar_${state.hexColor.replace("#", "")}_${state.finish}_${Date.now()}.png`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      showToast("Studio Spec Card saved");
    } catch (_) {
      showToast("Capture failed");
    }
  });

  // 10. Subtle CV Inspector & Click-to-Lock Base Paint
  btnInspector.addEventListener("click", () => {
    state.inspector = !state.inspector;
    btnInspector.classList.toggle("active", state.inspector);
    inspectorTools.classList.toggle("visible", state.inspector);
    if (!state.inspector) {
      state.pickBodyMode = false;
      btnPickBody.classList.remove("active");
      frameShell.classList.remove("pick-mode");
    }
    pushConfig({ inspector: state.inspector });
  });

  btnPickBody.addEventListener("click", () => {
    state.pickBodyMode = !state.pickBodyMode;
    btnPickBody.classList.toggle("active", state.pickBodyMode);
    frameShell.classList.toggle("pick-mode", state.pickBodyMode);
  });

  frameShell.addEventListener("click", async (e) => {
    if (!state.pickBodyMode) return;
    const rect = frameShell.getBoundingClientRect();
    const nx = (e.clientX - rect.left) / rect.width;
    const ny = (e.clientY - rect.top) / rect.height;

    try {
      await fetch("/api/calibrate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ nx, ny }),
      });
      showToast("Original car paint locked");
    } finally {
      state.pickBodyMode = false;
      btnPickBody.classList.remove("active");
      frameShell.classList.remove("pick-mode");
    }
  });

  btnResetBody.addEventListener("click", async () => {
    await fetch("/api/calibrate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "reset" }),
    });
    showToast("Auto paint detection restored");
  });

  // Poll ringan FPS / status saat CV Inspector aktif
  window.setInterval(async () => {
    if (!state.inspector) return;
    try {
      const res = await fetch("/api/status");
      const data = await res.json();
      if (state.sourceMode === "video" && state.mediaType === "photo") {
        fpsStat.textContent = `HD PHOTO · ${data.backend || "AI"}`;
      } else if (state.paused) {
        fpsStat.textContent = `PAUSED · ${data.backend || "AI"}`;
      } else {
        fpsStat.textContent = `${Number(data.fps || 0).toFixed(1)} FPS · ${data.backend || "AI"}`;
      }
    } catch (_) {}
  }, 800);

  // ==================== INITIALIZE ====================
  drawColorWheel(compactWheel, 0.96);
  drawColorWheel(largeWheel, state.wheelValue);
  bindWheelInteraction(compactWheel, false);
  bindWheelInteraction(largeWheel, true);

  setActiveColor(state.hexColor, false);
  updateSplitUI(state.splitRatio, false);
  updateSliderTrack(intensitySlider);
  updateSliderTrack(shadeSlider);
  syncPlaybackUI();
  uploadChip.classList.toggle("hidden", state.sourceMode === "webcam");
})();