/* ==========================================================================
   SearchLens — Universal Visual Intelligence & Multi-Part Lens Controller
   - Full-Viewport Midnight Indigo & Gold HUD Intro (PixelTrace Parity)
   - Desktop + Mobile Compatibility: Upload, Native Camera / Live Webcam,
     Ctrl+V Clipboard Paste, Full-Window Drag & Drop, URL Fetch
   - Google-Lens Multi-Part Detection: Clickable Pulsing Hotspots + Draw/Crop ROI
   - Universal Discovery Across Every Possibility:
     All Possibilities | About & Knowledge | Web & Visual | Text & Translate | Shopping | Visual DNA
   ========================================================================== */

(() => {
  "use strict";

  // ------------------------------------------------------------------------
  // 1. Tactile Click Sound Synthesizer (Web Audio API)
  // ------------------------------------------------------------------------
  class ClickSoundEngine {
    constructor() {
      this.ctx = null;
      this.enabled = localStorage.getItem("vs_sound") !== "off";
    }

    _ensureContext() {
      if (!this.ctx) {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        if (AudioCtx) this.ctx = new AudioCtx();
      }
      if (this.ctx && this.ctx.state === "suspended") {
        this.ctx.resume().catch(() => {});
      }
    }

    play(variant = "soft") {
      if (!this.enabled) return;
      this._ensureContext();
      if (!this.ctx) return;

      const now = this.ctx.currentTime;
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      const filter = this.ctx.createBiquadFilter();

      filter.type = "bandpass";
      filter.Q.setValueAtTime(1.8, now);

      if (variant === "primary") {
        osc.type = "triangle";
        osc.frequency.setValueAtTime(760, now);
        osc.frequency.exponentialRampToValueAtTime(240, now + 0.038);
        filter.frequency.setValueAtTime(1400, now);
        gain.gain.setValueAtTime(0.08, now);
        gain.gain.exponentialRampToValueAtTime(0.0008, now + 0.042);
      } else if (variant === "toggle") {
        osc.type = "sine";
        osc.frequency.setValueAtTime(920, now);
        osc.frequency.exponentialRampToValueAtTime(420, now + 0.032);
        filter.frequency.setValueAtTime(1700, now);
        gain.gain.setValueAtTime(0.065, now);
        gain.gain.exponentialRampToValueAtTime(0.0008, now + 0.035);
      } else {
        osc.type = "triangle";
        osc.frequency.setValueAtTime(800, now);
        osc.frequency.exponentialRampToValueAtTime(250, now + 0.025);
        filter.frequency.setValueAtTime(1450, now);
        gain.gain.setValueAtTime(0.055, now);
        gain.gain.exponentialRampToValueAtTime(0.0008, now + 0.028);
      }

      osc.connect(filter);
      filter.connect(gain);
      gain.connect(this.ctx.destination);
      osc.start(now);
      osc.stop(now + 0.048);
    }

    setEnabled(val) {
      this.enabled = Boolean(val);
      localStorage.setItem("vs_sound", this.enabled ? "on" : "off");
    }
  }

  const clickAudio = new ClickSoundEngine();

  document.addEventListener("pointerdown", (e) => {
    const target = e.target.closest(
      "button, a, .probe-chip, .cat-pill, .result-card, .roi-handle, .lens-hotspot, .part-pill, .possibility-chip"
    );
    if (!target) return;
    const variant = target.dataset.clickSound || (target.classList.contains("primary-cta") ? "primary" : "soft");
    clickAudio.play(variant);
  });

  // ------------------------------------------------------------------------
  // 2. Utilities & Application State
  // ------------------------------------------------------------------------
  function escHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  const DISCOVERY_TABS = [
    { id: "overview", label: "All Possibilities" },
    { id: "knowledge", label: "About & Knowledge" },
    { id: "web", label: "Web & Visual" },
    { id: "text", label: "Text & Translate" },
    { id: "shopping", label: "Shopping" },
    { id: "dna", label: "Visual DNA & Parts" },
  ];

  const state = {
    theme: localStorage.getItem("sl_theme") || "dark",
    layout: localStorage.getItem("sl_layout") || "studio",
    catalog: [],
    sampleProbes: [],
    recentScans: [],
    activeTab: "overview",
    activePartId: null,
    activePossibility: "",
    domain: { label: "Universal Visual Lens", slug: "general", is_shopping_primary: true },
    detection: {},
    predictions: [],
    parts: [],
    knowledge: [],
    webResults: [],
    shopping: { results: [], counts: { all: 0, amazon: 0, flipkart: 0, google: 0 } },
    portalLinks: {},
    textIntel: { raw_text: "", word_count: 0, urls: [], emails: [], phones: [], qr_codes: [] },
    visualDna: null,
    vectorResults: [],
    querySource: {
      type: "probe",
      probeId: null,
      imageBase64: null,
      imageUrl: "",
      brand: "KINETIC LABS",
      title: "AeroRunner Knit V2",
      defaultRoi: { x: 0.14, y: 0.22, w: 0.72, h: 0.56 },
    },
    roi: { x: 0.14, y: 0.22, w: 0.72, h: 0.56 },
    lastStats: { latency_ms: 0, vector_count: 21, model: "MobileNetV2-ONNX" },
  };

  // DOM References
  const htmlEl = document.documentElement;
  const bodyEl = document.body;
  const introEl = document.getElementById("searchlensIntro");
  const brandReplayBtn = document.getElementById("brandReplayBtn");
  const themeToggleBtn = document.getElementById("themeToggleBtn");
  const themeLabel = document.getElementById("themeLabel");
  const soundToggleBtn = document.getElementById("soundToggleBtn");
  const engineBadge = document.getElementById("engineBadge");
  const telemetryText = document.getElementById("telemetryText");
  const heroEyebrow = document.getElementById("heroEyebrow");
  const heroTitle = document.getElementById("heroTitle");
  const roiHeaderLabel = document.getElementById("roiHeaderLabel");

  const fileInput = document.getElementById("fileInput");
  const mobileCameraInput = document.getElementById("mobileCameraInput");
  const heroUploadBtn = document.getElementById("heroUploadBtn");
  const cameraCaptureBtn = document.getElementById("cameraCaptureBtn");
  const pasteClipboardBtn = document.getElementById("pasteClipboardBtn");
  const uploadBtn = document.getElementById("uploadBtn");
  const urlFetchForm = document.getElementById("urlFetchForm");
  const imageUrlInput = document.getElementById("imageUrlInput");

  const historyWrap = document.getElementById("historyWrap");
  const recentScansList = document.getElementById("recentScansList");
  const sampleProbesEl = document.getElementById("sampleProbes");

  const roiStage = document.getElementById("roiStage");
  const queryImage = document.getElementById("queryImage");
  const lensHotspotsLayer = document.getElementById("lensHotspotsLayer");
  const roiBox = document.getElementById("roiBox");
  const roiBadge = document.getElementById("roiBadge");
  const stageLoader = document.getElementById("stageLoader");
  const stageLoaderText = document.getElementById("stageLoaderText");
  const detectedPartsBar = document.getElementById("detectedPartsBar");
  const detectedPartsPills = document.getElementById("detectedPartsPills");
  const queryBrand = document.getElementById("queryBrand");
  const queryTitle = document.getElementById("queryTitle");
  const fullImageBtn = document.getElementById("fullImageBtn");
  const resetRoiBtn = document.getElementById("resetRoiBtn");
  const reindexCropBtn = document.getElementById("reindexCropBtn");
  const saveIndexBar = document.getElementById("saveIndexBar");
  const addToCatalogBtn = document.getElementById("addToCatalogBtn");

  const domainPill = document.getElementById("domainPill");
  const detectedColorPill = document.getElementById("detectedColorPill");
  const resultsCountLabel = document.getElementById("resultsCountLabel");
  const lensQueryForm = document.getElementById("lensQueryForm");
  const lensQueryInput = document.getElementById("lensQueryInput");
  const possibilitiesBar = document.getElementById("possibilitiesBar");
  const possibilitiesList = document.getElementById("possibilitiesList");
  const instantActionsRow = document.getElementById("instantActionsRow");
  const discoveryTabsEl = document.getElementById("discoveryTabs");
  const discoveryStage = document.getElementById("discoveryStage");

  const globalDropCurtain = document.getElementById("globalDropCurtain");
  const cameraModal = document.getElementById("cameraModal");
  const cameraModalBackdrop = document.getElementById("cameraModalBackdrop");
  const closeCameraBtn = document.getElementById("closeCameraBtn");
  const switchCameraBtn = document.getElementById("switchCameraBtn");
  const captureFrameBtn = document.getElementById("captureFrameBtn");
  const cameraVideo = document.getElementById("cameraVideo");
  const cameraCanvas = document.getElementById("cameraCanvas");
  const toastHost = document.getElementById("toastHost");

  // ------------------------------------------------------------------------
  // 3. Full-Viewport SearchLens Opening Sequence Controller
  // ------------------------------------------------------------------------
  let introFadeTimer = null;
  let introDoneTimer = null;
  let introActive = false;

  function clearIntroTimers() {
    if (introFadeTimer) {
      window.clearTimeout(introFadeTimer);
      introFadeTimer = null;
    }
    if (introDoneTimer) {
      window.clearTimeout(introDoneTimer);
      introDoneTimer = null;
    }
  }

  function finishIntroImmediate() {
    clearIntroTimers();
    introActive = false;
    if (introEl) {
      introEl.classList.remove("is-playing", "is-exiting");
      introEl.classList.add("is-hidden");
    }
    bodyEl.classList.remove("is-intro-active");
    bodyEl.classList.add("is-workspace-ready");
  }

  function dismissIntro(fast = false) {
    if (!introEl || !introActive) return;
    clearIntroTimers();
    introActive = false;
    introEl.classList.add("is-exiting");
    introDoneTimer = window.setTimeout(() => {
      introEl.classList.remove("is-playing", "is-exiting");
      introEl.classList.add("is-hidden");
      bodyEl.classList.remove("is-intro-active");
      bodyEl.classList.add("is-workspace-ready");
    }, fast ? 240 : 520);
  }

  function playIntroSequence() {
    if (!introEl) {
      bodyEl.classList.remove("is-intro-active");
      bodyEl.classList.add("is-workspace-ready");
      return;
    }

    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      finishIntroImmediate();
      return;
    }

    clearIntroTimers();
    introActive = true;
    bodyEl.classList.add("is-intro-active");
    bodyEl.classList.remove("is-workspace-ready");

    introEl.classList.remove("is-hidden", "is-exiting", "is-playing");
    void introEl.offsetWidth;
    introEl.classList.add("is-playing");

    introFadeTimer = window.setTimeout(() => {
      if (introActive) introEl.classList.add("is-exiting");
    }, 1950);

    introDoneTimer = window.setTimeout(() => {
      introActive = false;
      introEl.classList.remove("is-playing", "is-exiting");
      introEl.classList.add("is-hidden");
      bodyEl.classList.remove("is-intro-active");
      bodyEl.classList.add("is-workspace-ready");
    }, 2500);
  }

  if (introEl) introEl.addEventListener("click", () => dismissIntro(true));
  if (brandReplayBtn) brandReplayBtn.addEventListener("click", () => playIntroSequence());

  window.addEventListener("keydown", (e) => {
    if (introActive && (e.key === "Escape" || e.key === "Enter" || e.key === " ")) {
      e.preventDefault();
      dismissIntro(true);
    } else if (!cameraModal.hidden && e.key === "Escape") {
      closeCameraModal();
    }
  });

  // ------------------------------------------------------------------------
  // 4. Toast, Clipboard, Theme & Layout Mode Controllers
  // ------------------------------------------------------------------------
  function showToast(msg) {
    const el = document.createElement("div");
    el.className = "toast";
    el.textContent = msg;
    toastHost.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      el.style.transition = "opacity 0.2s ease";
      setTimeout(() => el.remove(), 220);
    }, 2600);
  }

  async function copyToClipboard(text, label = "Copied to clipboard") {
    try {
      await navigator.clipboard.writeText(text);
      showToast(label);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
      showToast(label);
    }
  }

  function applyTheme(theme) {
    state.theme = theme === "light" ? "light" : "dark";
    htmlEl.setAttribute("data-theme", state.theme);
    localStorage.setItem("sl_theme", state.theme);
    themeToggleBtn.setAttribute("aria-pressed", state.theme === "dark" ? "true" : "false");
    themeLabel.textContent = state.theme === "dark" ? "Light" : "Dark";
  }

  function applyLayout(layout) {
    const valid = ["studio", "matrix", "editorial"];
    state.layout = valid.includes(layout) ? layout : "studio";
    htmlEl.setAttribute("data-layout", state.layout);
    localStorage.setItem("sl_layout", state.layout);

    document.querySelectorAll(".layout-tab").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.layoutTarget === state.layout);
    });

    const eyebrowMarkup = `<span class="eyebrow-visual">VISUAL</span><span class="eyebrow-lens">LENS</span>`;
    heroEyebrow.innerHTML = eyebrowMarkup;
    heroTitle.textContent = "Search by sight, not keywords.";

    if (state.layout === "matrix") {
      roiHeaderLabel.textContent = "ROI_PART_DETECTOR";
      engineBadge.textContent = "LENS-HUD";
    } else if (state.layout === "editorial") {
      roiHeaderLabel.textContent = "INTERACTIVE LENS CANVAS";
      engineBadge.textContent = "ARCHIVE";
    } else {
      roiHeaderLabel.textContent = "INTERACTIVE LENS CANVAS";
      engineBadge.textContent = "CV / VECTOR";
    }

    renderRoiBox();
  }

  function updateSoundButton() {
    soundToggleBtn.classList.toggle("is-muted", !clickAudio.enabled);
    soundToggleBtn.setAttribute("aria-pressed", clickAudio.enabled ? "true" : "false");
  }

  themeToggleBtn.addEventListener("click", () => applyTheme(state.theme === "dark" ? "light" : "dark"));
  soundToggleBtn.addEventListener("click", () => {
    const next = !clickAudio.enabled;
    clickAudio.setEnabled(next);
    updateSoundButton();
    if (next) clickAudio.play("toggle");
    showToast(next ? "Click sound enabled" : "Click sound muted");
  });
  document.querySelectorAll(".layout-tab").forEach((btn) => {
    btn.addEventListener("click", () => applyLayout(btn.dataset.layoutTarget));
  });

  // ------------------------------------------------------------------------
  // 5. Interactive Google-Lens Canvas (Hotspots + Drag/Resize + Draw-New ROI)
  // ------------------------------------------------------------------------
  function clampRoi(roi) {
    const w = Math.max(0.1, Math.min(1.0, Number(roi.w) || 0.7));
    const h = Math.max(0.1, Math.min(1.0, Number(roi.h) || 0.7));
    const x = Math.max(0.0, Math.min(1.0 - w, Number(roi.x) || 0));
    const y = Math.max(0.0, Math.min(1.0 - h, Number(roi.y) || 0));
    return { x, y, w, h };
  }

  function renderRoiBox() {
    const { x, y, w, h } = state.roi;
    roiBox.style.left = `${(x * 100).toFixed(2)}%`;
    roiBox.style.top = `${(y * 100).toFixed(2)}%`;
    roiBox.style.width = `${(w * 100).toFixed(2)}%`;
    roiBox.style.height = `${(h * 100).toFixed(2)}%`;

    const px = Math.round(x * 100);
    const py = Math.round(y * 100);
    const pw = Math.round(w * 100);
    const ph = Math.round(h * 100);

    roiBadge.textContent =
      state.layout === "matrix" ? `ROI [${px},${py} ${pw}×${ph}]` : `Part Focus · ${pw}% × ${ph}%`;
    roiBadge.style.top = y < 0.1 ? "6px" : "-26px";
  }

  function renderDetectedParts() {
    lensHotspotsLayer.innerHTML = "";
    detectedPartsPills.innerHTML = "";

    const parts = state.parts || [];
    if (parts.length === 0) {
      detectedPartsBar.hidden = true;
      return;
    }

    detectedPartsBar.hidden = false;
    parts.forEach((part) => {
      // 1. Pulsing Google-Lens Hotspot Dot on Canvas
      const dot = document.createElement("button");
      dot.type = "button";
      dot.className = "lens-hotspot" + (state.activePartId === part.id ? " is-active" : "");
      dot.style.left = `${(part.cx * 100).toFixed(2)}%`;
      dot.style.top = `${(part.cy * 100).toFixed(2)}%`;
      dot.setAttribute("aria-label", `Inspect detected part: ${part.label}`);
      dot.innerHTML = `
        <span class="lens-hotspot-ring"></span>
        <span class="lens-hotspot-core"></span>
        <span class="lens-hotspot-tip">${escHtml(part.label)} · ${Math.round(part.confidence || 0)}%</span>
      `;
      dot.addEventListener("click", (e) => {
        e.stopPropagation();
        focusOnPart(part);
      });
      lensHotspotsLayer.appendChild(dot);

      // 2. One-Tap Part Pill below Canvas (great for mobile thumbs)
      const pill = document.createElement("button");
      pill.type = "button";
      pill.className = "part-pill" + (state.activePartId === part.id ? " is-active" : "");
      pill.innerHTML = `<span class="part-pill-num">${part.index}</span><span>${escHtml(part.label)}</span>`;
      pill.addEventListener("click", () => focusOnPart(part));
      detectedPartsPills.appendChild(pill);
    });
  }

  function focusOnPart(part) {
    state.activePartId = part.id;
    state.roi = clampRoi({ ...part.roi });
    renderRoiBox();
    renderDetectedParts();
    showToast(`Focusing on "${part.label}"…`);
    runLensSearch({ detectParts: false });
  }

  // Drag/resize existing ROI box OR draw a brand-new ROI box anywhere on stage
  let dragMode = null;
  let dragStart = null;

  roiBox.addEventListener("pointerdown", (e) => {
    const handle = e.target.closest(".roi-handle");
    dragMode = handle ? handle.dataset.handle : "move";
    const rect = roiStage.getBoundingClientRect();
    dragStart = {
      clientX: e.clientX,
      clientY: e.clientY,
      stageW: rect.width,
      stageH: rect.height,
      roi: { ...state.roi },
    };
    roiBox.setPointerCapture(e.pointerId);
    e.stopPropagation();
    e.preventDefault();
  });

  roiBox.addEventListener("pointermove", (e) => {
    if (!dragMode || !dragStart || dragMode === "draw") return;
    const dx = (e.clientX - dragStart.clientX) / dragStart.stageW;
    const dy = (e.clientY - dragStart.clientY) / dragStart.stageH;
    const r = { ...dragStart.roi };

    if (dragMode === "move") {
      r.x += dx;
      r.y += dy;
    } else {
      if (dragMode.includes("e")) r.w += dx;
      if (dragMode.includes("s")) r.h += dy;
      if (dragMode.includes("w")) {
        const nextX = Math.max(0, Math.min(r.x + r.w - 0.1, r.x + dx));
        r.w = r.w - (nextX - r.x);
        r.x = nextX;
      }
      if (dragMode.includes("n")) {
        const nextY = Math.max(0, Math.min(r.y + r.h - 0.1, r.y + dy));
        r.h = r.h - (nextY - r.y);
        r.y = nextY;
      }
    }

    state.activePartId = null;
    state.roi = clampRoi(r);
    renderRoiBox();
  });

  // Draw a brand-new custom ROI box when dragging on empty canvas area
  roiStage.addEventListener("pointerdown", (e) => {
    if (e.target.closest(".roi-box") || e.target.closest(".lens-hotspot")) return;
    const rect = roiStage.getBoundingClientRect();
    const startX = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const startY = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    dragMode = "draw";
    dragStart = { startX, startY, rect };
    roiStage.setPointerCapture(e.pointerId);
    e.preventDefault();
  });

  roiStage.addEventListener("pointermove", (e) => {
    if (dragMode !== "draw" || !dragStart) return;
    const curX = Math.max(0, Math.min(1, (e.clientX - dragStart.rect.left) / dragStart.rect.width));
    const curY = Math.max(0, Math.min(1, (e.clientY - dragStart.rect.top) / dragStart.rect.height));
    const x = Math.min(dragStart.startX, curX);
    const y = Math.min(dragStart.startY, curY);
    const w = Math.max(0.1, Math.abs(curX - dragStart.startX));
    const h = Math.max(0.1, Math.abs(curY - dragStart.startY));
    state.activePartId = null;
    state.roi = clampRoi({ x, y, w, h });
    renderRoiBox();
  });

  const endDrag = () => {
    const wasDraw = dragMode === "draw";
    dragMode = null;
    dragStart = null;
    if (wasDraw) {
      renderDetectedParts();
      runLensSearch({ detectParts: false });
    }
  };
  roiBox.addEventListener("pointerup", endDrag);
  roiBox.addEventListener("pointercancel", endDrag);
  roiStage.addEventListener("pointerup", endDrag);
  roiStage.addEventListener("pointercancel", endDrag);

  fullImageBtn.addEventListener("click", () => {
    state.activePartId = null;
    state.roi = { x: 0, y: 0, w: 1, h: 1 };
    renderRoiBox();
    renderDetectedParts();
    runLensSearch({ detectParts: false });
  });

  resetRoiBtn.addEventListener("click", () => {
    state.activePartId = state.parts[0]?.id || null;
    state.roi = clampRoi({ ...state.querySource.defaultRoi });
    renderRoiBox();
    renderDetectedParts();
    runLensSearch({ detectParts: false });
  });

  reindexCropBtn.addEventListener("click", () => runLensSearch({ detectParts: false }));

  // ------------------------------------------------------------------------
  // 6. Universal Rendering: History, Probes, Summary, Possibilities & 6 Tabs
  // ------------------------------------------------------------------------
  function addRecentScan(entry) {
    state.recentScans = [entry, ...state.recentScans.filter((s) => s.id !== entry.id)].slice(0, 6);
    renderRecentScans();
  }

  function renderRecentScans() {
    if (!state.recentScans.length) {
      historyWrap.hidden = true;
      return;
    }
    historyWrap.hidden = false;
    recentScansList.innerHTML = "";
    state.recentScans.forEach((scan) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "probe-chip" + (state.querySource.imageUrl === scan.imageBase64 ? " is-active" : "");
      btn.innerHTML = `
        <img class="probe-thumb" src="${scan.imageBase64}" alt="${escHtml(scan.title)}">
        <span>${escHtml(scan.title.slice(0, 18))}</span>
      `;
      btn.addEventListener("click", () => {
        state.querySource = {
          type: "base64",
          probeId: null,
          imageBase64: scan.imageBase64,
          imageUrl: scan.imageBase64,
          brand: scan.brand,
          title: scan.title,
          defaultRoi: scan.roi,
        };
        state.roi = clampRoi({ ...scan.roi });
        queryImage.src = scan.imageBase64;
        queryBrand.textContent = scan.brand;
        queryTitle.textContent = scan.title;
        saveIndexBar.hidden = false;
        renderRoiBox();
        renderRecentScans();
        renderSampleProbes();
        runLensSearch({ detectParts: true });
      });
      recentScansList.appendChild(btn);
    });
  }

  function renderSampleProbes() {
    sampleProbesEl.innerHTML = "";
    state.sampleProbes.forEach((probe) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "probe-chip";
      if (state.querySource.type === "probe" && state.querySource.probeId === probe.id) {
        btn.classList.add("is-active");
      }
      btn.dataset.clickSound = "tap";
      btn.innerHTML = `
        <img class="probe-thumb" src="${probe.image_url}" alt="${escHtml(probe.probe_label || probe.title)}">
        <span>${escHtml(probe.probe_label || probe.title)}</span>
      `;
      btn.addEventListener("click", () => selectCatalogProbe(probe));
      sampleProbesEl.appendChild(btn);
    });
  }

  function renderSummaryHeader() {
    domainPill.textContent = (state.domain?.label || "Universal Visual Lens").toUpperCase();

    if (state.detection?.detected_color) {
      detectedColorPill.hidden = false;
      detectedColorPill.textContent = `Tone: ${state.detection.detected_color}`;
    } else {
      detectedColorPill.hidden = true;
    }

    // Clickable Ranked AI Possibilities
    const preds = state.predictions || [];
    if (preds.length > 0) {
      possibilitiesBar.hidden = false;
      possibilitiesList.innerHTML = "";
      preds.forEach((p, idx) => {
        const chip = document.createElement("button");
        chip.type = "button";
        const isCurrent =
          state.activePossibility
            ? state.activePossibility.toLowerCase() === p.label.toLowerCase()
            : idx === 0;
        chip.className = "possibility-chip" + (isCurrent ? " is-active" : "");
        chip.innerHTML = `<span>${escHtml(p.label)}</span><span class="possibility-conf">${p.confidence}%</span>`;
        chip.title = `Explore "${p.label}" across Knowledge, Web & Shopping`;
        chip.addEventListener("click", () => explorePossibility(p.label));
        possibilitiesList.appendChild(chip);
      });
    } else {
      possibilitiesBar.hidden = true;
    }

    // Instant Action Banners (QR codes & Extracted Text)
    instantActionsRow.innerHTML = "";
    const qrList = state.textIntel?.qr_codes || [];
    qrList.forEach((qr) => {
      const banner = document.createElement("div");
      banner.className = "instant-banner";
      banner.innerHTML = `
        <div class="instant-banner-copy">
          <span class="instant-banner-k">QR CODE DECODED</span>
          <span class="instant-banner-v">${escHtml(qr.data)}</span>
        </div>
        <div class="instant-banner-actions">
          ${qr.is_url ? `<a class="ai-action-link" href="${escHtml(qr.data)}" target="_blank" rel="noopener">Open Link ↗</a>` : ""}
          <button type="button" class="ai-action-btn" data-copy-qr="${escHtml(qr.data)}">Copy</button>
        </div>
      `;
      banner.querySelector("[data-copy-qr]").addEventListener("click", () => {
        copyToClipboard(qr.data, "QR payload copied");
      });
      instantActionsRow.appendChild(banner);
    });

    if ((state.textIntel?.word_count || 0) >= 3) {
      const preview = state.textIntel.raw_text.replace(/\s+/g, " ").slice(0, 110);
      const banner = document.createElement("div");
      banner.className = "instant-banner instant-banner--indigo";
      banner.innerHTML = `
        <div class="instant-banner-copy">
          <span class="instant-banner-k">READABLE TEXT DETECTED (${state.textIntel.word_count} WORDS)</span>
          <span class="instant-banner-v">"${escHtml(preview)}${state.textIntel.raw_text.length > 110 ? "…" : ""}"</span>
        </div>
        <div class="instant-banner-actions">
          <button type="button" class="ai-action-btn" id="quickCopyOcrBtn">Copy Text</button>
          ${state.textIntel.translate_url ? `<a class="ai-action-link" href="${escHtml(state.textIntel.translate_url)}" target="_blank" rel="noopener">Translate ↗</a>` : ""}
          <button type="button" class="ai-action-btn" id="quickViewOcrBtn">Open Text Tab</button>
        </div>
      `;
      banner.querySelector("#quickCopyOcrBtn").addEventListener("click", () => {
        copyToClipboard(state.textIntel.raw_text, "Extracted text copied");
      });
      banner.querySelector("#quickViewOcrBtn").addEventListener("click", () => {
        state.activeTab = "text";
        renderDiscoveryTabs();
        renderDiscoveryStage();
      });
      instantActionsRow.appendChild(banner);
    }

    instantActionsRow.hidden = instantActionsRow.children.length === 0;
  }

  function renderDiscoveryTabs() {
    discoveryTabsEl.innerHTML = "";
    const counts = {
      overview:
        (state.knowledge?.length || 0) +
        (state.webResults?.length || 0) +
        (state.shopping?.results?.length || 0),
      knowledge: state.knowledge?.length || 0,
      web: state.webResults?.length || 0,
      text: (state.textIntel?.word_count || 0) + (state.textIntel?.qr_codes?.length || 0),
      shopping: state.shopping?.results?.length || 0,
      dna: (state.parts?.length || 0) + (state.vectorResults?.length || 0),
    };

    DISCOVERY_TABS.forEach((tab) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "cat-pill" + (state.activeTab === tab.id ? " is-active" : "");
      const badge = tab.id === "text"
        ? (state.textIntel?.word_count ? ` (${state.textIntel.word_count}w)` : "")
        : (counts[tab.id] ? ` (${counts[tab.id]})` : "");
      btn.textContent = `${tab.label}${badge}`;
      btn.dataset.clickSound = "tap";
      btn.addEventListener("click", () => {
        state.activeTab = tab.id;
        renderDiscoveryTabs();
        renderDiscoveryStage();
      });
      discoveryTabsEl.appendChild(btn);
    });
  }

  function buildPortalsBlock() {
    const p = state.portalLinks || {};
    return `
      <div class="discovery-section">
        <div class="discovery-section-head">
          <h3 class="discovery-section-title">Deep Reverse-Search &amp; External Portals</h3>
        </div>
        <div class="portals-grid">
          <a class="portal-btn" href="${escHtml(p.google_search || "https://www.google.com")}" target="_blank" rel="noopener">Google Search ↗</a>
          <a class="portal-btn" href="${escHtml(p.google_images || "https://www.google.com/imghp")}" target="_blank" rel="noopener">Google Images ↗</a>
          <a class="portal-btn" href="${escHtml(p.google_lens || "https://lens.google.com/")}" target="_blank" rel="noopener">Google Lens ↗</a>
          <a class="portal-btn" href="${escHtml(p.wikipedia || "https://en.wikipedia.org")}" target="_blank" rel="noopener">Wikipedia ↗</a>
          <a class="portal-btn" href="${escHtml(p.youtube || "https://www.youtube.com")}" target="_blank" rel="noopener">YouTube ↗</a>
          <a class="portal-btn" href="${escHtml(p.bing_visual || "https://www.bing.com/visualsearch")}" target="_blank" rel="noopener">Bing Visual ↗</a>
          <a class="portal-btn" href="${escHtml(p.yandex_images || "https://yandex.com/images/")}" target="_blank" rel="noopener">Yandex Images ↗</a>
          <a class="portal-btn" href="${escHtml(p.amazon || "https://www.amazon.in")}" target="_blank" rel="noopener">Amazon ↗</a>
          <a class="portal-btn" href="${escHtml(p.flipkart || "https://www.flipkart.com")}" target="_blank" rel="noopener">Flipkart ↗</a>
          <a class="portal-btn" href="${escHtml(p.google_shopping || "https://www.google.com/search?tbm=shop")}" target="_blank" rel="noopener">Google Shopping ↗</a>
        </div>
      </div>
    `;
  }

  function buildKnowledgeHeroHtml(card) {
    if (!card) return "";
    const hasImg = Boolean(card.image_url);
    return `
      <article class="knowledge-hero ${hasImg ? "" : "knowledge-hero--no-img"}">
        ${hasImg ? `<img class="knowledge-hero-img" src="${escHtml(card.image_url)}" alt="${escHtml(card.title)}" loading="lazy">` : ""}
        <div class="knowledge-hero-body">
          <span class="knowledge-badge">WIKIPEDIA KNOWLEDGE GRAPH</span>
          <h3 class="knowledge-title">${escHtml(card.title)}</h3>
          ${card.description ? `<p class="knowledge-desc">${escHtml(card.description)}</p>` : ""}
          <p class="knowledge-extract">${escHtml(card.summary)}</p>
          <div class="knowledge-actions">
            <a class="ai-action-link" href="${escHtml(card.url)}" target="_blank" rel="noopener">Read Full Article ↗</a>
            <a class="portal-btn" href="${escHtml(state.portalLinks.youtube || "https://www.youtube.com")}" target="_blank" rel="noopener">Watch Videos ↗</a>
            <a class="portal-btn" href="${escHtml(state.portalLinks.google_images || "https://www.google.com/imghp")}" target="_blank" rel="noopener">Similar Images ↗</a>
          </div>
        </div>
      </article>
    `;
  }

  function buildShoppingCardsHtml(items) {
    if (!items || !items.length) return "";
    return `
      <div class="results-grid">
        ${items.map((item, idx) => {
          const srcClass =
            item.source === "Amazon"
              ? "badge-source-amazon"
              : item.source === "Flipkart"
              ? "badge-source-flipkart"
              : "badge-source-google";
          const media = item.image_url
            ? `<img class="card-img" src="${escHtml(item.image_url)}" alt="${escHtml(item.title)}" loading="lazy">`
            : `<div class="shop-card-placeholder">
                 <span class="shop-placeholder-badge">${escHtml(item.source.toUpperCase())}</span>
                 <p class="shop-placeholder-snip">${escHtml(item.snippet || item.title)}</p>
               </div>`;
          return `
            <article class="result-card is-entering" style="--card-delay: ${Math.min(idx, 8) * 40}ms">
              <div class="card-media">
                ${media}
                <div class="card-badges-top">
                  <div class="badge-group-left">
                    <span class="badge-match ${srcClass}">${escHtml(item.source.toUpperCase())}</span>
                  </div>
                  ${item.rating ? `<span class="badge-l2">★ ${escHtml(item.rating)}</span>` : ""}
                </div>
                <a class="card-hover-cta card-link-cta" href="${escHtml(item.product_url)}" target="_blank" rel="noopener">
                  <span>View on ${escHtml(item.source)} ↗</span>
                </a>
              </div>
              <div class="card-body">
                <div class="card-meta-top">
                  <span class="card-brand">${escHtml(item.brand)}</span>
                  <span class="card-category">${escHtml(item.source)}</span>
                </div>
                <div class="card-title-row">
                  <h3 class="card-title">${escHtml(item.title)}</h3>
                  <span class="card-price">${escHtml(item.price)}</span>
                </div>
                <div class="card-footer">
                  <span class="card-cos">${item.rating ? `Rating ${escHtml(item.rating)}/5` : escHtml(item.brand)}</span>
                  <a class="card-probe-btn card-link-cta" href="${escHtml(item.product_url)}" target="_blank" rel="noopener">Open ↗</a>
                </div>
              </div>
            </article>
          `;
        }).join("")}
      </div>
    `;
  }

  function buildWebCardsHtml(items) {
    if (!items || !items.length) return "";
    return `
      <div class="web-list">
        ${items.map((w) => `
          <a class="web-card" href="${escHtml(w.url)}" target="_blank" rel="noopener">
            <div class="web-card-meta">
              <span>${escHtml(w.domain)}</span>
              <span class="web-kind-pill">${escHtml(w.kind || "Web")}</span>
            </div>
            <h4 class="web-card-title">${escHtml(w.title)}</h4>
            <p class="web-card-snip">${escHtml(w.snippet)}</p>
          </a>
        `).join("")}
      </div>
    `;
  }

  function renderDiscoveryStage() {
    discoveryStage.innerHTML = "";
    const tab = state.activeTab;

    // 1. UNIFIED OVERVIEW ("All Possibilities")
    if (tab === "overview") {
      let html = "";
      const primaryWiki = state.knowledge?.[0];
      const relatedWiki = (state.knowledge || []).slice(1, 3);
      const topWeb = (state.webResults || []).slice(0, 4);
      const topShop = (state.shopping?.results || []).slice(0, 6);

      if (primaryWiki) {
        html += `
          <div class="discovery-section">
            <div class="discovery-section-head">
              <h3 class="discovery-section-title">About This Visual Subject</h3>
              <button type="button" class="section-more-btn" data-jump-tab="knowledge">All Knowledge (${state.knowledge.length}) →</button>
            </div>
            ${buildKnowledgeHeroHtml(primaryWiki)}
          </div>
        `;
      }

      if (topWeb.length) {
        html += `
          <div class="discovery-section">
            <div class="discovery-section-head">
              <h3 class="discovery-section-title">Web References, Guides &amp; Context</h3>
              <button type="button" class="section-more-btn" data-jump-tab="web">All Web (${state.webResults.length}) →</button>
            </div>
            ${buildWebCardsHtml(topWeb)}
          </div>
        `;
      }

      if (topShop.length) {
        html += `
          <div class="discovery-section">
            <div class="discovery-section-head">
              <h3 class="discovery-section-title">Related Products &amp; Listings</h3>
              <button type="button" class="section-more-btn" data-jump-tab="shopping">All Shopping (${state.shopping.results.length}) →</button>
            </div>
            ${buildShoppingCardsHtml(topShop)}
          </div>
        `;
      }

      if (relatedWiki.length) {
        html += `
          <div class="discovery-section">
            <div class="discovery-section-head">
              <h3 class="discovery-section-title">Other Related Possibilities</h3>
            </div>
            <div class="knowledge-grid">
              ${relatedWiki.map((k) => `
                <a class="knowledge-mini" href="${escHtml(k.url)}" target="_blank" rel="noopener">
                  ${k.image_url ? `<img class="knowledge-mini-img" src="${escHtml(k.image_url)}" alt="${escHtml(k.title)}" loading="lazy">` : ""}
                  <div>
                    <h4 class="knowledge-mini-title">${escHtml(k.title)}</h4>
                    <p class="knowledge-mini-text">${escHtml(k.summary)}</p>
                  </div>
                </a>
              `).join("")}
            </div>
          </div>
        `;
      }

      html += buildPortalsBlock();
      discoveryStage.innerHTML = html;

      discoveryStage.querySelectorAll("[data-jump-tab]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.activeTab = btn.dataset.jumpTab;
          renderDiscoveryTabs();
          renderDiscoveryStage();
        });
      });
      return;
    }

    // 2. ABOUT & KNOWLEDGE TAB
    if (tab === "knowledge") {
      if (!state.knowledge?.length) {
        discoveryStage.innerHTML = `
          <div class="panel-card" style="text-align:center; padding:32px;">
            <p style="margin:0 0 12px; color:var(--text-secondary);">No encyclopedia article matched this exact phrasing — try clicking another AI possibility above or editing the search bar.</p>
          </div>
          ${buildPortalsBlock()}
        `;
        return;
      }

      const [first, ...rest] = state.knowledge;
      discoveryStage.innerHTML = `
        <div class="discovery-section">
          <div class="discovery-section-head">
            <h3 class="discovery-section-title">Primary Knowledge Match</h3>
          </div>
          ${buildKnowledgeHeroHtml(first)}
        </div>
        ${rest.length ? `
          <div class="discovery-section">
            <div class="discovery-section-head">
              <h3 class="discovery-section-title">Related Encyclopedia Possibilities</h3>
            </div>
            <div class="knowledge-grid">
              ${rest.map((k) => `
                <a class="knowledge-mini" href="${escHtml(k.url)}" target="_blank" rel="noopener">
                  ${k.image_url ? `<img class="knowledge-mini-img" src="${escHtml(k.image_url)}" alt="${escHtml(k.title)}" loading="lazy">` : ""}
                  <div>
                    <h4 class="knowledge-mini-title">${escHtml(k.title)}</h4>
                    <p class="knowledge-mini-text">${escHtml(k.summary)}</p>
                  </div>
                </a>
              `).join("")}
            </div>
          </div>
        ` : ""}
        ${buildPortalsBlock()}
      `;
      return;
    }

    // 3. WEB & VISUAL TAB
    if (tab === "web") {
      discoveryStage.innerHTML = `
        <div class="discovery-section">
          <div class="discovery-section-head">
            <h3 class="discovery-section-title">Live Web Discoveries (${state.webResults.length})</h3>
          </div>
          ${state.webResults.length ? buildWebCardsHtml(state.webResults) : `<div class="panel-card" style="padding:24px; color:var(--text-secondary);">No direct web listings returned — use the reverse-search portals below.</div>`}
        </div>
        ${buildPortalsBlock()}
      `;
      return;
    }

    // 4. TEXT, TRANSLATE & QR TAB
    if (tab === "text") {
      const ti = state.textIntel || {};
      const qrList = ti.qr_codes || [];
      const hasText = Boolean(ti.raw_text && ti.raw_text.trim());

      discoveryStage.innerHTML = `
        <div class="ocr-panel">
          <div class="discovery-section-head">
            <h3 class="discovery-section-title">Optical Character Recognition (OCR) &amp; Translation</h3>
            <span class="results-count-label">${ti.word_count || 0} words · ${ti.char_count || 0} chars</span>
          </div>

          <div class="ocr-full-text">${hasText ? escHtml(ti.raw_text) : "No readable text detected inside the selected crop. Try drawing a box directly around text or selecting 'Whole Image'."}</div>

          <div class="ocr-action-bar">
            ${hasText ? `<button type="button" class="primary-cta" id="copyFullOcrBtn">Copy Extracted Text</button>` : ""}
            ${ti.translate_url ? `<a class="portal-btn" href="${escHtml(ti.translate_url)}" target="_blank" rel="noopener">Translate in Google Translate ↗</a>` : ""}
            ${ti.search_text_url ? `<a class="portal-btn" href="${escHtml(ti.search_text_url)}" target="_blank" rel="noopener">Search Extracted Text ↗</a>` : ""}
          </div>

          ${(ti.urls?.length || ti.emails?.length || ti.phones?.length) ? `
            <div class="discovery-section">
              <h4 class="discovery-section-title">Detected Links &amp; Contacts</h4>
              <div class="portals-grid">
                ${(ti.urls || []).map((u) => `<a class="portal-btn" href="${escHtml(u)}" target="_blank" rel="noopener">URL: ${escHtml(u.slice(0, 42))} ↗</a>`).join("")}
                ${(ti.emails || []).map((em) => `<a class="portal-btn" href="mailto:${escHtml(em)}">Email: ${escHtml(em)}</a>`).join("")}
                ${(ti.phones || []).map((ph) => `<a class="portal-btn" href="tel:${escHtml(ph)}">Call: ${escHtml(ph)}</a>`).join("")}
              </div>
            </div>
          ` : ""}

          ${qrList.length ? `
            <div class="discovery-section">
              <h4 class="discovery-section-title">Decoded QR Codes (${qrList.length})</h4>
              ${qrList.map((qr) => `
                <div class="instant-banner">
                  <div class="instant-banner-copy">
                    <span class="instant-banner-k">QR PAYLOAD</span>
                    <span class="instant-banner-v">${escHtml(qr.data)}</span>
                  </div>
                  <div class="instant-banner-actions">
                    ${qr.is_url ? `<a class="ai-action-link" href="${escHtml(qr.data)}" target="_blank" rel="noopener">Open ↗</a>` : ""}
                    <button type="button" class="ai-action-btn" data-copy-payload="${escHtml(qr.data)}">Copy</button>
                  </div>
                </div>
              `).join("")}
            </div>
          ` : ""}
        </div>
      `;

      const copyFullBtn = discoveryStage.querySelector("#copyFullOcrBtn");
      if (copyFullBtn) {
        copyFullBtn.addEventListener("click", () => copyToClipboard(ti.raw_text, "Full OCR text copied"));
      }
      discoveryStage.querySelectorAll("[data-copy-payload]").forEach((btn) => {
        btn.addEventListener("click", () => copyToClipboard(btn.dataset.copyPayload, "QR payload copied"));
      });
      return;
    }

    // 5. SHOPPING TAB
    if (tab === "shopping") {
      const items = state.shopping?.results || [];
      discoveryStage.innerHTML = `
        <div class="discovery-section">
          <div class="discovery-section-head">
            <h3 class="discovery-section-title">Live Shopping Matches (${items.length})</h3>
            <div class="portal-launchers">
              <a class="portal-btn" href="${escHtml(state.portalLinks.amazon || "https://www.amazon.in")}" target="_blank" rel="noopener">Amazon ↗</a>
              <a class="portal-btn" href="${escHtml(state.portalLinks.flipkart || "https://www.flipkart.com")}" target="_blank" rel="noopener">Flipkart ↗</a>
              <a class="portal-btn" href="${escHtml(state.portalLinks.google_shopping || "https://www.google.com/search?tbm=shop")}" target="_blank" rel="noopener">Google Shopping ↗</a>
            </div>
          </div>
          ${items.length ? buildShoppingCardsHtml(items) : `<div class="panel-card" style="padding:28px; text-align:center; color:var(--text-secondary);">No direct store listings returned for this subject. Try editing the search bar or use the direct shopping portals above.</div>`}
        </div>
      `;
      return;
    }

    // 6. VISUAL DNA, PARTS & LOCAL VECTOR INDEX TAB
    if (tab === "dna") {
      const dna = state.visualDna || {};
      const exif = dna.exif || {};
      const palette = dna.palette || [];
      const vectors = (state.vectorResults || []).slice(0, 6);

      discoveryStage.innerHTML = `
        <div class="dna-grid">
          <div class="dna-card">
            <h3 class="discovery-section-title">Dominant Color Palette (Click to Copy)</h3>
            <div class="dna-palette-grid">
              ${palette.map((c) => `
                <button type="button" class="dna-swatch-btn" data-hex="${escHtml(c.hex)}">
                  <span class="dna-swatch-chip" style="background:${escHtml(c.hex)}"></span>
                  <span>${escHtml(c.hex.toUpperCase())} · ${c.percentage}%</span>
                </button>
              `).join("") || `<span class="results-count-label">Palette unavailable</span>`}
            </div>
          </div>

          <div class="dna-card">
            <h3 class="discovery-section-title">Optical Quality &amp; EXIF Camera DNA</h3>
            <div class="dna-kv-list">
              <div class="metric-chip">
                <span class="metric-k">RESOLUTION</span>
                <span class="metric-v">${exif.width || "--"} × ${exif.height || "--"}</span>
              </div>
              <div class="metric-chip">
                <span class="metric-k">SHARPNESS</span>
                <span class="metric-v">${dna.sharpness ? `${dna.sharpness.status} (${dna.sharpness.score})` : "--"}</span>
              </div>
              <div class="metric-chip">
                <span class="metric-k">EXPOSURE</span>
                <span class="metric-v">${dna.brightness ? `${dna.brightness.status} (${dna.brightness.value})` : "--"}</span>
              </div>
              <div class="metric-chip">
                <span class="metric-k">QUALITY / FACES</span>
                <span class="metric-v">${dna.quality_score ?? "--"}/100 · ${dna.face_count ?? 0} face(s)</span>
              </div>
              ${exif.camera ? `
                <div class="metric-chip">
                  <span class="metric-k">CAMERA</span>
                  <span class="metric-v">${escHtml(exif.camera)}</span>
                </div>
              ` : ""}
              ${exif.datetime ? `
                <div class="metric-chip">
                  <span class="metric-k">CAPTURED</span>
                  <span class="metric-v">${escHtml(exif.datetime)}</span>
                </div>
              ` : ""}
            </div>
          </div>
        </div>

        <div class="discovery-section">
          <div class="discovery-section-head">
            <h3 class="discovery-section-title">Local Neural Vector Index Similarity (${state.lastStats.model})</h3>
          </div>
          <div class="results-grid" id="vectorMiniGrid"></div>
        </div>
      `;

      discoveryStage.querySelectorAll("[data-hex]").forEach((btn) => {
        btn.addEventListener("click", () => copyToClipboard(btn.dataset.hex, `Copied ${btn.dataset.hex}`));
      });

      const vecGrid = discoveryStage.querySelector("#vectorMiniGrid");
      vectors.forEach((item, idx) => {
        const card = document.createElement("article");
        card.className = "result-card is-entering";
        card.style.setProperty("--card-delay", `${idx * 40}ms`);
        card.innerHTML = `
          <div class="card-media">
            <img class="card-img" src="${escHtml(item.image_url)}" alt="${escHtml(item.title)}" loading="lazy">
            <div class="card-badges-top">
              <div class="badge-group-left">
                <span class="badge-match">${item.match_percent}% MATCH</span>
                ${item.is_top_hit ? `<span class="badge-top">TOP HIT</span>` : ""}
              </div>
              <span class="badge-l2">L2: ${item.l2_distance.toFixed(3)}</span>
            </div>
            <button type="button" class="card-hover-cta" data-click-sound="primary">Inspect This Item</button>
          </div>
          <div class="card-body">
            <div class="card-meta-top">
              <span class="card-brand">${escHtml(item.brand)}</span>
              <span class="card-category">${escHtml(item.category)}</span>
            </div>
            <div class="card-title-row">
              <h3 class="card-title">${escHtml(item.title)}</h3>
            </div>
            <div class="card-footer">
              <span class="card-cos">cos(θ): ${item.cosine_similarity.toFixed(4)}</span>
              <button type="button" class="card-probe-btn" data-click-sound="tap">Probe ↗</button>
            </div>
          </div>
        `;
        const promote = () => selectCatalogProbe(item);
        card.querySelector(".card-hover-cta").addEventListener("click", promote);
        card.querySelector(".card-probe-btn").addEventListener("click", promote);
        vecGrid.appendChild(card);
      });
    }
  }

  function setLoading(isLoading, message = "Scanning visual features & possibilities…") {
    stageLoaderText.textContent = message;
    stageLoader.hidden = !isLoading;
  }

  // ------------------------------------------------------------------------
  // 7. Universal Lens API Orchestration
  // ------------------------------------------------------------------------
  function applyUniversalResponse(data, preserveParts = false) {
    if (data.domain) state.domain = data.domain;
    if (data.detection) state.detection = data.detection;
    if (data.predictions) state.predictions = data.predictions;
    if (!preserveParts && Array.isArray(data.parts)) {
      state.parts = data.parts;
      state.activePartId = data.parts[0]?.id || null;
    }
    if (data.knowledge) state.knowledge = data.knowledge;
    if (data.web_results) state.webResults = data.web_results;
    if (data.shopping) state.shopping = data.shopping;
    if (data.portal_links) state.portalLinks = data.portal_links;
    if (data.text_intel) state.textIntel = data.text_intel;
    if (data.visual_dna) state.visualDna = data.visual_dna;
    if (data.vector_results) state.vectorResults = data.vector_results;

    if (data.detection?.query) {
      lensQueryInput.value = data.detection.query;
    } else if (data.shopping?.query) {
      lensQueryInput.value = data.shopping.query;
    }

    state.lastStats = {
      latency_ms: data.latency_ms ?? state.lastStats.latency_ms,
      vector_count: data.vector_count ?? state.lastStats.vector_count,
      model: data.model || state.lastStats.model,
    };

    const totalFindings =
      (state.knowledge?.length || 0) +
      (state.webResults?.length || 0) +
      (state.shopping?.results?.length || 0);
    telemetryText.textContent = `${state.lastStats.latency_ms}ms · ${totalFindings} findings`;
    resultsCountLabel.textContent = `${totalFindings} possibilities · ${state.parts.length || 1} part(s)`;

    renderDetectedParts();
    renderSummaryHeader();
    renderDiscoveryTabs();
    renderDiscoveryStage();
  }

  function selectCatalogProbe(item) {
    state.activePossibility = "";
    state.activeTab = "overview";
    state.querySource = {
      type: "probe",
      probeId: item.id,
      imageBase64: null,
      imageUrl: item.image_url,
      brand: item.brand,
      title: item.title,
      defaultRoi: item.default_roi || { x: 0.14, y: 0.2, w: 0.72, h: 0.6 },
    };
    state.roi = clampRoi({ ...state.querySource.defaultRoi });

    queryImage.src = item.image_url;
    queryBrand.textContent = item.brand;
    queryTitle.textContent = item.title;
    saveIndexBar.hidden = true;
    renderRoiBox();
    renderSampleProbes();
    renderRecentScans();
    runLensSearch({ detectParts: true });
  }

  async function runLensSearch({ customQuery = "", detectParts = true } = {}) {
    setLoading(true, customQuery ? `Exploring "${customQuery}"…` : "Detecting parts, knowledge, OCR & matches…");
    try {
      const payload = { roi: state.roi, detect_parts: detectParts };
      if (customQuery) payload.custom_query = customQuery;

      if (state.querySource.type === "probe" && state.querySource.probeId) {
        payload.probe_id = state.querySource.probeId;
      } else if (state.querySource.imageBase64) {
        payload.image_base64 = state.querySource.imageBase64;
        payload.brand = state.querySource.brand;
        payload.title = state.querySource.title;
      } else if (!customQuery) {
        return;
      }

      const resp = await fetch("/api/lens_search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok || data.status !== "success") {
        throw new Error(data.message || "Visual analysis failed");
      }

      applyUniversalResponse(data, !detectParts);
    } catch (err) {
      showToast(err.message || "Search error");
    } finally {
      setLoading(false);
    }
  }

  async function explorePossibility(label) {
    state.activePossibility = label;
    lensQueryInput.value = label;
    setLoading(true, `Exploring possibility: "${label}"…`);
    try {
      const resp = await fetch("/api/lens_search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          custom_query: label,
          domain_slug: state.domain?.slug || "general",
        }),
      });
      const data = await resp.json();
      if (!resp.ok || data.status !== "success") {
        throw new Error(data.message || "Could not explore possibility");
      }
      applyUniversalResponse(data, true);
      showToast(`Showing all possibilities for "${label}"`);
    } catch (err) {
      showToast(err.message || "Explore failed");
    } finally {
      setLoading(false);
    }
  }

  lensQueryForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const q = lensQueryInput.value.trim();
    if (!q) return;
    explorePossibility(q);
  });

  // ------------------------------------------------------------------------
  // 8. Universal Input Handlers: Upload, Mobile Camera, Live Webcam, Paste, Drag-Drop, URL
  // ------------------------------------------------------------------------
  async function handleFileUpload(file, sourceLabel = "UPLOADED PHOTO") {
    if (!file || !file.type.startsWith("image/")) {
      showToast("Please choose a valid image file (JPG, PNG, WebP, etc.).");
      return;
    }

    state.activePossibility = "";
    state.activeTab = "overview";
    setLoading(true, "Analyzing photo, parts, text & all possibilities…");
    try {
      const formData = new FormData();
      formData.append("file", file);

      const resp = await fetch("/api/lens_search", { method: "POST", body: formData });
      const data = await resp.json();
      if (!resp.ok || data.status !== "success") {
        throw new Error(data.message || "Upload analysis failed");
      }

      const roi = data.suggested_roi || { x: 0.08, y: 0.08, w: 0.84, h: 0.84 };
      const title = data.query_meta?.title || file.name || "Scanned Photo";
      state.querySource = {
        type: "base64",
        probeId: null,
        imageBase64: data.preview_image,
        imageUrl: data.preview_image,
        brand: sourceLabel,
        title,
        defaultRoi: roi,
      };
      state.roi = clampRoi({ ...roi });

      queryImage.src = data.preview_image;
      queryBrand.textContent = sourceLabel;
      queryTitle.textContent = data.detection?.detected_object || title;
      saveIndexBar.hidden = false;

      addRecentScan({
        id: `scan-${Date.now()}`,
        imageBase64: data.preview_image,
        brand: sourceLabel,
        title: data.detection?.detected_object || title,
        roi: state.roi,
      });

      renderRoiBox();
      renderSampleProbes();
      applyUniversalResponse(data, false);
      showToast(`Identified "${data.detection?.detected_object || title}" (${data.parts?.length || 1} part(s) detected)`);
    } catch (err) {
      showToast(err.message || "Could not analyze image");
    } finally {
      setLoading(false);
    }
  }

  heroUploadBtn.addEventListener("click", () => fileInput.click());
  uploadBtn.addEventListener("click", () => fileInput.click());

  fileInput.addEventListener("change", (e) => {
    if (e.target.files?.[0]) {
      handleFileUpload(e.target.files[0], "UPLOADED PHOTO");
      fileInput.value = "";
    }
  });

  mobileCameraInput.addEventListener("change", (e) => {
    if (e.target.files?.[0]) {
      handleFileUpload(e.target.files[0], "CAMERA CAPTURE");
      mobileCameraInput.value = "";
    }
  });

  // Live Camera Modal (Desktop Webcam + Mobile Rear Camera Compatibility)
  let activeCameraStream = null;
  let cameraFacingMode = "environment";

  function isMobileDevice() {
    return /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent);
  }

  async function openCameraModal() {
    // On mobile phones, native capture="environment" gives instant full-res autofocus camera
    if (isMobileDevice()) {
      mobileCameraInput.click();
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      mobileCameraInput.click();
      return;
    }

    cameraModal.hidden = false;
    await startCameraStream();
  }

  async function startCameraStream() {
    stopCameraStream();
    try {
      activeCameraStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: cameraFacingMode }, width: { ideal: 1280 }, height: { ideal: 960 } },
        audio: false,
      });
      cameraVideo.srcObject = activeCameraStream;
    } catch {
      closeCameraModal();
      showToast("Camera permission unavailable — opening file picker instead");
      mobileCameraInput.click();
    }
  }

  function stopCameraStream() {
    if (activeCameraStream) {
      activeCameraStream.getTracks().forEach((t) => t.stop());
      activeCameraStream = null;
    }
    cameraVideo.srcObject = null;
  }

  function closeCameraModal() {
    stopCameraStream();
    cameraModal.hidden = true;
  }

  cameraCaptureBtn.addEventListener("click", openCameraModal);
  closeCameraBtn.addEventListener("click", closeCameraModal);
  cameraModalBackdrop.addEventListener("click", closeCameraModal);

  switchCameraBtn.addEventListener("click", () => {
    cameraFacingMode = cameraFacingMode === "environment" ? "user" : "environment";
    startCameraStream();
  });

  captureFrameBtn.addEventListener("click", () => {
    if (!cameraVideo.videoWidth) return;
    cameraCanvas.width = cameraVideo.videoWidth;
    cameraCanvas.height = cameraVideo.videoHeight;
    const ctx = cameraCanvas.getContext("2d");
    ctx.drawImage(cameraVideo, 0, 0);
    cameraCanvas.toBlob((blob) => {
      closeCameraModal();
      if (blob) {
        const file = new File([blob], `camera-capture-${Date.now()}.jpg`, { type: "image/jpeg" });
        handleFileUpload(file, "CAMERA CAPTURE");
      }
    }, "image/jpeg", 0.92);
  });

  // Clipboard Paste (Ctrl+V / Cmd+V anywhere + Paste button)
  window.addEventListener("paste", (e) => {
    if (document.activeElement?.tagName === "INPUT" || document.activeElement?.tagName === "TEXTAREA") {
      // Only intercept if clipboard actually contains an image file
      const hasImage = Array.from(e.clipboardData?.items || []).some((it) => it.type.startsWith("image/"));
      if (!hasImage) return;
    }
    const items = Array.from(e.clipboardData?.items || []);
    const imgItem = items.find((it) => it.type.startsWith("image/"));
    if (imgItem) {
      const file = imgItem.getAsFile();
      if (file) {
        e.preventDefault();
        handleFileUpload(file, "CLIPBOARD PASTE");
      }
    }
  });

  pasteClipboardBtn.addEventListener("click", async () => {
    if (navigator.clipboard?.read) {
      try {
        const clipItems = await navigator.clipboard.read();
        for (const item of clipItems) {
          const imgType = item.types.find((t) => t.startsWith("image/"));
          if (imgType) {
            const blob = await item.getType(imgType);
            const file = new File([blob], `pasted-${Date.now()}.png`, { type: imgType });
            handleFileUpload(file, "CLIPBOARD PASTE");
            return;
          }
        }
        showToast("No image in clipboard — copy any image or screenshot and press Ctrl/Cmd + V");
      } catch {
        showToast("Press Ctrl+V (Windows) or Cmd+V (Mac) anywhere to paste an image");
      }
    } else {
      showToast("Press Ctrl+V / Cmd+V anywhere to paste an image");
    }
  });

  // Full-Window Drag & Drop Support
  let dragDepth = 0;
  window.addEventListener("dragenter", (e) => {
    if (!Array.from(e.dataTransfer?.types || []).includes("Files")) return;
    e.preventDefault();
    dragDepth += 1;
    globalDropCurtain.hidden = false;
  });

  window.addEventListener("dragover", (e) => {
    if (!Array.from(e.dataTransfer?.types || []).includes("Files")) return;
    e.preventDefault();
  });

  window.addEventListener("dragleave", (e) => {
    if (!Array.from(e.dataTransfer?.types || []).includes("Files")) return;
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) globalDropCurtain.hidden = true;
  });

  window.addEventListener("drop", (e) => {
    if (!e.dataTransfer?.files?.length) return;
    e.preventDefault();
    dragDepth = 0;
    globalDropCurtain.hidden = true;
    const file = e.dataTransfer.files[0];
    if (file) handleFileUpload(file, "DROPPED IMAGE");
  });

  // Remote Image URL Fetch
  urlFetchForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const url = imageUrlInput.value.trim();
    if (!url) return;

    state.activePossibility = "";
    state.activeTab = "overview";
    setLoading(true, "Fetching & analyzing remote image…");
    try {
      const resp = await fetch("/api/lens_search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image_url: url, detect_parts: true }),
      });
      const data = await resp.json();
      if (!resp.ok || data.status !== "success") {
        throw new Error(data.message || "Could not fetch image URL");
      }

      const roi = data.suggested_roi || { x: 0.08, y: 0.08, w: 0.84, h: 0.84 };
      const title = data.detection?.detected_object || data.query_meta?.title || "Fetched Image";
      state.querySource = {
        type: "base64",
        probeId: null,
        imageBase64: data.preview_image,
        imageUrl: data.preview_image,
        brand: "REMOTE URL",
        title,
        defaultRoi: roi,
      };
      state.roi = clampRoi({ ...roi });

      queryImage.src = data.preview_image;
      queryBrand.textContent = "REMOTE URL";
      queryTitle.textContent = title;
      saveIndexBar.hidden = false;

      addRecentScan({
        id: `scan-${Date.now()}`,
        imageBase64: data.preview_image,
        brand: "REMOTE URL",
        title,
        roi: state.roi,
      });

      renderRoiBox();
      renderSampleProbes();
      applyUniversalResponse(data, false);
      imageUrlInput.value = "";
      showToast(`Analyzed remote image: "${title}"`);
    } catch (err) {
      showToast(err.message || "URL fetch failed");
    } finally {
      setLoading(false);
    }
  });

  // Save uploaded image to local vector index
  addToCatalogBtn.addEventListener("click", async () => {
    if (!state.querySource.imageBase64) return;
    try {
      const resp = await fetch("/api/catalog/add", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image_base64: state.querySource.imageBase64,
          brand: state.querySource.brand || "CUSTOM SCAN",
          title: state.detection?.detected_object || state.querySource.title || "Uploaded Photo",
          category: "Objects",
          price: 0,
        }),
      });
      const data = await resp.json();
      if (!resp.ok || data.status !== "success") {
        throw new Error(data.message || "Could not index photo");
      }
      state.catalog.push(data.item);
      showToast(`Saved "${data.item.title}" to Vector Index (${data.vector_count} vectors)`);
    } catch (err) {
      showToast(err.message || "Index error");
    }
  });

  // ------------------------------------------------------------------------
  // 9. Bootstrap Application
  // ------------------------------------------------------------------------
  async function init() {
    playIntroSequence();
    applyTheme(state.theme);
    updateSoundButton();
    applyLayout(state.layout);
    renderDiscoveryTabs();

    try {
      const resp = await fetch("/api/catalog");
      const data = await resp.json();
      if (!resp.ok || data.status !== "success") {
        throw new Error("Could not load SearchLens catalog");
      }

      state.catalog = data.items || [];
      state.sampleProbes = data.sample_probes || [];
      if (data.stats) {
        state.lastStats.vector_count = data.stats.vector_count;
        state.lastStats.model = data.stats.model || "MobileNetV2-ONNX";
      }

      renderSampleProbes();

      const firstProbe = state.sampleProbes[0] || state.catalog[0];
      if (firstProbe) {
        selectCatalogProbe(firstProbe);
      }
    } catch (err) {
      showToast(err.message || "Initialization error");
    }
  }

  init();
})();
