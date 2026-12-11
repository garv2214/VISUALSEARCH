/* ==========================================================================
   VisualSearch — Google Lens Shopping + Vector Embedding Controller
   - Tactile Web Audio API Click Sound Engine (enabled by default)
   - Built-in Light (Clean White & Faded Yellow) / Dark Mode Switcher
   - 3 Aesthetic Layout Modes (Clean Studio, Neural Matrix, Editorial Studio)
   - Interactive Draggable & Resizable ROI Bounding Box Cropper
   - Live Amazon, Flipkart & Google Shopping Search + ResNet-50 Vector Index
   ========================================================================== */

(() => {
  "use strict";

  // ------------------------------------------------------------------------
  // 1. Minimalist Tactile Click Sound Synthesizer (Web Audio API)
  // ------------------------------------------------------------------------
  class ClickSoundEngine {
    constructor() {
      this.ctx = null;
      this.enabled = localStorage.getItem("vs_sound") !== "off";
    }

    _ensureContext() {
      if (!this.ctx) {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        if (AudioCtx) {
          this.ctx = new AudioCtx();
        }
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
        gain.gain.setValueAtTime(0.085, now);
        gain.gain.exponentialRampToValueAtTime(0.0008, now + 0.042);
      } else if (variant === "toggle") {
        osc.type = "sine";
        osc.frequency.setValueAtTime(920, now);
        osc.frequency.exponentialRampToValueAtTime(420, now + 0.032);
        filter.frequency.setValueAtTime(1700, now);
        gain.gain.setValueAtTime(0.07, now);
        gain.gain.exponentialRampToValueAtTime(0.0008, now + 0.035);
      } else if (variant === "tap") {
        osc.type = "triangle";
        osc.frequency.setValueAtTime(640, now);
        osc.frequency.exponentialRampToValueAtTime(210, now + 0.028);
        filter.frequency.setValueAtTime(1250, now);
        gain.gain.setValueAtTime(0.065, now);
        gain.gain.exponentialRampToValueAtTime(0.0008, now + 0.03);
      } else {
        osc.type = "triangle";
        osc.frequency.setValueAtTime(840, now);
        osc.frequency.exponentialRampToValueAtTime(260, now + 0.024);
        filter.frequency.setValueAtTime(1500, now);
        gain.gain.setValueAtTime(0.055, now);
        gain.gain.exponentialRampToValueAtTime(0.0008, now + 0.026);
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
      "button, a, select, input[type='checkbox'], .probe-chip, .cat-pill, .result-card, .roi-handle, .roi-box"
    );
    if (!target) return;
    const variant = target.dataset.clickSound || (target.classList.contains("primary-cta") ? "primary" : "soft");
    clickAudio.play(variant);
  });

  // ------------------------------------------------------------------------
  // 2. Application State
  // ------------------------------------------------------------------------
  const SOURCE_TABS = [
    { id: "all", label: "All Shopping" },
    { id: "Amazon", label: "Amazon" },
    { id: "Flipkart", label: "Flipkart" },
    { id: "Google", label: "Google" },
    { id: "vector", label: "Vector Index" },
  ];

  const state = {
    theme: localStorage.getItem("vs_theme") || "light",
    layout: localStorage.getItem("vs_layout") || "studio",
    catalog: [],
    sampleProbes: [],
    activeTab: "all", // 'all' | 'Amazon' | 'Flipkart' | 'Google' | 'vector'
    shoppingResults: [],
    shoppingCounts: { all: 0, amazon: 0, flipkart: 0, google: 0 },
    vectorResults: [],
    portalLinks: {
      amazon: "https://www.amazon.in",
      flipkart: "https://www.flipkart.com",
      google_shopping: "https://www.google.com/search?tbm=shop",
      google_images: "https://www.google.com/search?tbm=isch",
      google_lens: "https://lens.google.com/",
    },
    querySource: {
      type: "probe", // 'probe' | 'base64'
      probeId: null,
      imageBase64: null,
      imageUrl: "",
      brand: "KINETIC LABS",
      title: "AeroRunner Knit V2",
      defaultRoi: { x: 0.14, y: 0.22, w: 0.72, h: 0.56 },
    },
    roi: { x: 0.14, y: 0.22, w: 0.72, h: 0.56 },
    lastStats: { latency_ms: 0, vector_count: 21, model: "ResNet-50" },
  };

  // DOM References
  const htmlEl = document.documentElement;
  const themeToggleBtn = document.getElementById("themeToggleBtn");
  const themeLabel = document.getElementById("themeLabel");
  const soundToggleBtn = document.getElementById("soundToggleBtn");
  const engineBadge = document.getElementById("engineBadge");
  const telemetryText = document.getElementById("telemetryText");
  const heroEyebrow = document.getElementById("heroEyebrow");
  const heroTitle = document.getElementById("heroTitle");
  const roiHeaderLabel = document.getElementById("roiHeaderLabel");

  const sampleProbesEl = document.getElementById("sampleProbes");
  const categoryPillsEl = document.getElementById("categoryPills");
  const resultsCountLabel = document.getElementById("resultsCountLabel");
  const resultsGrid = document.getElementById("resultsGrid");

  const lensQueryForm = document.getElementById("lensQueryForm");
  const lensQueryInput = document.getElementById("lensQueryInput");
  const portalAmazon = document.getElementById("portalAmazon");
  const portalFlipkart = document.getElementById("portalFlipkart");
  const portalGoogleShop = document.getElementById("portalGoogleShop");
  const portalGoogleLens = document.getElementById("portalGoogleLens");

  const roiStage = document.getElementById("roiStage");
  const queryImage = document.getElementById("queryImage");
  const roiBox = document.getElementById("roiBox");
  const roiBadge = document.getElementById("roiBadge");
  const stageLoader = document.getElementById("stageLoader");
  const queryBrand = document.getElementById("queryBrand");
  const queryTitle = document.getElementById("queryTitle");
  const aiTagsRow = document.getElementById("aiTagsRow");
  const aiTagsList = document.getElementById("aiTagsList");
  const webSearchLink = document.getElementById("webSearchLink");
  const addToCatalogBtn = document.getElementById("addToCatalogBtn");

  const resetRoiBtn = document.getElementById("resetRoiBtn");
  const reindexCropBtn = document.getElementById("reindexCropBtn");
  const uploadBtn = document.getElementById("uploadBtn");
  const fileInput = document.getElementById("fileInput");
  const urlFetchForm = document.getElementById("urlFetchForm");
  const imageUrlInput = document.getElementById("imageUrlInput");

  const inspectorToggleBtn = document.getElementById("inspectorToggleBtn");
  const inspectorBody = document.getElementById("inspectorBody");
  const runCvInspectBtn = document.getElementById("runCvInspectBtn");
  const inspectorStatus = document.getElementById("inspectorStatus");
  const inspectorMetrics = document.getElementById("inspectorMetrics");
  const cvSharpness = document.getElementById("cvSharpness");
  const cvBrightness = document.getElementById("cvBrightness");
  const cvQuality = document.getElementById("cvQuality");
  const cvPalette = document.getElementById("cvPalette");
  const cvOcrText = document.getElementById("cvOcrText");
  const toastHost = document.getElementById("toastHost");

  // ------------------------------------------------------------------------
  // 3. Theme & Layout Mode Controllers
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

  function applyTheme(theme) {
    state.theme = theme === "dark" ? "dark" : "light";
    htmlEl.setAttribute("data-theme", state.theme);
    localStorage.setItem("vs_theme", state.theme);
    themeToggleBtn.setAttribute("aria-pressed", state.theme === "dark" ? "true" : "false");
    themeLabel.textContent = state.theme === "dark" ? "Light" : "Dark";
  }

  function applyLayout(layout) {
    const valid = ["studio", "matrix", "editorial"];
    state.layout = valid.includes(layout) ? layout : "studio";
    htmlEl.setAttribute("data-layout", state.layout);
    localStorage.setItem("vs_layout", state.layout);

    document.querySelectorAll(".layout-tab").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.layoutTarget === state.layout);
    });

    if (state.layout === "matrix") {
      heroEyebrow.textContent = `VISUAL LENS TELEMETRY // AMAZON · FLIPKART · GOOGLE`;
      heroTitle.textContent = "SEARCH BY VISUAL EMBEDDINGS";
      roiHeaderLabel.textContent = "ROI_BOUNDING_BOX_DETECTOR";
      engineBadge.textContent = "V2.4-LENS";
    } else if (state.layout === "editorial") {
      heroEyebrow.textContent = "VISUAL LENS DISCOVERY — AMAZON · FLIPKART · GOOGLE";
      heroTitle.textContent = "Visual Object Discovery";
      roiHeaderLabel.textContent = "ACTIVE QUERY REGION";
      engineBadge.textContent = "STUDIO";
    } else {
      heroEyebrow.textContent = `CLEAN STUDIO EDITION // AMAZON · FLIPKART · GOOGLE LENS`;
      heroTitle.textContent = "Search by Visual Embeddings";
      roiHeaderLabel.textContent = "ACTIVE QUERY REGION";
      engineBadge.textContent = "ENGINE";
    }

    renderRoiBox();
  }

  function updateSoundButton() {
    soundToggleBtn.classList.toggle("is-muted", !clickAudio.enabled);
    soundToggleBtn.setAttribute("aria-pressed", clickAudio.enabled ? "true" : "false");
  }

  themeToggleBtn.addEventListener("click", () => {
    applyTheme(state.theme === "dark" ? "light" : "dark");
  });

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
  // 4. Interactive ROI Crop Box (Drag & Resize)
  // ------------------------------------------------------------------------
  function clampRoi(roi) {
    let w = Math.max(0.14, Math.min(1.0, roi.w));
    let h = Math.max(0.14, Math.min(1.0, roi.h));
    let x = Math.max(0.0, Math.min(1.0 - w, roi.x));
    let y = Math.max(0.0, Math.min(1.0 - h, roi.y));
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
      state.layout === "matrix" ? `ROI [${px},${py} ${pw}×${ph}]` : `Object Crop · ${pw}% × ${ph}%`;
    roiBadge.style.top = y < 0.09 ? "6px" : "-26px";
  }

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
    e.preventDefault();
  });

  roiBox.addEventListener("pointermove", (e) => {
    if (!dragMode || !dragStart) return;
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
        const nextX = Math.max(0, Math.min(r.x + r.w - 0.14, r.x + dx));
        r.w = r.w - (nextX - r.x);
        r.x = nextX;
      }
      if (dragMode.includes("n")) {
        const nextY = Math.max(0, Math.min(r.y + r.h - 0.14, r.y + dy));
        r.h = r.h - (nextY - r.y);
        r.y = nextY;
      }
    }

    state.roi = clampRoi(r);
    renderRoiBox();
  });

  const endDrag = () => {
    dragMode = null;
    dragStart = null;
  };
  roiBox.addEventListener("pointerup", endDrag);
  roiBox.addEventListener("pointercancel", endDrag);

  resetRoiBtn.addEventListener("click", () => {
    state.roi = clampRoi({ ...state.querySource.defaultRoi });
    renderRoiBox();
    runLensSearch();
  });

  reindexCropBtn.addEventListener("click", () => {
    runLensSearch();
  });

  // ------------------------------------------------------------------------
  // 5. Rendering Sample Probes, Source Filter Tabs & Live Results
  // ------------------------------------------------------------------------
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
        <img class="probe-thumb" src="${probe.image_url}" alt="${probe.probe_label || probe.title}">
        <span>${probe.probe_label || probe.title}</span>
      `;
      btn.addEventListener("click", () => selectCatalogProbe(probe));
      sampleProbesEl.appendChild(btn);
    });
  }

  function renderSourceTabs() {
    categoryPillsEl.innerHTML = "";
    const counts = state.shoppingCounts;
    SOURCE_TABS.forEach((tab) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "cat-pill";
      if (state.activeTab === tab.id) btn.classList.add("is-active");

      let suffix = "";
      if (tab.id === "all" && counts.all) suffix = ` (${counts.all})`;
      else if (tab.id === "Amazon" && counts.amazon) suffix = ` (${counts.amazon})`;
      else if (tab.id === "Flipkart" && counts.flipkart) suffix = ` (${counts.flipkart})`;
      else if (tab.id === "Google" && counts.google) suffix = ` (${counts.google})`;
      else if (tab.id === "vector" && state.vectorResults.length) suffix = ` (${state.vectorResults.length})`;

      btn.textContent = `${tab.label}${suffix}`;
      btn.dataset.clickSound = "tap";
      btn.addEventListener("click", () => {
        state.activeTab = tab.id;
        renderSourceTabs();
        renderActiveResults();
      });
      categoryPillsEl.appendChild(btn);
    });
  }

  function updatePortalLinks(links) {
    if (!links) return;
    state.portalLinks = links;
    portalAmazon.href = links.amazon || "https://www.amazon.in";
    portalFlipkart.href = links.flipkart || "https://www.flipkart.com";
    portalGoogleShop.href = links.google_shopping || "https://www.google.com/search?tbm=shop";
    portalGoogleLens.href = links.google_lens || "https://lens.google.com/";
  }

  function renderActiveResults() {
    if (state.activeTab === "vector") {
      renderVectorCards(state.vectorResults);
      return;
    }

    const filtered =
      state.activeTab === "all"
        ? state.shoppingResults
        : state.shoppingResults.filter((item) => item.source === state.activeTab);

    resultsCountLabel.textContent = `${filtered.length} live matches · "${lensQueryInput.value || "query"}"`;
    renderShoppingCards(filtered);
  }

  function renderShoppingCards(items) {
    resultsGrid.innerHTML = "";

    if (!items || items.length === 0) {
      resultsGrid.innerHTML = `
        <div class="panel-card" style="grid-column: 1 / -1; text-align: center; padding: 36px;">
          <p style="margin: 0 0 12px; color: var(--text-secondary);">No direct cards returned for this tab right now.</p>
          <div style="display:flex; gap:8px; justify-content:center; flex-wrap:wrap;">
            <a class="portal-btn" href="${state.portalLinks.amazon}" target="_blank" rel="noopener">Open on Amazon ↗</a>
            <a class="portal-btn" href="${state.portalLinks.flipkart}" target="_blank" rel="noopener">Open on Flipkart ↗</a>
            <a class="portal-btn" href="${state.portalLinks.google_shopping}" target="_blank" rel="noopener">Open on Google Shopping ↗</a>
          </div>
        </div>
      `;
      return;
    }

    items.forEach((item) => {
      const card = document.createElement("article");
      card.className = "result-card";
      const srcClass =
        item.source === "Amazon"
          ? "badge-source-amazon"
          : item.source === "Flipkart"
          ? "badge-source-flipkart"
          : "badge-source-google";

      const mediaHtml = item.image_url
        ? `<img class="card-img" src="${item.image_url}" alt="${item.title}" loading="lazy">`
        : `<div class="shop-card-placeholder">
             <span class="shop-placeholder-badge">${item.source.toUpperCase()}</span>
             <p class="shop-placeholder-snip">${item.snippet || item.title}</p>
           </div>`;

      card.innerHTML = `
        <div class="card-media">
          ${mediaHtml}
          <div class="card-badges-top">
            <div class="badge-group-left">
              <span class="badge-match ${srcClass}">${item.source.toUpperCase()}</span>
            </div>
            ${item.rating ? `<span class="badge-l2">★ ${item.rating}</span>` : ""}
          </div>
          <a class="card-hover-cta card-link-cta" href="${item.product_url}" target="_blank" rel="noopener" data-click-sound="primary">
            <span>View on ${item.source} ↗</span>
          </a>
        </div>
        <div class="card-body">
          <div class="card-meta-top">
            <span class="card-brand">${item.brand}</span>
            <span class="card-category">${item.source}</span>
          </div>
          <div class="card-title-row">
            <h3 class="card-title">${item.title}</h3>
            <span class="card-price">${item.price}</span>
          </div>
          <div class="card-footer">
            <span class="card-cos">${item.rating ? `Rating ${item.rating}/5` : item.brand}</span>
            <a class="card-probe-btn card-link-cta" href="${item.product_url}" target="_blank" rel="noopener" data-click-sound="tap">Open ↗</a>
          </div>
        </div>
      `;
      resultsGrid.appendChild(card);
    });
  }

  function renderVectorCards(results) {
    resultsGrid.innerHTML = "";
    resultsCountLabel.textContent = `${results.length} local vector matches`;

    if (!results || results.length === 0) {
      resultsGrid.innerHTML = `
        <div class="panel-card" style="grid-column: 1 / -1; text-align: center; padding: 36px;">
          <p style="margin: 0; color: var(--text-secondary);">No local vector matches found.</p>
        </div>
      `;
      return;
    }

    results.forEach((item) => {
      const card = document.createElement("article");
      card.className = "result-card";
      card.innerHTML = `
        <div class="card-media">
          <img class="card-img" src="${item.image_url}" alt="${item.title}" loading="lazy">
          <div class="card-badges-top">
            <div class="badge-group-left">
              <span class="badge-match">${item.match_percent}% MATCH</span>
              ${item.is_top_hit ? `<span class="badge-top">TOP HIT</span>` : ""}
            </div>
            <span class="badge-l2">L2: ${item.l2_distance.toFixed(4)}</span>
          </div>
          <button type="button" class="card-hover-cta" data-click-sound="primary">
            <span>Find Similar to This</span>
          </button>
        </div>
        <div class="card-body">
          <div class="card-meta-top">
            <span class="card-brand">${item.brand}</span>
            <span class="card-category">${item.category}</span>
          </div>
          <div class="card-title-row">
            <h3 class="card-title">${item.title}</h3>
            <span class="card-price">$${item.price.toLocaleString()}</span>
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
      resultsGrid.appendChild(card);
    });
  }

  function renderPredictions(predictions, detection) {
    if (!predictions || predictions.length === 0) {
      aiTagsRow.hidden = true;
      return;
    }
    aiTagsList.innerHTML = "";
    if (detection?.detected_color) {
      const cChip = document.createElement("span");
      cChip.className = "ai-tag";
      cChip.innerHTML = `Color: <strong>${detection.detected_color}</strong>`;
      aiTagsList.appendChild(cChip);
    }
    predictions.slice(0, 2).forEach((p) => {
      const chip = document.createElement("span");
      chip.className = "ai-tag";
      chip.innerHTML = `<strong>${p.label}</strong> ${p.confidence}%`;
      aiTagsList.appendChild(chip);
    });

    webSearchLink.href = state.portalLinks.google_images || "https://www.google.com/search?tbm=isch";
    addToCatalogBtn.hidden = state.querySource.type !== "base64";
    aiTagsRow.hidden = false;
  }

  function updateTelemetry(data) {
    state.lastStats = {
      latency_ms: data.latency_ms ?? state.lastStats.latency_ms,
      vector_count: data.vector_count ?? state.lastStats.vector_count,
      model: data.model || state.lastStats.model,
    };
    const totalLive = data.shopping?.counts?.all ?? state.shoppingResults.length;
    telemetryText.textContent = `${state.lastStats.latency_ms}ms · ${totalLive} live hits`;
  }

  function setLoading(isLoading) {
    stageLoader.hidden = !isLoading;
  }

  // ------------------------------------------------------------------------
  // 6. Google Lens Visual Shopping Search Integration
  // ------------------------------------------------------------------------
  function applyLensResponse(data) {
    if (data.shopping) {
      state.shoppingResults = data.shopping.results || [];
      state.shoppingCounts = data.shopping.counts || { all: 0, amazon: 0, flipkart: 0, google: 0 };
      lensQueryInput.value = data.shopping.query || "";
      updatePortalLinks(data.shopping.portal_links);
    }
    if (data.vector_results) {
      state.vectorResults = data.vector_results;
    }
    updateTelemetry(data);
    renderPredictions(data.predictions || [], data.detection);
    renderSourceTabs();
    renderActiveResults();
  }

  function selectCatalogProbe(item) {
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
    renderRoiBox();
    renderSampleProbes();
    runLensSearch();
  }

  async function runLensSearch(customQuery = "") {
    setLoading(true);
    try {
      const payload = { roi: state.roi };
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
        throw new Error(data.message || "Visual search failed");
      }

      applyLensResponse(data);
    } catch (err) {
      showToast(err.message || "Search error");
    } finally {
      setLoading(false);
    }
  }

  // Editable detected query bar submit
  lensQueryForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const q = lensQueryInput.value.trim();
    if (!q) return;
    runLensSearch(q);
  });

  // File Upload & Drag-and-Drop
  async function handleFileUpload(file) {
    if (!file || !file.type.startsWith("image/")) {
      showToast("Please select a valid image file.");
      return;
    }
    setLoading(true);
    try {
      const formData = new FormData();
      formData.append("file", file);

      const resp = await fetch("/api/lens_search", { method: "POST", body: formData });
      const data = await resp.json();
      if (!resp.ok || data.status !== "success") {
        throw new Error(data.message || "Upload search failed");
      }

      const roi = data.suggested_roi || { x: 0.08, y: 0.08, w: 0.84, h: 0.84 };
      state.querySource = {
        type: "base64",
        probeId: null,
        imageBase64: data.preview_image,
        imageUrl: data.preview_image,
        brand: data.query_meta?.brand || "UPLOADED PHOTO",
        title: data.query_meta?.title || file.name,
        defaultRoi: roi,
      };
      state.roi = clampRoi({ ...roi });

      queryImage.src = data.preview_image;
      queryBrand.textContent = state.querySource.brand;
      queryTitle.textContent = state.querySource.title;
      renderRoiBox();
      renderSampleProbes();
      applyLensResponse(data);
      showToast(`Found live Amazon, Flipkart & Google matches for "${data.shopping?.query || file.name}"`);
    } catch (err) {
      showToast(err.message || "Upload failed");
    } finally {
      setLoading(false);
    }
  }

  uploadBtn.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) {
      handleFileUpload(e.target.files[0]);
      fileInput.value = "";
    }
  });

  ["dragenter", "dragover"].forEach((ev) => {
    roiStage.addEventListener(ev, (e) => {
      e.preventDefault();
      roiStage.classList.add("is-dragover");
    });
  });
  ["dragleave", "drop"].forEach((ev) => {
    roiStage.addEventListener(ev, (e) => {
      e.preventDefault();
      roiStage.classList.remove("is-dragover");
    });
  });
  roiStage.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) handleFileUpload(file);
  });

  // Remote Image URL Fetch
  urlFetchForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const url = imageUrlInput.value.trim();
    if (!url) return;

    setLoading(true);
    try {
      const resp = await fetch("/api/lens_search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image_url: url }),
      });
      const data = await resp.json();
      if (!resp.ok || data.status !== "success") {
        throw new Error(data.message || "Could not fetch URL");
      }

      const roi = data.suggested_roi || { x: 0.08, y: 0.08, w: 0.84, h: 0.84 };
      state.querySource = {
        type: "base64",
        probeId: null,
        imageBase64: data.preview_image,
        imageUrl: data.preview_image,
        brand: data.query_meta?.brand || "REMOTE URL PHOTO",
        title: data.query_meta?.title || "Fetched Image",
        defaultRoi: roi,
      };
      state.roi = clampRoi({ ...roi });

      queryImage.src = data.preview_image;
      queryBrand.textContent = state.querySource.brand;
      queryTitle.textContent = state.querySource.title;
      renderRoiBox();
      renderSampleProbes();
      applyLensResponse(data);
      imageUrlInput.value = "";
      showToast(`Found live matches for "${data.shopping?.query || "remote image"}"`);
    } catch (err) {
      showToast(err.message || "URL fetch failed");
    } finally {
      setLoading(false);
    }
  });

  // Save uploaded photo to local vector index
  addToCatalogBtn.addEventListener("click", async () => {
    if (!state.querySource.imageBase64) return;
    try {
      const resp = await fetch("/api/catalog/add", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image_base64: state.querySource.imageBase64,
          brand: state.querySource.brand || "CUSTOM UPLOAD",
          title: state.querySource.title || "Uploaded Photo",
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
  // 7. Collapsible CV & OCR Quality Inspector
  // ------------------------------------------------------------------------
  inspectorToggleBtn.addEventListener("click", () => {
    const expanded = inspectorToggleBtn.getAttribute("aria-expanded") === "true";
    inspectorToggleBtn.setAttribute("aria-expanded", String(!expanded));
    inspectorBody.hidden = expanded;
  });

  runCvInspectBtn.addEventListener("click", async () => {
    inspectorStatus.textContent = "Analyzing active ROI…";
    try {
      const payload = { roi: state.roi };
      if (state.querySource.type === "probe" && state.querySource.probeId) {
        payload.probe_id = state.querySource.probeId;
      } else if (state.querySource.imageBase64) {
        payload.image = state.querySource.imageBase64;
      }

      const resp = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const res = await resp.json();
      if (!resp.ok || res.status !== "success") {
        throw new Error(res.message || "CV analysis failed");
      }

      const d = res.data;
      cvSharpness.textContent = `${d.quality.blur_status} (${d.quality.laplacian_variance})`;
      cvBrightness.textContent = `${d.quality.brightness_status} (${d.quality.brightness})`;
      cvQuality.textContent = `${d.quality.quality_score}/100`;

      cvPalette.innerHTML = "";
      (d.dominant_colors || []).forEach((c) => {
        const pill = document.createElement("span");
        pill.className = "swatch-pill";
        pill.innerHTML = `<span class="swatch-dot" style="background:${c.hex}"></span>${c.hex} (${c.percentage}%)`;
        cvPalette.appendChild(pill);
      });

      cvOcrText.textContent = d.ocr?.text ? d.ocr.text : "No readable text detected in selected ROI.";
      inspectorMetrics.hidden = false;
      inspectorStatus.textContent = `Updated ${res.timestamp}`;
    } catch (err) {
      inspectorStatus.textContent = err.message || "Analysis error";
    }
  });

  // ------------------------------------------------------------------------
  // 8. Bootstrap Application
  // ------------------------------------------------------------------------
  async function init() {
    applyTheme(state.theme);
    updateSoundButton();
    applyLayout(state.layout);
    renderSourceTabs();

    try {
      const resp = await fetch("/api/catalog");
      const data = await resp.json();
      if (!resp.ok || data.status !== "success") {
        throw new Error("Could not load VisualSearch catalog");
      }

      state.catalog = data.items || [];
      state.sampleProbes = data.sample_probes || [];
      if (data.stats) {
        state.lastStats.vector_count = data.stats.vector_count;
        state.lastStats.model = data.stats.model || "ResNet-50";
        applyLayout(state.layout);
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
