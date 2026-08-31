/**
 * VISUAL SEARCH - Interactive Cyber Terminal Dashboard
 * Handles Live Webcam, Drag & Drop, OpenCV/Tesseract Analysis, 
 * Dominant Color Palette, Object Detection, Google Lens and Keyboard Navigation.
 */

document.addEventListener('DOMContentLoaded', () => {
  // ==========================================
  // 1. DOM SELECTORS
  // ==========================================
  
  // Command Navigation
  const commandCards = Array.from(document.querySelectorAll('.command-card'));
  const hudActiveCmdText = document.getElementById('hudActiveCmdText');
  const engineStatusTag = document.getElementById('engineStatusTag');
  
  // File Input & Dropzone
  const fileInput = document.getElementById('fileInput');
  const triggerBrowseBtn = document.getElementById('triggerBrowseBtn');
  const dropzoneArea = document.getElementById('dropzoneArea');
  const dropzoneView = document.getElementById('dropzoneView');
  
  // Camera View
  const cameraView = document.getElementById('cameraView');
  const webcamVideo = document.getElementById('webcamVideo');
  const captureCanvas = document.getElementById('captureCanvas');
  const snapPhotoBtn = document.getElementById('snapPhotoBtn');
  const closeCameraBtn = document.getElementById('closeCameraBtn');
  
  // Results View & Tabs
  const resultsView = document.getElementById('resultsView');
  const resultTabs = Array.from(document.querySelectorAll('.res-tab'));
  const tabPanes = Array.from(document.querySelectorAll('.tab-pane'));
  const newSearchBtn = document.getElementById('newSearchBtn');
  
  // OCR Tab Elements
  const ocrTextDisplay = document.getElementById('ocrTextDisplay');
  const ocrWordCount = document.getElementById('ocrWordCount');
  const ocrConfidence = document.getElementById('ocrConfidence');
  const copyOcrBtn = document.getElementById('copyOcrBtn');
  
  // Visual & Color Metrics Elements
  const sharpnessVal = document.getElementById('sharpnessVal');
  const blurStatus = document.getElementById('blurStatus');
  const brightnessVal = document.getElementById('brightnessVal');
  const brightnessStatus = document.getElementById('brightnessStatus');
  const contrastVal = document.getElementById('contrastVal');
  const qualityScoreVal = document.getElementById('qualityScoreVal');
  const paletteSwatches = document.getElementById('paletteSwatches');
  
  // Object Detection Elements
  const annotatedImagePreview = document.getElementById('annotatedImagePreview');
  const objectsList = document.getElementById('objectsList');
  
  // Lens Links
  const googleLensLink = document.getElementById('googleLensLink');
  const googleSearchLink = document.getElementById('googleSearchLink');
  const bingVisualLink = document.getElementById('bingVisualLink');
  
  // Terminal Log Console
  const logConsole = document.getElementById('logConsole');
  const clearLogsBtn = document.getElementById('clearLogsBtn');
  
  // Auth & Profile
  const authModal = document.getElementById('authModal');
  const headerAuthBtn = document.getElementById('headerAuthBtn');
  const pfpBtn = document.getElementById('pfpBtn');
  const closeAuthModal = document.getElementById('closeAuthModal');
  const authLoginBtn = document.getElementById('authLoginBtn');
  const authSignupBtn = document.getElementById('authSignupBtn');
  const authUsernameInput = document.getElementById('authUsername');
  const operatorBadge = document.getElementById('operatorBadge');
  const operatorName = document.getElementById('operatorName');
  const pfpAvatar = document.getElementById('pfpAvatar');
  const authBtnText = document.getElementById('authBtnText');

  // ==========================================
  // 2. APPLICATION STATE
  // ==========================================
  let activeCommandIndex = 0;
  let webcamStream = null;
  let isAnalyzing = false;
  let latestAnalysisData = null;
  let currentUser = null;

  const COMMAND_NAMES = ['upload', 'camera', 'ocr', 'analyze', 'lens'];

  // ==========================================
  // 3. TERMINAL LOGGER
  // ==========================================
  function log(message, type = 'info') {
    if (!logConsole) return;
    
    const now = new Date();
    const timeStr = `[${String(now.getHours()).padStart(2, '0')}:${String(now.getMinutes()).padStart(2, '0')}:${String(now.getSeconds()).padStart(2, '0')}]`;
    
    const logLine = document.createElement('div');
    logLine.className = 'log-line';
    
    let typeClass = 'log-info';
    if (type === 'success') typeClass = 'log-success';
    else if (type === 'warn') typeClass = 'log-warn';
    else if (type === 'error') typeClass = 'log-error';
    else if (type === 'sys') typeClass = 'log-sys';
    
    logLine.innerHTML = `<span class="log-time">${timeStr}</span> <span class="${typeClass}">${escapeHtml(message)}</span>`;
    
    logConsole.appendChild(logLine);
    
    // Prune excessive logs if exceeding 150 items
    while (logConsole.children.length > 150) {
      logConsole.removeChild(logConsole.firstChild);
    }
    
    // Smooth scroll to bottom
    logConsole.scrollTop = logConsole.scrollHeight;
  }

  function escapeHtml(text) {
    if (typeof text !== 'string') text = String(text);
    return text
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#039;');
  }

  if (clearLogsBtn) {
    clearLogsBtn.addEventListener('click', () => {
      logConsole.innerHTML = '';
      log('Console cleared. Terminal ready.', 'sys');
    });
  }

  // ==========================================
  // 4. SYSTEM INITIALIZATION & DIAGNOSTICS
  // ==========================================
  async function initSystemDiagnostics() {
    log('Booting Visual Search Kernel 2.0...', 'sys');
    try {
      const resp = await fetch('/api/system_info');
      if (resp.ok) {
        const sys = await resp.json();
        log(`Host: ${sys.os} (${sys.architecture})`, 'info');
        log(`Python Kernel: v${sys.python_version} | OpenCV: v${sys.opencv_version}`, 'info');
        log(`OCR Engine: Tesseract v${sys.tesseract_version}`, 'success');
        if (sys.tesseract_path && sys.tesseract_path !== 'Not Found') {
          log(`Tesseract Path: ${sys.tesseract_path}`, 'info');
        }
      }
    } catch (e) {
      log(`Diagnostic warning: Unable to poll system info (${e.message})`, 'warn');
    }

    // Check Auth Status
    try {
      const authResp = await fetch('/api/auth/status');
      if (authResp.ok) {
        const authData = await authResp.json();
        if (authData.logged_in && authData.user) {
          setOperatorProfile(authData.user.username);
        }
      }
    } catch (e) {
      // Offline mode
    }

    log('Command Center is active. Use [1-5], Arrow Keys or Click.', 'success');
  }

  // ==========================================
  // 5. VIEWPORT SWITCHING CONTROLLER
  // ==========================================
  function showView(viewName) {
    // Hide all viewports
    dropzoneView.classList.add('hidden');
    cameraView.classList.add('hidden');
    resultsView.classList.add('hidden');

    if (viewName === 'camera') {
      cameraView.classList.remove('hidden');
    } else if (viewName === 'results') {
      resultsView.classList.remove('hidden');
    } else {
      // Default: Dropzone / Upload
      dropzoneView.classList.remove('hidden');
    }
  }

  // ==========================================
  // 6. COMMAND EXECUTION & NAVIGATION
  // ==========================================
  function selectCommand(index, execute = false) {
    if (index < 0 || index >= commandCards.length) return;
    
    activeCommandIndex = index;
    
    commandCards.forEach((card, i) => {
      if (i === activeCommandIndex) {
        card.classList.add('active');
        card.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      } else {
        card.classList.remove('active');
      }
    });

    const cmdKey = COMMAND_NAMES[activeCommandIndex];
    if (hudActiveCmdText) {
      hudActiveCmdText.textContent = cmdKey;
    }

    if (execute) {
      executeCommand(cmdKey);
    }
  }

  function executeCommand(cmd) {
    log(`Executing command: [${cmd.toUpperCase()}]`, 'info');
    
    switch (cmd) {
      case 'upload':
        stopWebcamStream();
        showView('dropzone');
        if (fileInput) fileInput.click();
        break;

      case 'camera':
        startWebcamStream();
        break;

      case 'ocr':
        if (latestAnalysisData) {
          showView('results');
          switchResultTab('tabOcr');
          log(`Viewing extracted OCR text (${latestAnalysisData.ocr.word_count} words).`, 'success');
        } else {
          log('No image loaded. Please upload an image or take a snapshot first.', 'warn');
          showView('dropzone');
          if (fileInput) fileInput.click();
        }
        break;

      case 'analyze':
        if (latestAnalysisData) {
          showView('results');
          switchResultTab('tabVisual');
          log('Viewing visual quality metrics & dominant color clusters.', 'success');
        } else {
          log('No image loaded. Please upload an image or take a snapshot first.', 'warn');
          showView('dropzone');
          if (fileInput) fileInput.click();
        }
        break;

      case 'lens':
        if (latestAnalysisData) {
          showView('results');
          switchResultTab('tabLens');
          log('Opening Google Lens visual knowledge search pane.', 'success');
        } else {
          log('No image loaded. Redirecting to Google Lens Search portal...', 'info');
          window.open('https://lens.google.com/', '_blank');
        }
        break;
    }
  }

  // Add click events to Command cards
  commandCards.forEach((card, index) => {
    card.addEventListener('click', () => {
      selectCommand(index, true);
    });
  });

  // ==========================================
  // 7. KEYBOARD SHORTCUTS & NAVIGATION
  // ==========================================
  window.addEventListener('keydown', (e) => {
    // If typing in input / textarea, do not trigger shortcuts
    if (['INPUT', 'TEXTAREA'].includes(document.activeElement.tagName)) {
      if (e.key === 'Escape') {
        closeAuthModalDialog();
      }
      return;
    }

    // Number keys 1-5
    if (['1', '2', '3', '4', '5'].includes(e.key)) {
      const idx = parseInt(e.key, 10) - 1;
      selectCommand(idx, true);
      e.preventDefault();
      return;
    }

    // Arrow Up / Down
    if (e.key === 'ArrowUp') {
      const newIdx = (activeCommandIndex - 1 + commandCards.length) % commandCards.length;
      selectCommand(newIdx, false);
      e.preventDefault();
      return;
    }

    if (e.key === 'ArrowDown') {
      const newIdx = (activeCommandIndex + 1) % commandCards.length;
      selectCommand(newIdx, false);
      e.preventDefault();
      return;
    }

    // Enter to execute current command
    if (e.key === 'Enter') {
      const cmdKey = COMMAND_NAMES[activeCommandIndex];
      executeCommand(cmdKey);
      e.preventDefault();
      return;
    }

    // Spacebar to capture photo when camera view is active
    if (e.key === ' ' && !cameraView.classList.contains('hidden')) {
      snapPhoto();
      e.preventDefault();
      return;
    }

    // Escape to close camera or modal
    if (e.key === 'Escape') {
      if (!cameraView.classList.contains('hidden')) {
        stopWebcamStream();
        showView('dropzone');
        log('Live camera feed closed.', 'info');
      }
      closeAuthModalDialog();
    }
  });

  // ==========================================
  // 8. FILE UPLOAD & DRAG-AND-DROP
  // ==========================================
  if (triggerBrowseBtn && fileInput) {
    triggerBrowseBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      fileInput.click();
    });
  }

  if (dropzoneArea && fileInput) {
    dropzoneArea.addEventListener('click', () => {
      fileInput.click();
    });

    ['dragenter', 'dragover'].forEach(eventName => {
      dropzoneArea.addEventListener(eventName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropzoneArea.classList.add('dragover');
      });
    });

    ['dragleave', 'drop'].forEach(eventName => {
      dropzoneArea.addEventListener(eventName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropzoneArea.classList.remove('dragover');
      });
    });

    dropzoneArea.addEventListener('drop', (e) => {
      const dt = e.dataTransfer;
      const files = dt.files;
      if (files && files.length > 0) {
        handleFileUpload(files[0]);
      }
    });
  }

  if (fileInput) {
    fileInput.addEventListener('change', (e) => {
      if (fileInput.files && fileInput.files.length > 0) {
        handleFileUpload(fileInput.files[0]);
      }
    });
  }

  async function handleFileUpload(file) {
    if (!file.type.startsWith('image/')) {
      log(`Error: "${file.name}" is not a valid image file.`, 'error');
      return;
    }

    log(`File selected: ${file.name} (${(file.size / 1024).toFixed(1)} KB)`, 'info');
    log('Uploading to Vision Processing Kernel...', 'info');

    const formData = new FormData();
    formData.append('file', file);

    await sendImageForAnalysis(formData, true);
  }

  // ==========================================
  // 9. WEBCAM STREAM & SNAPSHOT CAPTURE
  // ==========================================
  async function startWebcamStream() {
    stopWebcamStream();
    showView('camera');
    log('Initializing video capture device (Webcam)...', 'info');

    try {
      const constraints = {
        video: {
          width: { ideal: 1280 },
          height: { ideal: 720 },
          facingMode: 'environment'
        },
        audio: false
      };

      webcamStream = await navigator.mediaDevices.getUserMedia(constraints);
      webcamVideo.srcObject = webcamStream;
      log('Live camera stream established. Press [SPACE] or Click button to snap.', 'success');
    } catch (err) {
      log(`Camera access failed: ${err.message}. Trying standard fallback...`, 'warn');
      try {
        webcamStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
        webcamVideo.srcObject = webcamStream;
        log('Fallback camera stream active.', 'success');
      } catch (fallbackErr) {
        log(`Unable to open camera: ${fallbackErr.message}. Check permissions.`, 'error');
        showView('dropzone');
      }
    }
  }

  function stopWebcamStream() {
    if (webcamStream) {
      webcamStream.getTracks().forEach(track => track.stop());
      webcamStream = null;
      if (webcamVideo) webcamVideo.srcObject = null;
    }
  }

  function snapPhoto() {
    if (!webcamVideo || !captureCanvas) return;
    
    const width = webcamVideo.videoWidth || 640;
    const height = webcamVideo.videoHeight || 480;

    captureCanvas.width = width;
    captureCanvas.height = height;

    const ctx = captureCanvas.getContext('2d');
    ctx.drawImage(webcamVideo, 0, 0, width, height);

    const base64Data = captureCanvas.toDataURL('image/jpeg', 0.92);
    log(`Frame captured: ${width}x${height}px. Analyzing...`, 'info');

    stopWebcamStream();

    sendImageForAnalysis({ image: base64Data }, false);
  }

  if (snapPhotoBtn) {
    snapPhotoBtn.addEventListener('click', snapPhoto);
  }

  if (closeCameraBtn) {
    closeCameraBtn.addEventListener('click', () => {
      stopWebcamStream();
      showView('dropzone');
      log('Camera session terminated.', 'info');
    });
  }

  // ==========================================
  // 10. BACKEND VISION PIPELINE INTEGRATION
  // ==========================================
  async function sendImageForAnalysis(payload, isFormData = false) {
    if (isAnalyzing) return;
    isAnalyzing = true;
    
    if (engineStatusTag) {
      engineStatusTag.textContent = 'ENGINE: PROCESSING...';
      engineStatusTag.style.color = 'var(--text-amber)';
    }

    const startTime = performance.now();
    log('Running OpenCV Laplacian variance & sharpness filter...', 'sys');
    log('Applying K-Means clustering for dominant palette...', 'sys');
    log('Executing Tesseract OCR engine...', 'sys');

    try {
      const options = {
        method: 'POST'
      };

      if (isFormData) {
        options.body = payload;
      } else {
        options.headers = { 'Content-Type': 'application/json' };
        options.body = JSON.stringify(payload);
      }

      const response = await fetch('/api/analyze', { ...options });
      const elapsed = Math.round(performance.now() - startTime);

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        throw new Error(errorData.message || `Server returned status ${response.status}`);
      }

      const result = await response.json();
      latestAnalysisData = result.data;

      log(`Vision analysis completed in ${elapsed}ms.`, 'success');
      log(`Detected: ${latestAnalysisData.objects.length} entities | OCR Confidence: ${latestAnalysisData.ocr.confidence}%`, 'info');

      renderAnalysisResults(latestAnalysisData);
      showView('results');

    } catch (err) {
      log(`Analysis Pipeline Error: ${err.message}`, 'error');
      showView('dropzone');
    } finally {
      isAnalyzing = false;
      if (engineStatusTag) {
        engineStatusTag.textContent = 'ENGINE: READY';
        engineStatusTag.style.color = 'var(--text-cyan)';
      }
      if (fileInput) fileInput.value = '';
    }
  }

  // ==========================================
  // 11. RESULTS HUD RENDERING
  // ==========================================
  function renderAnalysisResults(data) {
    if (!data) return;

    // 1. OCR Rendering
    const ocrText = data.ocr.text || '(No legible text detected in image)';
    ocrTextDisplay.textContent = ocrText;
    ocrWordCount.textContent = `${data.ocr.word_count || 0} Words`;
    ocrConfidence.textContent = `Confidence: ${data.ocr.confidence || 0}%`;

    // 2. Visual Quality Metrics
    sharpnessVal.textContent = `${data.quality.laplacian_variance}`;
    blurStatus.textContent = data.quality.blur_status.toUpperCase();
    blurStatus.style.color = data.quality.blur_status === 'Sharp' ? 'var(--text-green)' : (data.quality.blur_status === 'Moderate' ? 'var(--text-amber)' : 'var(--text-pink)');

    brightnessVal.textContent = `${data.quality.brightness}`;
    brightnessStatus.textContent = `${data.quality.brightness_status.toUpperCase()} LIGHT`;

    contrastVal.textContent = `${data.quality.contrast}`;
    qualityScoreVal.textContent = `${data.quality.quality_score} / 100`;

    // 3. Dominant Color Swatches (K-Means)
    paletteSwatches.innerHTML = '';
    if (data.dominant_colors && data.dominant_colors.length > 0) {
      data.dominant_colors.forEach(col => {
        const swatch = document.createElement('div');
        swatch.className = 'swatch-card';
        swatch.title = `Click to copy ${col.hex} (${col.percentage}%)`;
        swatch.innerHTML = `
          <div class="swatch-color-box" style="background-color: ${col.hex};"></div>
          <div class="swatch-meta">
            <span class="swatch-hex">${col.hex}</span>
            <span class="swatch-pct">${col.percentage}%</span>
          </div>
        `;
        swatch.addEventListener('click', () => {
          navigator.clipboard.writeText(col.hex);
          log(`Copied color ${col.hex} to clipboard.`, 'success');
        });
        paletteSwatches.appendChild(swatch);
      });
    }

    // 4. Objects & Bounding Boxes
    if (annotatedImagePreview && data.annotated_image) {
      annotatedImagePreview.src = data.annotated_image;
    }

    objectsList.innerHTML = '';
    if (data.objects && data.objects.length > 0) {
      data.objects.forEach(obj => {
        const item = document.createElement('div');
        item.className = 'object-item';
        item.innerHTML = `
          <span class="object-name">${escapeHtml(obj.label)}</span>
          <span class="object-conf">${obj.confidence}% match</span>
        `;
        objectsList.appendChild(item);
      });
    } else {
      objectsList.innerHTML = '<div class="object-item"><span class="object-name">No bounding entities found</span></div>';
    }

    // 5. Visual Search Links
    if (googleLensLink) {
      googleLensLink.href = 'https://lens.google.com/';
    }
    if (googleSearchLink && data.search_links && data.search_links.google_query) {
      googleSearchLink.href = data.search_links.google_query;
      googleSearchLink.style.display = data.ocr.text ? 'inline-flex' : 'none';
    }
    if (bingVisualLink) {
      bingVisualLink.href = 'https://www.bing.com/visualsearch';
    }

    // Default to OCR tab
    switchResultTab('tabOcr');
  }

  // ==========================================
  // 12. TAB SWITCHING & ACTIONS
  // ==========================================
  function switchResultTab(tabId) {
    resultTabs.forEach(tab => {
      if (tab.dataset.tab === tabId) {
        tab.classList.add('active');
      } else {
        tab.classList.remove('active');
      }
    });

    tabPanes.forEach(pane => {
      if (pane.id === tabId) {
        pane.classList.add('active');
      } else {
        pane.classList.remove('active');
      }
    });
  }

  resultTabs.forEach(tab => {
    tab.addEventListener('click', () => {
      switchResultTab(tab.dataset.tab);
    });
  });

  if (copyOcrBtn) {
    copyOcrBtn.addEventListener('click', () => {
      if (ocrTextDisplay && ocrTextDisplay.textContent) {
        navigator.clipboard.writeText(ocrTextDisplay.textContent);
        const originalText = copyOcrBtn.textContent;
        copyOcrBtn.textContent = '✅ COPIED!';
        copyOcrBtn.style.color = 'var(--text-green)';
        log('OCR Text copied to clipboard.', 'success');
        setTimeout(() => {
          copyOcrBtn.textContent = originalText;
          copyOcrBtn.style.color = '';
        }, 2000);
      }
    });
  }

  if (newSearchBtn) {
    newSearchBtn.addEventListener('click', () => {
      stopWebcamStream();
      showView('dropzone');
      selectCommand(0, false);
      log('Workspace reset. Ready for new image or camera stream.', 'info');
    });
  }

  // ==========================================
  // 13. OPERATOR AUTHENTICATION & MODAL
  // ==========================================
  function openAuthModalDialog() {
    if (authModal) {
      authModal.classList.remove('hidden');
      if (authUsernameInput) {
        authUsernameInput.focus();
      }
    }
  }

  function closeAuthModalDialog() {
    if (authModal) {
      authModal.classList.add('hidden');
    }
  }

  function setOperatorProfile(username) {
    currentUser = username;
    if (operatorBadge) operatorBadge.classList.remove('hidden');
    if (operatorName) operatorName.textContent = `OPERATOR: ${username.toUpperCase()}`;
    if (pfpAvatar) pfpAvatar.textContent = username.substring(0, 2).toUpperCase();
    if (authBtnText) authBtnText.textContent = `LOGOUT (${username.substring(0, 8)})`;
  }

  function clearOperatorProfile() {
    currentUser = null;
    if (operatorBadge) operatorBadge.classList.add('hidden');
    if (pfpAvatar) pfpAvatar.textContent = 'OP';
    if (authBtnText) authBtnText.textContent = 'LOGIN / SIGNUP';
  }

  if (headerAuthBtn) {
    headerAuthBtn.addEventListener('click', () => {
      if (currentUser) {
        // Logout
        fetch('/api/auth/logout', { method: 'POST' }).finally(() => {
          clearOperatorProfile();
          log('Operator logged out.', 'info');
        });
      } else {
        openAuthModalDialog();
      }
    });
  }

  if (pfpBtn) {
    pfpBtn.addEventListener('click', () => {
      if (!currentUser) {
        openAuthModalDialog();
      } else {
        log(`Active operator session: ${currentUser}`, 'info');
      }
    });
  }

  if (closeAuthModal) {
    closeAuthModal.addEventListener('click', closeAuthModalDialog);
  }

  if (authModal) {
    authModal.addEventListener('click', (e) => {
      if (e.target === authModal) {
        closeAuthModalDialog();
      }
    });
  }

  async function performLogin() {
    const username = authUsernameInput.value.trim();
    if (!username) {
      log('Please enter a valid operator handle.', 'warn');
      return;
    }

    try {
      const resp = await fetch('/api/auth/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ username })
      });
      if (resp.ok) {
        setOperatorProfile(username);
        closeAuthModalDialog();
        log(`Authentication successful. Operator session established: [${username}]`, 'success');
      }
    } catch (e) {
      log(`Authentication error: ${e.message}`, 'error');
    }
  }

  if (authLoginBtn) {
    authLoginBtn.addEventListener('click', performLogin);
  }

  if (authSignupBtn) {
    authSignupBtn.addEventListener('click', performLogin);
  }

  if (authUsernameInput) {
    authUsernameInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        performLogin();
      }
    });
  }

  // ==========================================
  // 14. INITIALIZE DASHBOARD
  // ==========================================
  initSystemDiagnostics();
  selectCommand(0, false);
});
