(() => {
  "use strict";

  const $ = (selector) => document.querySelector(selector);

  const els = {
    statusPill: $("#status-pill"),
    statusText: $("#status-text"),
    dropzone: $("#dropzone"),
    fileInput: $("#file-input"),
    preview: $("#preview"),
    previewImg: $("#preview-img"),
    previewName: $("#preview-name"),
    previewDims: $("#preview-dims"),
    clearBtn: $("#clear-btn"),
    gridCols: $("#grid-cols"),
    gridRows: $("#grid-rows"),
    threshold: $("#threshold"),
    thresholdValue: $("#threshold-value"),
    analyzeBtn: $("#analyze-btn"),
    emptyState: $("#empty-state"),
    resultsContent: $("#results-content"),
    loading: $("#loading"),
    loadingText: $("#loading-text"),
    toast: $("#toast"),
    threatCard: $("#threat-card"),
    threatBadge: $("#threat-badge"),
    threatTitle: $("#threat-title"),
    threatSubtitle: $("#threat-subtitle"),
    confidenceRing: $("#confidence-ring"),
    confidenceValue: $("#confidence-value"),
    confidenceLabel: $("#confidence-label"),
    maxScore: $("#max-score"),
    triggeredCount: $("#triggered-count"),
    kpiP50: $("#kpi-p50"),
    kpiP95: $("#kpi-p95"),
    kpiP99: $("#kpi-p99"),
    kpiMisses: $("#kpi-misses"),
    kpiDeadline: $("#kpi-deadline"),
    kpiSavings: $("#kpi-savings"),
    kpiPatches: $("#kpi-patches"),
    latencyChip: $("#latency-chip"),
    heatmapChip: $("#heatmap-chip"),
    energyChip: $("#energy-chip"),
    scoreChip: $("#score-chip"),
    heatmap: $("#heatmap"),
    reportTitle: $("#report-title"),
    reportStatus: $("#report-status"),
    reportBody: $("#report-body"),
    auditTerminal: $("#audit-terminal"),
    metaBar: $("#meta-bar"),
    sampleNormal: $("#sample-normal"),
    sampleAnomaly: $("#sample-anomaly"),
    patchDialog: $("#patch-dialog"),
    patchDialogTitle: $("#patch-dialog-title"),
    patchDialogBody: $("#patch-dialog-body"),
    patchDialogClose: $("#patch-dialog-close"),
    compareOriginal: $("#compare-original"),
    compareAnnotated: $("#compare-annotated"),
    downloadAnnotated: $("#download-annotated"),
    compareSummary: $("#compare-summary"),
    zoneLabels: {
      critico: $("#zone-label-critico"),
      precaucion: $("#zone-label-precaucion"),
      estable: $("#zone-label-estable"),
    },
    zoneCounts: {
      critico: $("#zone-count-critico"),
      precaucion: $("#zone-count-precaucion"),
      estable: $("#zone-count-estable"),
      agua: $("#zone-count-agua"),
    },
  };

  let selectedFile = null;
  let previewUrl = null;
  let comparisonUrl = null;
  let toastTimer = null;
  let lastAnalysis = null;
  let waterMask = null;
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const charts = { latency: null, score: null, energy: null };

  // Consultar el backend de inmediato evita que un fallo posterior en la
  // inicialización deje el indicador atrapado en "Conectando…".
  checkHealth();

  const fmtMs = (value) => `${Number(value).toFixed(3)} ms`;
  const fmtScore = (value) => Number(value).toFixed(3);
  const fmtPct = (value) => `${Number(value).toFixed(1)}%`;

  function fmtBytes(bytes) {
    if (!Number.isFinite(bytes)) return "—";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function escapeHtml(value) {
    return String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#039;");
  }

  function showToast(message, options = {}) {
    els.toast.textContent = message;
    els.toast.hidden = false;
    els.toast.classList.toggle("setup", Boolean(options.setup));
    clearTimeout(toastTimer);
    if (options.sticky) return;
    toastTimer = setTimeout(() => {
      els.toast.hidden = true;
    }, 6500);
  }

  els.toast.addEventListener("click", () => {
    els.toast.hidden = true;
  });

  // ---------------------------------------------------------------------
  // Estado del backend
  // ---------------------------------------------------------------------
  function showSetupError(message) {
    els.statusPill.classList.remove("ok");
    els.statusPill.classList.add("err");
    els.statusText.textContent = "Backend no conectado";
    showToast(message, { sticky: true, setup: true });
  }

  async function checkHealth() {
    if (window.location.protocol === "file:") {
      showSetupError(
        "Estás abriendo el HTML directamente. Ejecuta ./run_web.sh y entra a " +
          "http://127.0.0.1:8000."
      );
      return;
    }

    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 8000);

    try {
      const response = await fetch("/api/health", {
        cache: "no-store",
        signal: controller.signal,
      });
      if (!response.ok) {
        showSetupError(
          `El servidor en ${window.location.origin} no es app.py (HTTP ${response.status}). ` +
            "Ejecuta ./run_web.sh y abre http://127.0.0.1:8000."
        );
        return;
      }
      const data = await response.json();
      if (data.ok) {
        els.statusPill.classList.add("ok");
        const size = Number(data.model_size_kb);
        els.statusText.textContent = Number.isFinite(size)
          ? `Modelo INT8 listo · ${size.toFixed(1)} KB`
          : "Modelo INT8 listo";
      } else {
        els.statusPill.classList.add("err");
        els.statusText.textContent = "Modelo no disponible";
        if (data.error) showToast(data.error);
      }
    } catch {
      showSetupError(
        "No se pudo contactar el backend. Ejecuta ./run_web.sh y abre " +
          "http://127.0.0.1:8000."
      );
    } finally {
      clearTimeout(timeout);
    }
  }

  // ---------------------------------------------------------------------
  // Selección de archivo
  // ---------------------------------------------------------------------
  function setFile(file) {
    if (!file) return;
    if (file.type && !file.type.startsWith("image/")) {
      showToast("Selecciona un archivo de imagen (JPG, PNG o WEBP).");
      return;
    }
    if (file.size > 20 * 1024 * 1024) {
      showToast("La imagen supera el límite de 20 MB.");
      return;
    }

    selectedFile = file;
    if (previewUrl && previewUrl !== comparisonUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = URL.createObjectURL(file);

    els.previewImg.src = previewUrl;
    els.previewName.textContent = file.name;
    els.previewDims.textContent = `${fmtBytes(file.size)} · ${file.type || "imagen"}`;
    els.preview.hidden = false;
    els.analyzeBtn.disabled = false;
    els.dropzone.classList.add("has-file");

    const probe = new Image();
    probe.onload = () => {
      els.previewDims.textContent = `${probe.naturalWidth} × ${probe.naturalHeight} px · ${fmtBytes(file.size)}`;
    };
    probe.src = previewUrl;
  }

  function clearFile() {
    selectedFile = null;
    if (previewUrl && previewUrl !== comparisonUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = null;
    els.fileInput.value = "";
    els.preview.hidden = true;
    els.previewImg.removeAttribute("src");
    els.analyzeBtn.disabled = true;
    els.dropzone.classList.remove("has-file");
  }

  // ---------------------------------------------------------------------
  // Carga de imagen
  // ---------------------------------------------------------------------
  ["dragenter", "dragover"].forEach((eventName) => {
    els.dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      els.dropzone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((eventName) => {
    els.dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      els.dropzone.classList.remove("dragover");
    });
  });

  els.dropzone.addEventListener("drop", (event) => {
    const file = event.dataTransfer?.files?.[0];
    if (file) setFile(file);
  });

  els.fileInput.addEventListener("change", () => {
    const file = els.fileInput.files?.[0];
    if (file) setFile(file);
  });

  els.clearBtn.addEventListener("click", clearFile);

  function syncThresholdFill() {
    const min = Number(els.threshold.min) || 0;
    const max = Number(els.threshold.max) || 100;
    const value = Number(els.threshold.value);
    const pct = max > min ? ((value - min) / (max - min)) * 100 : 0;
    els.threshold.style.setProperty("--fill", `${pct.toFixed(2)}%`);
    els.threshold.setAttribute("aria-valuetext", value.toFixed(2));
  }

  els.threshold.addEventListener("input", () => {
    els.thresholdValue.textContent = Number(els.threshold.value).toFixed(2);
    syncThresholdFill();
  });

  // ---------------------------------------------------------------------
  // Análisis
  // ---------------------------------------------------------------------
  els.analyzeBtn.addEventListener("click", analyze);

  async function analyze() {
    if (!selectedFile) return;

    setLoading(true, "Filtro INT8 en el borde…");
    const form = new FormData();
    form.append("file", selectedFile, selectedFile.name);
    form.append("grid_cols", els.gridCols.value);
    form.append("grid_rows", els.gridRows.value);
    form.append("threshold", els.threshold.value);

    try {
      const response = await fetch("/api/analyze", { method: "POST", body: form });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        if (response.status === 405) {
          throw new Error(
            "HTTP 405: esta página no está servida por app.py. Ejecuta " +
              "./run_web.sh y abre http://127.0.0.1:8000."
          );
        }
        const detail = Array.isArray(data.detail)
          ? data.detail.map((item) => item.msg || String(item)).join(", ")
          : data.detail;
        throw new Error(detail || `Error HTTP ${response.status}`);
      }
      render(data);
    } catch (error) {
      showToast(error.message || "No se pudo analizar la imagen.");
    } finally {
      setLoading(false);
    }
  }

  function setLoading(active, text) {
    if (active) {
      els.loading.hidden = false;
      if (!els.loading.open) els.loading.showModal();
    } else {
      if (els.loading.open) els.loading.close();
      els.loading.hidden = true;
    }
    if (text) els.loadingText.textContent = text;
    els.analyzeBtn.disabled = active || !selectedFile;
    els.analyzeBtn.querySelector(".btn-spinner").hidden = !active;
    els.analyzeBtn.querySelector(".btn-label").textContent = active
      ? "Analizando…"
      : "Analizar imagen";
    $("#dashboard")?.setAttribute("aria-busy", String(active));
    document.body.style.cursor = active ? "progress" : "";
  }

  // ---------------------------------------------------------------------
  // Render
  // ---------------------------------------------------------------------
  // ---------------------------------------------------------------------
  // Exclusión de agua: la minería solo se evalúa sobre tierra firme
  // ---------------------------------------------------------------------
  function patchRgb(ctx, left, top, right, bottom, scale) {
    const x0 = Math.max(0, Math.floor(left * scale));
    const y0 = Math.max(0, Math.floor(top * scale));
    const x1 = Math.min(ctx.canvas.width, Math.max(x0 + 1, Math.ceil(right * scale)));
    const y1 = Math.min(ctx.canvas.height, Math.max(y0 + 1, Math.ceil(bottom * scale)));
    const w = x1 - x0;
    const h = y1 - y0;
    const data = ctx.getImageData(x0, y0, w, h).data;
    const stride = Math.max(1, Math.floor(Math.sqrt(w * h) / 200));
    let sumR = 0;
    let sumG = 0;
    let sumB = 0;
    let samples = 0;

    for (let y = 0; y < h; y += stride) {
      for (let x = 0; x < w; x += stride) {
        const i = (y * w + x) * 4;
        sumR += data[i];
        sumG += data[i + 1];
        sumB += data[i + 2];
        samples += 1;
      }
    }

    return {
      r: sumR / samples / 255,
      g: sumG / samples / 255,
      b: sumB / samples / 255,
    };
  }

  function isWater({ r, g, b }) {
    const brightness = (r + g + b) / 3;
    // El agua es azul/verde-azulada; la vegetación oscura nunca domina en azul.
    return b >= r * 0.95 && b >= g * 0.9 && brightness < 0.55;
  }

  function computeWaterMask(cols, rows) {
    const img = els.previewImg;
    if (!img.complete || !img.naturalWidth) return null;

    const maxSide = 1600;
    const scale = Math.min(1, maxSide / Math.max(img.naturalWidth, img.naturalHeight));
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(img.naturalWidth * scale));
    canvas.height = Math.max(1, Math.round(img.naturalHeight * scale));
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

    const patchW = Math.floor(img.naturalWidth / cols);
    const patchH = Math.floor(img.naturalHeight / rows);
    const mask = [];

    for (let index = 0; index < cols * rows; index += 1) {
      const col = index % cols;
      const row = Math.floor(index / cols);
      const left = col * patchW;
      const top = row * patchH;
      const right = col === cols - 1 ? img.naturalWidth : (col + 1) * patchW;
      const bottom = row === rows - 1 ? img.naturalHeight : (row + 1) * patchH;
      mask.push(isWater(patchRgb(ctx, left, top, right, bottom, scale)));
    }
    return mask;
  }

  function landLevel(edge, config) {
    const threshold = Number(config.threshold) || 0;
    const critical = criticalScore(threshold);
    const scores = edge.scores.map(Number);
    const max = scores.length ? Math.max(...scores) : 0;
    const triggered = scores.filter((score) => score >= threshold).length;
    const reds = scores.filter((score) => score >= critical).length;
    const ratio = triggered / Math.max(1, scores.length);
    if (reds || max >= critical || ratio >= 0.5) return "CRITICO";
    if (max >= threshold + 0.05 || ratio >= 0.25) return "ALTO";
    if (triggered) return "MEDIO";
    return "BAJO";
  }

  // Recalcula zonas, nivel y hallazgos usando solo tierra y las bandas actuales.
  function correctForWater(data, mask) {
    const threshold = Number(data.config.threshold) || 0;
    const scores = data.edge.scores.map((score, index) =>
      mask?.[index] ? 0 : Number(score)
    );
    const triggered = scores.filter((score) => score >= threshold).length;
    const max = scores.length ? Math.max(...scores) : 0;
    const level = landLevel({ ...data.edge, scores }, data.config);
    const confidence =
      level === "BAJO" ? (1 - max) * 100 : Math.min(99.5, max * 100 + 5);
    const waterCount = mask ? mask.filter(Boolean).length : 0;
    const findings = (data.report?.anomalias_detectadas || []).filter(
      (text) => !/(agua|turbidez|hídric|relave|sedimento)/i.test(text)
    );
    if (waterCount) {
      findings.push(
        `${waterCount} parche(s) de agua excluidos: solo se registra turbidez, ` +
          "no se interpreta como minería sobre el agua."
      );
    }
    if (!scores.some((score) => score >= threshold)) {
      findings.push(
        "Sin indicios locales de minería ilegal en las zonas de tierra analizadas."
      );
    }

    return {
      ...data,
      edge: {
        ...data.edge,
        scores,
        triggered_patches: triggered,
        max_score: max,
      },
      report: {
        ...(data.report || {}),
        nivel_de_amenaza: level,
        probabilidad_porcentaje: Math.round(Math.max(0, Math.min(100, confidence)) * 10) / 10,
        anomalias_detectadas: findings,
      },
    };
  }

  function render(data) {
    const cols = Math.max(1, Number(data.config.grid_cols) || 4);
    const rows = Math.max(1, Number(data.config.grid_rows) || 4);
    waterMask = computeWaterMask(cols, rows);
    const view = correctForWater(data, waterMask);

    lastAnalysis = view;
    els.emptyState.hidden = true;
    els.resultsContent.hidden = false;

    renderThreat(view.edge, view.report);
    renderKPIs(view.edge);
    renderComparison(view);
    renderHeatmap(view.edge, view.config);
    renderCharts(view.edge, view.config);
    renderReport(view.report, view.audit_text);
    renderMeta(data);

    els.resultsContent.scrollIntoView({
      behavior: reduceMotion.matches ? "auto" : "smooth",
      block: "start",
    });
  }

  function threatInfo(report) {
    const raw = String(report?.nivel_de_amenaza || "").trim().toUpperCase();
    const map = {
      CRITICO: {
        label: "CRÍTICO",
        cls: "critico",
        title: "Alerta roja",
        desc: "Indicios severos de minería ilegal o alteración crítica.",
      },
      "CRÍTICO": {
        label: "CRÍTICO",
        cls: "critico",
        title: "Alerta roja",
        desc: "Indicios severos de minería ilegal o alteración crítica.",
      },
      ALTO: {
        label: "ALTO",
        cls: "alto",
        title: "Atención requerida",
        desc: "Anomalía relevante en cobertura o sedimentos: verificar.",
      },
      MEDIO: {
        label: "MEDIO",
        cls: "medio",
        title: "Monitoreo activo",
        desc: "Cambios moderados: conviene seguimiento multitemporal.",
      },
      BAJO: {
        label: "BAJO",
        cls: "bajo",
        title: "Operación normal",
        desc: "Cobertura estable, sin anomalías relevantes.",
      },
    };
    return (
      map[raw] || {
        label: "PENDIENTE",
        cls: "pendiente",
        title: "Sin clasificación",
        desc: "El reporte local no está disponible.",
      }
    );
  }

  function renderThreat(edge, report) {
    const info = threatInfo(report);
    els.threatCard.className = `panel threat-card ${info.cls}`;
    els.threatBadge.className = `threat-badge ${info.cls}`;
    els.threatBadge.textContent = info.label;
    els.threatTitle.textContent = info.title;
    els.threatSubtitle.textContent = info.desc;

    const hasReport = Boolean(report);
    const confidence = hasReport
      ? Number(report.probabilidad_porcentaje)
      : Number(edge.max_score) * 100;
    const rounded = Math.max(0, Math.min(100, Math.round(confidence)));

    els.confidenceRing.value = rounded;
    els.confidenceRing.style.setProperty("--ring-value", String(rounded));
    els.confidenceRing.setAttribute(
      "aria-valuetext",
      hasReport ? `${rounded}% de confianza` : `${rounded}% de score máximo`
    );
    els.confidenceValue.textContent = `${rounded}%`;
    els.confidenceLabel.textContent = hasReport ? "Confianza" : "Score máx.";
    els.maxScore.textContent = fmtScore(edge.max_score);
    els.triggeredCount.textContent = `${edge.triggered_patches} / ${edge.total_patches}`;
  }

  function renderKPIs(edge) {
    els.kpiP50.textContent = fmtMs(edge.p50_ms);
    els.kpiP95.textContent = fmtMs(edge.p95_ms);
    els.kpiP99.textContent = fmtMs(edge.p99_ms);
    els.kpiMisses.textContent = String(edge.deadline_misses);
    els.kpiDeadline.textContent = `deadline ${fmtMs(edge.deadline_ms)}`;
    els.kpiSavings.textContent = fmtPct(edge.energy_savings_pct);
    els.kpiPatches.textContent = `${edge.triggered_patches} / ${edge.total_patches}`;
  }

  // Amarillo empieza en el umbral; rojo 0.15 por encima, nunca antes de 0.70.
  function criticalScore(threshold) {
    const thr = Number(threshold) || 0;
    return Math.max(0.7, thr + 0.15);
  }

  function scoreColor(score, threshold) {
    const t = Math.max(0, Math.min(1, Number(score)));
    const thr = Number(threshold) || 0.55;
    const stops = [
      [0, [34, 197, 94]],
      [thr, [234, 179, 8]],
      [criticalScore(thr), [239, 68, 68]],
    ];
    let a = stops[0];
    let b = stops[stops.length - 1];
    for (let i = 0; i < stops.length - 1; i += 1) {
      if (t >= stops[i][0] && t <= stops[i + 1][0]) {
        a = stops[i];
        b = stops[i + 1];
        break;
      }
    }
    const span = b[0] - a[0] || 1;
    const k = (t - a[0]) / span;
    const rgb = a[1].map((value, i) => Math.round(value + (b[1][i] - value) * k));
    return `rgb(${rgb.join(",")})`;
  }

  // ---------------------------------------------------------------------
  // Comparativa: original vs. imagen anotada por zonas
  // ---------------------------------------------------------------------
  const ZONES = {
    critico: { color: "#ef4444", fill: "rgba(239,68,68,.24)" },
    precaucion: { color: "#fbbf24", fill: "rgba(251,191,36,.26)" },
    estable: { color: "#34d399", fill: "rgba(52,211,153,.22)" },
  };

  function zoneOf(score, threshold) {
    const value = Number(score);
    const thr = Number(threshold) || 0;
    if (value >= criticalScore(thr)) return "critico";
    if (value >= thr) return "precaucion";
    return "estable";
  }

  function renderComparison(data) {
    const { image, edge, config } = data;
    if (!previewUrl) return;

    if (comparisonUrl && comparisonUrl !== previewUrl) {
      URL.revokeObjectURL(comparisonUrl);
    }
    comparisonUrl = previewUrl;

    els.compareOriginal.src = previewUrl;
    els.compareOriginal.alt = `Imagen satelital cargada: ${image.filename || "captura"}`;

    const threshold = Number(config.threshold) || 0;
    const critical = criticalScore(threshold);
    els.zoneLabels.critico.textContent = `Crítico en tierra · score ≥ ${critical.toFixed(2)}`;
    els.zoneLabels.precaucion.textContent =
      critical > threshold
        ? `Precaución en tierra · ${threshold.toFixed(2)} – ${critical.toFixed(2)}`
        : "Precaución en tierra · sin franja";
    els.zoneLabels.estable.textContent = `Sin problema en tierra · score < ${threshold.toFixed(2)}`;

    const source = new Image();
    source.onload = () => drawAnnotated(source, edge, config);
    source.onerror = () => {
      els.compareSummary.textContent = "No se pudo generar la imagen anotada.";
    };
    source.src = previewUrl;
  }

  function drawAnnotated(img, edge, config) {
    const maxSide = 1600;
    const scale = Math.min(1, maxSide / Math.max(img.naturalWidth, img.naturalHeight));
    const width = Math.max(1, Math.round(img.naturalWidth * scale));
    const height = Math.max(1, Math.round(img.naturalHeight * scale));

    const canvas = els.compareAnnotated;
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(img, 0, 0, width, height);

    const cols = Math.max(1, Number(config.grid_cols) || 4);
    const rows = Math.max(1, Number(config.grid_rows) || 4);
    const patchW = Math.floor(img.naturalWidth / cols);
    const patchH = Math.floor(img.naturalHeight / rows);
    const counts = { critico: 0, precaucion: 0, estable: 0, agua: 0 };

    edge.scores.forEach((score, index) => {
      const col = index % cols;
      const row = Math.floor(index / cols);
      const left = col * patchW;
      const top = row * patchH;
      const right = col === cols - 1 ? img.naturalWidth : (col + 1) * patchW;
      const bottom = row === rows - 1 ? img.naturalHeight : (row + 1) * patchH;

      // El agua se excluye: no se marca como zona de minería.
      if (waterMask?.[index]) {
        counts.agua += 1;
        return;
      }

      const cx = ((left + right) / 2) * scale;
      const cy = ((top + bottom) / 2) * scale;
      const base = Math.min((right - left) * scale, (bottom - top) * scale);
      const value = Math.max(0, Math.min(1, Number(score)));
      const radius = Math.max(5, base * (0.22 + 0.14 * value));
      const lineWidth = Math.max(2, base * 0.012);
      const zoneKey = zoneOf(score, config.threshold);
      const zone = ZONES[zoneKey];
      counts[zoneKey] += 1;

      ctx.beginPath();
      ctx.arc(cx, cy, radius, 0, Math.PI * 2);
      ctx.fillStyle = zone.fill;
      ctx.fill();
      ctx.lineWidth = lineWidth + 2;
      ctx.strokeStyle = "rgba(2, 6, 23, 0.85)";
      ctx.stroke();
      ctx.lineWidth = lineWidth;
      ctx.strokeStyle = zone.color;
      ctx.stroke();

      if (zoneKey !== "estable") {
        ctx.fillStyle = "#ffffff";
        ctx.font = `600 ${Math.max(10, radius * 0.8)}px Inter, system-ui, sans-serif`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(value.toFixed(2), cx, cy);
      }
    });

    Object.entries(counts).forEach(([key, count]) => {
      els.zoneCounts[key].textContent = `${count} ${count === 1 ? "parche" : "parches"}`;
    });
    const land = edge.scores.length - counts.agua;
    els.compareSummary.textContent =
      `Se marcaron ${land} zonas de tierra: ${counts.critico} críticas, ` +
      `${counts.precaucion} en precaución y ${counts.estable} sin problema. ` +
      `${counts.agua} ${counts.agua === 1 ? "parche de agua quedó" : "parches de agua quedaron"} ` +
      `sin marcar: se monitorizan aparte como turbidez, no como minería. ` +
      `El radio crece con el score.`;
    els.compareAnnotated.setAttribute(
      "aria-label",
      `Imagen anotada sobre tierra: ${counts.critico} zonas críticas, ` +
        `${counts.precaucion} en precaución y ${counts.estable} sin problema. ` +
        `${counts.agua} parches de agua excluidos del marcado.`
    );
    els.downloadAnnotated.disabled = false;
  }

  els.downloadAnnotated.addEventListener("click", () => {
    const name = (lastAnalysis?.image?.filename || "imagen").replace(/\.[^.]+$/, "");
    const link = document.createElement("a");
    link.download = `${name}_zonas.png`;
    link.href = els.compareAnnotated.toDataURL("image/png");
    link.click();
  });

  function openPatchDialog(edge, config, index) {
    const cols = Math.max(1, Number(config.grid_cols) || 4);
    const score = Number(edge.scores[index] ?? 0);
    const row = Math.floor(index / cols) + 1;
    const col = (index % cols) + 1;

    const water = Boolean(waterMask?.[index]);
    els.patchDialogTitle.textContent = `Parche (${row}, ${col})`;
    els.patchDialogBody.innerHTML = [
      ["Score del filtro INT8", water ? "No evaluado (agua)" : fmtScore(score)],
      [
        "Estado",
        water
          ? "Agua · excluida del análisis de minería"
          : score >= Number(config.threshold)
            ? "Sobre el umbral"
            : "Bajo el umbral",
      ],
      ["Latencia", fmtMs(edge.latencies_ms[index] ?? 0)],
      ["Posición", `Fila ${row} · Columna ${col} · Índice ${index + 1}`],
    ]
      .map(
        ([label, value]) =>
          `<div class="patch-detail"><span>${escapeHtml(label)}</span><strong>${escapeHtml(
            String(value)
          )}</strong></div>`
      )
      .join("");

    els.patchDialog.showModal();
  }

  function renderHeatmap(edge, config) {
    const cols = Math.max(1, Number(config.grid_cols) || 4);
    const rows = Math.max(1, Number(config.grid_rows) || 4);

    els.heatmap.style.gridTemplateColumns = `repeat(${cols}, minmax(0, 1fr))`;
    els.heatmap.replaceChildren();

    edge.scores.forEach((score, index) => {
      const cell = document.createElement("button");
      const water = Boolean(waterMask?.[index]);
      cell.className = water ? "heatmap-cell is-water" : "heatmap-cell";
      cell.type = "button";
      cell.style.background = water ? "#38bdf8" : scoreColor(score, config.threshold);
      cell.style.setProperty("--score", water ? "0" : Number(score).toFixed(3));
      cell.textContent = water ? "Agua" : Number(score).toFixed(2);
      const row = Math.floor(index / cols) + 1;
      const col = (index % cols) + 1;
      cell.setAttribute(
        "aria-label",
        water
          ? `Parche fila ${row}, columna ${col}, agua excluida del análisis de minería. Ver detalle.`
          : `Parche fila ${row}, columna ${col}, score ${Number(score).toFixed(2)}. Ver detalle.`
      );
      cell.dataset.index = String(index);
      els.heatmap.appendChild(cell);
    });

    els.heatmapChip.textContent = `${cols} × ${rows}`;
  }

  function renderCharts(edge, config) {
    if (typeof Chart === "undefined") {
      document.querySelectorAll(".chart-box").forEach((box) => {
        box.innerHTML = '<p class="chart-fallback">No se pudo cargar Chart.js.</p>';
      });
      return;
    }

    const labels = edge.scores.map((_, index) => `P${index + 1}`);
    const threshold = Number(config.threshold);
    const gridColor = "rgba(148,163,184,.12)";

    Chart.defaults.color = "#94a3b8";
    Chart.defaults.font.family = 'Inter, "Segoe UI", system-ui, sans-serif';

    charts.latency?.destroy();
    charts.latency = new Chart(document.getElementById("latency-chart"), {
      type: "line",
      data: {
        labels,
        datasets: [
          {
            label: "Latencia (ms)",
            data: edge.latencies_ms,
            borderColor: "#22d3ee",
            backgroundColor: "rgba(34,211,238,.12)",
            fill: true,
            tension: 0.35,
            pointRadius: 3,
            pointBackgroundColor: "#22d3ee",
            borderWidth: 2,
          },
          {
            label: "Deadline",
            data: labels.map(() => edge.deadline_ms),
            borderColor: "rgba(248,113,113,.8)",
            borderDash: [6, 5],
            pointRadius: 0,
            borderWidth: 1.5,
            fill: false,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: reduceMotion.matches ? false : { duration: 500 },
        interaction: { mode: "index", intersect: false },
        plugins: {
          legend: { labels: { boxWidth: 10, usePointStyle: true } },
          tooltip: {
            callbacks: {
              label: (ctx) =>
                `${ctx.dataset.label}: ${Number(ctx.parsed.y).toFixed(3)} ms`,
            },
          },
        },
        scales: {
          x: { grid: { color: gridColor }, ticks: { maxRotation: 0 } },
          y: {
            grid: { color: gridColor },
            beginAtZero: true,
            title: { display: true, text: "ms" },
          },
        },
      },
    });

    charts.score?.destroy();
    charts.score = new Chart(document.getElementById("score-chart"), {
      type: "bar",
      data: {
        labels,
        datasets: [
          {
            label: "Score",
            data: edge.scores,
            backgroundColor: edge.scores.map((score) =>
              score >= threshold
                ? "rgba(248,113,113,.75)"
                : "rgba(52,211,153,.65)"
            ),
            borderRadius: 6,
            borderSkipped: false,
          },
          {
            type: "line",
            label: "Umbral",
            data: labels.map(() => threshold),
            borderColor: "rgba(251,191,36,.9)",
            borderDash: [6, 5],
            pointRadius: 0,
            borderWidth: 1.5,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: reduceMotion.matches ? false : { duration: 500 },
        plugins: {
          legend: { labels: { boxWidth: 10, usePointStyle: true } },
          tooltip: {
            callbacks: {
              label: (ctx) =>
                `${ctx.dataset.label}: ${Number(ctx.parsed.y).toFixed(3)}`,
            },
          },
        },
        scales: {
          x: { grid: { display: false } },
          y: {
            grid: { color: gridColor },
            min: 0,
            max: 1,
            title: { display: true, text: "probabilidad" },
          },
        },
      },
    });

    charts.energy?.destroy();
    charts.energy = new Chart(document.getElementById("energy-chart"), {
      type: "bar",
      data: {
        labels: ["Siempre pesado", "Híbrido INT8"],
        datasets: [
          {
            label: "Energía relativa",
            data: [edge.energy_always_heavy, edge.energy_hybrid],
            backgroundColor: ["rgba(248,113,113,.65)", "rgba(34,211,238,.65)"],
            borderColor: ["rgba(248,113,113,.9)", "rgba(34,211,238,.9)"],
            borderWidth: 1,
            borderRadius: 8,
            borderSkipped: false,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: reduceMotion.matches ? false : { duration: 500 },
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (ctx) => `${Number(ctx.parsed.y).toFixed(2)} unidades`,
            },
          },
        },
        scales: {
          x: { grid: { display: false } },
          y: {
            grid: { color: gridColor },
            beginAtZero: true,
            title: { display: true, text: "unidades" },
          },
        },
      },
    });

    els.latencyChip.textContent = `p95 ${fmtMs(edge.p95_ms)}`;
    els.scoreChip.textContent = `umbral ${threshold.toFixed(2)}`;
    els.energyChip.textContent = `${
      edge.energy_savings_pct >= 0 ? "−" : "+"
    }${Math.abs(edge.energy_savings_pct).toFixed(1)}%`;
  }

  function renderReport(report, auditText) {
    if (els.auditTerminal) {
      els.auditTerminal.textContent = auditText || "";
    }

    if (report) {
      els.reportTitle.textContent = `Nivel ${String(
        report.nivel_de_amenaza
      ).toUpperCase()}`;
      els.reportStatus.textContent = "Local INT8 OK";
      els.reportStatus.className = "report-status ok";

      const anomalies =
        Array.isArray(report.anomalias_detectadas) &&
        report.anomalias_detectadas.length
          ? `<ul>${report.anomalias_detectadas
              .map((item) => `<li>${escapeHtml(item)}</li>`)
              .join("")}</ul>`
          : "<p>No se detectaron patrones anómalos significativos.</p>";

      els.reportBody.innerHTML = `
        <div class="report-grid">
          <div class="report-item">
            <h4>Anomalías detectadas</h4>
            ${anomalies}
          </div>
          <div class="report-item">
            <h4>Firmas espectrales / NDVI</h4>
            <p>${escapeHtml(report.firmas_espectrales)}</p>
          </div>
          <div class="report-item">
            <h4>Recurso / cobertura</h4>
            <p>${escapeHtml(report.recurso_detectado)}</p>
          </div>
          <div class="report-item">
            <h4>Acción recomendada</h4>
            <p>${escapeHtml(report.accion_recomendada)}</p>
          </div>
          <div class="report-item full">
            <h4>Justificación técnica</h4>
            <p>${escapeHtml(report.explicacion)}</p>
          </div>
        </div>
      `;
      return;
    }

    els.reportTitle.textContent = "Reporte local no disponible";
    els.reportStatus.textContent = "Sin reporte";
    els.reportStatus.className = "report-status warn";
    els.reportBody.innerHTML = `
      <div class="report-empty">
        <div>
          <strong>Las métricas del filtro INT8 sí están disponibles.</strong><br />
          No se pudo construir el diagnóstico de auditoría local.
        </div>
      </div>
    `;
  }

  function renderMeta(data) {
    const { image, edge_time_s, total_time_s, config } = data;
    const parts = [
      ["Archivo", image.filename || "—"],
      ["Resolución", `${image.width} × ${image.height} px`],
      ["Formato", image.format || "—"],
      ["Hash", image.sha256],
      ["Borde INT8", `${Number(edge_time_s).toFixed(3)} s`],
      [
        "Total local",
        total_time_s != null ? `${Number(total_time_s).toFixed(3)} s` : "—",
      ],
      ["Cuadrícula", `${config.grid_cols} × ${config.grid_rows}`],
      ["Umbral", Number(config.threshold).toFixed(2)],
      ["Modo", "100% local (sin API)"],
    ];

    els.metaBar.innerHTML = parts
      .map(
        ([key, value]) =>
          `<span><strong>${escapeHtml(key)}:</strong> ${escapeHtml(
            String(value)
          )}</span>`
      )
      .join("");
  }

  // ---------------------------------------------------------------------
  // Tarjetas con profundidad
  // ---------------------------------------------------------------------
  function initTiltCards() {
    if (reduceMotion.matches) return;

    document.querySelectorAll(".kpi, .threat-card, .chart-card").forEach((card) => {
      card.classList.add("tilt-card");
      let frame = 0;
      let tiltX = 0;
      let tiltY = 0;

      card.addEventListener("pointermove", (event) => {
        const rect = card.getBoundingClientRect();
        tiltX = (0.5 - (event.clientY - rect.top) / rect.height) * 8;
        tiltY = ((event.clientX - rect.left) / rect.width - 0.5) * 8;
        if (!frame) {
          frame = requestAnimationFrame(() => {
            frame = 0;
            card.style.setProperty("--tilt-x", `${tiltX.toFixed(2)}deg`);
            card.style.setProperty("--tilt-y", `${tiltY.toFixed(2)}deg`);
          });
        }
      });

      card.addEventListener("pointerleave", () => {
        if (frame) cancelAnimationFrame(frame);
        frame = 0;
        card.style.setProperty("--tilt-x", "0deg");
        card.style.setProperty("--tilt-y", "0deg");
      });
    });
  }

  async function loadSample(url, name) {
    try {
      const response = await fetch(url);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const blob = await response.blob();
      setFile(new File([blob], name, { type: blob.type || "image/png" }));
      showToast(`Escena cargada: ${name}`);
    } catch (error) {
      showToast(`No se pudo cargar ${name}: ${error.message}`);
    }
  }

  els.sampleNormal.addEventListener("click", () =>
    loadSample("/samples/sample_satellite.png", "sample_satellite.png")
  );
  els.sampleAnomaly.addEventListener("click", () =>
    loadSample("/samples/sample_anomaly.png", "sample_anomaly.png")
  );

  els.heatmap.addEventListener("click", (event) => {
    const cell = event.target.closest(".heatmap-cell");
    if (!cell || !lastAnalysis) return;
    openPatchDialog(lastAnalysis.edge, lastAnalysis.config, Number(cell.dataset.index));
  });

  els.patchDialogClose.addEventListener("click", () => els.patchDialog.close());
  els.patchDialog.addEventListener("click", (event) => {
    if (event.target === els.patchDialog) els.patchDialog.close();
  });

  // Inicio
  [syncThresholdFill, initTiltCards].forEach((init) => {
    try {
      init();
    } catch (error) {
      console.error("No se pudo inicializar la interfaz:", error);
    }
  });
})();