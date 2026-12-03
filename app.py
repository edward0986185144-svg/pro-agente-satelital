"""PRO.AGENTE — Backend web para el pipeline Edge de análisis satelital.

Ejecuta el filtro INT8 local (TensorFlow Lite) y genera un reporte de
auditoría heurístico con estadísticas RGB. No usa APIs externas: todo el
análisis ocurre en el equipo.

Uso:
    python app.py
    # o
    uvicorn app:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import hashlib
import io
import os
import sys
import tempfile
import textwrap
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

# Debe configurarse antes de importar TensorFlow.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image as PILImage
from PIL import UnidentifiedImageError

from untitled6 import EdgeLightweightFilter

MODELS_DIR = ROOT / "models"
STATIC_DIR = ROOT / "static"
MODEL_PATH = MODELS_DIR / "edge_filter_int8.tflite"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

MODELS_DIR.mkdir(exist_ok=True)

app = FastAPI(title="PRO.AGENTE — Observatorio Satelital", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

SAMPLES_DIR = ROOT / "samples"
if SAMPLES_DIR.exists():
    app.mount("/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")

# ---------------------------------------------------------------------------
# Modelo de borde (se carga una sola vez, con lock para TFLite)
# ---------------------------------------------------------------------------
_edge: Optional[EdgeLightweightFilter] = None
_edge_error: Optional[str] = None
_edge_lock = threading.Lock()


def _bootstrap_edge() -> None:
    global _edge, _edge_error
    try:
        filt = EdgeLightweightFilter()
        if MODEL_PATH.exists():
            try:
                filt.load_quantized(str(MODEL_PATH))
            except Exception:
                filt.train_and_quantize(str(MODELS_DIR))
        else:
            filt.train_and_quantize(str(MODELS_DIR))
        _edge = filt
    except Exception as exc:  # pragma: no cover - depende del entorno
        _edge_error = f"{type(exc).__name__}: {exc}"


_bootstrap_edge()


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _report_to_dict(report: SatelliteReport) -> dict:
    if hasattr(report, "model_dump"):
        return report.model_dump()
    return report.dict()  # Pydantic v1


def _suffix_for_format(fmt: Optional[str]) -> str:
    mapping = {
        "JPEG": ".jpg",
        "PNG": ".png",
        "WEBP": ".webp",
        "BMP": ".bmp",
        "TIFF": ".tiff",
        "GIF": ".gif",
    }
    return mapping.get((fmt or "").upper(), ".img")


def _edge_to_json(metrics: dict) -> dict:
    return {
        "total_patches": int(metrics["total_patches"]),
        "triggered_patches": int(metrics["triggered_patches"]),
        "max_score": float(metrics["max_score"]),
        "mean_score": float(metrics["mean_score"]),
        "scores": [float(x) for x in metrics["scores"]],
        "latencies_ms": [float(x) for x in metrics["latencies_ms"]],
        "p50_ms": float(metrics["p50_ms"]),
        "p95_ms": float(metrics["p95_ms"]),
        "p99_ms": float(metrics["p99_ms"]),
        "deadline_ms": float(metrics["deadline_ms"]),
        "deadline_misses": int(metrics["deadline_misses"]),
        "energy_always_heavy": float(metrics["energy_always_heavy"]),
        "energy_hybrid": float(metrics["energy_hybrid"]),
        "energy_savings_pct": float(metrics["energy_savings_pct"]),
        "should_escalate_to_cloud": bool(metrics["should_escalate_to_cloud"]),
    }


# ---------------------------------------------------------------------------
# Reporte local (sin API): heurística RGB + scores del filtro INT8
# ---------------------------------------------------------------------------
RISK_LABELS = {
    "CRITICO": "CRÍTICO — ALERTA ROJA",
    "ALTO": "ALTO — ATENCIÓN PRIORITARIA",
    "MEDIO": "MEDIO — MONITOREO ACTIVO",
    "BAJO": "BAJO — OPERACIÓN NORMAL",
}


def _classify_patch(stat: dict) -> str:
    """Clasificación RGB orientativa de un parche (sin banda NIR)."""
    r, g, b = stat["r"], stat["g"], stat["b"]
    brightness = stat["brightness"]
    # El agua se comprueba primero: puede ser turbia y tener ExG positivo.
    if b >= r * 0.95 and b >= g * 0.9 and brightness < 0.55:
        return "agua"
    if stat["exg"] >= 0.05 and brightness < 0.62:
        return "vegetacion"
    if r >= g and brightness >= 0.32:
        return "suelo_desnudo"
    return "mixto"


def _patch_stats(image: PILImage.Image, cols: int, rows: int) -> list[dict]:
    """Estadísticas RGB por parche, con la misma geometría del filtro INT8."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    pw, ph = max(1, w // cols), max(1, h // rows)
    stats: list[dict] = []

    for r_idx in range(rows):
        for c_idx in range(cols):
            left = c_idx * pw
            top = r_idx * ph
            right = w if c_idx == cols - 1 else (c_idx + 1) * pw
            bottom = h if r_idx == rows - 1 else (r_idx + 1) * ph
            patch = np.asarray(
                rgb.crop((left, top, right, bottom)), dtype=np.float32
            ) / 255.0
            r, g, b = patch[..., 0], patch[..., 1], patch[..., 2]
            stats.append(
                {
                    "r": float(r.mean()),
                    "g": float(g.mean()),
                    "b": float(b.mean()),
                    "brightness": float(((r + g + b) / 3.0).mean()),
                    "exg": float((2.0 * g - r - b).mean()),
                }
            )
    return stats


def _build_local_report(
    image: PILImage.Image,
    metrics: dict,
    meta: dict,
    total_time_s: float,
) -> tuple[dict, str]:
    """Genera el reporte de auditoría y su versión en texto para la consola."""
    cols = int(meta["grid_cols"])
    rows = int(meta["grid_rows"])
    threshold = float(meta["threshold"])
    stats = _patch_stats(image, cols, rows)
    scores = metrics["scores"]

    patches = []
    for idx, (score, stat) in enumerate(zip(scores, stats)):
        item = dict(stat)
        item["score"] = float(score)
        item["class"] = _classify_patch(stat)
        item["row"] = idx // cols + 1
        item["col"] = idx % cols + 1
        patches.append(item)

    total = len(patches)
    # La minería solo se evalúa sobre tierra: el agua se registra aparte.
    triggered = [
        p for p in patches if p["score"] >= threshold and p["class"] != "agua"
    ]
    water_triggered = [
        p for p in patches if p["score"] >= threshold and p["class"] == "agua"
    ]
    veg = sum(1 for p in patches if p["class"] == "vegetacion")
    bare = sum(1 for p in patches if p["class"] == "suelo_desnudo")
    water = sum(1 for p in patches if p["class"] == "agua")
    mix = total - veg - bare - water

    trig_bare = [p for p in triggered if p["class"] == "suelo_desnudo"]
    trig_water = water_triggered
    trig_veg = [p for p in triggered if p["class"] == "vegetacion"]

    findings: list[str] = []
    if trig_bare:
        findings.append(
            f"{len(trig_bare)} parche(s) con firma de suelo desnudo/alta "
            "reflectancia y score alto; compatible con excavación, remoción "
            "de cobertura o infraestructura minera."
        )
    if trig_water:
        findings.append(
            f"{len(trig_water)} parche(s) con firma de agua/turbidez y score "
            "alto; posible alteración acuática o sedimentos. Se monitoriza "
            "aparte y no se interpreta como minería sobre el agua."
        )
    if trig_veg:
        findings.append(
            f"{len(trig_veg)} parche(s) con pérdida de verdor y score alto; "
            "posible deforestación o degradación de cobertura vegetal."
        )
    if not findings:
        if triggered:
            findings.append(
                f"{len(triggered)} parche(s) sobre el umbral con patrones "
                "atípicos; se recomienda revisión visual y comparación multitemporal."
            )
        else:
            findings.append(
                "No se detectaron parches sobre el umbral; sin indicios locales "
                "de minería ilegal en esta escena."
            )

    mean_exg = sum(p["exg"] for p in patches) / total if total else 0.0
    mean_bright = sum(p["brightness"] for p in patches) / total if total else 0.0
    spectral = (
        f"Índice verde-rojo (ExG) medio {mean_exg:+.3f} y brillo medio "
        f"{mean_bright:.2f}. Clases: {veg} vegetación, {bare} suelo desnudo, "
        f"{water} agua, {mix} mixto. Sin banda NIR: el NDVI se aproxima con "
        "ExG y requiere validación multiespectral."
    )

    if veg >= bare and veg >= water:
        dominance = "Predominio de cobertura vegetal con núcleos de suelo expuesto."
    elif bare >= water:
        dominance = "Predominio de suelo expuesto/alterado sobre la cobertura vegetal."
    else:
        dominance = "Predominio de superficies de agua o humedad sobre el terreno."
    coverage = (
        f"Escena con {veg}/{total} parches de vegetación, {bare} de suelo "
        f"desnudo, {water} de agua y {mix} mixtos. {dominance}"
    )

    land_scores = [p["score"] for p in patches if p["class"] != "agua"]
    max_score = max(land_scores) if land_scores else 0.0
    reds = sum(1 for s in land_scores if s >= max(0.70, threshold + 0.15))
    ratio = len(triggered) / len(land_scores) if land_scores else 0.0
    if reds or max_score >= max(0.70, threshold + 0.15) or ratio >= 0.5:
        level = "CRITICO"
    elif max_score >= threshold + 0.05 or ratio >= 0.25:
        level = "ALTO"
    elif triggered:
        level = "MEDIO"
    else:
        level = "BAJO"

    if level == "BAJO":
        confidence = (1.0 - max_score) * 100.0
    else:
        confidence = min(99.5, max_score * 100.0 + 5.0)
    confidence = round(max(0.0, min(100.0, confidence)), 1)

    recommendations = {
        "CRITICO": (
            "Activar protocolo de verificación prioritaria: solicitar una "
            "imagen de mayor resolución, comparar con una escena previa y "
            "notificar a la autoridad ambiental/minera."
        ),
        "ALTO": (
            "Programar una segunda pasada y validación en campo; revisar "
            "accesos, cambios de cobertura y cuerpos de agua asociados."
        ),
        "MEDIO": (
            "Mantener monitoreo activo y repetir el análisis con otra fecha "
            "para confirmar la persistencia de los cambios."
        ),
        "BAJO": "Sin acción inmediata; continuar el monitoreo rutinario de la escena.",
    }

    mean_land = sum(land_scores) / len(land_scores) if land_scores else 0.0
    justification = (
        f"Diagnóstico local sin API externa: filtro INT8 sobre tierra con score "
        f"máximo {max_score:.3f}, media {mean_land:.3f} y "
        f"{len(triggered)}/{len(land_scores)} parches de tierra sobre el umbral "
        f"{threshold:.2f}; {water} parche(s) de agua excluidos y registrados solo "
        "como turbidez. Estadísticas RGB por parche. La clasificación es "
        "orientativa y no sustituye una validación multiespectral ni una "
        "inspección en campo."
    )

    report = {
        "nivel_de_amenaza": level,
        "probabilidad_porcentaje": confidence,
        "anomalias_detectadas": findings,
        "firmas_espectrales": spectral,
        "recurso_detectado": coverage,
        "accion_recomendada": recommendations[level],
        "explicacion": justification,
        "generado_localmente": True,
    }

    audit_text = _build_audit_text(meta, metrics, report, total_time_s)
    return report, audit_text


def _build_audit_text(
    meta: dict, metrics: dict, report: dict, total_time_s: float
) -> str:
    """Construye el reporte de consola con ancho fijo y texto envuelto."""
    width = 72
    lines: list[str] = []

    def add_section(title: str) -> None:
        lines.append("─" * width)
        lines.append(f"  {title}")
        lines.append("─" * width)

    def add_field(label: str, value: str) -> None:
        prefix = f"  {label:<21}: "
        available = max(10, width - len(prefix))
        chunks = textwrap.wrap(str(value), width=available) or [""]
        lines.append(prefix + chunks[0])
        for chunk in chunks[1:]:
            lines.append(" " * len(prefix) + chunk)

    def add_paragraph(text: str) -> None:
        for chunk in textwrap.wrap(str(text), width=width - 4) or [""]:
            lines.append("    " + chunk)

    def add_bullets(items: list[str]) -> None:
        for item in items:
            chunks = textwrap.wrap(str(item), width=width - 6) or [""]
            lines.append(f"    • {chunks[0]}")
            for chunk in chunks[1:]:
                lines.append("      " + chunk)

    filled = max(0, min(20, int(round(report["probabilidad_porcentaje"] / 5))))
    bar = "[" + "█" * filled + "░" * (20 - filled) + "]"

    lines.append("═" * width)
    lines.append("  SISTEMA DE MONITOREO Y ANÁLISIS SATELITAL — PRO.AGENTE")
    lines.append("  Detección local de indicios de minería ilegal")
    lines.append("═" * width)
    add_field("ARCHIVO AUDITADO", meta["filename"])
    add_field("RESOLUCIÓN MATRIZ", f"{meta['width']} × {meta['height']} px")
    add_field("HASH IDENTIFICADOR", meta["sha256"])
    add_field("TIMESTAMP PROCESO", meta["timestamp"])
    add_field("TIEMPO EJECUCIÓN", f"{total_time_s:.3f} s")
    add_field(
        "LATENCIA BORDE INT8",
        f"p50={metrics['p50_ms']:.3f} ms · p95={metrics['p95_ms']:.3f} ms · "
        f"p99={metrics['p99_ms']:.3f} ms",
    )
    add_field(
        "AHORRO ENERGÉTICO",
        f"{metrics['energy_savings_pct']:.1f}% "
        f"({metrics['triggered_patches']}/{metrics['total_patches']} parches)",
    )
    add_section("EVALUACIÓN DE RIESGO")
    add_field("CLASIFICACIÓN", RISK_LABELS[report["nivel_de_amenaza"]])
    add_field("CONFIANZA", f"{report['probabilidad_porcentaje']:.1f}%  {bar}")
    add_section("HALLAZGOS TÉCNICOS")
    lines.append("  ANOMALÍAS REGISTRADAS:")
    add_bullets(report["anomalias_detectadas"])
    lines.append("  FIRMAS ESPECTRALES / NDVI:")
    add_paragraph(report["firmas_espectrales"])
    lines.append("  COBERTURA / RECURSO:")
    add_paragraph(report["recurso_detectado"])
    add_section("RECOMENDACIONES OPERATIVAS")
    lines.append("  PROTOCOLO SUGERIDO:")
    add_paragraph(report["accion_recomendada"])
    lines.append("  JUSTIFICACIÓN TÉCNICA:")
    add_paragraph(report["explicacion"])
    lines.append("═" * width)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict:
    return {
        "ok": _edge is not None,
        "model_loaded": _edge is not None,
        "model_size_kb": _edge.size_int8_kb if _edge is not None else None,
        "error": _edge_error,
        "mode": "local",
    }


@app.get("/health")
def health_alias() -> dict:
    """Alias de /api/health para monitores que usan la convención /health."""
    return health()


@app.post("/api/analyze")
def analyze(
    file: UploadFile = File(...),
    grid_cols: int = Form(4),
    grid_rows: int = Form(4),
    threshold: float = Form(0.55),
) -> JSONResponse:
    request_started = time.perf_counter()
    if _edge is None:
        detail = "El modelo INT8 no está disponible."
        if _edge_error:
            detail = f"{detail} {_edge_error}"
        raise HTTPException(status_code=503, detail=detail)

    cols = int(_clamp(grid_cols, 1, 8))
    rows = int(_clamp(grid_rows, 1, 8))
    thr = float(_clamp(threshold, 0.0, 1.0))

    data = file.file.read()
    if not data:
        raise HTTPException(status_code=400, detail="El archivo está vacío.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"La imagen supera el límite de {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )

    try:
        image = PILImage.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(
            status_code=400,
            detail="El archivo no es una imagen válida (usa JPG, PNG o WEBP).",
        ) from exc

    fmt = image.format
    width, height = image.size
    image_hash = hashlib.sha256(data).hexdigest()[:16]

    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=_suffix_for_format(fmt)
        ) as tmp:
            tmp.write(data)
            tmp_path = tmp.name

        started = time.perf_counter()
        with _edge_lock:
            edge_metrics = _edge.evaluate_image_patches(
                image, grid=(cols, rows), score_threshold=thr
            )
        edge_time = time.perf_counter() - started

        edge_json = _edge_to_json(edge_metrics)
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        total_time = time.perf_counter() - request_started

        meta = {
            "filename": file.filename or "imagen",
            "width": width,
            "height": height,
            "sha256": image_hash,
            "timestamp": timestamp,
            "grid_cols": cols,
            "grid_rows": rows,
            "threshold": thr,
        }
        report, audit_text = _build_local_report(
            image, edge_metrics, meta, total_time
        )

        payload = {
            "image": {
                "filename": meta["filename"],
                "width": width,
                "height": height,
                "format": fmt,
                "sha256": image_hash,
                "size_bytes": len(data),
            },
            "edge": edge_json,
            "edge_time_s": edge_time,
            "total_time_s": total_time,
            "report": report,
            "audit_text": audit_text,
            "config": {"grid_cols": cols, "grid_rows": rows, "threshold": thr},
        }
        return JSONResponse(payload)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
