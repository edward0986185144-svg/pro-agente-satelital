import base64
import hashlib
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import requests
import tensorflow as tf

try:
    from google.colab import files, userdata
except ImportError:
    files = None
    userdata = None

try:
    from IPython.display import display
except ImportError:
    def display(obj):
        print(obj)

from PIL import Image as PILImage
from pydantic import BaseModel, Field, ValidationError
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ==================================================
# CONFIGURACIÓN DE LOGGING Y MÓDULOS
# ==================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("EdgeCloudSatellitePipeline")

# ==================================================
# SCHEMA Y MODELO DE DATOS (Pydantic)
# ==================================================
class SatelliteReport(BaseModel):
    nivel_de_amenaza: str = Field(..., description="Categoría: CRITICO, ALTO, MEDIO, BAJO")
    probabilidad_porcentaje: float = Field(..., ge=0, le=100, description="Nivel de confianza de 0 a 100")
    anomalias_detectadas: List[str] = Field(default_factory=list, description="Lista de anomalías observadas")
    firmas_espectrales: str = Field(..., description="Análisis de firmas espectrales")
    recurso_detectado: str = Field(..., description="Recurso o terreno identificado")
    accion_recomendada: str = Field(..., description="Acción operativa sugerida")
    explicacion: str = Field(..., description="Justificación técnica detallada")

@dataclass
class APIConfig:
    api_key: str
    base_url: str = "https://api.meta.ai/v1"
    model: str = "muse-spark-1.3"
    temperature: float = 0.1
    max_tokens: int = 2048
    timeout: int = 30

# ==================================================
# PUNTO 1 Y 2: MODELO LIGERO INT8, ENERGÍA Y LATENCIA
# ==================================================
class EdgeLightweightFilter:
    """
    Modelo ligero cuantizado a INT8 para filtrar parches/ventanas en el borde,
    medir latencia/deadlines y estimar ahorro energético antes de escalar a la nube.
    """
    FEATURE_DIM = 16

    def __init__(self):
        self.fp32_model: Optional[tf.keras.Model] = None
        self.int8_bytes: Optional[bytes] = None
        self.interpreter: Optional[tf.lite.Interpreter] = None
        self.input_details = None
        self.output_details = None
        self.size_fp32_kb = 0.0
        self.size_int8_kb = 0.0

    @staticmethod
    def extract_patch_features(patch: np.ndarray) -> np.ndarray:
        """Extrae estadísticas compactas (16 rasgos) de un parche RGB (H, W, 3)."""
        arr = patch.astype(np.float32) / 255.0
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        # Índice verde-rojo aproximado y brillo
        brightness = (r + g + b) / 3.0
        excess_green = (2.0 * g - r - b)

        feats = np.array([
            r.mean(), r.std(), np.percentile(r, 90),
            g.mean(), g.std(), np.percentile(g, 90),
            b.mean(), b.std(), np.percentile(b, 90),
            brightness.mean(), brightness.std(), brightness.max(),
            excess_green.mean(), excess_green.std(), excess_green.min(), excess_green.max()
        ], dtype=np.float32)
        return feats

    def _build_synthetic_training_data(self, n_samples: int = 2400) -> Tuple[np.ndarray, np.ndarray]:
        """Genera datos sintéticos calibrados de parches normales vs. anómalos."""
        X = np.zeros((n_samples, self.FEATURE_DIM), dtype=np.float32)
        y = np.zeros((n_samples,), dtype=np.int32)

        for i in range(n_samples):
            is_anomaly = (i % 4 == 0)
            if not is_anomaly:
                # Cobertura normal (vegetación/suelo estable)
                X[i] = np.random.normal(loc=0.35, scale=0.12, size=self.FEATURE_DIM)
                X[i, 12] = np.random.normal(loc=0.18, scale=0.08)  # excess_green positivo
                y[i] = 0
            else:
                # Parche con alta variabilidad/contraste (incendio, desmonte, turbidez, etc.)
                X[i] = np.random.normal(loc=0.68, scale=0.22, size=self.FEATURE_DIM)
                X[i, 11] = np.random.uniform(0.85, 1.0)             # brillo pico alto
                X[i, 12] = np.random.normal(loc=-0.25, scale=0.15) # caída de verdor
                y[i] = 1

        return np.clip(X, -1.0, 1.5).astype(np.float32), y

    def train_and_quantize(self, output_dir: str = "."):
        os.makedirs(output_dir, exist_ok=True)
        X, y = self._build_synthetic_training_data()
        split = int(0.8 * len(X))
        X_train, X_val = X[:split], X[split:]
        y_train, y_val = y[:split], y[split:]

        self.fp32_model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(self.FEATURE_DIM,)),
            tf.keras.layers.Dense(20, activation="relu"),
            tf.keras.layers.Dense(10, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid")
        ])
        self.fp32_model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.005),
            loss="binary_crossentropy",
            metrics=["accuracy"]
        )
        self.fp32_model.fit(X_train, y_train, epochs=12, batch_size=64, verbose=0)

        fp32_path = os.path.join(output_dir, "edge_filter_fp32.keras")
        int8_path = os.path.join(output_dir, "edge_filter_int8.tflite")
        self.fp32_model.save(fp32_path)
        self.size_fp32_kb = os.path.getsize(fp32_path) / 1024.0
        acc_fp32 = np.mean((self.fp32_model.predict(X_val, verbose=0).ravel() >= 0.5).astype(int) == y_val)

        def representative_dataset():
            for i in range(min(200, len(X_train))):
                yield [X_train[i:i+1]]

        converter = tf.lite.TFLiteConverter.from_keras_model(self.fp32_model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = representative_dataset
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8

        self.int8_bytes = converter.convert()
        with open(int8_path, "wb") as f:
            f.write(self.int8_bytes)
        self.size_int8_kb = len(self.int8_bytes) / 1024.0

        self.interpreter = tf.lite.Interpreter(model_content=self.int8_bytes)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()[0]
        self.output_details = self.interpreter.get_output_details()[0]

        probs_int8 = np.array([self.predict_int8(x) for x in X_val])
        acc_int8 = np.mean((probs_int8 >= 0.5).astype(int) == y_val)

        logger.info(
            f"Filtro INT8 listo | FP32: {self.size_fp32_kb:.2f} KB ({acc_fp32*100:.1f}%) "
            f"-> INT8: {self.size_int8_kb:.2f} KB ({acc_int8*100:.1f}%)"
        )

    def load_quantized(self, path: str = "edge_filter_int8.tflite"):
        """Carga un modelo TFLite INT8 ya convertido, evitando reentrenar."""
        with open(path, "rb") as f:
            self.int8_bytes = f.read()
        self.size_int8_kb = len(self.int8_bytes) / 1024.0
        self.interpreter = tf.lite.Interpreter(model_content=self.int8_bytes)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()[0]
        self.output_details = self.interpreter.get_output_details()[0]
        logger.info(f"Modelo INT8 cargado desde '{path}' ({self.size_int8_kb:.2f} KB)")

    def predict_int8(self, features: np.ndarray) -> float:
        in_scale, in_zp = self.input_details["quantization"]
        out_scale, out_zp = self.output_details["quantization"]

        x_q = np.clip(np.round(features / in_scale + in_zp), -128, 127).astype(np.int8)
        x_q = np.expand_dims(x_q, axis=0)
        self.interpreter.set_tensor(self.input_details["index"], x_q)
        self.interpreter.invoke()
        y_q = self.interpreter.get_tensor(self.output_details["index"])[0, 0]
        return float((float(y_q) - out_zp) * out_scale)

    def evaluate_image_patches(
        self,
        img: PILImage.Image,
        grid: Tuple[int, int] = (4, 4),
        score_threshold: float = 0.55,
        deadline_ms: Optional[float] = None
    ) -> dict:
        """Divide la imagen en parches, mide latencia/deadlines y calcula ahorro energético."""
        rgb = img.convert("RGB")
        w, h = rgb.size
        cols, rows = grid
        pw, ph = max(1, w // cols), max(1, h // rows)

        scores = []
        latencies_ms = []

        for r_idx in range(rows):
            for c_idx in range(cols):
                left = c_idx * pw
                top = r_idx * ph
                right = w if c_idx == cols - 1 else (c_idx + 1) * pw
                bottom = h if r_idx == rows - 1 else (r_idx + 1) * ph

                patch = np.array(rgb.crop((left, top, right, bottom)))
                feats = self.extract_patch_features(patch)

                t0 = time.perf_counter()
                prob = self.predict_int8(feats)
                t1 = time.perf_counter()

                latencies_ms.append((t1 - t0) * 1000.0)
                scores.append(prob)

        latencies_arr = np.array(latencies_ms)
        scores_arr = np.array(scores)

        p50, p95, p99 = np.percentile(latencies_arr, [50, 95, 99])
        effective_deadline = deadline_ms if deadline_ms is not None else max(p95 * 1.2, 0.20)
        misses = int(np.sum(latencies_arr > effective_deadline))

        # Costos relativos: filtro local barato vs. escalado/análisis pesado
        COST_LOCAL = 0.08
        COST_HEAVY = 1.00
        triggered_patches = int(np.sum(scores_arr >= score_threshold))
        total_patches = len(scores_arr)

        energy_always_heavy = total_patches * COST_HEAVY
        energy_hybrid = total_patches * COST_LOCAL + triggered_patches * COST_HEAVY
        energy_savings_pct = (1.0 - (energy_hybrid / energy_always_heavy)) * 100.0

        return {
            "total_patches": total_patches,
            "triggered_patches": triggered_patches,
            "max_score": float(scores_arr.max()),
            "mean_score": float(scores_arr.mean()),
            "scores": scores_arr,
            "latencies_ms": latencies_arr,
            "p50_ms": float(p50),
            "p95_ms": float(p95),
            "p99_ms": float(p99),
            "deadline_ms": float(effective_deadline),
            "deadline_misses": misses,
            "energy_always_heavy": energy_always_heavy,
            "energy_hybrid": energy_hybrid,
            "energy_savings_pct": energy_savings_pct,
            "should_escalate_to_cloud": triggered_patches > 0
        }

# ==================================================
# NÚCLEO DE ANÁLISIS SATELITAL (REMOTO)
# ==================================================
class SatelliteAnalyzer:
    """Procesador de imágenes satelitales mediante modelos de visión-lenguaje."""

    SYSTEM_PROMPT = """
    Eres PRO.AGENTE, un sistema experto en observación terrestre mediante sensores ópticos,
    multiespectrales e imágenes SAR.
    Analiza exclusivamente la evidencia visible en la imagen.
    Devuelve ÚNICAMENTE un objeto JSON estricto acorde al esquema solicitado. Sin introducciones ni bloques adicionales.
    """

    PROMPT_TEMPLATE = """
    Analiza la imagen satelital proporcionada y clasifica el nivel de amenaza en:
    - CRITICO: Incendios masivos, inundaciones severas, erupciones volcánicas.
    - ALTO: Minería ilegal, deforestación extensa, contaminación severa.
    - MEDIO: Alteraciones ambientales moderadas, cambios en vegetación.
    - BAJO: Cobertura normal, sin anomalías relevantes.

    Esquema JSON requerido:
    {
      "nivel_de_amenaza": "CRITICO | ALTO | MEDIO | BAJO",
      "probabilidad_porcentaje": 85.0,
      "anomalias_detectadas": ["Anomalía 1"],
      "firmas_espectrales": "Descripción técnica",
      "recurso_detectado": "Descripción técnica",
      "accion_recomendada": "Acción inmediata",
      "explicacion": "Justificación técnica estructurada"
    }
    """

    def __init__(self, config: APIConfig):
        self.config = config
        self.session = self._build_session()

    def _build_session(self) -> requests.Session:
        session = requests.Session()
        retries = Retry(
            total=3,
            backoff_factor=1,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=frozenset(["POST"]),
            raise_on_status=False
        )
        adapter = HTTPAdapter(max_retries=retries)
        session.mount("https://", adapter)
        session.headers.update({
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json"
        })
        return session

    @staticmethod
    def get_image_sha256(image_path: str) -> str:
        sha256_hash = hashlib.sha256()
        with open(image_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()[:16]

    def analyze_image(self, image_path: str) -> Optional[SatelliteReport]:
        logger.info(f"Procesando telemetría de archivo: {image_path}")
        start_time = time.time()

        try:
            with PILImage.open(image_path) as img_meta:
                mime_type = img_meta.get_format_mimetype() or "image/jpeg"
            with open(image_path, "rb") as file:
                base64_img = base64.b64encode(file.read()).decode("utf-8")
        except Exception as err:
            logger.error(f"Fallo de lectura en archivo '{image_path}': {err}")
            return None

        payload = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "messages": [
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": self.PROMPT_TEMPLATE},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{mime_type};base64,{base64_img}",
                                "detail": "high"
                            }
                        }
                    ]
                }
            ]
        }

        try:
            response = self.session.post(
                f"{self.config.base_url}/chat/completions",
                json=payload,
                timeout=self.config.timeout
            )
            response.raise_for_status()

            raw_content = response.json()["choices"][0]["message"]["content"]
            logger.info(f"Análisis remoto finalizado en {time.time() - start_time:.2f}s")
            return self._parse_and_validate(raw_content)

        except requests.exceptions.HTTPError as http_err:
            status_code = http_err.response.status_code if http_err.response is not None else None
            if status_code == 402:
                logger.critical("Error HTTP 402: Payment Required. Se requiere configurar la facturación en la API.")
            else:
                logger.error(f"Error HTTP {status_code}: {http_err}")
            return None
        except Exception as err:
            logger.error(f"Error de ejecución en la solicitud: {err}")
            return None

    def _parse_and_validate(self, raw_text: str) -> Optional[SatelliteReport]:
        try:
            match = re.search(r"\{.*\}", raw_text, re.DOTALL)
            if not match:
                raise ValueError("Respuesta sin formato JSON interpretable.")

            data = json.loads(match.group(0))
            return SatelliteReport(**data)

        except (ValidationError, json.JSONDecodeError, ValueError) as err:
            logger.error(f"Fallo en la validación de esquema Pydantic: {err}")
            return None

# ==================================================
# MÉTRICAS Y VISUALIZACIÓN DE BORDE + REPORTE FINAL
# ==================================================
def plot_edge_metrics(edge_metrics: dict):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(edge_metrics["latencies_ms"], marker="o", markersize=4, label="Latencia parche (ms)")
    axes[0].axhline(
        edge_metrics["deadline_ms"],
        color="red",
        linestyle="--",
        label=f"Deadline ({edge_metrics['deadline_ms']:.3f} ms)"
    )
    axes[0].set_title("Latencia por parche (Filtro INT8)")
    axes[0].set_xlabel("Índice de parche")
    axes[0].set_ylabel("Tiempo (ms)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].bar(
        ["Siempre pesado", "Híbrido (INT8 + escalado)"],
        [edge_metrics["energy_always_heavy"], edge_metrics["energy_hybrid"]]
    )
    axes[1].set_title("Consumo energético relativo estimado")
    axes[1].set_ylabel("Unidades relativas de energía")
    axes[1].grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.show()

def render_dashboard(
    report: SatelliteReport,
    image_path: str,
    execution_time: float,
    image_hash: str,
    edge_metrics: Optional[dict] = None
):
    """Genera un reporte técnico estilizado tipo terminal de control."""
    img = PILImage.open(image_path)
    prob = report.probabilidad_porcentaje
    bars = int(prob // 5)
    progress_bar = f"[{'█' * bars}{'░' * (20 - bars)}] {prob:.1f}%"

    amenaza_map = {
        "CRITICO": "🔴 [ NIVELES CRÍTICOS - ALERTA ROJA ]",
        "ALTO":    "🟠 [ NIVELES ALTOS - ATENCIÓN REQUERIDA ]",
        "MEDIO":   "🟡 [ NIVELES MEDIOS - MONITOREO ACTIVO ]",
        "BAJO":    "🟢 [ NIVELES BAJOS - OPERACIÓN NORMAL ]"
    }

    amenaza_str = amenaza_map.get(report.nivel_de_amenaza.upper(), f"⚪ [ {report.nivel_de_amenaza.upper()} ]")
    ts_utc = f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S} UTC"

    print("\n" + "╔" + "═" * 78 + "╗")
    print("║          SISTEMA DE MONITOREO Y ANÁLISIS SATELITAL — PRO.AGENTE           ║")
    print("╠" + "═" * 78 + "╣")
    print(f"║ 📄 ARCHIVO AUDITADO  : {image_path:<52} ║")
    print(f"║ 📐 RESOLUCIÓN MATRIZ : {f'{img.width} x {img.height} px':<52} ║")
    print(f"║ 🔐 HASH IDENTIFICADOR: {image_hash:<52} ║")
    print(f"║ 🕒 TIMESTAMP PROCESO : {ts_utc:<52} ║")
    print(f"║ ⏱️ TIEMPO EJECUCIÓN  : {f'{execution_time:.2f} segundos':<52} ║")
    if edge_metrics:
        lat_txt = f"p50={edge_metrics['p50_ms']:.3f}ms p95={edge_metrics['p95_ms']:.3f}ms"
        ahorro_txt = (
            f"{edge_metrics['energy_savings_pct']:.1f}% "
            f"({edge_metrics['triggered_patches']}/{edge_metrics['total_patches']} parches)"
        )
        print(f"║ ⚡ LATENCIA BORDE INT8: {lat_txt:<52} ║")
        print(f"║ 🔋 AHORRO ENERGÉTICO : {ahorro_txt:<52} ║")
    print("╠" + "═" * 78 + "╣")
    print("║                             EVALUACIÓN DE RIESGO                          ║")
    print("╠" + "═" * 78 + "╣")
    print(f"║ 🚨 CLASIFICACIÓN    : {amenaza_str:<52} ║")
    print(f"║ 📊 NIVELES DE CONFIANZA: {progress_bar:<49} ║")
    print("╠" + "═" * 78 + "╣")
    print("║                             HALLAZGOS TÉCNICOS                            ║")
    print("╠" + "═" * 78 + "╣")

    print("║ 🔍 ANOMALÍAS REGISTRADAS:                                                 ║")
    if report.anomalias_detectadas:
        for item in report.anomalias_detectadas:
            print(f"║   • {item:<71} ║")
    else:
        print("║   • No se detectaron patrones anómalos significativos.                   ║")

    print("║                                                                           ║")
    print("║ 📡 FIRMAS ESPECTRALES E NDVI:                                             ║")
    print(f"║   {report.firmas_espectrales:<72} ║")

    print("║                                                                           ║")
    print("║ 🌍 IDENTIFICACIÓN DE COBERTURA / RECURSO:                                 ║")
    print(f"║   {report.recurso_detectado:<72} ║")

    print("╠" + "═" * 78 + "╣")
    print("║                       RECOMENDACIONES OPERATIVAS                          ║")
    print("╠" + "═" * 78 + "╣")
    print(f"║ 🛡 PROTOCOLO SUGERIDO : {report.accion_recomendada:<51} ║")
    print("║                                                                           ║")
    print("║ 📝 JUSTIFICACIÓN TÉCNICA:                                                 ║")

    words = report.explicacion.split()
    line = "║   "
    for word in words:
        if len(line) + len(word) + 1 > 76:
            print(line.ljust(79) + "║")
            line = "║   " + word
        else:
            line += (" " if line != "║   " else "") + word
    if line != "║   ":
        print(line.ljust(79) + "║")

    print("╚" + "═" * 78 + "╝\n")
    display(img)

# ==================================================
# PUNTO DE ENTRADA PRINCIPAL
# ==================================================
if __name__ == "__main__":
    if userdata is None or files is None:
        raise SystemExit(
            "Este script está diseñado para Google Colab. "
            "Para la versión web ejecuta 'python app.py'."
        )

    try:
        api_key = userdata.get('MODEL_API_KEY')
    except Exception:
        api_key = None

    if not api_key:
        logger.error("Falta la credencial 'MODEL_API_KEY' en los secretos de Google Colab.")
    else:
        edge_filter = EdgeLightweightFilter()
        edge_filter.train_and_quantize()

        config = APIConfig(api_key=api_key)
        analyzer = SatelliteAnalyzer(config)

        print("Sube la imagen satelital para la auditoría técnica...")
        uploaded = files.upload()

        if uploaded:
            image_path = list(uploaded.keys())[0]
            img_obj = PILImage.open(image_path)

            # Paso 1 y 2: Filtrado local INT8, latencia y ahorro energético
            edge_metrics = edge_filter.evaluate_image_patches(
                img_obj,
                grid=(4, 4),
                score_threshold=0.55
            )
            plot_edge_metrics(edge_metrics)

            logger.info(
                f"Borde INT8 -> p50: {edge_metrics['p50_ms']:.3f} ms, p95: {edge_metrics['p95_ms']:.3f} ms, "
                f"misses: {edge_metrics['deadline_misses']}, ahorro energía: {edge_metrics['energy_savings_pct']:.1f}%"
            )

            # Escalado condicional al modelo remoto
            if edge_metrics["should_escalate_to_cloud"]:
                start_t = time.time()
                img_hash = analyzer.get_image_sha256(image_path)
                report = analyzer.analyze_image(image_path)
                exec_time = time.time() - start_t

                if report:
                    render_dashboard(report, image_path, exec_time, img_hash, edge_metrics)
                else:
                    logger.error("No se pudo generar el reporte debido a un fallo en el pipeline remoto.")
            else:
                logger.info(
                    "El filtro INT8 no detectó parches sospechosos por encima del umbral; "
                    "se omite la llamada remota para ahorrar energía y ancho de banda."
                )
        else:
            logger.warning("No se proporcionó ningún archivo de imagen.")