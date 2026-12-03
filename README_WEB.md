# PRO.AGENTE — Observatorio Satelital (versión web)

Dashboard web que ejecuta el pipeline **Edge–Cloud** de análisis satelital:
un filtro INT8 de TensorFlow Lite corre en el "borde" (tu equipo), mide
latencia y ahorro energético, y solo si hay parches sospechosos escala al
modelo remoto de visión-lenguaje.

La interfaz muestra en vivo:

- Nivel de amenaza y confianza (anillo).
- Latencia p50 / p95 / p99 y *deadline misses*.
- Ahorro energético frente a "siempre pesado".
- Mapa de calor de scores por parche.
- Gráficas de latencia, score y consumo.
- Reporte remoto (anomalías, firmas espectrales, acción recomendada).

---

## Inicio rápido

### macOS (este equipo)

```sh
./run_web.sh
```

Abre <http://127.0.0.1:8000> en el navegador. El lanzador usa `.venv_mac`
(TensorFlow 2.16.2 para Apple Silicon) y avisa si el puerto 8000 está ocupado.

```sh
# Si otro proceso ocupa el puerto, el script muestra su PID:
lsof -nP -iTCP:8000 -sTCP:LISTEN
kill <PID>
```

### Windows

```bat
run_web.bat
```

Si prefieres hacerlo a mano:

```bat
.venv\Scripts\python.exe app.py
```

> **Importante:** usa siempre el entorno virtual. El Python global tiene
> NumPy 2.x, incompatible con TensorFlow 2.15/2.16.

### Crear el entorno desde cero

```sh
# macOS arm64
python3 -m venv .venv_mac
.venv_mac/bin/python -m pip install -r requirements-web.txt
.venv_mac/bin/python -m pip install "tensorflow==2.16.2" "numpy<2"
```

---

## Uso

1. Arrastra una imagen satelital (JPG, PNG o WEBP, máximo 20 MB) o haz clic
   en la zona de carga.
2. Ajusta la cuadrícula (columnas × filas) y el umbral de escalado.
3. Opcional: pega una API key del modelo remoto.
4. Pulsa **Analizar imagen**.

Las métricas del borde siempre se calculan. El análisis remoto solo se
ejecuta si el filtro INT8 detecta parches sobre el umbral **y** hay una API
key configurada.

Hay dos imágenes de prueba en `samples/`:

- `sample_satellite.png`: escena normal (no escala a la nube).
- `sample_anomaly.png`: escena con anomalía (escala si hay API key).

---

## Modelo remoto (opcional)

El backend lee la configuración de variables de entorno:

| Variable        | Valor por defecto          |
| --------------- | -------------------------- |
| `MODEL_API_KEY` | *(vacío)*                  |
| `MODEL_BASE_URL`| `https://api.meta.ai/v1`   |
| `MODEL_NAME`    | `muse-spark-1.3`           |

También puedes pegar la API key en el formulario: se envía solo con esa
petición y no se guarda en disco.

Ejemplo en PowerShell:

```powershell
$env:MODEL_API_KEY = "tu-api-key"
$env:MODEL_BASE_URL = "https://tu-proveedor/v1"
$env:MODEL_NAME = "tu-modelo"
.\.venv\Scripts\python.exe app.py
```

Si el proveedor no responde, la app muestra el error y mantiene las métricas
del borde.

---

## API

| Método | Ruta           | Descripción                              |
| ------ | -------------- | ---------------------------------------- |
| GET    | `/`            | Dashboard.                               |
| GET    | `/api/health`  | Estado del modelo INT8 y del entorno.    |
| POST   | `/api/analyze` | Analiza una imagen (`multipart/form-data`). |

Campos de `/api/analyze`:

- `file` (obligatorio): imagen.
- `grid_cols` (por defecto `4`).
- `grid_rows` (por defecto `4`).
- `threshold` (por defecto `0.55`).
- `api_key` (opcional).

Colores de las zonas sobre tierra: **verde** si `score < umbral`,
**amarillo** si `umbral ≤ score < max(0.70, umbral + 0.15)` y **rojo** desde
ese último valor. El agua se muestra en azul y nunca cuenta como minería.

Respuesta:

```json
{
  "image": { "filename": "...", "width": 640, "height": 480, "format": "PNG", "sha256": "...", "size_bytes": 123 },
  "edge": {
    "total_patches": 16,
    "triggered_patches": 8,
    "max_score": 0.906,
    "mean_score": 0.443,
    "p50_ms": 0.038,
    "p95_ms": 0.05,
    "p99_ms": 0.059,
    "deadline_ms": 0.2,
    "deadline_misses": 0,
    "energy_always_heavy": 16.0,
    "energy_hybrid": 9.28,
    "energy_savings_pct": 42.0,
    "should_escalate_to_cloud": true,
    "scores": [0.0, 0.0, 0.883, "..."],
    "latencies_ms": [0.038, 0.041, "..."]
  },
  "edge_time_s": 0.003,
  "remote": { "attempted": true, "ok": true, "configured": true, "error": null },
  "remote_time_s": 0.8,
  "report": { "nivel_de_amenaza": "ALTO", "probabilidad_porcentaje": 87.5, "...": "..." },
  "config": { "grid_cols": 4, "grid_rows": 4, "threshold": 0.55 }
}
```

`report` es `null` cuando no se ejecutó el modelo remoto.

---

## Estructura

```
.
├── app.py                 # Backend FastAPI
├── untitled6.py           # Pipeline Edge-Cloud (también corre en Colab)
├── train_filter.py        # Reentrena el filtro INT8 de 16 rasgos
├── DATASET.md             # Cómo etiquetar imágenes de tierra/minería
├── run_web.sh             # Lanzador para macOS
├── run_web.bat            # Lanzador para Windows
├── requirements-web.txt   # Dependencias de la versión web
├── models/
│   ├── edge_filter_int8.tflite   # Modelo de borde cacheado
│   └── edge_filter_fp32.keras    # Modelo base (respaldo)
├── samples/               # Imágenes de prueba
└── static/
    ├── index.html
    ├── styles.css
    ├── app.js
    └── vendor/chart.umd.min.js
```

Si borras `models/edge_filter_int8.tflite`, el backend entrena el modelo al
arrancar (unos segundos) y lo guarda de nuevo en `models/`.

---

## Reentrenar el filtro INT8

El modelo original se entrenaba con ruido gaussiano sintético. Para usar
imágenes reales de tierra, sigue [DATASET.md](DATASET.md) y ejecuta:

```sh
.venv_mac/bin/python train_filter.py --dry-run
.venv_mac/bin/python train_filter.py --data-dir data/images
```

Sin imágenes etiquetadas, el script usa un **bootstrap sintético** a partir de
`samples/` solo para verificar el pipeline. El resultado se guarda en
`models/training_report.json`, con copia de seguridad del modelo anterior en
`models/backups/<fecha>/`. Después de entrenar, **reinicia** `./run_web.sh`.

> En macOS con TensorFlow 2.16 el convertidor falla si convierte un modelo
> Keras con variables. `train_filter.py` congela los pesos como constantes antes
> de cuantizar; no cambies ese paso.

---

## Solución de problemas

- **`numpy.core.umath failed to import`** → estás usando el Python global con
  NumPy 2.x. Ejecuta con `.venv\Scripts\python.exe`.
- **`Error HTTP 405` al analizar** → la página no está siendo servida por
  `app.py` (por ejemplo, Live Server, `file://` u otro puerto). Ejecuta
  `run_web.bat` y abre <http://127.0.0.1:8000>. El dashboard ahora muestra un
  aviso cuando detecta este caso.
- **Puerto 8000 ocupado** → cambia el puerto:
  `uvicorn app:app --host 127.0.0.1 --port 8001`
- **El análisis remoto no se ejecuta** → revisa la API key, la URL base y que
  el filtro haya marcado parches sobre el umbral.
- **Imagen rechazada** → formatos válidos: JPG, PNG, WEBP; máximo 20 MB.
