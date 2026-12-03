# Cómo entrenar el detector con imágenes de tierra

El modelo que usa `app.py` es un filtro **INT8 de 16 rasgos**: no ve la imagen
completa, sino estadísticas de cada parche (medias, desviaciones y percentiles
de R/G/B, brillo y ExG). Por eso puedes entrenarlo con imágenes etiquetadas a
nivel de imagen o de parche sin cambiar `app.py`.

> Estado actual: no tenías imágenes etiquetadas, así que generé un modelo de
> **bootstrap sintético** con `samples/` para dejar el pipeline funcionando.
> Es un demo: **no es un detector validado de minería ilegal**.

---

## 1. Preparar tus imágenes

Crea esta estructura:

```
data/images/
├── normal/          # escenas sin minería (bosque, suelo estable, cultivo, agua…)
│   ├── escena_001.jpg
│   └── escena_002.png
└── mineria/         # escenas con minería confirmada o claramente visible
    ├── mina_001.jpg
    └── mina_002.png
```

Formatos: JPG, PNG, WEBP, BMP, TIFF. Se aceptan también los alias
`no_mineria`/`sano` y `mineria_ilegal`/`anomalia`.

Cada imagen se divide con la misma cuadrícula del dashboard (por defecto
**4 × 4** = 16 parches). Todos los parches de una imagen heredan la clase de la
carpeta. Los parches de agua se fuerzan a clase `0`: el agua nunca es minería y
además el dashboard la enmascara con círculos/celdas azules.

### Etiquetas por parche (opcional)

Si solo algunas zonas de una imagen son minería, añade `data/images/labels.csv`:

```csv
image,index,label
escena_001.jpg,2,1
escena_001.jpg,3,1
escena_001.jpg,6,1
```

- `index` es el parche en orden de fila, empezando en **0** (fila 0, col 0 = 0;
  fila 0, col 1 = 1; …; fila 3, col 3 = 15).
- `label`: `1` = minería, `0` = normal.
- Las etiquetas del CSV sobrescriben la clase de la carpeta.
- Hay un ejemplo en `data/images/labels.example.csv`.

---

## 2. Entrenar

```sh
# Comprobar cuántas muestras se generan, sin escribir nada
.venv_mac/bin/python train_filter.py --dry-run

# Entrenamiento real con tus imágenes
.venv_mac/bin/python train_filter.py --data-dir data/images --epochs 25

# Si además quieres mezclar el bootstrap de samples/
.venv_mac/bin/python train_filter.py --data-dir data/images --bootstrap
```

Opciones útiles:

| Opción | Qué hace |
| ------ | -------- |
| `--cols`, `--rows` | Cuadrícula; debe coincidir con la que usarás en la interfaz (4 × 4 por defecto). |
| `--augment N` | Variantes de brillo/contraste/ruido por parche (6 por defecto). |
| `--threshold` | No existe: el umbral se sugiere al final; ajústalo en la interfaz. |
| `--no-balance` | No equilibra clases; usa pesos de clase durante el entrenamiento. |
| `--max-samples` | Tope de muestras tras balancear (20000 por defecto). |
| `--dry-run` | Solo prepara datos e imprime conteos. |

Salidas en `models/`:

- `edge_filter_int8.tflite` → modelo que carga `app.py` al arrancar.
- `edge_filter_fp32.keras` → modelo base legible.
- `training_report.json` → métricas, matriz de confusión y **umbral sugerido**.
- `backups/<fecha>/` → modelos anteriores, por si quieres volver.

Después de entrenar:

```sh
./run_web.sh
```

y recarga con **Cmd + Shift + R**.

---

## 3. Verificar que el modelo sirve

En `models/training_report.json` revisa:

- `fp32` e `int8`: accuracy/precision/recall/f1 similares (diferencia < 0.05).
- `samples`: `sample_satellite.png` debe dar **0 parches sobre umbral** y
  `sample_anomaly.png` debe dar **8**.
- `umbral_sugerido`: escríbelo en el campo *Umbral* del dashboard.

Señales de alerta:

- F1 perfecto (1.0) con pocas imágenes → probable sobreajuste; añade más datos.
- La escena normal marca parches → etiqueta esos parches como `0` en el CSV.
- El agua marca minería → comprueba que esos parches estén como `0`; la regla
  RGB de `app.py` y del frontend ya los excluye igualmente.

---

## 4. Dónde conseguir datos (opciones públicas)

No encontré un dataset abierto y específico de **minería ilegal** con etiquetas
listas. Estos son proxies de **cambio de cobertura / deforestación**, útiles para
empezar, pero hay que revisar visualmente qué zonas son realmente minería:

- `remote-sensing-ense3-grenoble-inp/deforestation-amazon` — serie temporal
  Sentinel-2 de la Amazonía.
- `Duo1111/Deforestation` — imágenes con etiqueta de deforestación.
- `brianhuster/deforestation-activity-detection-for-yolo` — actividad de
  deforestación con anotaciones.
- `itskaouther/sentinel2_arc_of-deforestation_resolution_10m` — Sentinel-2 a 10 m.

Puedes descargarlos con `huggingface-cli dataset download <id>` o desde
<https://huggingface.co/datasets>. El análisis de la app **no usa internet**;
estos datos solo se emplean para entrenar offline.

Búsquedas que suelen dar mejores resultados: *artisanal gold mining Sentinel-2*,
*mining land cover change Amazon*, *mine site detection satellite labels*.

### Recomendación mínima

- 30–50 imágenes por clase para un primer modelo útil; 100+ es mejor.
- Mezcla regiones, estaciones y sensores distintos para evitar que el modelo
  aprenda el color de una sola zona.
- Reserva ~20% de las imágenes solo para validar. El script ya separa 80/20.

---

## 5. Por qué el modelo anterior fallaba

`untitled6.py::_build_synthetic_training_data` generaba vectores con
`np.random.normal`: ruido sin relación con imágenes de tierra. Por eso los
scores salían casi binarios (`0.004` o `~0.88`). `train_filter.py`, en cambio,
extrae los **mismos 16 rasgos** de parches reales con
`EdgeLightweightFilter.extract_patch_features`, así que el contrato con
`app.py` no cambia: entrada `float32[16]`, salida `sigmoid`, TFLite INT8 de
~3 KB y latencia mínima.
