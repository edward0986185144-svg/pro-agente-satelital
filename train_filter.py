"""Entrena el filtro INT8 de 16 rasgos usado por app.py.

Dos modos:

1. Con imágenes etiquetadas (recomendado):
   data/images/normal/*.jpg|png|...  -> clase 0 (sin minería)
   data/images/mineria/*.jpg|png|... -> clase 1 (minería)

   Opcionalmente, etiquetas por parche en data/images/labels.csv:
       image,index,label
       escena1.jpg,2,1
       escena1.jpg,3,1
   `index` es el parche en orden fila (0-based), con la misma cuadrícula que app.py.

2. Bootstrap (cuando no hay imágenes etiquetadas): usa samples/sample_satellite.png
   como escena normal y samples/sample_anomaly.png con positivos simulados en los
   índices 2,3,6,7,10,11,14,15. Además genera positivos sintéticos alterando
   parches de tierra de la escena normal. ES SOLO UN DEMO, no un detector real.

Uso (macOS):
    .venv_mac/bin/python train_filter.py
    .venv_mac/bin/python train_filter.py --data-dir data/images --epochs 25
    .venv_mac/bin/python train_filter.py --dry-run

El modelo se guarda en models/edge_filter_int8.tflite con copia de seguridad
en models/backups/<fecha>/. Después de entrenar, reinicia app.py para que
cargue el modelo nuevo.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import tensorflow as tf  # noqa: E402

from untitled6 import EdgeLightweightFilter  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
FOLDER_ALIASES = {
    0: ("normal", "no_mineria", "sano"),
    1: ("mineria", "mineria_ilegal", "anomalia"),
}
BOOTSTRAP_POSITIVE_INDICES = {2, 3, 6, 7, 10, 11, 14, 15}


def resolve_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (ROOT / path).resolve()


def iter_images(folder: Path) -> Iterable[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTS
    )


def split_patches(img: Image.Image, cols: int, rows: int) -> Iterable[Tuple[int, Image.Image]]:
    """Misma geometría que EdgeLightweightFilter.evaluate_image_patches y app.py."""
    w, h = img.size
    pw, ph = max(1, w // cols), max(1, h // rows)
    for r in range(rows):
        for c in range(cols):
            left, top = c * pw, r * ph
            right = w if c == cols - 1 else (c + 1) * pw
            bottom = h if r == rows - 1 else (r + 1) * ph
            yield r * cols + c, img.crop((left, top, right, bottom))


def features_from_patch(patch) -> np.ndarray:
    """Los mismos 16 rasgos que usa app.py en producción."""
    return EdgeLightweightFilter.extract_patch_features(np.asarray(patch))


def is_water(feats: np.ndarray) -> bool:
    """Regla RGB idéntica a app.py::_classify_patch, sobre medias de los rasgos."""
    r, g, b, brightness = feats[0], feats[3], feats[6], feats[9]
    return bool(b >= r * 0.95 and b >= g * 0.9 and brightness < 0.55)


def land_class(feats: np.ndarray) -> str:
    """Etiqueta orientativa del parche; el agua nunca cuenta como minería."""
    if is_water(feats):
        return "agua"
    r, g, brightness = feats[0], feats[3], feats[9]
    exg = feats[12]
    if exg >= 0.05 and brightness < 0.62:
        return "vegetacion"
    if r >= g and brightness >= 0.32:
        return "suelo_desnudo"
    return "mixto"


def augment_patch(patch: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Variaciones suaves de iluminación/contraste/ruido antes de extraer rasgos."""
    arr = np.asarray(patch, dtype=np.float32)
    contrast = rng.uniform(0.90, 1.10)
    brightness = rng.uniform(0.85, 1.15)
    arr = (arr - 127.5) * contrast + 127.5
    arr = arr * brightness
    arr += rng.normal(0.0, 4.0, size=arr.shape)
    arr += rng.normal(0.0, 6.0, size=(1, 1, 3))
    return np.clip(arr, 0, 255).astype(np.uint8)


def simulate_mining(patch: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Degrada un parche de tierra a suelo expuesto/sedimento (bootstrap demo)."""
    arr = np.asarray(patch, dtype=np.float32).copy()
    # Firma parecida a sample_anomaly.png: rojo alto, verde bajo, azul muy bajo.
    soil = np.array(
        [rng.uniform(185, 235), rng.uniform(70, 125), rng.uniform(35, 85)],
        dtype=np.float32,
    )
    alpha = rng.uniform(0.70, 0.95)
    arr = arr * (1.0 - alpha) + soil * alpha
    speckle = rng.random(arr.shape[:2]) < rng.uniform(0.08, 0.30)
    arr[speckle] = np.clip(arr[speckle] + rng.uniform(20.0, 60.0), 0, 255)
    means = arr.mean(axis=(0, 1), keepdims=True)
    arr = (arr - means) * rng.uniform(1.10, 1.35) + means
    return np.clip(arr, 0, 255).astype(np.uint8)


def load_label_overrides(path: Path) -> Dict[Tuple[str, int], int]:
    if not path.is_file():
        return {}
    overrides: Dict[Tuple[str, int], int] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            try:
                name = Path(str(row["image"]).strip()).name
                idx = int(str(row["index"]).strip())
                label = 1 if int(str(row["label"]).strip()) > 0 else 0
            except (KeyError, TypeError, ValueError):
                continue
            overrides[(name, idx)] = label
    return overrides


def add_record(
    records: List[Tuple[np.ndarray, int]],
    patch,
    label: int,
    augment: int,
    rng: np.random.Generator,
    stats: Counter,
    override: Optional[int] = None,
) -> None:
    feats = features_from_patch(patch)
    cls = land_class(feats)
    stats[cls] += 1
    # El agua se etiqueta como negativa: nunca es minería.
    final_label = 0 if cls == "agua" else (label if override is None else override)

    records.append((feats, final_label))
    for _ in range(max(0, augment)):
        aug = augment_patch(np.asarray(patch), rng)
        records.append((features_from_patch(aug), final_label))


def collect_folder_data(
    data_dir: Path,
    cols: int,
    rows: int,
    augment: int,
    rng: np.random.Generator,
    stats: Counter,
    overrides: Dict[Tuple[str, int], int],
) -> List[Tuple[np.ndarray, int]]:
    records: List[Tuple[np.ndarray, int]] = []
    for label, aliases in FOLDER_ALIASES.items():
        for name in aliases:
            folder = data_dir / name
            for image_path in iter_images(folder):
                with Image.open(image_path) as opened:
                    img = opened.convert("RGB")
                for idx, patch in split_patches(img, cols, rows):
                    add_record(
                        records,
                        patch,
                        int(label),
                        augment,
                        rng,
                        stats,
                        overrides.get((image_path.name, idx)),
                    )
    return records


def collect_bootstrap(
    cols: int,
    rows: int,
    augment: int,
    rng: np.random.Generator,
    stats: Counter,
) -> Tuple[List[Tuple[np.ndarray, int]], Dict[str, int]]:
    records: List[Tuple[np.ndarray, int]] = []
    details: Dict[str, int] = {"synthetic_positives": 0}

    normal_path = ROOT / "samples" / "sample_satellite.png"
    anomaly_path = ROOT / "samples" / "sample_anomaly.png"

    normal_patches = []
    if normal_path.is_file():
        with Image.open(normal_path) as opened:
            img = opened.convert("RGB")
        normal_patches = list(split_patches(img, cols, rows))
        for _idx, patch in normal_patches:
            add_record(records, patch, 0, augment, rng, stats)
            # Endurece los negativos de suelo desnudo: no todo suelo es minería.
            if land_class(features_from_patch(patch)) == "suelo_desnudo":
                for _ in range(max(0, augment)):
                    aug = augment_patch(np.asarray(patch), rng)
                    add_record(records, aug, 0, 0, rng, stats)

        # Positivos sintéticos: misma tierra, pero con firma de suelo expuesto.
        for _idx, patch in normal_patches:
            if land_class(features_from_patch(patch)) == "agua":
                continue
            for _ in range(max(1, augment // 2)):
                altered = simulate_mining(np.asarray(patch), rng)
                add_record(records, altered, 1, 0, rng, stats)
                details["synthetic_positives"] += 1

    if anomaly_path.is_file():
        with Image.open(anomaly_path) as opened:
            img = opened.convert("RGB")
        for idx, patch in split_patches(img, cols, rows):
            label = 1 if idx in BOOTSTRAP_POSITIVE_INDICES else 0
            add_record(records, patch, label, augment, rng, stats)

    return records, details


def balance_dataset(
    X: np.ndarray, y: np.ndarray, rng: np.random.Generator, max_samples: int
) -> Tuple[np.ndarray, np.ndarray]:
    classes = np.unique(y)
    groups = [np.where(y == c)[0] for c in classes]
    target = max(len(group) for group in groups)
    chosen = []
    for group in groups:
        replace = len(group) < target
        chosen.append(rng.choice(group, size=target, replace=replace))
    idx = np.concatenate(chosen)
    rng.shuffle(idx)
    if len(idx) > max_samples:
        idx = rng.choice(idx, size=max_samples, replace=False)
    return X[idx], y[idx]


def binary_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict:
    pred = (probs >= threshold).astype(np.int32)
    tn = int(np.sum((y_true == 0) & (pred == 0)))
    fp = int(np.sum((y_true == 0) & (pred == 1)))
    fn = int(np.sum((y_true == 1) & (pred == 0)))
    tp = int(np.sum((y_true == 1) & (pred == 1)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (tp + tn) / max(1, len(y_true))
    return {
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def best_threshold(y_true: np.ndarray, probs: np.ndarray) -> Tuple[float, float]:
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.05, 0.96, 0.01):
        f1 = binary_metrics(y_true, probs, float(t))["f1"]
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return round(best_t, 2), round(float(best_f1), 4)


def build_model(learning_rate: float) -> tf.keras.Model:
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(EdgeLightweightFilter.FEATURE_DIM,)),
        tf.keras.layers.Dense(20, activation="relu"),
        tf.keras.layers.Dense(10, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    return model


def quantize_int8(
    model: tf.keras.Model, X_train: np.ndarray, rng: np.random.Generator
) -> bytes:
    """Convierte a INT8 usando los pesos ya entrenados como constantes.

    TF 2.16 + Keras 3 produce un error de MLIR (ReadVariableOp sin atributo
    'value') al convertir un modelo Keras directamente. Congelar los pesos en
    un ConcreteFunction evita ese problema y mantiene la misma arquitectura.
    """
    weights = [tf.constant(v.numpy(), dtype=tf.float32) for v in model.weights]
    if len(weights) != 6:
        raise RuntimeError("Se esperaban 6 pesos (3 Dense); se encontraron %d" % len(weights))
    w1, b1, w2, b2, w3, b3 = weights

    @tf.function(input_signature=[tf.TensorSpec([None, 16], tf.float32, name="input")])
    def inference(x):
        h = tf.nn.relu(tf.matmul(x, w1) + b1)
        h = tf.nn.relu(tf.matmul(h, w2) + b2)
        return tf.nn.sigmoid(tf.matmul(h, w3) + b3)

    concrete = inference.get_concrete_function()

    idx = list(rng.choice(len(X_train), size=min(500, len(X_train)), replace=False))
    # Incluye extremos por rasgo para que el rango de cuantización no se recorte.
    for j in range(X_train.shape[1]):
        idx.append(int(np.argmin(X_train[:, j])))
        idx.append(int(np.argmax(X_train[:, j])))
    idx = np.unique(idx)

    def representative_dataset():
        for i in idx:
            yield [X_train[i:i + 1].astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete])
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return converter.convert()


def sample_summary(model_path: Path, cols: int, rows: int) -> Dict[str, dict]:
    filt = EdgeLightweightFilter()
    filt.load_quantized(str(model_path))
    out: Dict[str, dict] = {}
    for name in ("sample_satellite.png", "sample_anomaly.png"):
        path = ROOT / "samples" / name
        if not path.is_file():
            continue
        with Image.open(path) as opened:
            img = opened.convert("RGB")
        metrics = filt.evaluate_image_patches(img, grid=(cols, rows), score_threshold=0.55)
        scores = np.asarray(metrics["scores"], dtype=np.float32)
        out[name] = {
            "max_score": round(float(scores.max()), 4),
            "mean_score": round(float(scores.mean()), 4),
            "sobre_umbral_0_55": int(np.sum(scores >= 0.55)),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/images", help="Carpeta con normal/ y mineria/")
    parser.add_argument("--labels-csv", default=None, help="CSV opcional image,index,label")
    parser.add_argument("--bootstrap", action="store_true", help="Incluir bootstrap sintético")
    parser.add_argument("--no-bootstrap", action="store_true", help="Fallar si no hay imágenes")
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--augment", type=int, default=6, help="Variantes por parche")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.002)
    parser.add_argument("--no-balance", action="store_true")
    parser.add_argument("--max-samples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Solo preparar datos y métricas")
    args = parser.parse_args()

    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    data_dir = resolve_path(args.data_dir)
    output_dir = resolve_path(args.output_dir)
    labels_csv = resolve_path(args.labels_csv) if args.labels_csv else data_dir / "labels.csv"
    overrides = load_label_overrides(labels_csv)
    stats: Counter = Counter()

    records = collect_folder_data(
        data_dir, args.cols, args.rows, args.augment, rng, stats, overrides
    )
    used_bootstrap = False
    bootstrap_details: Dict[str, int] = {}
    if args.bootstrap or (not records and not args.no_bootstrap):
        extra, bootstrap_details = collect_bootstrap(
            args.cols, args.rows, args.augment, rng, stats
        )
        records.extend(extra)
        used_bootstrap = True

    if not records:
        raise SystemExit(
            "No hay imágenes para entrenar. Crea data/images/normal y data/images/mineria "
            "o ejecuta sin --no-bootstrap para usar el bootstrap sintético."
        )

    X = np.clip(
        np.stack([r[0] for r in records]).astype(np.float32), -1.0, 1.5
    )
    y = np.array([r[1] for r in records], dtype=np.int32)
    counts_before = Counter(y.tolist())

    if not args.no_balance:
        X, y = balance_dataset(X, y, rng, args.max_samples)

    order = rng.permutation(len(X))
    split = max(1, int(0.8 * len(order)))
    train_idx, val_idx = order[:split], order[split:]
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    # Asegura que la validación tenga ambas clases para métricas útiles.
    for cls in np.unique(y):
        if cls in np.unique(y_val):
            continue
        candidates = np.where(y_train == cls)[0]
        if len(candidates):
            i = candidates[0]
            X_val = np.vstack([X_val, X_train[i]])
            y_val = np.append(y_val, cls)
            X_train = np.delete(X_train, i, axis=0)
            y_train = np.delete(y_train, i)

    if data_dir.is_dir():
        source = f"{data_dir}" + (" + bootstrap sintético" if used_bootstrap else "")
    else:
        source = "bootstrap sintético (samples/)"
    print(f"Fuente de datos : {source}")
    print(f"Parches por clase RGB: {dict(stats)}")
    print(f"Muestras (clases 0/1): {dict(counts_before)} -> balanceadas {dict(Counter(y.tolist()))}")
    print(f"Train / validación  : {len(X_train)} / {len(y_val)}")

    if used_bootstrap:
        print(
            "\nAVISO: se usaron datos sintéticos/de demo. Este modelo sirve para "
            "verificar el pipeline, NO para detectar minería real. Añade imágenes "
            "etiquetadas en data/images/ para un entrenamiento real."
        )

    if args.dry_run:
        print("Dry-run: no se escribió ningún modelo.")
        return

    started = time.perf_counter()
    model = build_model(args.learning_rate)
    classes = np.unique(y_train)
    class_weight = None
    if not args.no_balance and len(classes) == 2:
        class_weight = {
            int(c): float(len(y_train) / (len(classes) * np.sum(y_train == c)))
            for c in classes
        }
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        )
    ]
    model.fit(
        X_train,
        y_train,
        validation_split=0.2,
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=0,
    )

    fp32_probs = model.predict(X_val, verbose=0).ravel()
    fp32_metrics = binary_metrics(y_val, fp32_probs)
    suggested_threshold, suggested_f1 = best_threshold(y_val, fp32_probs)
    tflite_bytes = quantize_int8(model, X_train, rng)

    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = output_dir / "backups" / timestamp
    backup_dir.mkdir(parents=True, exist_ok=True)
    for name in ("edge_filter_int8.tflite", "edge_filter_fp32.keras"):
        existing = output_dir / name
        if existing.is_file():
            shutil.copy2(existing, backup_dir / name)

    cand_keras = output_dir / "edge_filter_fp32.candidate.keras"
    cand_tflite = output_dir / "edge_filter_int8.candidate.tflite"
    model.save(cand_keras)
    cand_tflite.write_bytes(tflite_bytes)

    verifier = EdgeLightweightFilter()
    verifier.load_quantized(str(cand_tflite))
    int8_probs = np.array([verifier.predict_int8(x) for x in X_val], dtype=np.float32)
    if not np.all(np.isfinite(int8_probs)) or np.any(int8_probs < 0) or np.any(int8_probs > 1):
        raise RuntimeError("El modelo INT8 candidato dioScores inválidos; se conservó el anterior.")
    int8_metrics = binary_metrics(y_val, int8_probs)
    if int8_metrics["accuracy"] + 0.05 < fp32_metrics["accuracy"]:
        raise RuntimeError(
            "El INT8 candidato perdió demasiada precisión frente a FP32; "
            "se conservó el modelo anterior. Revisa los candidatos *.candidate.*"
        )

    os.replace(cand_tflite, output_dir / "edge_filter_int8.tflite")
    os.replace(cand_keras, output_dir / "edge_filter_fp32.keras")
    final_model = output_dir / "edge_filter_int8.tflite"

    report = {
        "generado_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "fuente": (
            "bootstrap"
            if used_bootstrap and not data_dir.is_dir()
            else "dataset+bootstrap" if used_bootstrap else "dataset"
        ),
        "usa_bootstrap": used_bootstrap,
        "bootstrap_detalles": bootstrap_details,
        "data_dir": str(data_dir) if data_dir.is_dir() else None,
        "labels_csv": str(labels_csv) if labels_csv.is_file() else None,
        "grid": {"cols": args.cols, "rows": args.rows},
        "parches_por_clase_rgb": dict(stats),
        "muestras_por_clase_antes_balance": {str(k): int(v) for k, v in counts_before.items()},
        "muestras_train": int(len(X_train)),
        "muestras_validacion": int(len(y_val)),
        "fp32": fp32_metrics,
        "int8": int8_metrics,
        "tamano_int8_kb": round(final_model.stat().st_size / 1024.0, 3),
        "umbral_sugerido": suggested_threshold,
        "f1_en_umbral_sugerido": suggested_f1,
        "tiempo_entrenamiento_s": round(time.perf_counter() - started, 2),
        "backup": str(backup_dir),
        "samples": sample_summary(final_model, args.cols, args.rows),
        "contrato": {
            "features": EdgeLightweightFilter.FEATURE_DIM,
            "salida": "sigmoid",
            "formato": "TFLite INT8 (entrada y salida int8)",
        },
    }
    if used_bootstrap:
        report["advertencia"] = (
            "Entrenamiento de demostración con datos sintéticos; no es un detector "
            "de minería ilegal validado."
        )
    (output_dir / "training_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\nResultado")
    print(f"  FP32 : accuracy={fp32_metrics['accuracy']:.3f} f1={fp32_metrics['f1']:.3f}")
    print(f"  INT8 : accuracy={int8_metrics['accuracy']:.3f} f1={int8_metrics['f1']:.3f}")
    print(f"  Tamaño INT8: {report['tamano_int8_kb']:.2f} KB")
    print(f"  Umbral sugerido en la interfaz: {suggested_threshold}")
    for name, summary in report["samples"].items():
        print(
            f"  {name}: max={summary['max_score']:.3f} "
            f"mean={summary['mean_score']:.3f} sobre_umbral={summary['sobre_umbral_0_55']}"
        )
    print(f"  Modelo: {final_model}")
    print(f"  Backup: {backup_dir}")
    print("\nReinicia el servidor para que app.py cargue el modelo nuevo:")
    print("  ./run_web.sh")


if __name__ == "__main__":
    main()
