from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

from app import _build_local_report, _edge, _edge_error
from untitled6 import EdgeLightweightFilter


def simulate_patch_anomalies(
    img: Image.Image, cols: int = 4, rows: int = 4, target_cells: tuple[tuple[int, int], ...] = ((1, 2), (2, 1))
) -> Image.Image:
    """Simula alteraciones locales (suelo expuesto/sedimento) en celdas (fila, col) 0-indexed."""
    out = img.convert("RGB").copy()
    w, h = out.size
    pw, ph = max(1, w // cols), max(1, h // rows)
    draw = ImageDraw.Draw(out)

    for r_idx, c_idx in target_cells:
        if 0 <= r_idx < rows and 0 <= c_idx < cols:
            left = c_idx * pw
            top = r_idx * ph
            right = w if c_idx == cols - 1 else (c_idx + 1) * pw
            bottom = h if r_idx == rows - 1 else (r_idx + 1) * ph

            patch = np.asarray(out.crop((left, top, right, bottom)), dtype=np.float32)
            # Sube rojo/brillo y reduce verdor relativo para simular remoción/sedimentos
            patch[..., 0] = np.clip(patch[..., 0] * 1.28 + 35, 0, 255)
            patch[..., 1] = np.clip(patch[..., 1] * 0.72, 0, 255)
            patch[..., 2] = np.clip(patch[..., 2] * 0.85, 0, 255)

            sim_patch = Image.fromarray(patch.astype(np.uint8))
            out.paste(sim_patch, (left, top))
            draw.rectangle([left, top, right - 1, bottom - 1], outline=(255, 80, 80), width=2)

    return out


def run_test(nasa_image_path: str, cols: int = 4, rows: int = 4, threshold: float = 0.55) -> None:
    if _edge is None:
        filt = EdgeLightweightFilter()
        filt.train_and_quantize("models")
        edge = filt
        if _edge_error:
            print("Aviso previo del servidor:", _edge_error)
    else:
        edge = _edge

    original = Image.open(nasa_image_path)
    simulated = simulate_patch_anomalies(original, cols=cols, rows=rows)

    sim_out_path = Path("samples") / "nasa_simulada.png"
    sim_out_path.parent.mkdir(exist_ok=True)
    simulated.save(sim_out_path)

    for label, current_img, fname in [
        ("ORIGINAL NASA", original, Path(nasa_image_path).name),
        ("SIMULADA (PARCHES ALTERADOS)", simulated, sim_out_path.name),
    ]:
        metrics = edge.evaluate_image_patches(
            current_img, grid=(cols, rows), score_threshold=threshold
        )
        meta = {
            "filename": fname,
            "width": current_img.width,
            "height": current_img.height,
            "sha256": "prueba_local_nasa",
            "timestamp": "simulación local",
            "grid_cols": cols,
            "grid_rows": rows,
            "threshold": threshold,
        }
        report, audit_text = _build_local_report(current_img, metrics, meta, total_time_s=0.05)

        print(f"\n=== {label} ===")
        print(
            f"Parches activados: {metrics['triggered_patches']}/{metrics['total_patches']} | "
            f"Max score: {metrics['max_score']:.3f} | "
            f"Ahorro energético: {metrics['energy_savings_pct']:.1f}% | "
            f"Nivel: {report['nivel_de_amenaza']} ({report['probabilidad_porcentaje']}%)"
        )
        print("Hallazgos:", report["anomalias_detectadas"])

    print(f"\nImagen simulada guardada en: {sim_out_path} (puedes subirla también a la web en 127.0.0.1:8000)")


if __name__ == "__main__":
    # Cambia la ruta por una de tus imágenes de la NASA
    sample_file = "samples/OIP.jpg"
    if not Path(sample_file).exists():
        print(f"Coloca tu imagen de la NASA en '{sample_file}' o cambia 'sample_file' en test_nasa_sim.py.")
    else:
        run_test(sample_file, cols=4, rows=4, threshold=0.55)