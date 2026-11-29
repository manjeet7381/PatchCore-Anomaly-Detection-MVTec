
# =========================================================
# PROJECT 2: PATCHCORE PREDICTION
# MVTec AD - Bottle
# =========================================================

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import torch
import yaml

from anomalib.data import MVTecAD
from anomalib.models import Patchcore
from anomalib.engine import Engine


# ---------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(r"E:\Manjeet\Project 2")
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)

PATHS = CONFIG["paths"]

CHECKPOINT_DIR = Path(PATHS["checkpoint_dir"])
PREDICTION_DIR = Path(PATHS["prediction_dir"])

PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
HEATMAP_DIR = PREDICTION_DIR / "heatmaps"
HEATMAP_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# 2. ARGUMENTS
# ---------------------------------------------------------

parser = argparse.ArgumentParser(
    description="PatchCore anomaly prediction"
)

parser.add_argument(
    "--input",
    type=str,
    required=True,
    help="Input image path or directory"
)

parser.add_argument(
    "--checkpoint",
    type=str,
    default=None,
    help="Optional explicit checkpoint path"
)

args = parser.parse_args()

INPUT_PATH = Path(args.input)


# ---------------------------------------------------------
# 3. DEVICE
# ---------------------------------------------------------

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("=" * 65)
print("PATCHCORE PREDICTION")
print("=" * 65)
print("Device:", DEVICE)
print("Input:", INPUT_PATH)


# ---------------------------------------------------------
# 4. CHECK INPUT
# ---------------------------------------------------------

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"Input not found: {INPUT_PATH}"
    )


# ---------------------------------------------------------
# 5. FIND CHECKPOINT
# ---------------------------------------------------------

if args.checkpoint:
    CHECKPOINT_PATH = Path(args.checkpoint)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )
else:
    checkpoint_paths = list(
        CHECKPOINT_DIR.rglob("*.ckpt")
    )

    if not checkpoint_paths:
        checkpoint_paths = list(
            Path(PATHS["results_dir"]).rglob("*.ckpt")
        )

    if not checkpoint_paths:
        raise FileNotFoundError(
            "No PatchCore checkpoint found."
        )

    best = [
        p for p in checkpoint_paths
        if "best" in p.name.lower()
    ]

    CHECKPOINT_PATH = best[0] if best else checkpoint_paths[0]


print("\nCheckpoint:", CHECKPOINT_PATH)


# ---------------------------------------------------------
# 6. CREATE DATA MODULE
# ---------------------------------------------------------

datamodule = MVTecAD(
    root=Path(PATHS["dataset_root"]),
    category=CONFIG["dataset"]["category"],
    train_batch_size=CONFIG["dataset"]["train_batch_size"],
    eval_batch_size=CONFIG["dataset"]["test_batch_size"],
    num_workers=CONFIG["dataset"]["num_workers"],
)


# ---------------------------------------------------------
# 7. MODEL AND ENGINE
# ---------------------------------------------------------

model = Patchcore()

engine = Engine(
    default_root_dir=str(PREDICTION_DIR),
    logger=False,
)


# ---------------------------------------------------------
# 8. PREDICTION
# ---------------------------------------------------------

print("\nRunning prediction...")

predictions = engine.predict(
    model=model,
    datamodule=datamodule,
    ckpt_path=str(CHECKPOINT_PATH),
    return_predictions=True,
)

print("\nPrediction completed.")


# ---------------------------------------------------------
# 9. CONVERT TENSORS
# ---------------------------------------------------------

def to_numpy(value):
    if value is None:
        return None

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()

    if hasattr(value, "cpu"):
        try:
            return value.cpu().numpy()
        except Exception:
            pass

    return np.asarray(value)


def get_field(batch, field):
    if isinstance(batch, dict):
        return batch.get(field)

    return getattr(batch, field, None)


def get_scalar(value):
    arr = to_numpy(value)

    if arr is None:
        return None

    arr = np.asarray(arr).reshape(-1)

    if arr.size == 0:
        return None

    return arr[0].item()


def normalize_map(anomaly_map):
    arr = to_numpy(anomaly_map)

    if arr is None:
        return None

    arr = np.squeeze(arr)

    if arr.ndim != 2:
        return None

    arr = arr.astype(np.float32)

    mn = float(np.min(arr))
    mx = float(np.max(arr))

    if mx - mn > 1e-8:
        arr = (arr - mn) / (mx - mn)
    else:
        arr = np.zeros_like(arr)

    return arr


# ---------------------------------------------------------
# 10. SAVE OUTPUTS
# ---------------------------------------------------------

import cv2

records = []
prediction_count = 0

if predictions is None:
    print(
        "Anomalib returned no prediction objects. "
        "Check the prediction output directory."
    )
else:
    for batch_idx, batch in enumerate(predictions):

        scores = get_field(batch, "pred_score")
        labels = get_field(batch, "pred_label")
        maps = get_field(batch, "anomaly_map")
        masks = get_field(batch, "pred_mask")
        paths = get_field(batch, "image_path")

        scores_np = to_numpy(scores)
        labels_np = to_numpy(labels)
        maps_np = to_numpy(maps)
        masks_np = to_numpy(masks)

        if paths is None:
            paths_list = [f"prediction_{batch_idx}_{i}" for i in range(
                len(scores_np) if scores_np is not None else 1
            )]
        elif isinstance(paths, (str, Path)):
            paths_list = [str(paths)]
        else:
            paths_list = list(paths)

        n = len(paths_list)

        for i in range(n):

            prediction_count += 1

            image_path = Path(str(paths_list[i]))
            image_name = image_path.name

            score = (
                float(scores_np.reshape(-1)[i])
                if scores_np is not None
                else None
            )

            label = (
                int(labels_np.reshape(-1)[i])
                if labels_np is not None
                else None
            )

            status = (
                "ANOMALY"
                if label == 1
                else "NORMAL"
                if label == 0
                else "UNKNOWN"
            )

            anomaly_map = None

            if maps_np is not None:
                try:
                    anomaly_map = normalize_map(maps_np[i])
                except Exception:
                    anomaly_map = normalize_map(maps_np)

            # Save anomaly heatmap
            if anomaly_map is not None:
                heatmap = (
                    anomaly_map * 255
                ).astype(np.uint8)

                heatmap_color = cv2.applyColorMap(
                    heatmap,
                    cv2.COLORMAP_JET
                )

                heatmap_path = (
                    HEATMAP_DIR /
                    f"{image_path.stem}_heatmap.png"
                )

                cv2.imwrite(
                    str(heatmap_path),
                    heatmap_color
                )

            # Save overlay if original image can be read
            original = cv2.imread(str(image_path))

            if original is not None and anomaly_map is not None:

                resized_map = cv2.resize(
                    anomaly_map,
                    (original.shape[1], original.shape[0])
                )

                heatmap = (
                    resized_map * 255
                ).astype(np.uint8)

                heatmap_color = cv2.applyColorMap(
                    heatmap,
                    cv2.COLORMAP_JET
                )

                overlay = cv2.addWeighted(
                    original,
                    0.6,
                    heatmap_color,
                    0.4,
                    0
                )

                overlay_path = (
                    PREDICTION_DIR /
                    f"{image_path.stem}_overlay.png"
                )

                cv2.imwrite(
                    str(overlay_path),
                    overlay
                )

            records.append({
                "image": image_name,
                "image_path": str(image_path),
                "anomaly_score": score,
                "predicted_label": label,
                "status": status,
            })

            print(
                f"{image_name} | "
                f"Score: {score} | "
                f"Prediction: {status}"
            )


# ---------------------------------------------------------
# 11. SAVE CSV
# ---------------------------------------------------------

if records:
    df = pd.DataFrame(records)

    csv_path = (
        PREDICTION_DIR /
        "prediction_summary.csv"
    )

    df.to_csv(csv_path, index=False)

    print("\nPrediction CSV saved:", csv_path)


# ---------------------------------------------------------
# 12. SUMMARY
# ---------------------------------------------------------

print("\n" + "=" * 65)
print("PREDICTION SUMMARY")
print("=" * 65)

print("Total predictions:", prediction_count)
print("Output directory:", PREDICTION_DIR)
print("Heatmaps:", HEATMAP_DIR)

print("\nDONE")
