
# =========================================================
# PROJECT 2: PATCHCORE EVALUATION
# MVTec AD - Bottle
# =========================================================

from pathlib import Path
import json
import yaml
import torch
import pandas as pd

from anomalib.data import MVTecAD
from anomalib.models import Patchcore
from anomalib.engine import Engine


# ---------------------------------------------------------
# 1. LOAD CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(r"E:\Manjeet\Project 2")
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)

PATHS = CONFIG["paths"]

DATASET_ROOT = Path(PATHS["dataset_root"])
CATEGORY = CONFIG["dataset"]["category"]

RESULTS_DIR = Path(PATHS["evaluation_dir"])
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_DIR = Path(PATHS["checkpoint_dir"])


# ---------------------------------------------------------
# 2. DEVICE
# ---------------------------------------------------------

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("=" * 65)
print("PATCHCORE MODEL EVALUATION")
print("=" * 65)
print("Device:", DEVICE)
print("Dataset:", DATASET_ROOT)
print("Category:", CATEGORY)


# ---------------------------------------------------------
# 3. FIND TRAINED CHECKPOINT
# ---------------------------------------------------------

checkpoint_paths = list(CHECKPOINT_DIR.rglob("*.ckpt"))

if not checkpoint_paths:
    checkpoint_list = PATHS["results_dir"]
    checkpoint_paths = list(
        Path(checkpoint_list).rglob("*.ckpt")
    )

if not checkpoint_paths:
    raise FileNotFoundError(
        "No PatchCore checkpoint found.\n"
        f"Search location: {CHECKPOINT_DIR}"
    )

# Prefer a checkpoint named best if available
best_checkpoints = [
    p for p in checkpoint_paths
    if "best" in p.name.lower()
]

CHECKPOINT_PATH = (
    best_checkpoints[0]
    if best_checkpoints
    else checkpoint_paths[0]
)

print("\nCheckpoint selected:")
print(CHECKPOINT_PATH)


# ---------------------------------------------------------
# 4. LOAD DATASET
# ---------------------------------------------------------

datamodule = MVTecAD(
    root=DATASET_ROOT,
    category=CATEGORY,
    train_batch_size=CONFIG["dataset"]["train_batch_size"],
    eval_batch_size=CONFIG["dataset"]["test_batch_size"],
    num_workers=CONFIG["dataset"]["num_workers"],
)

print("\nDataset module initialized.")


# ---------------------------------------------------------
# 5. BUILD MODEL
# ---------------------------------------------------------

model = Patchcore()

engine = Engine(
    default_root_dir=str(RESULTS_DIR),
    logger=False,
)


# ---------------------------------------------------------
# 6. TEST MODEL
# ---------------------------------------------------------

print("\nStarting evaluation...")

test_results = engine.test(
    model=model,
    datamodule=datamodule,
    ckpt_path=str(CHECKPOINT_PATH),
)

print("\nEvaluation finished.")


# ---------------------------------------------------------
# 7. SAVE METRICS
# ---------------------------------------------------------

def convert_to_serializable(obj):
    if isinstance(obj, dict):
        return {
            k: convert_to_serializable(v)
            for k, v in obj.items()
        }

    if isinstance(obj, list):
        return [convert_to_serializable(v) for v in obj]

    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass

    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj

    return str(obj)


json_path = RESULTS_DIR / "evaluation_metrics.json"

with open(json_path, "w", encoding="utf-8") as f:
    json.dump(
        convert_to_serializable(test_results),
        f,
        indent=4,
    )

print("\nSaved JSON metrics:", json_path)


# ---------------------------------------------------------
# 8. CSV EXPORT
# ---------------------------------------------------------

if isinstance(test_results, list) and len(test_results) > 0:
    rows = []

    for result in test_results:
        if isinstance(result, dict):
            rows.append(result)
        else:
            rows.append({"result": str(result)})

    df = pd.DataFrame(rows)

    csv_path = RESULTS_DIR / "evaluation_metrics.csv"
    df.to_csv(csv_path, index=False)

    print("Saved CSV metrics:", csv_path)


# ---------------------------------------------------------
# 9. SUMMARY
# ---------------------------------------------------------

print("\n" + "=" * 65)
print("EVALUATION SUMMARY")
print("=" * 65)

print("Checkpoint:", CHECKPOINT_PATH)
print("Results directory:", RESULTS_DIR)

print("\nRaw results:")
print(test_results)

print("\nEVALUATION COMPLETE")
