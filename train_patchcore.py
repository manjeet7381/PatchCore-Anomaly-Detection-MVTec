# ============================================================
# PROJECT 2: PATCHCORE - MVTec AD BOTTLE ANOMALY DETECTION
# Windows-safe training script (no Developer Mode required)
# ============================================================

from pathlib import Path
import json
import traceback

import torch

from anomalib.data import MVTecAD
from anomalib.models import Patchcore
from anomalib.engine import Engine


# ============================================================
# CONFIGURATION
# ============================================================

DATA_ROOT = Path(r"E:\Manjeet\Project 2\mvtec_anomaly_detection")
OUTPUT_ROOT = Path(r"E:\Manjeet\Project 2\PatchCore_Results")

CATEGORY = "bottle"

TRAIN_BATCH_SIZE = 8
TEST_BATCH_SIZE = 8
NUM_WORKERS = 0

SEED = 42


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def print_section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def get_image_count(folder):
    extensions = {".png", ".jpg", ".jpeg", ".bmp"}

    if not folder.exists():
        return 0

    return sum(
        1
        for file in folder.iterdir()
        if file.is_file() and file.suffix.lower() in extensions
    )


def validate_dataset():
    print_section("DATASET VALIDATION")

    bottle_path = DATA_ROOT / CATEGORY

    required_folders = [
        bottle_path / "train" / "good",
        bottle_path / "test" / "good",
        bottle_path / "test" / "broken_large",
        bottle_path / "test" / "broken_small",
        bottle_path / "test" / "contamination",
        bottle_path / "ground_truth" / "broken_large",
        bottle_path / "ground_truth" / "broken_small",
        bottle_path / "ground_truth" / "contamination",
    ]

    for folder in required_folders:
        if not folder.exists():
            raise FileNotFoundError(
                f"Missing required folder:\n{folder}"
            )

    train_good = get_image_count(
        bottle_path / "train" / "good"
    )

    if train_good == 0:
        raise RuntimeError(
            "No normal images found in train/good."
        )

    print(f"Dataset root : {DATA_ROOT}")
    print(f"Category     : {CATEGORY}")
    print(f"Train good  : {train_good}")

    test_categories = [
        "good",
        "broken_large",
        "broken_small",
        "contamination",
    ]

    total_test = 0

    for defect in test_categories:
        count = get_image_count(
            bottle_path / "test" / defect
        )

        total_test += count

        print(f"Test {defect:15s}: {count}")

    print(f"Total test images: {total_test}")

    return bottle_path


def show_device():
    print_section("DEVICE INFORMATION")

    print("PyTorch version:", torch.__version__)
    print("CUDA available :", torch.cuda.is_available())

    if torch.cuda.is_available():

        print("GPU           :", torch.cuda.get_device_name(0))
        print("CUDA version   :", torch.version.cuda)

        torch.cuda.empty_cache()

    else:
        print("\nWARNING: CUDA unavailable. Running on CPU.")


def save_json(data, output_file):
    def json_converter(obj):

        if isinstance(obj, Path):
            return str(obj)

        if hasattr(obj, "item"):
            try:
                return obj.item()
            except Exception:
                pass

        if hasattr(obj, "tolist"):
            try:
                return obj.tolist()
            except Exception:
                pass

        return str(obj)

    try:
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(
                data,
                f,
                indent=4,
                default=json_converter,
            )

        print(f"Saved results: {output_file}")

    except Exception as error:
        print("JSON save failed:", error)


def find_checkpoints():
    print_section("SEARCHING FOR CHECKPOINTS")

    checkpoints = list(
        OUTPUT_ROOT.rglob("*.ckpt")
    )

    if not checkpoints:
        print("No checkpoint files found yet.")
        return []

    for checkpoint in checkpoints:
        print(checkpoint)

    checkpoint_file = OUTPUT_ROOT / "checkpoint_paths.txt"

    with open(checkpoint_file, "w", encoding="utf-8") as f:
        for checkpoint in checkpoints:
            f.write(str(checkpoint) + "\n")

    print("\nCheckpoint list saved:", checkpoint_file)

    return checkpoints


# ============================================================
# MAIN
# ============================================================

def main():

    print_section(
        "PROJECT 2: PATCHCORE - MVTec AD BOTTLE"
    )

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 1. GPU INFORMATION
    # --------------------------------------------------------

    show_device()

    if not torch.cuda.is_available():
        print(
            "\nWARNING: This run will use CPU. "
            "For faster inference and memory-bank building, "
            "CUDA is recommended."
        )

    # --------------------------------------------------------
    # 2. RANDOM SEED
    # --------------------------------------------------------

    print_section("SETTING RANDOM SEED")

    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    # --------------------------------------------------------
    # 3. DATASET VALIDATION
    # --------------------------------------------------------

    bottle_path = validate_dataset()

    # --------------------------------------------------------
    # 4. LOAD DATA
    # --------------------------------------------------------

    print_section("LOADING MVTec AD DATASET")

    datamodule = MVTecAD(
        root=str(DATA_ROOT),
        category=CATEGORY,
        train_batch_size=TRAIN_BATCH_SIZE,
        eval_batch_size=TEST_BATCH_SIZE,
        num_workers=NUM_WORKERS,
    )

    print("MVTec AD datamodule initialized.")
    print("Training uses normal/good images.")

    # --------------------------------------------------------
    # 5. INITIALIZE PATCHCORE
    # --------------------------------------------------------

    print_section("INITIALIZING PATCHCORE")

    model = Patchcore()

    print("PatchCore initialized.")
    print("Backbone: Wide ResNet-50")
    print("Method: Normal feature memory bank")

    # --------------------------------------------------------
    # 6. INITIALIZE ENGINE
    # --------------------------------------------------------

    print_section("INITIALIZING ENGINE")

    engine = Engine(
        default_root_dir=str(OUTPUT_ROOT),
        logger=False,
    )

    print("Engine initialized.")

    # --------------------------------------------------------
    # 7. WINDOWS SYMLINK WORKAROUND
    # --------------------------------------------------------
    # Anomalib's Engine.fit() normally requests a versioned
    # directory and creates a "latest" symlink on Windows.
    #
    # Force versioned_dir=False so that Anomalib uses a regular
    # directory named "latest" instead.
    #
    # No Developer Mode or Administrator privileges required.
    # --------------------------------------------------------

    original_setup_workspace = engine._setup_workspace

    def setup_workspace_without_symlink(*args, **kwargs):

        kwargs["versioned_dir"] = False

        return original_setup_workspace(
            *args,
            **kwargs
        )

    engine._setup_workspace = setup_workspace_without_symlink

    print("Windows symlink workaround activated.")
    print("Versioned symlink creation disabled.")

    # --------------------------------------------------------
    # 8. FIT / MEMORY BANK CONSTRUCTION
    # --------------------------------------------------------

    print_section("PATCHCORE FIT")

    print("Starting PatchCore fitting...")
    print("Processing normal bottle training images.")
    print("This is not conventional epoch-based training.")

    engine.fit(
        model=model,
        datamodule=datamodule,
    )

    print("\nPatchCore fitting completed.")

    # --------------------------------------------------------
    # 9. OUTPUT DIRECTORY
    # --------------------------------------------------------

    print_section("OUTPUT DIRECTORY")

    print("Results root:")
    print(OUTPUT_ROOT)

    print("\nModel output folders:")

    model_output = (
        OUTPUT_ROOT
        / "Patchcore"
        / "MVTecAD"
        / CATEGORY
    )

    if model_output.exists():

        for path in model_output.iterdir():
            print(path)

    # --------------------------------------------------------
    # 10. CHECKPOINT SEARCH
    # --------------------------------------------------------

    checkpoints = find_checkpoints()

    # --------------------------------------------------------
    # 11. TEST
    # --------------------------------------------------------

    print_section("PATCHCORE TESTING")

    print("Testing normal and anomalous images...")

    test_results = engine.test(
        model=model,
        datamodule=datamodule,
    )

    # --------------------------------------------------------
    # 12. PRINT METRICS
    # --------------------------------------------------------

    print_section("FINAL TEST RESULTS")

    print(test_results)

    # --------------------------------------------------------
    # 13. SAVE RESULTS
    # --------------------------------------------------------

    results_file = OUTPUT_ROOT / "test_results.json"

    save_json(
        test_results,
        results_file
    )

    # --------------------------------------------------------
    # 14. FINAL SUMMARY
    # --------------------------------------------------------

    print_section("PIPELINE COMPLETED")

    print("Dataset       : MVTec AD")
    print("Category      : bottle")
    print("Model         : PatchCore")
    print("Backbone      : Wide ResNet-50")
    print("Train images  : Good bottles only")
    print("Test images   : Good + defective bottles")
    print("GPU          :", torch.cuda.is_available())
    print("Output folder:", OUTPUT_ROOT)
    print("Results JSON  :", results_file)

    print("\nCompleted successfully.")


# ============================================================
# WINDOWS ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        print("\nTraining stopped by user.")

    except Exception as error:

        print_section("TRAINING ERROR")

        print("Error:", error)

        traceback.print_exc()