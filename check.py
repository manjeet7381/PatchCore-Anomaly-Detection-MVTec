
from pathlib import Path

ROOT = Path(r"E:\Manjeet\Project 2\mvtec_anomaly_detection")
CATEGORY = ROOT / "bottle"

TRAIN = CATEGORY / "train"
TEST = CATEGORY / "test"
MASKS = CATEGORY / "ground_truth"

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}

DEFECT_CLASSES = [
    "broken_large",
    "broken_small",
    "contamination",
]


def get_images(folder):
    if not folder.exists():
        return []

    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )


def main():
    print("=" * 65)
    print("MVTec AD - BOTTLE DATASET VERIFICATION")
    print("=" * 65)

    required = [TRAIN / "good", TEST / "good", MASKS]

    for defect in DEFECT_CLASSES:
        required.append(TEST / defect)
        required.append(MASKS / defect)

    missing_folders = [p for p in required if not p.exists()]

    if missing_folders:
        print("\nERROR: Missing folders:")
        for folder in missing_folders:
            print(folder)
        return

    train_images = get_images(TRAIN / "good")
    test_good = get_images(TEST / "good")

    print("\nTRAINING")
    print("-" * 45)
    print("Good images:", len(train_images))

    print("\nTESTING AND MASK VERIFICATION")
    print("-" * 45)

    total_test = len(test_good)
    total_defects = 0
    total_missing_masks = 0

    print(f"{'Category':20} {'Images':>10} {'Masks':>10} {'Missing':>10}")

    print(
        f"{'good':20} "
        f"{len(test_good):>10} "
        f"{'-':>10} "
        f"{'-':>10}"
    )

    for defect in DEFECT_CLASSES:
        images = get_images(TEST / defect)
        masks = get_images(MASKS / defect)

        mask_stems = {m.stem for m in masks}

        missing = [
            img for img in images
            if f"{img.stem}_mask" not in mask_stems
        ]

        print(
            f"{defect:20} "
            f"{len(images):>10} "
            f"{len(masks):>10} "
            f"{len(missing):>10}"
        )

        if missing:
            print("  Missing masks for:")
            for image in missing:
                print("   ", image.name)

        total_test += len(images)
        total_defects += len(images)
        total_missing_masks += len(missing)

    print("\nSUMMARY")
    print("-" * 45)
    print("Training images:", len(train_images))
    print("Testing images :", total_test)
    print("Defect images  :", total_defects)
    print("Missing masks  :", total_missing_masks)

    if total_missing_masks == 0:
        print("\nAll defective test images have matching masks.")
    else:
        print("\nWARNING: Fix missing masks before evaluating localization.")


if __name__ == "__main__":
    main()
