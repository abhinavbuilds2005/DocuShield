"""
Preprocess and split the Roboflow Aadhaar Card dataset (cutm-iwh4a/aadhaar-card-details)
into leakage-free train / valid / test partitions with canonical field labels.

Raw Roboflow classes:
    0 -> aadhaar_number
    1 -> dob
    2 -> gender
    3 -> name
    4 -> address

Output canonical classes (in data/processed/aadhaar_field_detection/data.yaml):
    0: aadhaar_number
    1: name
    2: dob
    3: gender
    4: address
"""

import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set

RAW_ROOT = Path("data/raw/aadhaar_card")
PROCESSED_ROOT = Path("data/processed/aadhaar_field_detection")
REPORTS_DIR = Path("reports/aadhaar_field_detection")

CANONICAL_NAMES = ["aadhaar_number", "name", "dob", "gender", "address"]

# Map Roboflow numeric class ID -> canonical class ID
RAW_TO_CANONICAL_ID: Dict[int, int] = {
    0: 0,  # aadhaar_number
    3: 1,  # name
    1: 2,  # dob
    2: 3,  # gender
    4: 4,  # address
}


def safe_copy_file(src: Path, dst: Path) -> None:
    """Copies files in 64KB chunks (safe on Windows Python 3.13)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(src, "rb") as rf, open(dst, "wb") as wf:
        while chunk := rf.read(65536):
            wf.write(chunk)


def split_stems_stratified(
    stem_classes: Dict[str, Set[int]], seed: int = 42
) -> Dict[str, str]:
    """
    Splits unique source image stems into train (70%), valid (15%), test (15%)
    while stratifying on whether the stem contains 'address' (class 4) so rare
    address annotations appear in all splits without augmentation leakage.
    """
    rng = random.Random(seed)
    with_addr = sorted([s for s, cls_set in stem_classes.items() if 4 in cls_set])
    without_addr = sorted([s for s, cls_set in stem_classes.items() if 4 not in cls_set])
    rng.shuffle(with_addr)
    rng.shuffle(without_addr)

    stem_to_split: Dict[str, str] = {}

    def assign_group(group: List[str]) -> None:
        n = len(group)
        n_train = max(1, int(round(n * 0.70)))
        n_valid = max(1, int(round(n * 0.15)))
        for idx, stem in enumerate(group):
            if idx < n_train:
                stem_to_split[stem] = "train"
            elif idx < n_train + n_valid:
                stem_to_split[stem] = "valid"
            else:
                stem_to_split[stem] = "test"

    assign_group(with_addr)
    assign_group(without_addr)
    return stem_to_split


def remap_and_clamp_label(raw_label_path: Path) -> List[str]:
    """Remaps raw class IDs to canonical IDs and clamps YOLO boxes to [0, 1]."""
    out_lines: List[str] = []
    for raw_line in raw_label_path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 5:
            continue
        raw_cid = int(parts[0])
        if raw_cid not in RAW_TO_CANONICAL_ID:
            continue
        cid = RAW_TO_CANONICAL_ID[raw_cid]
        xc, yc, bw, bh = map(float, parts[1:5])

        # Clamp bounding box inside [0, 1]
        x1 = max(0.0, min(1.0, xc - bw / 2.0))
        y1 = max(0.0, min(1.0, yc - bh / 2.0))
        x2 = max(0.0, min(1.0, xc + bw / 2.0))
        y2 = max(0.0, min(1.0, yc + bh / 2.0))
        cw = x2 - x1
        ch = y2 - y1
        if cw <= 0.002 or ch <= 0.002:
            continue
        cxc = (x1 + x2) / 2.0
        cyc = (y1 + y2) / 2.0
        out_lines.append(f"{cid} {cxc:.6f} {cyc:.6f} {cw:.6f} {ch:.6f}")
    return out_lines


def preprocess_aadhaar_dataset() -> Dict[str, object]:
    raw_train_img = RAW_ROOT / "train" / "images"
    raw_train_lbl = RAW_ROOT / "train" / "labels"
    if not raw_train_img.exists() or not raw_train_lbl.exists():
        raise FileNotFoundError(f"Raw Roboflow Aadhaar dataset not found at {RAW_ROOT}")

    stem_classes: Dict[str, Set[int]] = defaultdict(set)
    pairs = []
    for img_path in sorted(raw_train_img.glob("*")):
        if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
            continue
        lbl_path = raw_train_lbl / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        stem = img_path.name.split(".rf.")[0]
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            p = line.strip().split()
            if p:
                stem_classes[stem].add(int(p[0]))
        pairs.append((stem, img_path, lbl_path))

    stem_to_split = split_stems_stratified(stem_classes, seed=42)

    if PROCESSED_ROOT.exists():
        shutil.rmtree(PROCESSED_ROOT)
    for split in ("train", "valid", "test"):
        (PROCESSED_ROOT / split / "images").mkdir(parents=True, exist_ok=True)
        (PROCESSED_ROOT / split / "labels").mkdir(parents=True, exist_ok=True)

    split_image_counts: Counter = Counter()
    split_stem_sets: Dict[str, Set[str]] = defaultdict(set)
    split_box_counts: Dict[str, Counter] = {s: Counter() for s in ("train", "valid", "test")}

    for stem, img_path, lbl_path in pairs:
        split = stem_to_split[stem]
        remapped = remap_and_clamp_label(lbl_path)
        if not remapped:
            continue

        dst_img = PROCESSED_ROOT / split / "images" / img_path.name
        dst_lbl = PROCESSED_ROOT / split / "labels" / lbl_path.name
        safe_copy_file(img_path, dst_img)
        dst_lbl.write_text("\n".join(remapped) + "\n", encoding="utf-8")

        split_image_counts[split] += 1
        split_stem_sets[split].add(stem)
        for line in remapped:
            cid = int(line.split()[0])
            split_box_counts[split][CANONICAL_NAMES[cid]] += 1

    data_yaml_path = PROCESSED_ROOT / "data.yaml"
    data_yaml_content = (
        "# DocuShield AI — Real Aadhaar Field Detection Dataset (Leakage-Free Splits)\n"
        f"path: {PROCESSED_ROOT.resolve().as_posix()}\n"
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n\n"
        f"nc: {len(CANONICAL_NAMES)}\n"
        f"names: {CANONICAL_NAMES}\n"
    )
    data_yaml_path.write_text(data_yaml_content, encoding="utf-8")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "source": "Roboflow Universe cutm-iwh4a/aadhaar-card-details (v1)",
        "unique_source_stems": len(stem_classes),
        "classes": CANONICAL_NAMES,
        "splits": {
            s: {
                "images": split_image_counts[s],
                "unique_stems": len(split_stem_sets[s]),
                "boxes": dict(split_box_counts[s]),
            }
            for s in ("train", "valid", "test")
        },
        "data_yaml": str(data_yaml_path.resolve()),
    }
    (REPORTS_DIR / "dataset_analysis_report.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    preprocess_aadhaar_dataset()
