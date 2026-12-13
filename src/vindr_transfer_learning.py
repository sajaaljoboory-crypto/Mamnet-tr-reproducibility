"""Leakage-controlled VinDr transfer-learning workflow.

This file is intentionally separate from the retained Mammo-TR pipeline.  Each
transfer-learning stage writes to a new output directory and never overwrites
the zero-shot VinDr results.  Step 1 creates a study-level development split
from the official VinDr training partition and locks the official test cohort.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from urllib.parse import urlparse

import cv2
import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit


TARGET_MAP = {
    "BI-RADS 1": 0,
    "BI-RADS 2": 0,
    "BI-RADS 4": 1,
    "BI-RADS 5": 1,
}
EXCLUDED_BIRADS = {"BI-RADS 3"}
REQUIRED_COLUMNS = {
    "study_id",
    "series_id",
    "image_id",
    "laterality",
    "view_position",
    "height",
    "width",
    "breast_birads",
    "breast_density",
    "split",
}
CLAHE_TILE_GRID = (8, 16)
CLAHE_CLIP_LIMIT = 1.0
PATCH_SIZE = 224
PATCH_STRIDE = 224
MIN_NONZERO_PATCH_PERCENT = 1.0
EFFICIENTNET_IMAGE_SIZE = 384
RESNET_FEATURE_DIMENSION = 2048
GRAPH_K = 8
IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]

# Keep all default paths portable.  The original workflow used machine-specific
# F: drive paths, which made the script fail immediately on another computer.
# Users can point the script to their data/checkpoints with environment
# variables or the corresponding command-line arguments.
PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "output" / "vindr_transfer_learning"
DEFAULT_CHECKPOINT_ROOT = Path(
    os.environ.get("MAMNET_CHECKPOINT_ROOT", str(PROJECT_ROOT / "checkpoints"))
).resolve()
RETAIN_SOURCE_GEOMETRY = os.environ.get(
    "VINDR_RETAIN_SOURCE_GEOMETRY", "0"
).strip().lower() in {"1", "true", "yes"}
GEOMETRY_MODE = (
    "source_crop_geometry_retained"
    if RETAIN_SOURCE_GEOMETRY
    else "restore_official_aspect_ratio_retaining_png_height"
)


def valid_no_augmentation_efficientnet_checkpoint(candidate_name: object) -> bool:
    """Accept the original and final Step-14 no-augmentation checkpoints."""
    value = str(candidate_name or "")
    return value == "without_augmentation" or value.startswith(
        "efficientnetv2s_no_aug_l2"
    )


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def image_path(
    image_root: Path,
    study_id: str,
    series_id: str,
    image_id: str,
) -> Path:
    """Resolve both official study-organised and converter series-organised PNGs."""
    candidates = (
        image_root / str(series_id) / f"{image_id}.png",
        image_root / str(study_id) / f"{image_id}.png",
        image_root / f"{image_id}.png",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def read_annotations(vindr_root: Path) -> tuple[pd.DataFrame, Path, Path]:
    annotation_path = vindr_root / "breast-level_annotations.csv"
    image_root = vindr_root / "images_png"
    if not annotation_path.is_file():
        raise FileNotFoundError(f"Missing VinDr annotations: {annotation_path}")
    if not image_root.is_dir():
        raise FileNotFoundError(f"Missing VinDr PNG directory: {image_root}")

    annotations = pd.read_csv(annotation_path, dtype=str)
    missing = sorted(REQUIRED_COLUMNS - set(annotations.columns))
    if missing:
        raise ValueError(f"VinDr annotations lack required columns: {missing}")

    text_columns = [
        "study_id",
        "series_id",
        "image_id",
        "laterality",
        "view_position",
        "breast_birads",
        "breast_density",
        "split",
    ]
    for column in text_columns:
        annotations[column] = annotations[column].astype(str).str.strip()
    annotations["laterality"] = annotations["laterality"].str.upper()
    annotations["view_position"] = annotations["view_position"].str.upper()
    annotations["split"] = annotations["split"].str.lower()
    annotations["width"] = pd.to_numeric(
        annotations["width"], errors="raise"
    ).astype(int)
    annotations["height"] = pd.to_numeric(
        annotations["height"], errors="raise"
    ).astype(int)
    return annotations, annotation_path, image_root


def build_pair_manifest(
    annotations: pd.DataFrame,
    image_root: Path,
    official_split: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    subset = annotations.loc[annotations["split"].eq(official_split)].copy()
    if subset.empty:
        raise RuntimeError(f"VinDr official split is empty: {official_split}")

    pairs: list[dict] = []
    invalid: list[dict] = []
    for (study_id, laterality), group in subset.groupby(
        ["study_id", "laterality"], sort=True
    ):
        cc = group.loc[group["view_position"].eq("CC")]
        mlo = group.loc[group["view_position"].eq("MLO")]
        birads_values = sorted(group["breast_birads"].unique().tolist())
        density_values = sorted(group["breast_density"].unique().tolist())
        valid = (
            len(group) == 2
            and len(cc) == 1
            and len(mlo) == 1
            and len(birads_values) == 1
            and len(density_values) == 1
        )
        if not valid:
            invalid.append(
                {
                    "OfficialSplit": official_split,
                    "StudyId": str(study_id),
                    "Laterality": str(laterality),
                    "Rows": int(len(group)),
                    "Views": "+".join(sorted(group["view_position"].unique())),
                    "BiradsValues": "+".join(birads_values),
                    "DensityValues": "+".join(density_values),
                }
            )
            continue

        birads = birads_values[0]
        if birads in EXCLUDED_BIRADS:
            continue
        if birads not in TARGET_MAP:
            raise RuntimeError(
                f"Unmapped breast BI-RADS value in {official_split}: {birads!r}"
            )

        cc_row = cc.iloc[0]
        mlo_row = mlo.iloc[0]
        cc_path = image_path(
            image_root,
            study_id,
            cc_row["series_id"],
            cc_row["image_id"],
        )
        mlo_path = image_path(
            image_root,
            study_id,
            mlo_row["series_id"],
            mlo_row["image_id"],
        )
        pairs.append(
            {
                "PairKey": f"{study_id}_{laterality}",
                "StudyId": str(study_id),
                "Laterality": str(laterality),
                "BreastBirads": birads,
                "DensityName": density_values[0],
                "Target": int(TARGET_MAP[birads]),
                "OfficialSplit": official_split,
                "CC_ImageId": str(cc_row["image_id"]),
                "MLO_ImageId": str(mlo_row["image_id"]),
                "CC_Path": str(cc_path),
                "MLO_Path": str(mlo_path),
                "CC_OfficialWidth": int(cc_row["width"]),
                "CC_OfficialHeight": int(cc_row["height"]),
                "MLO_OfficialWidth": int(mlo_row["width"]),
                "MLO_OfficialHeight": int(mlo_row["height"]),
            }
        )

    manifest = pd.DataFrame(pairs)
    if manifest.empty:
        raise RuntimeError(f"No eligible pairs were found in VinDr {official_split}.")
    manifest = manifest.sort_values(["StudyId", "Laterality"]).reset_index(drop=True)
    invalid_frame = pd.DataFrame(invalid)
    return manifest, invalid_frame


def check_paths(*manifests: pd.DataFrame) -> list[str]:
    missing: list[str] = []
    for manifest in manifests:
        for column in ("CC_Path", "MLO_Path"):
            for value in manifest[column].astype(str):
                if not Path(value).is_file():
                    missing.append(value)
    return missing


def split_development_pairs(
    development: pd.DataFrame,
    validation_fraction: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    studies = (
        development.groupby("StudyId", as_index=False)
        .agg(
            BreastPairs=("PairKey", "size"),
            PositiveBreasts=("Target", "sum"),
        )
        .sort_values("StudyId")
        .reset_index(drop=True)
    )
    studies["HasPositiveBreast"] = studies["PositiveBreasts"].gt(0).astype(int)
    if studies["HasPositiveBreast"].value_counts().min() < 2:
        raise RuntimeError("Insufficient study-level strata for a stratified split.")

    splitter = StratifiedShuffleSplit(
        n_splits=1,
        test_size=validation_fraction,
        random_state=seed,
    )
    train_indices, validation_indices = next(
        splitter.split(studies[["StudyId"]], studies["HasPositiveBreast"])
    )
    training_studies = set(studies.iloc[train_indices]["StudyId"].astype(str))
    validation_studies = set(
        studies.iloc[validation_indices]["StudyId"].astype(str)
    )
    if training_studies & validation_studies:
        raise RuntimeError("StudyId leakage was created by the development split.")

    development = development.copy()
    development["SplitRole"] = np.where(
        development["StudyId"].isin(training_studies),
        "TransferTraining",
        "Validation",
    )
    training = development.loc[
        development["SplitRole"].eq("TransferTraining")
    ].copy()
    validation = development.loc[
        development["SplitRole"].eq("Validation")
    ].copy()
    return development, training, validation


def distribution_row(name: str, frame: pd.DataFrame) -> dict:
    return {
        "SplitRole": name,
        "StudyIds": int(frame["StudyId"].nunique()),
        "BreastPairs": int(len(frame)),
        "NegativePairs": int(frame["Target"].eq(0).sum()),
        "PositivePairs": int(frame["Target"].eq(1).sum()),
        "PositivePercent": float(100.0 * frame["Target"].mean()),
        "DensityA": int(frame["DensityName"].eq("DENSITY A").sum()),
        "DensityB": int(frame["DensityName"].eq("DENSITY B").sum()),
        "DensityC": int(frame["DensityName"].eq("DENSITY C").sum()),
        "DensityD": int(frame["DensityName"].eq("DENSITY D").sum()),
    }


def geometry_correct(
    image: np.ndarray,
    official_width: int,
    official_height: int,
) -> np.ndarray:
    """Restore the official aspect ratio while retaining the PNG height."""
    if image.dtype != np.uint8 or image.ndim != 2:
        raise ValueError("Geometry correction expects a two-dimensional uint8 image.")
    if RETAIN_SOURCE_GEOMETRY:
        return np.ascontiguousarray(image)
    if official_width <= 0 or official_height <= 0:
        raise ValueError("Official VinDr dimensions must be positive.")
    current_height = int(image.shape[0])
    target_width = max(
        1,
        int(round(current_height * float(official_width) / float(official_height))),
    )
    if target_width == image.shape[1]:
        return np.ascontiguousarray(image)
    interpolation = cv2.INTER_CUBIC if target_width > image.shape[1] else cv2.INTER_AREA
    return np.ascontiguousarray(
        cv2.resize(image, (target_width, current_height), interpolation=interpolation),
        dtype=np.uint8,
    )


def standardize_orientation(
    image: np.ndarray, laterality: str
) -> tuple[np.ndarray, bool]:
    laterality = str(laterality).upper()
    if laterality == "L":
        return image.copy(), False
    if laterality == "R":
        return np.ascontiguousarray(np.fliplr(image)), True
    raise ValueError(f"Unexpected laterality: {laterality!r}")


def apply_clahe_preserving_zeros(image: np.ndarray) -> np.ndarray:
    if image.dtype != np.uint8 or image.ndim != 2:
        raise ValueError("CLAHE expects a two-dimensional uint8 image.")
    clahe = cv2.createCLAHE(
        clipLimit=float(CLAHE_CLIP_LIMIT), tileGridSize=CLAHE_TILE_GRID
    )
    enhanced = clahe.apply(image)
    enhanced[image == 0] = 0
    return enhanced


def patch_axis_starts(length: int) -> list[int]:
    if length < PATCH_SIZE:
        raise ValueError(f"Image axis {length} is smaller than patch size {PATCH_SIZE}.")
    starts = list(range(0, length - PATCH_SIZE + 1, PATCH_STRIDE))
    final_start = length - PATCH_SIZE
    if not starts or starts[-1] != final_start:
        starts.append(final_start)
    return starts


def patch_counts(image: np.ndarray) -> tuple[int, int]:
    candidates = 0
    retained = 0
    for y in patch_axis_starts(int(image.shape[0])):
        for x in patch_axis_starts(int(image.shape[1])):
            candidates += 1
            patch = image[y : y + PATCH_SIZE, x : x + PATCH_SIZE]
            nonzero_percent = float(100.0 * np.mean(patch > 0))
            retained += int(nonzero_percent >= MIN_NONZERO_PATCH_PERCENT)
    return candidates, retained


def resize_and_pad(image: np.ndarray) -> np.ndarray:
    height, width = image.shape
    scale = min(EFFICIENTNET_IMAGE_SIZE / height, EFFICIENTNET_IMAGE_SIZE / width)
    resized_height = max(
        1, min(EFFICIENTNET_IMAGE_SIZE, int(round(height * scale)))
    )
    resized_width = max(
        1, min(EFFICIENTNET_IMAGE_SIZE, int(round(width * scale)))
    )
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(
        image, (resized_width, resized_height), interpolation=interpolation
    )
    canvas = np.zeros(
        (EFFICIENTNET_IMAGE_SIZE, EFFICIENTNET_IMAGE_SIZE), dtype=np.uint8
    )
    y_start = (EFFICIENTNET_IMAGE_SIZE - resized_height) // 2
    canvas[y_start : y_start + resized_height, :resized_width] = resized
    return canvas


def efficientnet_tensor(image: np.ndarray) -> np.ndarray:
    square = resize_and_pad(image)
    scaled = square.astype(np.float32) / 255.0
    channels = np.repeat(scaled[None, :, :], repeats=3, axis=0)
    return np.ascontiguousarray((channels - IMAGENET_MEAN) / IMAGENET_STD)


def preprocess_png(
    path: Path,
    laterality: str,
    official_width: int,
    official_height: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    with Image.open(path) as pil_image:
        downloaded = np.asarray(pil_image.convert("L"), dtype=np.uint8)
    corrected = geometry_correct(downloaded, official_width, official_height)
    oriented, flipped = standardize_orientation(corrected, laterality)
    processed = apply_clahe_preserving_zeros(oriented)
    return downloaded, corrected, oriented, processed, flipped


def select_smoke_pairs(
    training: pd.DataFrame,
    validation: pd.DataFrame,
) -> pd.DataFrame:
    combined = pd.concat([training, validation], ignore_index=True)
    selected: list[pd.Series] = []
    used: set[str] = set()
    for (role, target, laterality), group in combined.groupby(
        ["SplitRole", "Target", "Laterality"], sort=True
    ):
        ordered = group.sort_values(["DensityName", "BreastBirads", "StudyId"])
        choice = ordered.iloc[len(ordered) // 2]
        key = str(choice["PairKey"])
        if key not in used:
            selected.append(choice)
            used.add(key)
    result = pd.DataFrame(selected).sort_values(
        ["SplitRole", "Target", "Laterality"]
    )
    if len(result) != 8:
        raise RuntimeError(
            "Expected eight smoke-test pairs spanning role, target, and laterality; "
            f"found {len(result)}."
        )
    return result.reset_index(drop=True)


def verify_manifest_hash(split_dir: Path, name: str, integrity: dict) -> Path:
    path = split_dir / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing Step 1 manifest: {path}")
    expected = integrity.get("manifests", {}).get(name, {}).get("sha256")
    actual = sha256_file(path)
    if expected != actual:
        raise RuntimeError(f"Step 1 manifest hash mismatch: {name}")
    return path


def run_step2(args: argparse.Namespace) -> None:
    split_dir = Path(args.split_dir).resolve()
    output_dir = Path(args.step2_output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    integrity_path = split_dir / "split_integrity.json"
    if not integrity_path.is_file():
        raise FileNotFoundError(f"Missing Step 1 integrity report: {integrity_path}")
    integrity = json.loads(integrity_path.read_text(encoding="utf-8"))
    if not bool(integrity.get("official_test_locked_until_final_stage")):
        raise RuntimeError("The official VinDr test cohort is not marked as locked.")

    print("Step 1/6: verifying locked Step 1 manifests", flush=True)
    training_path = verify_manifest_hash(
        split_dir, "vindr_transfer_training_manifest.csv", integrity
    )
    validation_path = verify_manifest_hash(
        split_dir, "vindr_validation_manifest.csv", integrity
    )
    training = pd.read_csv(training_path, dtype={"StudyId": str})
    validation = pd.read_csv(validation_path, dtype={"StudyId": str})
    if not training["SplitRole"].eq("TransferTraining").all():
        raise RuntimeError("Training manifest contains an unexpected split role.")
    if not validation["SplitRole"].eq("Validation").all():
        raise RuntimeError("Validation manifest contains an unexpected split role.")

    print("Step 2/6: selecting deterministic development-only smoke pairs", flush=True)
    selected = select_smoke_pairs(training, validation)
    selected.to_csv(
        output_dir / "selected_smoke_pairs.csv", index=False, encoding="utf-8-sig"
    )

    print("Step 3/6: decoding and preprocessing CC-MLO PNGs", flush=True)
    figure, axes = plt.subplots(len(selected), 4, figsize=(16, 3.8 * len(selected)))
    titles = ["Downloaded CC", "Processed CC", "Downloaded MLO", "Processed MLO"]
    for column, title in enumerate(titles):
        axes[0, column].set_title(title, fontsize=11, fontweight="bold")

    records: list[dict] = []
    for row_number, row in selected.iterrows():
        panels: list[np.ndarray] = []
        for view in ("CC", "MLO"):
            downloaded, corrected, oriented, processed, flipped = preprocess_png(
                Path(str(row[f"{view}_Path"])),
                str(row["Laterality"]),
                int(row[f"{view}_OfficialWidth"]),
                int(row[f"{view}_OfficialHeight"]),
            )
            official_ratio = float(row[f"{view}_OfficialWidth"]) / float(
                row[f"{view}_OfficialHeight"]
            )
            corrected_ratio = float(corrected.shape[1]) / float(corrected.shape[0])
            ratio_error = abs(corrected_ratio - official_ratio) / official_ratio
            zero_preserved = bool(np.all(processed[oriented == 0] == 0))
            candidates, retained = patch_counts(processed)
            tensor = efficientnet_tensor(processed)
            if not RETAIN_SOURCE_GEOMETRY and ratio_error > 0.001:
                raise RuntimeError(f"Aspect-ratio restoration failed for {row['PairKey']}.")
            if not zero_preserved:
                raise RuntimeError(f"CLAHE changed zero background for {row['PairKey']}.")
            if retained <= 0:
                raise RuntimeError(f"No graph patch retained for {row['PairKey']}.")
            if tensor.shape != (3, EFFICIENTNET_IMAGE_SIZE, EFFICIENTNET_IMAGE_SIZE):
                raise RuntimeError(f"Unexpected EfficientNet tensor shape: {tensor.shape}")
            if not np.isfinite(tensor).all():
                raise RuntimeError("Non-finite EfficientNet tensor values were produced.")
            left_band = processed[:, : max(1, processed.shape[1] // 10)]
            right_band = processed[:, -max(1, processed.shape[1] // 10) :]
            records.append(
                {
                    "PairKey": row["PairKey"],
                    "SplitRole": row["SplitRole"],
                    "StudyId": row["StudyId"],
                    "Laterality": row["Laterality"],
                    "Target": int(row["Target"]),
                    "BreastBirads": row["BreastBirads"],
                    "DensityName": row["DensityName"],
                    "View": view,
                    "DownloadedWidth": int(downloaded.shape[1]),
                    "DownloadedHeight": int(downloaded.shape[0]),
                    "CorrectedWidth": int(corrected.shape[1]),
                    "CorrectedHeight": int(corrected.shape[0]),
                    "OfficialWidth": int(row[f"{view}_OfficialWidth"]),
                    "OfficialHeight": int(row[f"{view}_OfficialHeight"]),
                    "AspectRatioRelativeError": float(ratio_error),
                    "SourceGeometryRetained": bool(
                        downloaded.shape == corrected.shape
                    ),
                    "HorizontalFlipApplied": bool(flipped),
                    "OriginalZeroPixelsPreserved": zero_preserved,
                    "CandidatePatches": int(candidates),
                    "RetainedPatches": int(retained),
                    "LeftBandNonzeroFraction": float(np.mean(left_band > 0)),
                    "RightBandNonzeroFraction": float(np.mean(right_band > 0)),
                    "EfficientNetTensorShape": "3x384x384",
                    "EfficientNetTensorFinite": bool(np.isfinite(tensor).all()),
                    "ProcessedMinimum": int(processed.min()),
                    "ProcessedMaximum": int(processed.max()),
                }
            )
            panels.extend([downloaded, processed])

        display_panels = [panels[0], panels[1], panels[2], panels[3]]
        for column, panel in enumerate(display_panels):
            axes[row_number, column].imshow(panel, cmap="gray", vmin=0, vmax=255)
            axes[row_number, column].axis("off")
            axes[row_number, column].text(
                0.02,
                0.02,
                f"{panel.shape[1]}x{panel.shape[0]}",
                transform=axes[row_number, column].transAxes,
                color="white",
                fontsize=8,
                bbox={"facecolor": "black", "alpha": 0.6, "pad": 2},
            )
        axes[row_number, 0].set_ylabel(
            f"{row['SplitRole']} | T{int(row['Target'])} | {row['Laterality']}\n"
            f"{row['BreastBirads']} | {row['DensityName']}",
            fontsize=8,
        )

    print("Step 4/6: saving preprocessing audit and visual QC", flush=True)
    audit = pd.DataFrame(records)
    audit.to_csv(
        output_dir / "preprocessing_smoke_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )
    figure.suptitle(
        "VinDr transfer learning Step 2: PNG preprocessing smoke test\n"
        "Development images only; no locked-test access, model loading, inference, or training",
        fontsize=14,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.965))
    figure.savefig(output_dir / "preprocessing_smoke_qc.png", dpi=160, bbox_inches="tight")
    plt.close(figure)

    print("Step 5/6: checking orientation and preprocessing invariants", flush=True)
    expected_flip = audit["Laterality"].eq("R")
    orientation_rule_passed = bool(
        np.array_equal(audit["HorizontalFlipApplied"].to_numpy(), expected_flip.to_numpy())
    )
    aspect_ratio_restoration_passed = bool(
        audit["AspectRatioRelativeError"].le(0.001).all()
    )
    source_geometry_retention_passed = bool(
        audit["SourceGeometryRetained"].all()
    )
    geometry_policy_passed = (
        source_geometry_retention_passed
        if RETAIN_SOURCE_GEOMETRY
        else aspect_ratio_restoration_passed
    )
    checks = {
        "geometry_mode": GEOMETRY_MODE,
        "selected_pairs": int(len(selected)),
        "processed_images": int(len(audit)),
        "transfer_training_pairs_sampled": int(
            selected["SplitRole"].eq("TransferTraining").sum()
        ),
        "validation_pairs_sampled": int(selected["SplitRole"].eq("Validation").sum()),
        "locked_test_manifest_opened": False,
        "locked_test_images_opened": False,
        "aspect_ratio_restoration_passed": aspect_ratio_restoration_passed,
        "source_geometry_retention_passed": source_geometry_retention_passed,
        "geometry_policy_passed": geometry_policy_passed,
        "orientation_rule_passed": orientation_rule_passed,
        "clahe_zero_preservation_passed": bool(
            audit["OriginalZeroPixelsPreserved"].all()
        ),
        "all_images_have_retained_patches": bool(audit["RetainedPatches"].gt(0).all()),
        "efficientnet_tensor_checks_passed": bool(
            audit["EfficientNetTensorFinite"].all()
        ),
        "minimum_retained_patches": int(audit["RetainedPatches"].min()),
        "maximum_retained_patches": int(audit["RetainedPatches"].max()),
        "model_loaded": False,
        "model_inference_performed": False,
        "model_training_performed": False,
    }
    checks["passed"] = bool(
        checks["geometry_policy_passed"]
        and checks["orientation_rule_passed"]
        and checks["clahe_zero_preservation_passed"]
        and checks["all_images_have_retained_patches"]
        and checks["efficientnet_tensor_checks_passed"]
        and not checks["locked_test_manifest_opened"]
        and not checks["locked_test_images_opened"]
    )
    write_json(output_dir / "preprocessing_smoke_integrity.json", checks)
    if not checks["passed"]:
        raise RuntimeError(f"Step 2 preprocessing smoke test failed: {checks}")

    print("Step 6/6: writing the human-readable summary", flush=True)
    summary = "\n".join(
        [
            "VINDR TRANSFER LEARNING - STEP 2 PREPROCESSING SMOKE TEST",
            "=" * 68,
            f"Selected development pairs: {len(selected)}",
            f"Processed CC/MLO images: {len(audit)}",
            "Locked official test manifest opened: NO",
            "Locked official test images opened: NO",
            f"Geometry mode: {checks['geometry_mode']}",
            f"Selected geometry policy passed: {checks['geometry_policy_passed']}",
            f"Laterality orientation rule passed: {checks['orientation_rule_passed']}",
            f"CLAHE zero preservation passed: {checks['clahe_zero_preservation_passed']}",
            f"All images retained graph patches: {checks['all_images_have_retained_patches']}",
            f"Retained patch range: {checks['minimum_retained_patches']} to {checks['maximum_retained_patches']}",
            f"EfficientNet tensor checks passed: {checks['efficientnet_tensor_checks_passed']}",
            "Model loading, inference, and training: NO",
            "",
            "STEP 2 STATUS: PASSED",
            "Next step: build development graph caches and verify graph distributions.",
        ]
    ) + "\n"
    (output_dir / "step2_summary.txt").write_text(summary, encoding="utf-8")
    print(summary, flush=True)
    print(f"Step 2 outputs: {output_dir}", flush=True)


def run_step1(args: argparse.Namespace) -> None:
    vindr_root = Path(args.vindr_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Step 1/8: reading official VinDr annotations", flush=True)
    annotations, annotation_path, image_root = read_annotations(vindr_root)
    official_counts = (
        annotations.groupby("split")
        .agg(Images=("image_id", "size"), Studies=("study_id", "nunique"))
        .reset_index()
    )
    official_counts.to_csv(
        output_dir / "official_split_counts.csv", index=False, encoding="utf-8-sig"
    )

    print("Step 2/8: constructing official training and locked-test pairs", flush=True)
    development, invalid_training = build_pair_manifest(
        annotations, image_root, "training"
    )
    locked_test, invalid_test = build_pair_manifest(annotations, image_root, "test")

    print("Step 3/8: checking all eligible PNG paths", flush=True)
    missing_paths = check_paths(development, locked_test)
    (output_dir / "missing_paths.txt").write_text(
        "\n".join(missing_paths) + ("\n" if missing_paths else ""),
        encoding="utf-8",
    )
    if missing_paths:
        raise RuntimeError(f"Missing {len(missing_paths):,} eligible PNG files.")

    print("Step 4/8: creating the study-level transfer split", flush=True)
    development, training, validation = split_development_pairs(
        development,
        validation_fraction=float(args.validation_fraction),
        seed=int(args.seed),
    )
    locked_test = locked_test.copy()
    locked_test["SplitRole"] = "LockedOfficialTest"

    print("Step 5/8: running leakage and schema checks", flush=True)
    role_studies = {
        "TransferTraining": set(training["StudyId"].astype(str)),
        "Validation": set(validation["StudyId"].astype(str)),
        "LockedOfficialTest": set(locked_test["StudyId"].astype(str)),
    }
    overlaps = {
        "training_vs_validation": len(
            role_studies["TransferTraining"] & role_studies["Validation"]
        ),
        "training_vs_test": len(
            role_studies["TransferTraining"] & role_studies["LockedOfficialTest"]
        ),
        "validation_vs_test": len(
            role_studies["Validation"] & role_studies["LockedOfficialTest"]
        ),
    }
    if any(overlaps.values()):
        raise RuntimeError(f"StudyId leakage detected: {overlaps}")
    for name, frame in (
        ("development", development),
        ("training", training),
        ("validation", validation),
        ("locked_test", locked_test),
    ):
        if frame["PairKey"].duplicated().any():
            raise RuntimeError(f"Duplicate PairKey values in {name} manifest.")
        if not set(frame["Target"].unique()).issubset({0, 1}):
            raise RuntimeError(f"Unexpected targets in {name} manifest.")

    print("Step 6/8: saving immutable split manifests", flush=True)
    development.to_csv(
        output_dir / "vindr_development_manifest.csv",
        index=False,
        encoding="utf-8-sig",
    )
    training.to_csv(
        output_dir / "vindr_transfer_training_manifest.csv",
        index=False,
        encoding="utf-8-sig",
    )
    validation.to_csv(
        output_dir / "vindr_validation_manifest.csv",
        index=False,
        encoding="utf-8-sig",
    )
    locked_test.to_csv(
        output_dir / "vindr_locked_test_manifest.csv",
        index=False,
        encoding="utf-8-sig",
    )
    invalid_frames = [
        frame for frame in (invalid_training, invalid_test) if not frame.empty
    ]
    invalid = (
        pd.concat(invalid_frames, ignore_index=True)
        if invalid_frames
        else pd.DataFrame(
            columns=[
                "OfficialSplit",
                "StudyId",
                "Laterality",
                "Rows",
                "Views",
                "BiradsValues",
                "DensityValues",
            ]
        )
    )
    invalid.to_csv(
        output_dir / "invalid_pair_groups.csv", index=False, encoding="utf-8-sig"
    )

    print("Step 7/8: saving distribution and integrity reports", flush=True)
    distribution = pd.DataFrame(
        [
            distribution_row("TransferTraining", training),
            distribution_row("Validation", validation),
            distribution_row("LockedOfficialTest", locked_test),
        ]
    )
    distribution.to_csv(
        output_dir / "split_distribution.csv", index=False, encoding="utf-8-sig"
    )

    integrity = {
        "step": "VinDr transfer learning Step 1: locked split preparation",
        "seed": int(args.seed),
        "validation_fraction": float(args.validation_fraction),
        "source_annotations": str(annotation_path),
        "source_annotations_sha256": sha256_file(annotation_path),
        "source_images": str(image_root),
        "planned_geometry_mode": GEOMETRY_MODE,
        "target_definition": {
            "0": "BI-RADS 1-2",
            "1": "BI-RADS 4-5",
            "excluded": "BI-RADS 3",
        },
        "study_id_overlaps": overlaps,
        "invalid_pair_groups": int(len(invalid)),
        "missing_png_paths": int(len(missing_paths)),
        "official_test_used_for_training": False,
        "official_test_used_for_validation": False,
        "official_test_locked_until_final_stage": True,
        "model_training_performed": False,
        "model_inference_performed": False,
        "manifests": {},
    }
    for name in (
        "vindr_development_manifest.csv",
        "vindr_transfer_training_manifest.csv",
        "vindr_validation_manifest.csv",
        "vindr_locked_test_manifest.csv",
    ):
        path = output_dir / name
        integrity["manifests"][name] = {
            "path": str(path),
            "sha256": sha256_file(path),
        }
    write_json(output_dir / "split_integrity.json", integrity)

    print("Step 8/8: writing the human-readable summary", flush=True)
    lines = [
        "VINDR TRANSFER LEARNING - STEP 1 SPLIT SUMMARY",
        "=" * 58,
        "Official VinDr training is divided by StudyId into transfer-training and validation.",
        "The official VinDr test cohort is locked and must not be used before final evaluation.",
        "",
        distribution.to_string(index=False, float_format=lambda value: f"{value:.2f}"),
        "",
        f"Invalid CC-MLO groups: {len(invalid):,}",
        f"Missing eligible PNG paths: {len(missing_paths):,}",
        f"StudyId overlaps: {overlaps}",
        "Model training performed: NO",
        "Model inference performed: NO",
        f"Next step: PNG preprocessing smoke test ({GEOMETRY_MODE}).",
    ]
    summary = "\n".join(lines) + "\n"
    (output_dir / "step1_summary.txt").write_text(summary, encoding="utf-8")
    print(summary, flush=True)
    print(f"Step 1 outputs: {output_dir}", flush=True)


def extract_patch_records(image: np.ndarray) -> list[dict]:
    """Match the retained Mammo-TR graph-patch extraction policy exactly."""
    records: list[dict] = []
    for y in patch_axis_starts(int(image.shape[0])):
        for x in patch_axis_starts(int(image.shape[1])):
            patch = image[y : y + PATCH_SIZE, x : x + PATCH_SIZE]
            nonzero_percent = float(100.0 * np.mean(patch > 0))
            records.append(
                {
                    "x": int(x),
                    "y": int(y),
                    "nonzero_percent": nonzero_percent,
                    "retained": bool(
                        nonzero_percent >= MIN_NONZERO_PATCH_PERCENT
                    ),
                    "patch": patch,
                }
            )
    return records


def prepare_patch_for_resnet(patch: np.ndarray) -> np.ndarray:
    scaled = patch.astype(np.float32) / 255.0
    channels = np.repeat(scaled[None, :, :], repeats=3, axis=0)
    return np.ascontiguousarray((channels - IMAGENET_MEAN) / IMAGENET_STD)


def build_knn_edge_index(position: np.ndarray, k: int = GRAPH_K) -> np.ndarray:
    """Build the same symmetric spatial k-NN graph used by the trained GATv2."""
    position = np.asarray(position, dtype=np.float32)
    if position.ndim != 2 or position.shape[1] != 2:
        raise ValueError(f"Expected normalized positions shaped (N, 2): {position.shape}")
    if not np.isfinite(position).all():
        raise ValueError("Non-finite normalized graph coordinates were found.")
    node_count = int(position.shape[0])
    if node_count < 2:
        return np.empty((2, 0), dtype=np.int32)
    effective_k = min(int(k), node_count - 1)
    delta = position[:, None, :] - position[None, :, :]
    distance_squared = np.einsum("ijk,ijk->ij", delta, delta)
    np.fill_diagonal(distance_squared, np.inf)
    neighbours = np.argsort(distance_squared, axis=1, kind="stable")[:, :effective_k]
    source = np.repeat(np.arange(node_count, dtype=np.int32), effective_k)
    target = neighbours.reshape(-1).astype(np.int32, copy=False)
    directed = np.column_stack([source, target])
    directed = np.concatenate([directed, directed[:, ::-1]], axis=0)
    directed = np.unique(directed, axis=0)
    directed = directed[directed[:, 0] != directed[:, 1]]
    return directed.T.astype(np.int32, copy=False)


def validate_edge_index(edge_index: np.ndarray, node_count: int) -> None:
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(f"Invalid edge-index shape: {edge_index.shape}")
    if not edge_index.size:
        return
    if int(edge_index.min()) < 0 or int(edge_index.max()) >= node_count:
        raise ValueError("An edge endpoint is outside the node range.")
    if np.any(edge_index[0] == edge_index[1]):
        raise ValueError("A graph self-edge was found.")
    pairs = edge_index.T
    if len(np.unique(pairs, axis=0)) != len(pairs):
        raise ValueError("Duplicate directed graph edges were found.")
    forward = np.sort(
        edge_index[0].astype(np.int64) * node_count
        + edge_index[1].astype(np.int64)
    )
    reverse = np.sort(
        edge_index[1].astype(np.int64) * node_count
        + edge_index[0].astype(np.int64)
    )
    if not np.array_equal(forward, reverse):
        raise ValueError("The graph edge set is not symmetric.")


def development_image_table(manifest: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for pair in manifest.itertuples(index=False):
        for view in ("CC", "MLO"):
            rows.append(
                {
                    "ImageId": str(getattr(pair, f"{view}_ImageId")),
                    "PairKey": str(pair.PairKey),
                    "StudyId": str(pair.StudyId),
                    "Laterality": str(pair.Laterality),
                    "View": view,
                    "Target": int(pair.Target),
                    "BreastBirads": str(pair.BreastBirads),
                    "DensityName": str(pair.DensityName),
                    "SplitRole": str(pair.SplitRole),
                    "Path": str(getattr(pair, f"{view}_Path")),
                    "OfficialWidth": int(getattr(pair, f"{view}_OfficialWidth")),
                    "OfficialHeight": int(getattr(pair, f"{view}_OfficialHeight")),
                }
            )
    table = pd.DataFrame(rows).sort_values(
        ["StudyId", "Laterality", "View"]
    ).reset_index(drop=True)
    if table["ImageId"].duplicated().any():
        duplicates = table.loc[table["ImageId"].duplicated(), "ImageId"].tolist()
        raise RuntimeError(f"Duplicate VinDr image identifiers: {duplicates[:5]}")
    return table


def load_frozen_resnet50_for_graphs(device):
    import torch
    from torchvision.models import ResNet50_Weights, resnet50

    weights = ResNet50_Weights.IMAGENET1K_V2
    checkpoint_name = Path(urlparse(weights.url).path).name
    checkpoint_path = Path(torch.hub.get_dir()) / "checkpoints" / checkpoint_name
    if not checkpoint_path.is_file():
        raise RuntimeError(
            "The original ResNet-50 IMAGENET1K_V2 weights are not cached locally: "
            f"{checkpoint_path}"
        )
    encoder = resnet50(weights=weights)
    encoder.fc = torch.nn.Identity()
    for parameter in encoder.parameters():
        parameter.requires_grad = False
    encoder.eval().to(device)
    if any(parameter.requires_grad for parameter in encoder.parameters()):
        raise RuntimeError("The ResNet-50 feature extractor is not completely frozen.")
    return encoder, weights, checkpoint_path


def extract_graph_cache(
    image_table: pd.DataFrame,
    cache_path: Path,
    config_signature: str,
    encoder,
    device,
    patch_batch_size: int,
) -> None:
    import torch

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "r+" if cache_path.exists() else "w"
    with h5py.File(cache_path, mode) as store:
        existing_signature = str(store.attrs.get("config_signature", ""))
        if existing_signature and existing_signature != config_signature:
            raise RuntimeError(
                f"Existing graph cache uses different settings: {cache_path}"
            )
        store.attrs["config_signature"] = config_signature
        store.attrs["split_role"] = str(image_table["SplitRole"].iloc[0])
        store.attrs["feature_dimension"] = RESNET_FEATURE_DIMENSION
        store.attrs["patch_size"] = PATCH_SIZE
        store.attrs["patch_stride"] = PATCH_STRIDE
        store.attrs["minimum_nonzero_patch_percent"] = MIN_NONZERO_PATCH_PERCENT
        store.attrs["graph_k"] = GRAPH_K
        store.attrs["geometry"] = GEOMETRY_MODE
        store.attrs["orientation"] = "left_unchanged_right_horizontal_flip"
        images_group = store.require_group("images")
        temporary_group = store.require_group("_temporary")
        for key in list(temporary_group.keys()):
            del temporary_group[key]
        completed = len(images_group)
        total = len(image_table)
        print(
            f"  {cache_path.stem}: {completed:,}/{total:,} graphs already cached",
            flush=True,
        )
        started = time.monotonic()
        new_count = 0
        for ordinal, row in enumerate(image_table.itertuples(index=False), start=1):
            image_id = str(row.ImageId)
            if image_id in images_group:
                continue
            downloaded, corrected, oriented, processed, flipped = preprocess_png(
                Path(row.Path),
                str(row.Laterality),
                int(row.OfficialWidth),
                int(row.OfficialHeight),
            )
            candidates = extract_patch_records(processed)
            retained = [record for record in candidates if record["retained"]]
            if not retained:
                raise RuntimeError(f"No graph patch retained for {row.Path}")
            feature_batches: list[np.ndarray] = []
            for start in range(0, len(retained), patch_batch_size):
                batch = retained[start : start + patch_batch_size]
                array = np.stack(
                    [prepare_patch_for_resnet(record["patch"]) for record in batch]
                )
                tensor = torch.from_numpy(array).to(device=device, dtype=torch.float32)
                with torch.inference_mode():
                    output = encoder(tensor)
                if output.ndim != 2 or output.shape[1] != RESNET_FEATURE_DIMENSION:
                    raise RuntimeError(
                        f"Unexpected ResNet feature shape: {tuple(output.shape)}"
                    )
                feature_batches.append(
                    output.detach().cpu().numpy().astype(np.float32)
                )
            features = np.concatenate(feature_batches, axis=0)
            if not np.isfinite(features).all():
                raise RuntimeError(f"Non-finite ResNet features for {image_id}")
            coordinates = np.asarray(
                [[record["x"], record["y"]] for record in retained],
                dtype=np.int32,
            )
            centers = coordinates.astype(np.float32) + PATCH_SIZE / 2.0
            normalized = np.column_stack(
                [
                    centers[:, 0] / processed.shape[1],
                    centers[:, 1] / processed.shape[0],
                ]
            ).astype(np.float32)
            if not ((normalized >= 0.0) & (normalized <= 1.0)).all():
                raise RuntimeError(f"Invalid normalized coordinates for {image_id}")
            edges = build_knn_edge_index(normalized, GRAPH_K)
            validate_edge_index(edges, len(retained))
            temporary = temporary_group.create_group(image_id)
            temporary.create_dataset(
                "features", data=features.astype(np.float16), compression="lzf"
            )
            temporary.create_dataset(
                "xy_normalized", data=normalized, compression="lzf"
            )
            temporary.create_dataset("edge_index", data=edges, compression="lzf")
            temporary.attrs["candidate_patches"] = len(candidates)
            temporary.attrs["retained_patches"] = len(retained)
            temporary.attrs["downloaded_width"] = int(downloaded.shape[1])
            temporary.attrs["downloaded_height"] = int(downloaded.shape[0])
            temporary.attrs["processed_width"] = int(processed.shape[1])
            temporary.attrs["processed_height"] = int(processed.shape[0])
            temporary.attrs["horizontal_flip_applied"] = bool(flipped)
            temporary.attrs["target"] = int(row.Target)
            temporary.attrs["view"] = str(row.View)
            store.flush()
            store.move(f"_temporary/{image_id}", f"images/{image_id}")
            store.flush()
            new_count += 1
            completed_now = completed + new_count
            if completed_now % 100 == 0 or completed_now == total:
                elapsed = max(time.monotonic() - started, 1e-6)
                rate = new_count / elapsed
                remaining = (total - completed_now) / rate if rate > 0 else float("nan")
                print(
                    f"  {cache_path.stem}: {completed_now:,}/{total:,} | "
                    f"new rate {rate:.2f} images/s | ETA {remaining / 60.0:.1f} min",
                    flush=True,
                )


def verify_graph_cache(
    image_table: pd.DataFrame,
    cache_path: Path,
    config_signature: str,
) -> pd.DataFrame:
    expected = set(image_table["ImageId"].astype(str))
    rows: list[dict] = []
    with h5py.File(cache_path, "r") as store:
        if str(store.attrs.get("config_signature", "")) != config_signature:
            raise RuntimeError(f"Graph-cache signature mismatch: {cache_path}")
        if list(store["_temporary"].keys()):
            raise RuntimeError(f"Unfinished temporary graph groups: {cache_path}")
        actual = set(store["images"].keys())
        if actual != expected:
            raise RuntimeError(
                f"Graph-cache membership mismatch: expected {len(expected)}, got {len(actual)}"
            )
        for row in image_table.itertuples(index=False):
            group = store[f"images/{row.ImageId}"]
            nodes = int(group.attrs["retained_patches"])
            candidates = int(group.attrs["candidate_patches"])
            feature_shape = tuple(group["features"].shape)
            xy = group["xy_normalized"][:]
            edges = group["edge_index"][:].astype(np.int32)
            if feature_shape != (nodes, RESNET_FEATURE_DIMENSION):
                raise RuntimeError(f"Feature shape mismatch for {row.ImageId}")
            if xy.shape != (nodes, 2) or not np.isfinite(xy).all():
                raise RuntimeError(f"Coordinate validation failed for {row.ImageId}")
            if not np.isfinite(group["features"][:]).all():
                raise RuntimeError(f"Feature validation failed for {row.ImageId}")
            validate_edge_index(edges, nodes)
            rows.append(
                {
                    "ImageId": str(row.ImageId),
                    "PairKey": str(row.PairKey),
                    "StudyId": str(row.StudyId),
                    "Laterality": str(row.Laterality),
                    "View": str(row.View),
                    "Target": int(row.Target),
                    "BreastBirads": str(row.BreastBirads),
                    "DensityName": str(row.DensityName),
                    "SplitRole": str(row.SplitRole),
                    "CandidatePatches": candidates,
                    "RetainedNodes": nodes,
                    "DirectedEdges": int(edges.shape[1]),
                    "ProcessedWidth": int(group.attrs["processed_width"]),
                    "ProcessedHeight": int(group.attrs["processed_height"]),
                    "HorizontalFlipApplied": bool(
                        group.attrs["horizontal_flip_applied"]
                    ),
                    "FeatureDimension": int(feature_shape[1]),
                }
            )
    return pd.DataFrame(rows)


def graph_distribution_table(summary: pd.DataFrame) -> pd.DataFrame:
    grouped = summary.groupby(["SplitRole", "Target", "View"], sort=True)
    result = grouped.agg(
        Graphs=("ImageId", "size"),
        CandidateMean=("CandidatePatches", "mean"),
        NodesMean=("RetainedNodes", "mean"),
        NodesMedian=("RetainedNodes", "median"),
        NodesMinimum=("RetainedNodes", "min"),
        NodesMaximum=("RetainedNodes", "max"),
        DirectedEdgesMean=("DirectedEdges", "mean"),
    ).reset_index()
    return result


def save_graph_distribution_figure(summary: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    roles = ["TransferTraining", "Validation"]
    views = ["CC", "MLO"]
    bins = np.arange(
        int(summary["RetainedNodes"].min()),
        int(summary["RetainedNodes"].max()) + 2,
        2,
    )
    for row_index, role in enumerate(roles):
        for column_index, view in enumerate(views):
            axis = axes[row_index, column_index]
            subset = summary.loc[
                summary["SplitRole"].eq(role) & summary["View"].eq(view)
            ]
            for target, color, label in (
                (0, "#4472C4", "BI-RADS 1-2"),
                (1, "#C55A11", "BI-RADS 4-5"),
            ):
                values = subset.loc[subset["Target"].eq(target), "RetainedNodes"]
                axis.hist(
                    values,
                    bins=bins,
                    density=True,
                    alpha=0.50,
                    color=color,
                    label=label,
                )
            axis.set_title(f"{role} - {view}")
            axis.grid(axis="y", alpha=0.2)
            if row_index == 1:
                axis.set_xlabel("Retained graph nodes")
            if column_index == 0:
                axis.set_ylabel("Density")
            axis.legend(fontsize=8)
    figure.suptitle(
        f"VinDr development graph-node distributions ({GEOMETRY_MODE})",
        fontsize=13,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def run_step3(args: argparse.Namespace) -> None:
    import torch

    split_dir = Path(args.split_dir).resolve()
    output_dir = Path(args.step3_output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    integrity_path = split_dir / "split_integrity.json"
    if not integrity_path.is_file():
        raise FileNotFoundError(f"Missing Step 1 integrity report: {integrity_path}")
    split_integrity = json.loads(integrity_path.read_text(encoding="utf-8"))
    if not bool(split_integrity.get("official_test_locked_until_final_stage")):
        raise RuntimeError("The official VinDr test cohort is not marked as locked.")

    print("Step 1/7: verifying development manifests without opening test", flush=True)
    training_path = verify_manifest_hash(
        split_dir, "vindr_transfer_training_manifest.csv", split_integrity
    )
    validation_path = verify_manifest_hash(
        split_dir, "vindr_validation_manifest.csv", split_integrity
    )
    training = pd.read_csv(training_path, dtype={"StudyId": str})
    validation = pd.read_csv(validation_path, dtype={"StudyId": str})
    if set(training["StudyId"]) & set(validation["StudyId"]):
        raise RuntimeError("Training-validation StudyId leakage was detected.")
    training_images = development_image_table(training)
    validation_images = development_image_table(validation)
    if set(training_images["ImageId"]) & set(validation_images["ImageId"]):
        raise RuntimeError("Training-validation image leakage was detected.")

    print("Step 2/7: loading the frozen ResNet-50 feature extractor", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))
    torch.backends.cudnn.benchmark = False
    encoder, weights, checkpoint_path = load_frozen_resnet50_for_graphs(device)
    weight_sha256 = sha256_file(checkpoint_path)
    configuration = {
        "training_manifest_sha256": sha256_file(training_path),
        "validation_manifest_sha256": sha256_file(validation_path),
        "resnet_weights": str(weights),
        "resnet_checkpoint_sha256": weight_sha256,
        "feature_dimension": RESNET_FEATURE_DIMENSION,
        "geometry": GEOMETRY_MODE,
        "orientation": "left_unchanged_right_horizontal_flip",
        "clahe_clip_limit": CLAHE_CLIP_LIMIT,
        "clahe_tile_grid": list(CLAHE_TILE_GRID),
        "patch_size": PATCH_SIZE,
        "patch_stride": PATCH_STRIDE,
        "minimum_nonzero_patch_percent": MIN_NONZERO_PATCH_PERCENT,
        "graph_k": GRAPH_K,
    }
    canonical = json.dumps(configuration, sort_keys=True, separators=(",", ":"))
    signature = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    configuration["config_signature"] = signature
    write_json(output_dir / "graph_cache_configuration.json", configuration)
    print(
        f"  Device: {device}; development images: "
        f"{len(training_images):,} training + {len(validation_images):,} validation",
        flush=True,
    )

    print("Step 3/7: building resumable transfer-training graph cache", flush=True)
    training_cache = output_dir / "transfer_training_graphs.h5"
    extract_graph_cache(
        training_images,
        training_cache,
        signature,
        encoder,
        device,
        int(args.patch_batch_size),
    )

    print("Step 4/7: building resumable validation graph cache", flush=True)
    validation_cache = output_dir / "validation_graphs.h5"
    extract_graph_cache(
        validation_images,
        validation_cache,
        signature,
        encoder,
        device,
        int(args.patch_batch_size),
    )
    del encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("Step 5/7: validating all graph-cache records", flush=True)
    training_summary = verify_graph_cache(training_images, training_cache, signature)
    validation_summary = verify_graph_cache(validation_images, validation_cache, signature)
    training_summary.to_csv(
        output_dir / "transfer_training_image_graph_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    validation_summary.to_csv(
        output_dir / "validation_image_graph_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    combined = pd.concat([training_summary, validation_summary], ignore_index=True)
    distribution = graph_distribution_table(combined)
    distribution.to_csv(
        output_dir / "graph_distribution_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pair_summary = combined.pivot(
        index=["PairKey", "StudyId", "Laterality", "Target", "SplitRole"],
        columns="View",
        values="RetainedNodes",
    ).reset_index()
    if pair_summary[["CC", "MLO"]].isna().any().any():
        raise RuntimeError("A development pair is missing a CC or MLO graph.")
    pair_summary.to_csv(
        output_dir / "pair_graph_summary.csv", index=False, encoding="utf-8-sig"
    )

    print("Step 6/7: saving distribution figure and integrity report", flush=True)
    save_graph_distribution_figure(
        combined, output_dir / "graph_node_distribution.png"
    )
    checks = {
        "passed": True,
        "locked_test_manifest_opened": False,
        "locked_test_images_opened": False,
        "training_validation_study_overlap": 0,
        "training_validation_image_overlap": 0,
        "transfer_training_pairs": int(len(training)),
        "validation_pairs": int(len(validation)),
        "transfer_training_graphs": int(len(training_summary)),
        "validation_graphs": int(len(validation_summary)),
        "all_pairs_have_cc_and_mlo_graphs": True,
        "minimum_retained_nodes": int(combined["RetainedNodes"].min()),
        "maximum_retained_nodes": int(combined["RetainedNodes"].max()),
        "all_feature_dimensions": sorted(
            combined["FeatureDimension"].astype(int).unique().tolist()
        ),
        "all_graph_edges_validated": True,
        "all_cached_features_finite": True,
        "frozen_resnet_feature_inference_performed": True,
        "classification_inference_performed": False,
        "model_fine_tuning_performed": False,
        "config_signature": signature,
        "device": str(device),
        "cache_files": {
            "transfer_training_graphs.h5": {
                "bytes": int(training_cache.stat().st_size)
            },
            "validation_graphs.h5": {
                "bytes": int(validation_cache.stat().st_size)
            },
        },
    }
    write_json(output_dir / "step3_integrity.json", checks)

    print("Step 7/7: writing the human-readable summary", flush=True)
    role_means = combined.groupby(["SplitRole", "View"])["RetainedNodes"].mean()
    lines = [
        "VINDR TRANSFER LEARNING - STEP 3 GRAPH CACHE SUMMARY",
        "=" * 64,
        f"Device used for frozen feature extraction: {device}",
        f"Transfer-training pairs/graphs: {len(training):,} / {len(training_summary):,}",
        f"Validation pairs/graphs: {len(validation):,} / {len(validation_summary):,}",
        "Locked official test manifest opened: NO",
        "Locked official test images opened: NO",
        f"Graph node range: {combined['RetainedNodes'].min()} to {combined['RetainedNodes'].max()}",
        f"Training mean nodes (CC/MLO): {role_means.loc[('TransferTraining', 'CC')]:.2f} / {role_means.loc[('TransferTraining', 'MLO')]:.2f}",
        f"Validation mean nodes (CC/MLO): {role_means.loc[('Validation', 'CC')]:.2f} / {role_means.loc[('Validation', 'MLO')]:.2f}",
        f"Node feature dimension for GATv2 input: {RESNET_FEATURE_DIMENSION} ResNet + 2 coordinates = {RESNET_FEATURE_DIMENSION + 2}",
        "All feature tensors finite: YES",
        "All edge sets symmetric, unique, self-loop free, and in range: YES",
        "Every development breast has paired CC and MLO graphs: YES",
        "Classification inference performed: NO",
        "Model fine-tuning performed: NO",
        "",
        distribution.to_string(index=False, float_format=lambda value: f"{value:.2f}"),
        "",
        "STEP 3 STATUS: PASSED",
        "Next step: run an EfficientNet transfer-learning smoke test.",
    ]
    summary = "\n".join(lines) + "\n"
    (output_dir / "step3_summary.txt").write_text(summary, encoding="utf-8")
    print(summary, flush=True)
    print(f"Step 3 outputs: {output_dir}", flush=True)


def select_balanced_smoke_pairs(
    manifest: pd.DataFrame,
    pairs_per_target_laterality: int,
) -> pd.DataFrame:
    """Select deterministic diagnostic pairs without altering the full manifests."""
    selections: list[pd.DataFrame] = []
    for target in (0, 1):
        for laterality in ("L", "R"):
            group = manifest.loc[
                manifest["Target"].eq(target)
                & manifest["Laterality"].eq(laterality)
            ].sort_values(["DensityName", "BreastBirads", "StudyId"])
            if len(group) < pairs_per_target_laterality:
                raise RuntimeError(
                    f"Insufficient smoke pairs for target={target}, laterality={laterality}."
                )
            positions = np.linspace(
                0,
                len(group) - 1,
                num=pairs_per_target_laterality,
                dtype=int,
            )
            selections.append(group.iloc[positions])
    selected = pd.concat(selections, ignore_index=True).sort_values(
        ["Target", "Laterality", "StudyId"]
    )
    if selected["PairKey"].duplicated().any():
        raise RuntimeError("Duplicate pairs were selected for the EfficientNet smoke test.")
    return selected.reset_index(drop=True)


class EfficientNetSmokeDataset:
    def __init__(self, pairs: pd.DataFrame) -> None:
        self.pairs = pairs.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.pairs)

    @staticmethod
    def _tensor(row: pd.Series, view: str) -> np.ndarray:
        _, _, _, processed, _ = preprocess_png(
            Path(str(row[f"{view}_Path"])),
            str(row["Laterality"]),
            int(row[f"{view}_OfficialWidth"]),
            int(row[f"{view}_OfficialHeight"]),
        )
        return efficientnet_tensor(processed).astype(np.float32, copy=False)

    def __getitem__(self, index: int) -> dict:
        row = self.pairs.iloc[int(index)]
        return {
            "cc": self._tensor(row, "CC"),
            "mlo": self._tensor(row, "MLO"),
            "target": np.float32(row.Target),
            "pair_key": str(row.PairKey),
            "study_id": str(row.StudyId),
            "laterality": str(row.Laterality),
        }


def module_state_sha256(module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode("utf-8"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def efficientnet_smoke_evaluate(model, loader, device) -> tuple[pd.DataFrame, float]:
    import torch
    import torch.nn.functional as functional

    model.eval()
    records: list[dict] = []
    weighted_loss = 0.0
    count = 0
    with torch.inference_mode():
        for batch in loader:
            cc = batch["cc"].to(device=device, dtype=torch.float32)
            mlo = batch["mlo"].to(device=device, dtype=torch.float32)
            target = batch["target"].to(device=device, dtype=torch.float32)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                logits = model(cc, mlo)
                loss = functional.binary_cross_entropy_with_logits(logits, target)
            probabilities = torch.sigmoid(logits).detach().cpu().numpy()
            target_values = target.detach().cpu().numpy()
            batch_count = int(target.numel())
            weighted_loss += float(loss.item()) * batch_count
            count += batch_count
            for offset in range(batch_count):
                records.append(
                    {
                        "PairKey": str(batch["pair_key"][offset]),
                        "StudyId": str(batch["study_id"][offset]),
                        "Laterality": str(batch["laterality"][offset]),
                        "Target": int(target_values[offset]),
                        "Probability": float(probabilities[offset]),
                    }
                )
    result = pd.DataFrame(records)
    return result, weighted_loss / max(count, 1)


def run_step4(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as functional
    from torch.utils.data import DataLoader

    split_dir = Path(args.split_dir).resolve()
    output_dir = Path(args.step4_output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    source_checkpoint = Path(args.source_efficientnet_checkpoint).resolve()
    if not source_checkpoint.is_file():
        raise FileNotFoundError(f"Missing source EfficientNet checkpoint: {source_checkpoint}")

    print("Step 1/8: verifying manifests and the locked-test boundary", flush=True)
    split_integrity_path = split_dir / "split_integrity.json"
    if not split_integrity_path.is_file():
        raise FileNotFoundError(split_integrity_path)
    split_integrity = json.loads(split_integrity_path.read_text(encoding="utf-8"))
    if not bool(split_integrity.get("official_test_locked_until_final_stage")):
        raise RuntimeError("The official VinDr test cohort is not marked as locked.")
    training_path = verify_manifest_hash(
        split_dir, "vindr_transfer_training_manifest.csv", split_integrity
    )
    validation_path = verify_manifest_hash(
        split_dir, "vindr_validation_manifest.csv", split_integrity
    )
    training = pd.read_csv(training_path, dtype={"StudyId": str})
    validation = pd.read_csv(validation_path, dtype={"StudyId": str})
    if set(training["StudyId"]) & set(validation["StudyId"]):
        raise RuntimeError("Training-validation StudyId leakage was detected.")

    print("Step 2/8: selecting small balanced development-only smoke cohorts", flush=True)
    smoke_training = select_balanced_smoke_pairs(
        training, int(args.smoke_training_pairs_per_group)
    )
    smoke_validation = select_balanced_smoke_pairs(
        validation, int(args.smoke_validation_pairs_per_group)
    )
    if set(smoke_training["StudyId"]) & set(smoke_validation["StudyId"]):
        raise RuntimeError("Smoke-cohort StudyId leakage was detected.")
    smoke_training.to_csv(
        output_dir / "smoke_training_pairs.csv", index=False, encoding="utf-8-sig"
    )
    smoke_validation.to_csv(
        output_dir / "smoke_validation_pairs.csv", index=False, encoding="utf-8-sig"
    )

    print("Step 3/8: loading the exact Mammo-tr EfficientNetV2-S checkpoint", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))
    torch.backends.cudnn.benchmark = False
    import mammo_tr_complete_research_pipeline as source_pipeline

    namespace = source_pipeline._build_embedded_efficientnet_namespace()
    model = namespace.DualViewEfficientNetV2S(
        weights=None,
        fusion_dimension=512,
        dropout=0.30,
    ).to(device)
    source_sha256_before = sha256_file(source_checkpoint)
    checkpoint = torch.load(
        source_checkpoint, map_location=device, weights_only=False
    )
    if not valid_no_augmentation_efficientnet_checkpoint(
        checkpoint.get("candidate_name")
    ):
        raise RuntimeError("Unexpected EfficientNet source-checkpoint candidate.")
    incompatible = model.load_state_dict(checkpoint["model_state"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Checkpoint incompatibility: {incompatible}")
    original_backbone_hash = module_state_sha256(model.backbone)
    original_head_hash = module_state_sha256(model.fusion_head)

    training_loader = DataLoader(
        EfficientNetSmokeDataset(smoke_training),
        batch_size=int(args.smoke_batch_size),
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(int(args.seed)),
    )
    validation_loader = DataLoader(
        EfficientNetSmokeDataset(smoke_validation),
        batch_size=int(args.smoke_batch_size),
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    print("Step 4/8: running baseline validation-smoke inference", flush=True)
    baseline, baseline_loss = efficientnet_smoke_evaluate(
        model, validation_loader, device
    )
    baseline = baseline.rename(columns={"Probability": "BaselineProbability"})

    print("Step 5/8: verifying and exercising head-only transfer learning", flush=True)
    model.set_phase("head")
    head_phase_backbone_trainable = int(
        sum(parameter.numel() for parameter in model.backbone.parameters() if parameter.requires_grad)
    )
    head_phase_head_trainable = int(
        sum(parameter.numel() for parameter in model.fusion_head.parameters() if parameter.requires_grad)
    )
    if head_phase_backbone_trainable != 0 or head_phase_head_trainable <= 0:
        raise RuntimeError("Head-only freezing configuration is incorrect.")
    optimizer = torch.optim.AdamW(
        model.fusion_head.parameters(),
        lr=float(args.smoke_head_learning_rate),
        weight_decay=float(args.smoke_weight_decay),
    )
    # The source model is severely miscalibrated on VinDr before adaptation.
    # Keep the head warm-up in float32 so a large weighted loss cannot overflow
    # float16 gradients.  Full-model fine-tuning is not performed in this stage.
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    positive_weight = float(
        (len(training) - int(training["Target"].sum()))
        / int(training["Target"].sum())
    )
    pos_weight_tensor = torch.tensor(
        positive_weight, dtype=torch.float32, device=device
    )
    model.train_for_epoch()
    batch_records: list[dict] = []
    all_head_gradients_finite = True
    all_head_gradient_norms_positive = True
    backbone_gradients_absent = True
    for batch_index, batch in enumerate(training_loader, start=1):
        cc = batch["cc"].to(device=device, dtype=torch.float32)
        mlo = batch["mlo"].to(device=device, dtype=torch.float32)
        target = batch["target"].to(device=device, dtype=torch.float32)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=False,
        ):
            logits = model(cc, mlo)
            loss = functional.binary_cross_entropy_with_logits(
                logits, target, pos_weight=pos_weight_tensor
            )
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss in the EfficientNet head smoke test.")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        head_gradients = [
            parameter.grad
            for parameter in model.fusion_head.parameters()
            if parameter.grad is not None
        ]
        head_gradient_norm = float(
            torch.sqrt(
                sum(
                    torch.sum(gradient.detach().to(dtype=torch.float64) ** 2)
                    for gradient in head_gradients
                )
            ).item()
        )
        all_head_gradients_finite &= bool(
            head_gradients
            and all(torch.isfinite(gradient).all() for gradient in head_gradients)
        )
        all_head_gradient_norms_positive &= head_gradient_norm > 0.0
        backbone_gradients_absent &= all(
            parameter.grad is None for parameter in model.backbone.parameters()
        )
        torch.nn.utils.clip_grad_norm_(model.fusion_head.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()
        batch_records.append(
            {
                "Batch": batch_index,
                "Pairs": int(target.numel()),
                "Positives": int(target.sum().item()),
                "Loss": float(loss.item()),
                "HeadGradientNormBeforeClip": head_gradient_norm,
            }
        )
    trained_backbone_hash = module_state_sha256(model.backbone)
    trained_head_hash = module_state_sha256(model.fusion_head)
    backbone_unchanged_after_head = trained_backbone_hash == original_backbone_hash
    head_changed_after_update = trained_head_hash != original_head_hash
    head_checks = {
        "head_gradients_finite": bool(all_head_gradients_finite),
        "head_gradient_norms_positive": bool(all_head_gradient_norms_positive),
        "backbone_gradients_absent": bool(backbone_gradients_absent),
        "backbone_unchanged_after_head": bool(backbone_unchanged_after_head),
        "head_changed_after_update": bool(head_changed_after_update),
    }
    print(f"  Head-only integrity checks: {head_checks}", flush=True)
    if not all(head_checks.values()):
        write_json(output_dir / "failed_head_integrity_diagnostic.json", head_checks)
        pd.DataFrame(batch_records).to_csv(
            output_dir / "failed_head_training_batch_audit.csv",
            index=False,
            encoding="utf-8-sig",
        )
        raise RuntimeError("The head-only gradient/update integrity test failed.")
    pd.DataFrame(batch_records).to_csv(
        output_dir / "head_training_batch_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("Step 6/8: running post-update validation and finetune-gradient probe", flush=True)
    post, post_loss = efficientnet_smoke_evaluate(model, validation_loader, device)
    post = post.rename(columns={"Probability": "PostHeadUpdateProbability"})
    probabilities = baseline.merge(
        post[
            [
                "PairKey",
                "PostHeadUpdateProbability",
            ]
        ],
        on="PairKey",
        validate="one_to_one",
    )
    probabilities.to_csv(
        output_dir / "validation_smoke_probabilities.csv",
        index=False,
        encoding="utf-8-sig",
    )
    baseline_roc = float(
        roc_auc_score(probabilities["Target"], probabilities["BaselineProbability"])
    )
    baseline_pr = float(
        average_precision_score(
            probabilities["Target"], probabilities["BaselineProbability"]
        )
    )
    post_roc = float(
        roc_auc_score(
            probabilities["Target"], probabilities["PostHeadUpdateProbability"]
        )
    )
    post_pr = float(
        average_precision_score(
            probabilities["Target"], probabilities["PostHeadUpdateProbability"]
        )
    )

    model.zero_grad(set_to_none=True)
    model.set_phase("finetune")
    trainable_backbone_names = [
        name
        for name, parameter in model.backbone.named_parameters()
        if parameter.requires_grad
    ]
    frozen_backbone_names = [
        name
        for name, parameter in model.backbone.named_parameters()
        if not parameter.requires_grad
    ]
    if not trainable_backbone_names or not frozen_backbone_names:
        raise RuntimeError("Progressive-unfreezing scope is invalid.")
    if any(
        not (name.startswith("features.6.") or name.startswith("features.7."))
        for name in trainable_backbone_names
    ):
        raise RuntimeError("Unexpected EfficientNet backbone layer was unfrozen.")
    probe_batch = next(iter(training_loader))
    model.train_for_epoch()
    probe_cc = probe_batch["cc"][:1].to(device=device, dtype=torch.float32)
    probe_mlo = probe_batch["mlo"][:1].to(device=device, dtype=torch.float32)
    probe_target = probe_batch["target"][:1].to(device=device, dtype=torch.float32)
    probe_logits = model(probe_cc, probe_mlo)
    probe_loss = functional.binary_cross_entropy_with_logits(
        probe_logits, probe_target, pos_weight=pos_weight_tensor
    )
    probe_loss.backward()
    tail_gradients = [
        parameter.grad
        for parameter in model.backbone.parameters()
        if parameter.requires_grad and parameter.grad is not None
    ]
    frozen_gradients_absent = all(
        parameter.grad is None
        for parameter in model.backbone.parameters()
        if not parameter.requires_grad
    )
    tail_gradients_valid = bool(
        tail_gradients
        and all(torch.isfinite(gradient).all() for gradient in tail_gradients)
        and any(float(torch.sum(torch.abs(gradient)).item()) > 0.0 for gradient in tail_gradients)
    )
    if not tail_gradients_valid or not frozen_gradients_absent:
        raise RuntimeError("EfficientNet finetune-gradient probe failed.")
    model.zero_grad(set_to_none=True)

    print("Step 7/8: saving visual and machine-readable integrity reports", flush=True)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for axis, column, title in (
        (axes[0], "BaselineProbability", "Before VinDr head update"),
        (axes[1], "PostHeadUpdateProbability", "After one smoke head pass"),
    ):
        for target, color, label in (
            (0, "#4472C4", "BI-RADS 1-2"),
            (1, "#C55A11", "BI-RADS 4-5"),
        ):
            values = probabilities.loc[probabilities["Target"].eq(target), column]
            axis.scatter(
                np.full(len(values), target),
                values,
                color=color,
                alpha=0.8,
                label=label,
            )
        axis.set_xticks([0, 1], ["1-2", "4-5"])
        axis.set_xlabel("BI-RADS target group")
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Predicted probability")
    axes[1].legend(fontsize=8)
    figure.suptitle("EfficientNetV2-S transfer-learning smoke test (diagnostic only)")
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(
        output_dir / "efficientnet_smoke_probabilities.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)

    source_sha256_after = sha256_file(source_checkpoint)
    integrity = {
        "passed": True,
        "locked_test_manifest_opened": False,
        "locked_test_images_opened": False,
        "source_checkpoint": str(source_checkpoint),
        "source_checkpoint_sha256_before": source_sha256_before,
        "source_checkpoint_sha256_after": source_sha256_after,
        "source_checkpoint_unchanged": source_sha256_before == source_sha256_after,
        "checkpoint_candidate": str(checkpoint.get("candidate_name")),
        "checkpoint_epoch": int(checkpoint.get("epoch")),
        "checkpoint_phase": str(checkpoint.get("phase")),
        "checkpoint_validation_pr_auc": float(checkpoint.get("validation_pr_auc")),
        "strict_checkpoint_loading_passed": True,
        "device": str(device),
        "smoke_training_pairs": int(len(smoke_training)),
        "smoke_validation_pairs": int(len(smoke_validation)),
        "full_training_positive_weight": positive_weight,
        "head_warmup_precision": "float32",
        "float16_weighted_head_gradient_overflow_observed_in_initial_probe": True,
        "head_phase_backbone_trainable_parameters": head_phase_backbone_trainable,
        "head_phase_head_trainable_parameters": head_phase_head_trainable,
        "head_gradients_finite": bool(all_head_gradients_finite),
        "head_gradient_norms_positive": bool(all_head_gradient_norms_positive),
        "head_updated": bool(head_changed_after_update),
        "backbone_gradients_absent_during_head_phase": bool(backbone_gradients_absent),
        "backbone_unchanged_after_head_updates": bool(backbone_unchanged_after_head),
        "finetune_trainable_backbone_tensors": int(len(trainable_backbone_names)),
        "finetune_frozen_backbone_tensors": int(len(frozen_backbone_names)),
        "finetune_tail_gradients_finite_and_nonzero": bool(tail_gradients_valid),
        "finetune_frozen_gradients_absent": bool(frozen_gradients_absent),
        "backbone_optimizer_step_performed": False,
        "smoke_head_optimizer_steps": int(len(batch_records)),
        "smoke_checkpoint_saved": False,
        "full_model_training_performed": False,
        "baseline_validation_smoke_loss": baseline_loss,
        "post_head_validation_smoke_loss": post_loss,
        "baseline_validation_smoke_roc_auc": baseline_roc,
        "baseline_validation_smoke_pr_auc": baseline_pr,
        "post_head_validation_smoke_roc_auc": post_roc,
        "post_head_validation_smoke_pr_auc": post_pr,
    }
    if not integrity["source_checkpoint_unchanged"]:
        raise RuntimeError("The retained EfficientNet source checkpoint changed.")
    write_json(output_dir / "step4_integrity.json", integrity)

    print("Step 8/8: writing the human-readable summary", flush=True)
    lines = [
        "VINDR TRANSFER LEARNING - STEP 4 EFFICIENTNET SMOKE TEST",
        "=" * 68,
        f"Source checkpoint: {source_checkpoint}",
        f"Checkpoint epoch/phase: {checkpoint.get('epoch')} / {checkpoint.get('phase')}",
        f"Strict checkpoint loading passed: YES",
        f"Source checkpoint unchanged: YES",
        f"Device: {device}",
        f"Smoke training/validation pairs: {len(smoke_training)} / {len(smoke_validation)}",
        f"Full VinDr training positive weight: {positive_weight:.4f}",
        "Head warm-up precision: float32 (weighted float16 gradients overflowed in the initial probe)",
        f"Head-only optimizer steps: {len(batch_records)}",
        f"Backbone trainable parameters during head phase: {head_phase_backbone_trainable:,}",
        f"Fusion-head trainable parameters: {head_phase_head_trainable:,}",
        f"Head gradients finite and nonzero: YES",
        f"Head weights changed after optimizer steps: YES",
        f"Backbone unchanged during head-only updates: YES",
        f"Progressive-unfreezing scope limited to final two backbone feature blocks: YES",
        f"Unfrozen backbone-tail gradients finite and nonzero: YES",
        f"Frozen backbone gradients absent: YES",
        f"Baseline validation-smoke loss/ROC-AUC/PR-AUC: {baseline_loss:.4f} / {baseline_roc:.4f} / {baseline_pr:.4f}",
        f"Post-head validation-smoke loss/ROC-AUC/PR-AUC: {post_loss:.4f} / {post_roc:.4f} / {post_pr:.4f}",
        "Smoke metrics are diagnostic only and are not final experimental results.",
        "Locked official test manifest/images opened: NO / NO",
        "Backbone optimizer step performed: NO",
        "Smoke checkpoint saved: NO",
        "Full model training performed: NO",
        "",
        "STEP 4 STATUS: PASSED",
        "Next step: run a GATv2 transfer-learning smoke test.",
    ]
    summary = "\n".join(lines) + "\n"
    (output_dir / "step4_summary.txt").write_text(summary, encoding="utf-8")
    print(summary, flush=True)
    print(f"Step 4 outputs: {output_dir}", flush=True)


class GraphCachePairDataset:
    """Load paired CC/MLO graphs from one Step 3 split cache."""

    def __init__(self, pairs: pd.DataFrame, cache_path: Path) -> None:
        self.pairs = pairs.reset_index(drop=True)
        self.cache_path = Path(cache_path).resolve()
        self._cache: h5py.File | None = None

    def __len__(self) -> int:
        return len(self.pairs)

    def _ensure_open(self) -> h5py.File:
        if self._cache is None:
            self._cache = h5py.File(self.cache_path, "r")
        return self._cache

    def _graph(self, image_id: str, view: str):
        import torch
        from torch_geometric.data import Data

        group = self._ensure_open()[f"images/{image_id}"]
        visual = group["features"][:].astype(np.float32)
        position = group["xy_normalized"][:].astype(np.float32)
        edges = group["edge_index"][:].astype(np.int64)
        node_features = np.concatenate([visual, position], axis=1)
        if node_features.shape[1] != RESNET_FEATURE_DIMENSION + 2:
            raise RuntimeError(f"Unexpected GATv2 input width for {image_id}.")
        return Data(
            x=torch.from_numpy(node_features),
            edge_index=torch.from_numpy(edges),
            pos=torch.from_numpy(position),
            image_key=str(image_id),
            view=str(view),
        )

    def __getitem__(self, index: int) -> dict:
        import torch

        row = self.pairs.iloc[int(index)]
        return {
            "cc": self._graph(str(row.CC_ImageId), "CC"),
            "mlo": self._graph(str(row.MLO_ImageId), "MLO"),
            "target": torch.tensor(float(row.Target), dtype=torch.float32),
            "pair_key": str(row.PairKey),
            "study_id": str(row.StudyId),
            "laterality": str(row.Laterality),
        }

    def close(self) -> None:
        if self._cache is not None:
            self._cache.close()
            self._cache = None

    def __del__(self) -> None:
        self.close()


def set_gatv2_transfer_phase(
    model, phase: str, train_all_encoder: bool = False
) -> None:
    if phase not in {"head", "finetune"}:
        raise ValueError(f"Unknown GATv2 transfer phase: {phase}")
    for parameter in model.encoder.parameters():
        parameter.requires_grad = False
    for parameter in model.fusion.parameters():
        parameter.requires_grad = True
    if phase == "finetune":
        if train_all_encoder:
            for parameter in model.encoder.parameters():
                parameter.requires_grad = True
        else:
            for module in (
                model.encoder.convolutions[-1],
                model.encoder.normalizations[-1],
                model.encoder.pool,
            ):
                for parameter in module.parameters():
                    parameter.requires_grad = True


def gatv2_smoke_evaluate(model, loader, device) -> tuple[pd.DataFrame, float]:
    import torch
    import torch.nn.functional as functional

    model.eval()
    records: list[dict] = []
    weighted_loss = 0.0
    count = 0
    with torch.inference_mode():
        for batch in loader:
            cc = batch["cc"].to(device)
            mlo = batch["mlo"].to(device)
            target = batch["target"].to(device=device, dtype=torch.float32)
            logits = model(cc, mlo)
            loss = functional.binary_cross_entropy_with_logits(logits, target)
            probabilities = torch.sigmoid(logits).detach().cpu().numpy()
            targets = target.detach().cpu().numpy()
            batch_count = int(target.numel())
            weighted_loss += float(loss.item()) * batch_count
            count += batch_count
            for offset in range(batch_count):
                records.append(
                    {
                        "PairKey": str(batch["pair_key"][offset]),
                        "StudyId": str(batch["study_id"][offset]),
                        "Laterality": str(batch["laterality"][offset]),
                        "Target": int(targets[offset]),
                        "Probability": float(probabilities[offset]),
                    }
                )
    return pd.DataFrame(records), weighted_loss / max(count, 1)


def run_step5(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as functional
    from torch_geometric.loader import DataLoader

    split_dir = Path(args.split_dir).resolve()
    graph_dir = Path(args.step3_output_dir).resolve()
    output_dir = Path(args.step5_output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    source_checkpoint = Path(args.source_gatv2_checkpoint).resolve()
    if not source_checkpoint.is_file():
        raise FileNotFoundError(f"Missing source GATv2 checkpoint: {source_checkpoint}")

    print("Step 1/8: verifying development manifests and graph-cache integrity", flush=True)
    split_integrity_path = split_dir / "split_integrity.json"
    graph_integrity_path = graph_dir / "step3_integrity.json"
    if not split_integrity_path.is_file() or not graph_integrity_path.is_file():
        raise FileNotFoundError("Step 1 or Step 3 integrity report is missing.")
    split_integrity = json.loads(split_integrity_path.read_text(encoding="utf-8"))
    graph_integrity = json.loads(graph_integrity_path.read_text(encoding="utf-8"))
    if not bool(split_integrity.get("official_test_locked_until_final_stage")):
        raise RuntimeError("The official VinDr test cohort is not marked as locked.")
    if not bool(graph_integrity.get("passed")):
        raise RuntimeError("Step 3 graph-cache integrity did not pass.")
    training_path = verify_manifest_hash(
        split_dir, "vindr_transfer_training_manifest.csv", split_integrity
    )
    validation_path = verify_manifest_hash(
        split_dir, "vindr_validation_manifest.csv", split_integrity
    )
    training = pd.read_csv(training_path, dtype={"StudyId": str})
    validation = pd.read_csv(validation_path, dtype={"StudyId": str})
    training_cache = graph_dir / "transfer_training_graphs.h5"
    validation_cache = graph_dir / "validation_graphs.h5"
    expected_signature = str(graph_integrity["config_signature"])
    for cache_path, expected_graphs in (
        (training_cache, int(graph_integrity["transfer_training_graphs"])),
        (validation_cache, int(graph_integrity["validation_graphs"])),
    ):
        if not cache_path.is_file():
            raise FileNotFoundError(cache_path)
        with h5py.File(cache_path, "r") as cache:
            if str(cache.attrs.get("config_signature", "")) != expected_signature:
                raise RuntimeError(f"Graph-cache signature mismatch: {cache_path}")
            if len(cache["images"]) != expected_graphs:
                raise RuntimeError(f"Graph-cache count mismatch: {cache_path}")
            if int(cache.attrs["feature_dimension"]) != RESNET_FEATURE_DIMENSION:
                raise RuntimeError(f"Graph feature-width mismatch: {cache_path}")

    print("Step 2/8: selecting balanced development-only graph smoke cohorts", flush=True)
    smoke_training = select_balanced_smoke_pairs(
        training, int(args.smoke_training_pairs_per_group)
    )
    smoke_validation = select_balanced_smoke_pairs(
        validation, int(args.smoke_validation_pairs_per_group)
    )
    if set(smoke_training["StudyId"]) & set(smoke_validation["StudyId"]):
        raise RuntimeError("GATv2 smoke-cohort StudyId leakage was detected.")
    smoke_training.to_csv(
        output_dir / "smoke_training_pairs.csv", index=False, encoding="utf-8-sig"
    )
    smoke_validation.to_csv(
        output_dir / "smoke_validation_pairs.csv", index=False, encoding="utf-8-sig"
    )

    print("Step 3/8: loading the exact retained Mammo-tr GATv2 checkpoint", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))
    import mammo_tr_complete_research_pipeline as source_pipeline

    model = source_pipeline.PairedGATv2(
        input_dimension=2050,
        hidden_dimension=256,
        graph_layers=3,
        fusion_dimension=256,
        heads=4,
        dropout=0.30,
    ).to(device)
    source_sha256_before = sha256_file(source_checkpoint)
    checkpoint = torch.load(
        source_checkpoint, map_location=device, weights_only=False
    )
    if checkpoint.get("model_architecture") != "gatv2":
        raise RuntimeError("The retained graph checkpoint is not GATv2.")
    incompatible = model.load_state_dict(checkpoint["model_state"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"GATv2 checkpoint incompatibility: {incompatible}")
    original_encoder_hash = module_state_sha256(model.encoder)
    original_fusion_hash = module_state_sha256(model.fusion)

    training_dataset = GraphCachePairDataset(smoke_training, training_cache)
    validation_dataset = GraphCachePairDataset(smoke_validation, validation_cache)
    training_loader = DataLoader(
        training_dataset,
        batch_size=int(args.gat_smoke_batch_size),
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(int(args.seed)),
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=int(args.gat_smoke_batch_size),
        shuffle=False,
        num_workers=0,
    )

    print("Step 4/8: running baseline graph validation-smoke inference", flush=True)
    baseline, baseline_loss = gatv2_smoke_evaluate(model, validation_loader, device)
    baseline = baseline.rename(columns={"Probability": "BaselineProbability"})

    print("Step 5/8: verifying and exercising fusion-head-only adaptation", flush=True)
    set_gatv2_transfer_phase(model, "head")
    head_phase_encoder_trainable = int(
        sum(parameter.numel() for parameter in model.encoder.parameters() if parameter.requires_grad)
    )
    head_phase_fusion_trainable = int(
        sum(parameter.numel() for parameter in model.fusion.parameters() if parameter.requires_grad)
    )
    if head_phase_encoder_trainable != 0 or head_phase_fusion_trainable <= 0:
        raise RuntimeError("GATv2 head-only freezing configuration is incorrect.")
    optimizer = torch.optim.AdamW(
        model.fusion.parameters(),
        lr=float(args.gat_smoke_head_learning_rate),
        weight_decay=float(args.smoke_weight_decay),
    )
    positive_weight = float(
        (len(training) - int(training["Target"].sum()))
        / int(training["Target"].sum())
    )
    pos_weight_tensor = torch.tensor(
        positive_weight, dtype=torch.float32, device=device
    )
    model.train()
    model.encoder.eval()
    model.fusion.train()
    batch_records: list[dict] = []
    all_fusion_gradients_finite = True
    all_fusion_gradient_norms_positive = True
    encoder_gradients_absent = True
    for batch_index, batch in enumerate(training_loader, start=1):
        cc = batch["cc"].to(device)
        mlo = batch["mlo"].to(device)
        target = batch["target"].to(device=device, dtype=torch.float32)
        optimizer.zero_grad(set_to_none=True)
        logits = model(cc, mlo)
        loss = functional.binary_cross_entropy_with_logits(
            logits, target, pos_weight=pos_weight_tensor
        )
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite GATv2 fusion-head smoke loss.")
        loss.backward()
        fusion_gradients = [
            parameter.grad
            for parameter in model.fusion.parameters()
            if parameter.grad is not None
        ]
        gradient_norm = float(
            torch.sqrt(
                sum(
                    torch.sum(gradient.detach().to(dtype=torch.float64) ** 2)
                    for gradient in fusion_gradients
                )
            ).item()
        )
        all_fusion_gradients_finite &= bool(
            fusion_gradients
            and all(torch.isfinite(gradient).all() for gradient in fusion_gradients)
        )
        all_fusion_gradient_norms_positive &= gradient_norm > 0.0
        encoder_gradients_absent &= all(
            parameter.grad is None for parameter in model.encoder.parameters()
        )
        torch.nn.utils.clip_grad_norm_(model.fusion.parameters(), 5.0)
        optimizer.step()
        batch_records.append(
            {
                "Batch": batch_index,
                "Pairs": int(target.numel()),
                "Positives": int(target.sum().item()),
                "Loss": float(loss.item()),
                "FusionGradientNormBeforeClip": gradient_norm,
            }
        )
    trained_encoder_hash = module_state_sha256(model.encoder)
    trained_fusion_hash = module_state_sha256(model.fusion)
    encoder_unchanged_after_head = trained_encoder_hash == original_encoder_hash
    fusion_changed_after_update = trained_fusion_hash != original_fusion_hash
    head_checks = {
        "fusion_gradients_finite": bool(all_fusion_gradients_finite),
        "fusion_gradient_norms_positive": bool(all_fusion_gradient_norms_positive),
        "encoder_gradients_absent": bool(encoder_gradients_absent),
        "encoder_unchanged_after_head": bool(encoder_unchanged_after_head),
        "fusion_changed_after_update": bool(fusion_changed_after_update),
    }
    print(f"  GATv2 head-only integrity checks: {head_checks}", flush=True)
    if not all(head_checks.values()):
        write_json(output_dir / "gatv2_head_failure_diagnostic.json", head_checks)
        raise RuntimeError("The GATv2 fusion-head integrity test failed.")
    pd.DataFrame(batch_records).to_csv(
        output_dir / "fusion_head_training_batch_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("Step 6/8: running post-update validation and encoder-tail gradient probe", flush=True)
    post, post_loss = gatv2_smoke_evaluate(model, validation_loader, device)
    post = post.rename(columns={"Probability": "PostHeadUpdateProbability"})
    probabilities = baseline.merge(
        post[["PairKey", "PostHeadUpdateProbability"]],
        on="PairKey",
        validate="one_to_one",
    )
    probabilities.to_csv(
        output_dir / "validation_smoke_probabilities.csv",
        index=False,
        encoding="utf-8-sig",
    )
    baseline_roc = float(
        roc_auc_score(probabilities["Target"], probabilities["BaselineProbability"])
    )
    baseline_pr = float(
        average_precision_score(
            probabilities["Target"], probabilities["BaselineProbability"]
        )
    )
    post_roc = float(
        roc_auc_score(
            probabilities["Target"], probabilities["PostHeadUpdateProbability"]
        )
    )
    post_pr = float(
        average_precision_score(
            probabilities["Target"], probabilities["PostHeadUpdateProbability"]
        )
    )

    model.zero_grad(set_to_none=True)
    set_gatv2_transfer_phase(model, "finetune")
    trainable_encoder_names = [
        name
        for name, parameter in model.encoder.named_parameters()
        if parameter.requires_grad
    ]
    frozen_encoder_names = [
        name
        for name, parameter in model.encoder.named_parameters()
        if not parameter.requires_grad
    ]
    allowed_prefixes = ("convolutions.2.", "normalizations.2.", "pool.")
    if not trainable_encoder_names or not frozen_encoder_names:
        raise RuntimeError("GATv2 progressive-unfreezing scope is invalid.")
    if any(
        not name.startswith(allowed_prefixes) for name in trainable_encoder_names
    ):
        raise RuntimeError("An unexpected GATv2 encoder parameter was unfrozen.")
    probe_batch = next(iter(training_loader))
    model.train()
    probe_cc = probe_batch["cc"].to(device)
    probe_mlo = probe_batch["mlo"].to(device)
    probe_target = probe_batch["target"].to(device=device, dtype=torch.float32)
    probe_logits = model(probe_cc, probe_mlo)
    probe_loss = functional.binary_cross_entropy_with_logits(
        probe_logits, probe_target, pos_weight=pos_weight_tensor
    )
    probe_loss.backward()
    trainable_encoder_gradients = [
        parameter.grad
        for parameter in model.encoder.parameters()
        if parameter.requires_grad and parameter.grad is not None
    ]
    frozen_encoder_gradients_absent = all(
        parameter.grad is None
        for parameter in model.encoder.parameters()
        if not parameter.requires_grad
    )
    encoder_tail_gradients_valid = bool(
        trainable_encoder_gradients
        and all(
            torch.isfinite(gradient).all()
            for gradient in trainable_encoder_gradients
        )
        and any(
            float(torch.sum(torch.abs(gradient)).item()) > 0.0
            for gradient in trainable_encoder_gradients
        )
    )
    if not encoder_tail_gradients_valid or not frozen_encoder_gradients_absent:
        raise RuntimeError("GATv2 encoder-tail gradient probe failed.")
    model.zero_grad(set_to_none=True)

    print("Step 7/8: saving visual and machine-readable integrity reports", flush=True)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for axis, column, title in (
        (axes[0], "BaselineProbability", "Before VinDr fusion-head update"),
        (axes[1], "PostHeadUpdateProbability", "After one smoke fusion-head pass"),
    ):
        for target, color, label in (
            (0, "#4472C4", "BI-RADS 1-2"),
            (1, "#C55A11", "BI-RADS 4-5"),
        ):
            values = probabilities.loc[probabilities["Target"].eq(target), column]
            offsets = np.linspace(-0.04, 0.04, len(values))
            axis.scatter(
                np.full(len(values), target) + offsets,
                values,
                color=color,
                alpha=0.8,
                label=label,
            )
        axis.set_xticks([0, 1], ["1-2", "4-5"])
        axis.set_xlabel("BI-RADS target group")
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Predicted probability")
    axes[1].legend(fontsize=8)
    figure.suptitle("GATv2 transfer-learning smoke test (diagnostic only)")
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(
        output_dir / "gatv2_smoke_probabilities.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)

    source_sha256_after = sha256_file(source_checkpoint)
    integrity = {
        "passed": True,
        "locked_test_manifest_opened": False,
        "locked_test_images_opened": False,
        "source_checkpoint": str(source_checkpoint),
        "source_checkpoint_sha256_before": source_sha256_before,
        "source_checkpoint_sha256_after": source_sha256_after,
        "source_checkpoint_unchanged": source_sha256_before == source_sha256_after,
        "checkpoint_candidate": str(checkpoint.get("candidate_name")),
        "checkpoint_epoch": int(checkpoint.get("epoch")),
        "checkpoint_validation_pr_auc": float(checkpoint.get("validation_pr_auc")),
        "strict_checkpoint_loading_passed": True,
        "step3_graph_signature_verified": True,
        "device": str(device),
        "smoke_training_pairs": int(len(smoke_training)),
        "smoke_validation_pairs": int(len(smoke_validation)),
        "full_training_positive_weight": positive_weight,
        "head_phase_encoder_trainable_parameters": head_phase_encoder_trainable,
        "head_phase_fusion_trainable_parameters": head_phase_fusion_trainable,
        "fusion_gradients_finite": bool(all_fusion_gradients_finite),
        "fusion_gradient_norms_positive": bool(all_fusion_gradient_norms_positive),
        "fusion_updated": bool(fusion_changed_after_update),
        "encoder_gradients_absent_during_head_phase": bool(encoder_gradients_absent),
        "encoder_unchanged_after_head_updates": bool(encoder_unchanged_after_head),
        "finetune_trainable_encoder_tensors": int(len(trainable_encoder_names)),
        "finetune_frozen_encoder_tensors": int(len(frozen_encoder_names)),
        "finetune_trainable_encoder_names": trainable_encoder_names,
        "finetune_encoder_tail_gradients_finite_and_nonzero": bool(
            encoder_tail_gradients_valid
        ),
        "finetune_frozen_encoder_gradients_absent": bool(
            frozen_encoder_gradients_absent
        ),
        "encoder_optimizer_step_performed": False,
        "smoke_fusion_head_optimizer_steps": int(len(batch_records)),
        "smoke_checkpoint_saved": False,
        "full_model_training_performed": False,
        "baseline_validation_smoke_loss": baseline_loss,
        "post_head_validation_smoke_loss": post_loss,
        "baseline_validation_smoke_roc_auc": baseline_roc,
        "baseline_validation_smoke_pr_auc": baseline_pr,
        "post_head_validation_smoke_roc_auc": post_roc,
        "post_head_validation_smoke_pr_auc": post_pr,
    }
    if not integrity["source_checkpoint_unchanged"]:
        raise RuntimeError("The retained GATv2 source checkpoint changed.")
    write_json(output_dir / "step5_integrity.json", integrity)

    print("Step 8/8: writing the human-readable summary", flush=True)
    lines = [
        "VINDR TRANSFER LEARNING - STEP 5 GATV2 SMOKE TEST",
        "=" * 63,
        f"Source checkpoint: {source_checkpoint}",
        f"Checkpoint epoch/validation PR-AUC: {checkpoint.get('epoch')} / {checkpoint.get('validation_pr_auc'):.4f}",
        "Strict checkpoint loading passed: YES",
        "Step 3 graph-cache signature verified: YES",
        "Source checkpoint unchanged: YES",
        f"Device: {device}",
        f"Smoke training/validation pairs: {len(smoke_training)} / {len(smoke_validation)}",
        f"Full VinDr training positive weight: {positive_weight:.4f}",
        f"Fusion-head optimizer steps: {len(batch_records)}",
        f"Encoder trainable parameters during head phase: {head_phase_encoder_trainable:,}",
        f"Fusion-head trainable parameters: {head_phase_fusion_trainable:,}",
        "Fusion-head gradients finite and nonzero: YES",
        "Fusion-head weights changed after optimizer steps: YES",
        "Encoder unchanged during head-only updates: YES",
        "Progressive unfreezing limited to final GATv2 layer, final normalization, and attention pool: YES",
        "Unfrozen encoder-tail gradients finite and nonzero: YES",
        "Frozen encoder gradients absent: YES",
        f"Baseline validation-smoke loss/ROC-AUC/PR-AUC: {baseline_loss:.4f} / {baseline_roc:.4f} / {baseline_pr:.4f}",
        f"Post-head validation-smoke loss/ROC-AUC/PR-AUC: {post_loss:.4f} / {post_roc:.4f} / {post_pr:.4f}",
        "Smoke metrics are diagnostic only and are not final experimental results.",
        "Locked official test manifest/images opened: NO / NO",
        "Encoder optimizer step performed: NO",
        "Smoke checkpoint saved: NO",
        "Full model training performed: NO",
        "",
        "STEP 5 STATUS: PASSED",
        "Next step: run staged EfficientNet and GATv2 fine-tuning with validation-based checkpoint selection.",
    ]
    summary = "\n".join(lines) + "\n"
    (output_dir / "step5_summary.txt").write_text(summary, encoding="utf-8")
    print(summary, flush=True)
    print(f"Step 5 outputs: {output_dir}", flush=True)
    training_dataset.close()
    validation_dataset.close()


def atomic_torch_save(payload: dict, path: Path) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def ranking_metrics(frame: pd.DataFrame) -> dict[str, float]:
    targets = frame["Target"].to_numpy(dtype=np.int64)
    probabilities = frame["Probability"].to_numpy(dtype=np.float64)
    return {
        "roc_auc": float(roc_auc_score(targets, probabilities)),
        "pr_auc": float(average_precision_score(targets, probabilities)),
    }


def evaluate_efficientnet_full(model, loader, device, positive_weight: float) -> dict:
    import torch
    import torch.nn.functional as functional

    model.eval()
    records: list[dict] = []
    loss_sum = 0.0
    count = 0
    pos_weight = torch.tensor(positive_weight, dtype=torch.float32, device=device)
    with torch.inference_mode():
        for batch in loader:
            cc = batch["cc"].to(device=device, dtype=torch.float32, non_blocking=True)
            mlo = batch["mlo"].to(device=device, dtype=torch.float32, non_blocking=True)
            target = batch["target"].to(
                device=device, dtype=torch.float32, non_blocking=True
            )
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                logits = model(cc, mlo)
            loss = functional.binary_cross_entropy_with_logits(
                logits.float(), target, pos_weight=pos_weight
            )
            probabilities = torch.sigmoid(logits.float()).cpu().numpy()
            targets = target.cpu().numpy()
            batch_count = int(target.numel())
            loss_sum += float(loss.item()) * batch_count
            count += batch_count
            for offset in range(batch_count):
                records.append(
                    {
                        "PairKey": str(batch["pair_key"][offset]),
                        "StudyId": str(batch["study_id"][offset]),
                        "Laterality": str(batch["laterality"][offset]),
                        "Target": int(targets[offset]),
                        "Probability": float(probabilities[offset]),
                    }
                )
    predictions = pd.DataFrame(records)
    metrics = ranking_metrics(predictions)
    metrics["loss"] = loss_sum / max(count, 1)
    return {"predictions": predictions, **metrics}


def evaluate_gatv2_full(model, loader, device, positive_weight: float) -> dict:
    import torch
    import torch.nn.functional as functional

    model.eval()
    records: list[dict] = []
    loss_sum = 0.0
    count = 0
    pos_weight = torch.tensor(positive_weight, dtype=torch.float32, device=device)
    with torch.inference_mode():
        for batch in loader:
            cc = batch["cc"].to(device)
            mlo = batch["mlo"].to(device)
            target = batch["target"].to(device=device, dtype=torch.float32)
            logits = model(cc, mlo)
            loss = functional.binary_cross_entropy_with_logits(
                logits, target, pos_weight=pos_weight
            )
            probabilities = torch.sigmoid(logits).cpu().numpy()
            targets = target.cpu().numpy()
            batch_count = int(target.numel())
            loss_sum += float(loss.item()) * batch_count
            count += batch_count
            for offset in range(batch_count):
                records.append(
                    {
                        "PairKey": str(batch["pair_key"][offset]),
                        "StudyId": str(batch["study_id"][offset]),
                        "Laterality": str(batch["laterality"][offset]),
                        "Target": int(targets[offset]),
                        "Probability": float(probabilities[offset]),
                    }
                )
    predictions = pd.DataFrame(records)
    metrics = ranking_metrics(predictions)
    metrics["loss"] = loss_sum / max(count, 1)
    return {"predictions": predictions, **metrics}


def train_full_gatv2(
    args: argparse.Namespace,
    training: pd.DataFrame,
    validation: pd.DataFrame,
    training_cache: Path,
    validation_cache: Path,
    output_dir: Path,
    source_checkpoint: Path | None,
    configuration_signature: str,
    device,
) -> dict:
    import torch
    import torch.nn.functional as functional
    from torch_geometric.loader import DataLoader
    import mammo_tr_complete_research_pipeline as source_pipeline

    component_dir = output_dir / "gatv2"
    component_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = component_dir / "metrics.json"
    if metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if metrics.get("configuration_signature") != configuration_signature:
            raise RuntimeError("Completed GATv2 training uses different settings.")
        print("GATv2 fine-tuning is already complete; reusing it.", flush=True)
        return metrics

    model = source_pipeline.PairedGATv2(
        input_dimension=2050,
        hidden_dimension=256,
        graph_layers=3,
        fusion_dimension=256,
        heads=4,
        dropout=0.30,
    ).to(device)
    initialization_mode = getattr(args, "initialization_mode", "mamnet_transfer")
    if initialization_mode == "mamnet_transfer":
        if source_checkpoint is None:
            raise RuntimeError("A MAMNET-TR GATv2 checkpoint is required.")
        source = torch.load(source_checkpoint, map_location=device, weights_only=False)
        if source.get("model_architecture") != "gatv2":
            raise RuntimeError("Unexpected GATv2 source checkpoint.")
        model.load_state_dict(source["model_state"], strict=True)
        source_checkpoint_sha256 = sha256_file(source_checkpoint)
        initialization_description = "MAMNET-TR GATv2 checkpoint"
    else:
        source_checkpoint_sha256 = None
        initialization_description = (
            "Random task-specific GATv2 initialized over frozen ImageNet "
            "ResNet-50 patch features"
        )
    source_state_hash = module_state_sha256(model)

    training_dataset = GraphCachePairDataset(training, training_cache)
    validation_dataset = GraphCachePairDataset(validation, validation_cache)
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=int(args.gat_training_batch_size),
        shuffle=False,
        num_workers=0,
    )
    positive_weight = float(
        (len(training) - int(training["Target"].sum()))
        / int(training["Target"].sum())
    )
    if initialization_mode == "imagenet_only":
        encoder_tail_parameters = list(model.encoder.parameters())
    else:
        encoder_tail_parameters = list(model.encoder.convolutions[-1].parameters())
        encoder_tail_parameters += list(model.encoder.normalizations[-1].parameters())
        encoder_tail_parameters += list(model.encoder.pool.parameters())
    optimizer = torch.optim.AdamW(
        [
            {
                "params": encoder_tail_parameters,
                "lr": float(args.gat_encoder_learning_rate),
                "name": "encoder_tail",
            },
            {
                "params": list(model.fusion.parameters()),
                "lr": float(args.gat_head_learning_rate),
                "name": "fusion_head",
            },
        ],
        weight_decay=float(args.training_weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=int(args.training_scheduler_patience),
        min_lr=1e-7,
    )
    best_path = component_dir / "best_model.pt"
    last_path = component_dir / "last_checkpoint.pt"
    history_path = component_dir / "training_history.csv"
    first_epoch = 1
    history: list[dict] = []
    best_pr_auc = -np.inf
    best_epoch = 0
    best_phase = "source_baseline"
    epochs_without_improvement = 0

    if last_path.is_file():
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        if checkpoint.get("configuration_signature") != configuration_signature:
            raise RuntimeError("GATv2 resume-checkpoint settings differ.")
        model.load_state_dict(checkpoint["model_state"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        first_epoch = int(checkpoint["epoch"]) + 1
        best_pr_auc = float(checkpoint["best_pr_auc"])
        best_epoch = int(checkpoint["best_epoch"])
        best_phase = str(checkpoint["best_phase"])
        epochs_without_improvement = int(checkpoint["epochs_without_improvement"])
        if history_path.is_file():
            history = pd.read_csv(history_path).to_dict("records")
        print(f"Resuming GATv2 at epoch {first_epoch}.", flush=True)
    else:
        print(
            f"GATv2 epoch 0: evaluating {initialization_description}",
            flush=True,
        )
        baseline = evaluate_gatv2_full(
            model, validation_loader, device, positive_weight
        )
        best_pr_auc = float(baseline["pr_auc"])
        history.append(
            {
                "epoch": 0,
                "phase": "source_baseline",
                "train_loss": np.nan,
                "validation_loss": baseline["loss"],
                "validation_roc_auc": baseline["roc_auc"],
                "validation_pr_auc": baseline["pr_auc"],
                "head_learning_rate": 0.0,
                "encoder_learning_rate": 0.0,
                "elapsed_minutes": 0.0,
            }
        )
        pd.DataFrame(history).to_csv(history_path, index=False, encoding="utf-8-sig")
        atomic_torch_save(
            {
                "model_state": model.state_dict(),
                "epoch": 0,
                "phase": "source_baseline",
                "validation_pr_auc": best_pr_auc,
                "configuration_signature": configuration_signature,
                "source_checkpoint_sha256": source_checkpoint_sha256,
                "initialization_mode": initialization_mode,
            },
            best_path,
        )

    total_epochs = int(args.gat_head_epochs + args.gat_finetune_epochs)
    pos_weight = torch.tensor(positive_weight, dtype=torch.float32, device=device)
    started = time.monotonic()
    stopped_early = False
    for epoch in range(first_epoch, total_epochs + 1):
        phase = "head" if epoch <= int(args.gat_head_epochs) else "finetune"
        if epoch == int(args.gat_head_epochs) + 1:
            epochs_without_improvement = 0
        set_gatv2_transfer_phase(
            model,
            phase,
            train_all_encoder=initialization_mode == "imagenet_only",
        )
        for group in optimizer.param_groups:
            if group["name"] == "encoder_tail":
                if phase == "head":
                    group["lr"] = 0.0
                elif epoch == int(args.gat_head_epochs) + 1:
                    group["lr"] = float(args.gat_encoder_learning_rate)
            else:
                if phase == "head":
                    group["lr"] = float(args.gat_head_learning_rate)
                elif epoch == int(args.gat_head_epochs) + 1:
                    group["lr"] = float(args.gat_finetune_head_learning_rate)
        model.train()
        if phase == "head":
            model.encoder.eval()
            model.fusion.train()
        training_loader = DataLoader(
            training_dataset,
            batch_size=int(args.gat_training_batch_size),
            shuffle=True,
            num_workers=0,
            generator=torch.Generator().manual_seed(int(args.seed) + epoch),
        )
        loss_sum = 0.0
        sample_count = 0
        for batch_index, batch in enumerate(training_loader, start=1):
            cc = batch["cc"].to(device)
            mlo = batch["mlo"].to(device)
            target = batch["target"].to(device=device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            logits = model(cc, mlo)
            loss = functional.binary_cross_entropy_with_logits(
                logits, target, pos_weight=pos_weight
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite GATv2 loss at epoch {epoch}.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [parameter for parameter in model.parameters() if parameter.requires_grad],
                float(args.training_gradient_clip),
            )
            optimizer.step()
            batch_count = int(target.numel())
            loss_sum += float(loss.item()) * batch_count
            sample_count += batch_count
            if batch_index % 250 == 0:
                print(
                    f"  GATv2 epoch {epoch}/{total_epochs} [{phase}] "
                    f"batch {batch_index}/{len(training_loader)} "
                    f"loss={loss_sum / sample_count:.4f}",
                    flush=True,
                )
        train_loss = loss_sum / max(sample_count, 1)
        validation_result = evaluate_gatv2_full(
            model, validation_loader, device, positive_weight
        )
        if phase == "finetune":
            scheduler.step(validation_result["pr_auc"])
        improved = (
            float(validation_result["pr_auc"])
            > best_pr_auc + float(args.training_minimum_delta)
        )
        if improved:
            best_pr_auc = float(validation_result["pr_auc"])
            best_epoch = epoch
            best_phase = phase
            epochs_without_improvement = 0
            atomic_torch_save(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "phase": phase,
                    "validation_pr_auc": best_pr_auc,
                    "configuration_signature": configuration_signature,
                    "source_checkpoint_sha256": source_checkpoint_sha256,
                    "initialization_mode": initialization_mode,
                },
                best_path,
            )
        elif phase == "finetune":
            epochs_without_improvement += 1
        history.append(
            {
                "epoch": epoch,
                "phase": phase,
                "train_loss": train_loss,
                "validation_loss": validation_result["loss"],
                "validation_roc_auc": validation_result["roc_auc"],
                "validation_pr_auc": validation_result["pr_auc"],
                "head_learning_rate": optimizer.param_groups[1]["lr"],
                "encoder_learning_rate": optimizer.param_groups[0]["lr"],
                "elapsed_minutes": (time.monotonic() - started) / 60.0,
            }
        )
        pd.DataFrame(history).to_csv(history_path, index=False, encoding="utf-8-sig")
        atomic_torch_save(
            {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "epoch": epoch,
                "phase": phase,
                "best_pr_auc": best_pr_auc,
                "best_epoch": best_epoch,
                "best_phase": best_phase,
                "epochs_without_improvement": epochs_without_improvement,
                "configuration_signature": configuration_signature,
            },
            last_path,
        )
        print(
            f"GATv2 epoch {epoch}: train_loss={train_loss:.4f}, "
            f"val_PR-AUC={validation_result['pr_auc']:.4f}, "
            f"val_ROC-AUC={validation_result['roc_auc']:.4f}, "
            f"best={best_pr_auc:.4f} (epoch {best_epoch})",
            flush=True,
        )
        if (
            phase == "finetune"
            and epochs_without_improvement >= int(args.gat_patience)
        ):
            stopped_early = True
            print("GATv2 early stopping triggered.", flush=True)
            break

    best = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model_state"], strict=True)
    final_validation = evaluate_gatv2_full(
        model, validation_loader, device, positive_weight
    )
    final_validation["predictions"].to_csv(
        component_dir / "validation_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    metrics = {
        "component": "gatv2",
        "configuration_signature": configuration_signature,
        "initialization_mode": initialization_mode,
        "initialization_description": initialization_description,
        "source_checkpoint": (
            str(source_checkpoint) if source_checkpoint is not None else None
        ),
        "source_checkpoint_sha256": source_checkpoint_sha256,
        "source_state_sha256": source_state_hash,
        "training_pairs": int(len(training)),
        "validation_pairs": int(len(validation)),
        "positive_weight": positive_weight,
        "best_epoch": int(best["epoch"]),
        "best_phase": str(best["phase"]),
        "best_validation_pr_auc": float(final_validation["pr_auc"]),
        "best_validation_roc_auc": float(final_validation["roc_auc"]),
        "best_validation_loss": float(final_validation["loss"]),
        "stopped_early": bool(stopped_early),
        "completed_epochs": int(pd.DataFrame(history)["epoch"].max()),
        "official_test_used": False,
        "complete": True,
    }
    write_json(metrics_path, metrics)
    training_dataset.close()
    validation_dataset.close()
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics


def train_full_efficientnet(
    args: argparse.Namespace,
    training: pd.DataFrame,
    validation: pd.DataFrame,
    output_dir: Path,
    source_checkpoint: Path | None,
    configuration_signature: str,
    device,
) -> dict:
    import torch
    import torch.nn.functional as functional
    from torch.utils.data import DataLoader
    import mammo_tr_complete_research_pipeline as source_pipeline

    component_dir = output_dir / "efficientnet"
    component_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = component_dir / "metrics.json"
    if metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if metrics.get("configuration_signature") != configuration_signature:
            raise RuntimeError("Completed EfficientNet training uses different settings.")
        print("EfficientNet fine-tuning is already complete; reusing it.", flush=True)
        return metrics

    namespace = source_pipeline._build_embedded_efficientnet_namespace()
    initialization_mode = getattr(args, "initialization_mode", "mamnet_transfer")
    imagenet_weights = (
        namespace.EfficientNet_V2_S_Weights.IMAGENET1K_V1
        if initialization_mode == "imagenet_only"
        else None
    )
    model = namespace.DualViewEfficientNetV2S(
        weights=imagenet_weights,
        fusion_dimension=512,
        dropout=0.30,
    ).to(device)
    if initialization_mode == "mamnet_transfer":
        if source_checkpoint is None:
            raise RuntimeError("A MAMNET-TR EfficientNet checkpoint is required.")
        source = torch.load(source_checkpoint, map_location=device, weights_only=False)
        if not valid_no_augmentation_efficientnet_checkpoint(
            source.get("candidate_name")
        ):
            raise RuntimeError("Unexpected EfficientNet source checkpoint.")
        model.load_state_dict(source["model_state"], strict=True)
        source_checkpoint_sha256 = sha256_file(source_checkpoint)
        initialization_description = "MAMNET-TR EfficientNetV2-S checkpoint"
    else:
        source_checkpoint_sha256 = None
        initialization_description = "ImageNet-1K EfficientNetV2-S weights"
    source_state_hash = module_state_sha256(model)

    training_dataset = EfficientNetSmokeDataset(training)
    validation_dataset = EfficientNetSmokeDataset(validation)
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=int(args.efficientnet_training_batch_size),
        shuffle=False,
        num_workers=int(args.efficientnet_num_workers),
        pin_memory=device.type == "cuda",
        persistent_workers=int(args.efficientnet_num_workers) > 0,
    )
    positive_weight = float(
        (len(training) - int(training["Target"].sum()))
        / int(training["Target"].sum())
    )
    backbone_tail = list(model.backbone.features[-2:].parameters())
    optimizer = torch.optim.AdamW(
        [
            {
                "params": backbone_tail,
                "lr": float(args.efficientnet_backbone_learning_rate),
                "name": "backbone_tail",
            },
            {
                "params": list(model.fusion_head.parameters()),
                "lr": float(args.efficientnet_head_learning_rate),
                "name": "fusion_head",
            },
        ],
        weight_decay=float(args.training_weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=int(args.training_scheduler_patience),
        min_lr=1e-7,
    )
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=device.type == "cuda",
        init_scale=1024.0,
        growth_interval=2000,
    )
    best_path = component_dir / "best_model.pt"
    last_path = component_dir / "last_checkpoint.pt"
    history_path = component_dir / "training_history.csv"
    first_epoch = 1
    history: list[dict] = []
    best_pr_auc = -np.inf
    best_epoch = 0
    best_phase = "source_baseline"
    epochs_without_improvement = 0

    if last_path.is_file():
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        if checkpoint.get("configuration_signature") != configuration_signature:
            raise RuntimeError("EfficientNet resume-checkpoint settings differ.")
        model.load_state_dict(checkpoint["model_state"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        scaler.load_state_dict(checkpoint["scaler_state"])
        first_epoch = int(checkpoint["epoch"]) + 1
        best_pr_auc = float(checkpoint["best_pr_auc"])
        best_epoch = int(checkpoint["best_epoch"])
        best_phase = str(checkpoint["best_phase"])
        epochs_without_improvement = int(checkpoint["epochs_without_improvement"])
        if history_path.is_file():
            history = pd.read_csv(history_path).to_dict("records")
        if first_epoch > int(args.efficientnet_head_epochs) + 1 and history:
            history_frame = pd.DataFrame(history)
            finetune_history = history_frame.loc[
                history_frame["phase"].eq("finetune")
            ]
            positive_head_rates = pd.to_numeric(
                finetune_history["head_learning_rate"], errors="coerce"
            )
            positive_backbone_rates = pd.to_numeric(
                finetune_history["backbone_learning_rate"], errors="coerce"
            )
            restored_head_rate = float(positive_head_rates[positive_head_rates > 0].min())
            restored_backbone_rate = float(
                positive_backbone_rates[positive_backbone_rates > 0].min()
            )
            for group in optimizer.param_groups:
                group["lr"] = (
                    restored_backbone_rate
                    if group["name"] == "backbone_tail"
                    else restored_head_rate
                )
            scheduler._last_lr = [group["lr"] for group in optimizer.param_groups]
            write_json(
                component_dir / "scheduler_resume_correction.json",
                {
                    "reason": (
                        "A completed audit found that epoch-start assignment had "
                        "overridden the scheduler reduction after epoch 9."
                    ),
                    "last_completed_epoch": int(checkpoint["epoch"]),
                    "resume_epoch": first_epoch,
                    "restored_head_learning_rate": restored_head_rate,
                    "restored_backbone_learning_rate": restored_backbone_rate,
                    "selected_best_epoch_unaffected": int(best_epoch),
                },
            )
            print(
                "Restored scheduler-reduced EfficientNet learning rates on resume: "
                f"head={restored_head_rate:g}, backbone={restored_backbone_rate:g}.",
                flush=True,
            )
        print(f"Resuming EfficientNet at epoch {first_epoch}.", flush=True)
    else:
        print(
            f"EfficientNet epoch 0: evaluating {initialization_description}",
            flush=True,
        )
        baseline = evaluate_efficientnet_full(
            model, validation_loader, device, positive_weight
        )
        best_pr_auc = float(baseline["pr_auc"])
        history.append(
            {
                "epoch": 0,
                "phase": "source_baseline",
                "train_loss": np.nan,
                "validation_loss": baseline["loss"],
                "validation_roc_auc": baseline["roc_auc"],
                "validation_pr_auc": baseline["pr_auc"],
                "head_learning_rate": 0.0,
                "backbone_learning_rate": 0.0,
                "amp_skipped_steps": 0,
                "elapsed_minutes": 0.0,
            }
        )
        pd.DataFrame(history).to_csv(history_path, index=False, encoding="utf-8-sig")
        atomic_torch_save(
            {
                "model_state": model.state_dict(),
                "epoch": 0,
                "phase": "source_baseline",
                "validation_pr_auc": best_pr_auc,
                "configuration_signature": configuration_signature,
                "source_checkpoint_sha256": source_checkpoint_sha256,
                "initialization_mode": initialization_mode,
            },
            best_path,
        )

    total_epochs = int(
        args.efficientnet_head_epochs + args.efficientnet_finetune_epochs
    )
    pos_weight = torch.tensor(positive_weight, dtype=torch.float32, device=device)
    started = time.monotonic()
    stopped_early = False
    for epoch in range(first_epoch, total_epochs + 1):
        phase = (
            "head"
            if epoch <= int(args.efficientnet_head_epochs)
            else "finetune"
        )
        if epoch == int(args.efficientnet_head_epochs) + 1:
            epochs_without_improvement = 0
        model.set_phase(phase)
        for group in optimizer.param_groups:
            if group["name"] == "backbone_tail":
                if phase == "head":
                    group["lr"] = 0.0
                elif epoch == int(args.efficientnet_head_epochs) + 1:
                    group["lr"] = float(args.efficientnet_backbone_learning_rate)
            else:
                if phase == "head":
                    group["lr"] = float(args.efficientnet_head_learning_rate)
                elif epoch == int(args.efficientnet_head_epochs) + 1:
                    group["lr"] = float(args.efficientnet_finetune_head_learning_rate)
        model.train_for_epoch()
        training_loader = DataLoader(
            training_dataset,
            batch_size=int(args.efficientnet_training_batch_size),
            shuffle=True,
            num_workers=int(args.efficientnet_num_workers),
            pin_memory=device.type == "cuda",
            persistent_workers=int(args.efficientnet_num_workers) > 0,
            generator=torch.Generator().manual_seed(int(args.seed) + epoch),
        )
        loss_sum = 0.0
        sample_count = 0
        amp_skipped_steps = 0
        use_amp = phase == "finetune" and device.type == "cuda"
        for batch_index, batch in enumerate(training_loader, start=1):
            cc = batch["cc"].to(device=device, dtype=torch.float32, non_blocking=True)
            mlo = batch["mlo"].to(device=device, dtype=torch.float32, non_blocking=True)
            target = batch["target"].to(
                device=device, dtype=torch.float32, non_blocking=True
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_amp,
            ):
                logits = model(cc, mlo)
            loss = functional.binary_cross_entropy_with_logits(
                logits.float(), target, pos_weight=pos_weight
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite EfficientNet loss at epoch {epoch}.")
            if use_amp:
                scale_before = float(scaler.get_scale())
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [
                        parameter
                        for parameter in model.parameters()
                        if parameter.requires_grad
                    ],
                    float(args.training_gradient_clip),
                )
                scaler.step(optimizer)
                scaler.update()
                if float(scaler.get_scale()) < scale_before:
                    amp_skipped_steps += 1
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.fusion_head.parameters(),
                    float(args.training_gradient_clip),
                )
                optimizer.step()
            batch_count = int(target.numel())
            loss_sum += float(loss.item()) * batch_count
            sample_count += batch_count
            if batch_index % 250 == 0:
                print(
                    f"  EfficientNet epoch {epoch}/{total_epochs} [{phase}] "
                    f"batch {batch_index}/{len(training_loader)} "
                    f"loss={loss_sum / sample_count:.4f} "
                    f"amp_skips={amp_skipped_steps}",
                    flush=True,
                )
        train_loss = loss_sum / max(sample_count, 1)
        validation_result = evaluate_efficientnet_full(
            model, validation_loader, device, positive_weight
        )
        if phase == "finetune":
            scheduler.step(validation_result["pr_auc"])
        improved = (
            float(validation_result["pr_auc"])
            > best_pr_auc + float(args.training_minimum_delta)
        )
        if improved:
            best_pr_auc = float(validation_result["pr_auc"])
            best_epoch = epoch
            best_phase = phase
            epochs_without_improvement = 0
            atomic_torch_save(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "phase": phase,
                    "validation_pr_auc": best_pr_auc,
                    "configuration_signature": configuration_signature,
                    "source_checkpoint_sha256": source_checkpoint_sha256,
                    "initialization_mode": initialization_mode,
                },
                best_path,
            )
        elif phase == "finetune":
            epochs_without_improvement += 1
        history.append(
            {
                "epoch": epoch,
                "phase": phase,
                "train_loss": train_loss,
                "validation_loss": validation_result["loss"],
                "validation_roc_auc": validation_result["roc_auc"],
                "validation_pr_auc": validation_result["pr_auc"],
                "head_learning_rate": optimizer.param_groups[1]["lr"],
                "backbone_learning_rate": optimizer.param_groups[0]["lr"],
                "amp_skipped_steps": amp_skipped_steps,
                "elapsed_minutes": (time.monotonic() - started) / 60.0,
            }
        )
        pd.DataFrame(history).to_csv(history_path, index=False, encoding="utf-8-sig")
        atomic_torch_save(
            {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "scaler_state": scaler.state_dict(),
                "epoch": epoch,
                "phase": phase,
                "best_pr_auc": best_pr_auc,
                "best_epoch": best_epoch,
                "best_phase": best_phase,
                "epochs_without_improvement": epochs_without_improvement,
                "configuration_signature": configuration_signature,
            },
            last_path,
        )
        print(
            f"EfficientNet epoch {epoch}: train_loss={train_loss:.4f}, "
            f"val_PR-AUC={validation_result['pr_auc']:.4f}, "
            f"val_ROC-AUC={validation_result['roc_auc']:.4f}, "
            f"best={best_pr_auc:.4f} (epoch {best_epoch}), "
            f"AMP skips={amp_skipped_steps}",
            flush=True,
        )
        if (
            phase == "finetune"
            and epochs_without_improvement >= int(args.efficientnet_patience)
        ):
            stopped_early = True
            print("EfficientNet early stopping triggered.", flush=True)
            break

    best = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model_state"], strict=True)
    final_validation = evaluate_efficientnet_full(
        model, validation_loader, device, positive_weight
    )
    final_validation["predictions"].to_csv(
        component_dir / "validation_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    metrics = {
        "component": "efficientnet",
        "configuration_signature": configuration_signature,
        "initialization_mode": initialization_mode,
        "initialization_description": initialization_description,
        "source_checkpoint": (
            str(source_checkpoint) if source_checkpoint is not None else None
        ),
        "source_checkpoint_sha256": source_checkpoint_sha256,
        "source_state_sha256": source_state_hash,
        "training_pairs": int(len(training)),
        "validation_pairs": int(len(validation)),
        "positive_weight": positive_weight,
        "head_warmup_precision": "float32",
        "finetune_precision": "float16 autocast with float32 weighted loss and dynamic scaling",
        "best_epoch": int(best["epoch"]),
        "best_phase": str(best["phase"]),
        "best_validation_pr_auc": float(final_validation["pr_auc"]),
        "best_validation_roc_auc": float(final_validation["roc_auc"]),
        "best_validation_loss": float(final_validation["loss"]),
        "stopped_early": bool(stopped_early),
        "completed_epochs": int(pd.DataFrame(history)["epoch"].max()),
        "total_amp_skipped_steps": int(
            pd.to_numeric(pd.DataFrame(history)["amp_skipped_steps"], errors="coerce")
            .fillna(0)
            .sum()
        ),
        "official_test_used": False,
        "complete": True,
    }
    write_json(metrics_path, metrics)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics


def save_step6_training_figure(output_dir: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    for row, component, label in (
        (0, "gatv2", "GATv2"),
        (1, "efficientnet", "EfficientNetV2-S"),
    ):
        history = pd.read_csv(output_dir / component / "training_history.csv")
        trained = history.loc[history["epoch"].gt(0)]
        axes[row, 0].plot(trained["epoch"], trained["train_loss"], marker="o")
        axes[row, 0].set_title(f"{label} training loss")
        axes[row, 0].set_xlabel("Epoch")
        axes[row, 0].set_ylabel("Weighted BCE")
        axes[row, 1].plot(
            history["epoch"], history["validation_pr_auc"], marker="o", label="PR-AUC"
        )
        axes[row, 1].plot(
            history["epoch"], history["validation_roc_auc"], marker="s", label="ROC-AUC"
        )
        axes[row, 1].set_title(f"{label} validation ranking")
        axes[row, 1].set_xlabel("Epoch")
        axes[row, 1].set_ylabel("Metric")
        axes[row, 1].legend()
        for column in range(2):
            axes[row, column].grid(alpha=0.2)
    figure.suptitle("VinDr staged transfer learning (validation-selected)", fontweight="bold")
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(output_dir / "step6_training_curves.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def run_step6(args: argparse.Namespace) -> None:
    import torch

    split_dir = Path(args.split_dir).resolve()
    graph_dir = Path(args.step3_output_dir).resolve()
    output_dir = Path(args.step6_output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    initialization_mode = getattr(args, "initialization_mode", "mamnet_transfer")
    efficientnet_source = (
        Path(args.source_efficientnet_checkpoint).resolve()
        if initialization_mode == "mamnet_transfer"
        else None
    )
    gatv2_source = (
        Path(args.source_gatv2_checkpoint).resolve()
        if initialization_mode == "mamnet_transfer"
        else None
    )

    print("Step 1/6: verifying all pre-training integrity gates", flush=True)
    required_integrity = {
        "split": split_dir / "split_integrity.json",
        "graphs": graph_dir / "step3_integrity.json",
    }
    if initialization_mode == "mamnet_transfer":
        required_integrity.update(
            {
                "efficientnet_smoke": (
                    Path(args.step4_output_dir).resolve() / "step4_integrity.json"
                ),
                "gatv2_smoke": (
                    Path(args.step5_output_dir).resolve() / "step5_integrity.json"
                ),
            }
        )
    reports = {}
    for name, path in required_integrity.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name} integrity report: {path}")
        reports[name] = json.loads(path.read_text(encoding="utf-8"))
    if not reports["split"].get("official_test_locked_until_final_stage"):
        raise RuntimeError("The official test is not locked.")
    for name in required_integrity:
        if name == "split":
            continue
        if not reports[name].get("passed"):
            raise RuntimeError(f"Required integrity gate did not pass: {name}")
    if initialization_mode == "mamnet_transfer":
        for path in (efficientnet_source, gatv2_source):
            if path is None or not path.is_file():
                raise FileNotFoundError(path)
    training_path = verify_manifest_hash(
        split_dir, "vindr_transfer_training_manifest.csv", reports["split"]
    )
    validation_path = verify_manifest_hash(
        split_dir, "vindr_validation_manifest.csv", reports["split"]
    )
    training = pd.read_csv(training_path, dtype={"StudyId": str})
    validation = pd.read_csv(validation_path, dtype={"StudyId": str})
    if set(training["StudyId"]) & set(validation["StudyId"]):
        raise RuntimeError("Training-validation StudyId leakage was detected.")

    configuration = {
        "initialization_mode": initialization_mode,
        "training_manifest_sha256": sha256_file(training_path),
        "validation_manifest_sha256": sha256_file(validation_path),
        "graph_signature": reports["graphs"]["config_signature"],
        "efficientnet_source_sha256": (
            sha256_file(efficientnet_source)
            if efficientnet_source is not None
            else None
        ),
        "gatv2_source_sha256": (
            sha256_file(gatv2_source) if gatv2_source is not None else None
        ),
        "positive_weight": float(
            (len(training) - int(training["Target"].sum()))
            / int(training["Target"].sum())
        ),
        "selection_metric": "validation_pr_auc",
        "minimum_delta": float(args.training_minimum_delta),
        "weight_decay": float(args.training_weight_decay),
        "gradient_clip": float(args.training_gradient_clip),
        "gatv2": {
            "head_epochs": int(args.gat_head_epochs),
            "finetune_epochs": int(args.gat_finetune_epochs),
            "patience": int(args.gat_patience),
            "batch_size": int(args.gat_training_batch_size),
            "head_lr": float(args.gat_head_learning_rate),
            "finetune_head_lr": float(args.gat_finetune_head_learning_rate),
            "encoder_lr": float(args.gat_encoder_learning_rate),
            "initialization": (
                "MAMNET-TR checkpoint"
                if initialization_mode == "mamnet_transfer"
                else "random task-specific GATv2 over frozen ImageNet ResNet-50 features"
            ),
            "unfrozen": (
                "final convolution + final normalization + attention pool"
                if initialization_mode == "mamnet_transfer"
                else "all task-specific GATv2 encoder layers during fine-tuning"
            ),
        },
        "efficientnet": {
            "head_epochs": int(args.efficientnet_head_epochs),
            "finetune_epochs": int(args.efficientnet_finetune_epochs),
            "patience": int(args.efficientnet_patience),
            "batch_size": int(args.efficientnet_training_batch_size),
            "head_lr": float(args.efficientnet_head_learning_rate),
            "finetune_head_lr": float(args.efficientnet_finetune_head_learning_rate),
            "backbone_lr": float(args.efficientnet_backbone_learning_rate),
            "unfrozen": "final two feature blocks",
            "head_precision": "float32",
            "finetune_precision": "AMP with float32 loss",
            "initialization": (
                "MAMNET-TR checkpoint"
                if initialization_mode == "mamnet_transfer"
                else "EfficientNet_V2_S_Weights.IMAGENET1K_V1"
            ),
        },
        "seed": int(args.seed),
    }
    canonical = json.dumps(configuration, sort_keys=True, separators=(",", ":"))
    signature = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    configuration["configuration_signature"] = signature
    write_json(output_dir / "step6_configuration.json", configuration)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))
    print(
        f"  Device={device}; training pairs={len(training):,}; "
        f"validation pairs={len(validation):,}; test access=NO",
        flush=True,
    )

    print("Step 2/6: training/resuming GATv2", flush=True)
    gat_metrics = train_full_gatv2(
        args,
        training,
        validation,
        graph_dir / "transfer_training_graphs.h5",
        graph_dir / "validation_graphs.h5",
        output_dir,
        gatv2_source,
        signature,
        device,
    )

    print("Step 3/6: training/resuming EfficientNetV2-S", flush=True)
    efficientnet_metrics = train_full_efficientnet(
        args,
        training,
        validation,
        output_dir,
        efficientnet_source,
        signature,
        device,
    )

    print("Step 4/6: verifying initialization inputs", flush=True)
    if initialization_mode == "mamnet_transfer":
        source_unchanged = {
            "gatv2": (
                gatv2_source is not None
                and sha256_file(gatv2_source) == configuration["gatv2_source_sha256"]
            ),
            "efficientnet": (
                efficientnet_source is not None
                and sha256_file(efficientnet_source)
                == configuration["efficientnet_source_sha256"]
            ),
        }
        if not all(source_unchanged.values()):
            raise RuntimeError("A retained source checkpoint changed during Step 6.")
    else:
        source_unchanged = {
            "gatv2": "not_applicable_random_initialization",
            "efficientnet": "not_applicable_imagenet_initialization",
        }

    print("Step 5/6: saving training curves and integrity report", flush=True)
    save_step6_training_figure(output_dir)
    integrity = {
        "passed": True,
        "configuration_signature": signature,
        "locked_test_manifest_opened": False,
        "locked_test_images_opened": False,
        "training_validation_study_overlap": 0,
        "training_pairs": int(len(training)),
        "validation_pairs": int(len(validation)),
        "source_checkpoints_unchanged": source_unchanged,
        "gatv2_complete": bool(gat_metrics["complete"]),
        "efficientnet_complete": bool(efficientnet_metrics["complete"]),
        "checkpoint_selection_used_validation_only": True,
        "test_used_for_selection": False,
        "gatv2_best_epoch": int(gat_metrics["best_epoch"]),
        "gatv2_best_validation_pr_auc": float(
            gat_metrics["best_validation_pr_auc"]
        ),
        "efficientnet_best_epoch": int(efficientnet_metrics["best_epoch"]),
        "efficientnet_best_validation_pr_auc": float(
            efficientnet_metrics["best_validation_pr_auc"]
        ),
    }
    write_json(output_dir / "step6_integrity.json", integrity)

    print("Step 6/6: writing the human-readable summary", flush=True)
    lines = [
        "VINDR MODEL TRAINING - STEP 6 STAGED FINE-TUNING",
        "=" * 65,
        f"Training/validation pairs: {len(training):,} / {len(validation):,}",
        "Official test manifest/images opened: NO / NO",
        "Checkpoint selection data: validation only",
        f"Initialization mode: {initialization_mode}",
        (
            "Retained source checkpoints unchanged: YES"
            if initialization_mode == "mamnet_transfer"
            else "MAMNET-TR checkpoints used: NO"
        ),
        "",
        f"GATv2 best epoch/phase: {gat_metrics['best_epoch']} / {gat_metrics['best_phase']}",
        f"GATv2 validation PR-AUC/ROC-AUC: {gat_metrics['best_validation_pr_auc']:.4f} / {gat_metrics['best_validation_roc_auc']:.4f}",
        f"GATv2 early stopping: {gat_metrics['stopped_early']}",
        "",
        f"EfficientNet best epoch/phase: {efficientnet_metrics['best_epoch']} / {efficientnet_metrics['best_phase']}",
        f"EfficientNet validation PR-AUC/ROC-AUC: {efficientnet_metrics['best_validation_pr_auc']:.4f} / {efficientnet_metrics['best_validation_roc_auc']:.4f}",
        f"EfficientNet early stopping: {efficientnet_metrics['stopped_early']}",
        f"EfficientNet AMP skipped steps: {efficientnet_metrics['total_amp_skipped_steps']}",
        "",
        "STEP 6 STATUS: PASSED",
        "Next step: fit and freeze score fusion/calibration on validation data only.",
    ]
    summary = "\n".join(lines) + "\n"
    (output_dir / "step6_summary.txt").write_text(summary, encoding="utf-8")
    print(summary, flush=True)
    print(f"Step 6 outputs: {output_dir}", flush=True)


def empirical_reference_rank(
    values: np.ndarray, reference: np.ndarray
) -> np.ndarray:
    """Map scores to mid-ranks defined only by a frozen reference cohort."""
    values = np.asarray(values, dtype=np.float64)
    reference = np.sort(np.asarray(reference, dtype=np.float64))
    if reference.size == 0:
        raise ValueError("The empirical-rank reference cannot be empty.")
    lower = np.searchsorted(reference, values, side="left")
    upper = np.searchsorted(reference, values, side="right")
    ranks = ((lower + 1.0) + upper) / (2.0 * reference.size)
    return np.clip(ranks, 0.5 / reference.size, 1.0)


def fit_platt_on_rank_scores(
    scores: np.ndarray, targets: np.ndarray, seed: int
) -> dict[str, float]:
    from sklearn.linear_model import LogisticRegression

    epsilon = 1e-6
    scores = np.clip(np.asarray(scores, dtype=np.float64), epsilon, 1.0 - epsilon)
    logits = np.log(scores / (1.0 - scores)).reshape(-1, 1)
    model = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=2000,
        random_state=int(seed),
    )
    model.fit(logits, np.asarray(targets, dtype=np.int64))
    return {
        "coefficient": float(model.coef_[0, 0]),
        "intercept": float(model.intercept_[0]),
    }


def apply_platt_to_rank_scores(
    scores: np.ndarray, parameters: dict[str, float]
) -> np.ndarray:
    epsilon = 1e-6
    scores = np.clip(np.asarray(scores, dtype=np.float64), epsilon, 1.0 - epsilon)
    logits = np.log(scores / (1.0 - scores))
    calibrated_logits = (
        float(parameters["coefficient"]) * logits
        + float(parameters["intercept"])
    )
    calibrated_logits = np.clip(calibrated_logits, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-calibrated_logits))


def probability_metrics(targets: np.ndarray, probabilities: np.ndarray) -> dict:
    from sklearn.metrics import brier_score_loss, log_loss

    targets = np.asarray(targets, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    clipped = np.clip(probabilities, 1e-7, 1.0 - 1e-7)
    return {
        "roc_auc": float(roc_auc_score(targets, probabilities)),
        "pr_auc": float(average_precision_score(targets, probabilities)),
        "brier_score": float(brier_score_loss(targets, clipped)),
        "log_loss": float(log_loss(targets, clipped, labels=[0, 1])),
    }


def maximum_f2_threshold(targets: np.ndarray, probabilities: np.ndarray) -> float:
    from sklearn.metrics import precision_recall_curve

    targets = np.asarray(targets, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    precision, recall, thresholds = precision_recall_curve(targets, probabilities)
    if thresholds.size == 0:
        return 0.5
    f2 = 5.0 * precision[:-1] * recall[:-1] / (
        4.0 * precision[:-1] + recall[:-1] + 1e-12
    )
    maximum = float(np.nanmax(f2))
    candidates = np.flatnonzero(np.isclose(f2, maximum, atol=1e-12, rtol=0.0))
    best = max(
        map(int, candidates),
        key=lambda index: (
            recall[index],
            precision[index],
            thresholds[index],
        ),
    )
    return float(thresholds[best])


def threshold_metrics(
    targets: np.ndarray, probabilities: np.ndarray, threshold: float
) -> dict:
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
        f1_score,
        matthews_corrcoef,
    )

    targets = np.asarray(targets, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    predictions = (probabilities >= float(threshold)).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(targets, predictions, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f2 = (
        5.0 * precision * sensitivity / (4.0 * precision + sensitivity)
        if precision + sensitivity
        else 0.0
    )
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(targets, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(precision),
        "f1": float(f1_score(targets, predictions, zero_division=0)),
        "f2": float(f2),
        "mcc": float(matthews_corrcoef(targets, predictions)),
        "tp": int(tp),
        "fn": int(fn),
        "tn": int(tn),
        "fp": int(fp),
    }


def select_rank_fusion_weight(
    targets: np.ndarray,
    gat_ranks: np.ndarray,
    efficientnet_ranks: np.ndarray,
    weights: np.ndarray,
) -> tuple[float, pd.DataFrame]:
    rows = []
    for weight in weights:
        scores = weight * gat_ranks + (1.0 - weight) * efficientnet_ranks
        metrics = probability_metrics(targets, scores)
        rows.append(
            {
                "GATv2Weight": float(weight),
                "EfficientNetWeight": float(1.0 - weight),
                "ValidationPRAUC": metrics["pr_auc"],
                "ValidationROCAUC": metrics["roc_auc"],
                "ValidationBrier": metrics["brier_score"],
                "ValidationLogLoss": metrics["log_loss"],
            }
        )
    frame = pd.DataFrame(rows)
    selected = max(
        frame.to_dict("records"),
        key=lambda row: (
            row["ValidationPRAUC"],
            row["ValidationROCAUC"],
            -abs(row["GATv2Weight"] - 0.5),
        ),
    )
    return float(selected["GATv2Weight"]), frame


def save_step7_figure(
    output_dir: Path,
    candidates: pd.DataFrame,
    selected_weight: float,
    targets: np.ndarray,
    efficientnet_probability: np.ndarray,
    gatv2_probability: np.ndarray,
    equal_rank_score: np.ndarray,
    adaptive_rank_score: np.ndarray,
    oof_raw: np.ndarray,
    oof_calibrated: np.ndarray,
) -> None:
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import precision_recall_curve

    figure, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes[0, 0].plot(
        candidates["GATv2Weight"], candidates["ValidationPRAUC"], label="PR-AUC"
    )
    axes[0, 0].plot(
        candidates["GATv2Weight"], candidates["ValidationROCAUC"], label="ROC-AUC"
    )
    axes[0, 0].axvline(selected_weight, color="black", linestyle="--", label="Selected")
    axes[0, 0].set_xlabel("GATv2 weight (EfficientNet weight = 1 - weight)")
    axes[0, 0].set_ylabel("Validation metric")
    axes[0, 0].set_title("Validation-only fusion-weight selection")
    axes[0, 0].legend()

    axes[0, 1].plot([0, 1], [0, 1], color="gray", linestyle="--", label="Ideal")
    for values, label in ((oof_raw, "Uncalibrated"), (oof_calibrated, "Platt")):
        observed, predicted = calibration_curve(
            targets, values, n_bins=8, strategy="quantile"
        )
        axes[0, 1].plot(predicted, observed, marker="o", label=label)
    axes[0, 1].set_xlabel("Mean predicted probability")
    axes[0, 1].set_ylabel("Observed positive fraction")
    axes[0, 1].set_title("Study-grouped out-of-fold calibration")
    axes[0, 1].legend()

    for values, label in (
        (efficientnet_probability, "EfficientNetV2-S"),
        (gatv2_probability, "GATv2"),
        (equal_rank_score, "Equal rank fusion"),
        (adaptive_rank_score, "Adaptive rank fusion"),
    ):
        precision, recall, _ = precision_recall_curve(targets, values)
        axes[1, 0].plot(recall, precision, label=label)
    axes[1, 0].set_xlabel("Recall")
    axes[1, 0].set_ylabel("Precision")
    axes[1, 0].set_title("Validation precision-recall curves")
    axes[1, 0].legend(fontsize=8)

    axes[1, 1].hist(
        adaptive_rank_score[targets == 0], bins=25, alpha=0.65, label="Negative"
    )
    axes[1, 1].hist(
        adaptive_rank_score[targets == 1], bins=25, alpha=0.65, label="Positive"
    )
    axes[1, 1].set_xlabel("Adaptive rank-fusion score")
    axes[1, 1].set_ylabel("Breast pairs")
    axes[1, 1].set_title("Validation score distribution")
    axes[1, 1].legend()
    for axis in axes.flat:
        axis.grid(alpha=0.2)
    figure.suptitle(
        "VinDr validation-only score fusion and calibration", fontweight="bold"
    )
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(output_dir / "step7_fusion_calibration.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def run_step7(args: argparse.Namespace) -> None:
    from sklearn.model_selection import StratifiedGroupKFold

    step6_dir = Path(args.step6_output_dir).resolve()
    output_dir = Path(args.step7_output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    integrity_path = step6_dir / "step6_integrity.json"
    gat_path = step6_dir / "gatv2" / "validation_predictions.csv"
    efficientnet_path = step6_dir / "efficientnet" / "validation_predictions.csv"
    gat_checkpoint = step6_dir / "gatv2" / "best_model.pt"
    efficientnet_checkpoint = step6_dir / "efficientnet" / "best_model.pt"

    print("Step 1/7: verifying Step 6 and locking input hashes", flush=True)
    required = (
        integrity_path,
        gat_path,
        efficientnet_path,
        gat_checkpoint,
        efficientnet_checkpoint,
    )
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    step6_integrity = json.loads(integrity_path.read_text(encoding="utf-8"))
    if not step6_integrity.get("passed"):
        raise RuntimeError("Step 6 integrity did not pass.")
    if step6_integrity.get("locked_test_manifest_opened"):
        raise RuntimeError("Step 6 reports that the locked test manifest was opened.")
    input_hashes = {path.name + "@" + path.parent.name: sha256_file(path) for path in required}

    print("Step 2/7: aligning validation predictions one-to-one", flush=True)
    gat = pd.read_csv(gat_path, dtype={"StudyId": str})
    efficientnet = pd.read_csv(efficientnet_path, dtype={"StudyId": str})
    key_columns = ["PairKey", "StudyId", "Laterality", "Target"]
    for name, frame in (("GATv2", gat), ("EfficientNet", efficientnet)):
        if frame.duplicated("PairKey").any():
            raise RuntimeError(f"Duplicate PairKey in {name} validation predictions.")
        if not np.isfinite(frame["Probability"].to_numpy(dtype=np.float64)).all():
            raise RuntimeError(f"Non-finite probability in {name} predictions.")
    validation = gat.rename(columns={"Probability": "GATv2Probability"}).merge(
        efficientnet.rename(columns={"Probability": "EfficientNetProbability"}),
        on=key_columns,
        how="inner",
        validate="one_to_one",
    )
    validation = validation.sort_values("PairKey").reset_index(drop=True)
    expected_pairs = int(step6_integrity["validation_pairs"])
    if len(validation) != expected_pairs:
        raise RuntimeError(
            f"Aligned validation count {len(validation)} != expected {expected_pairs}."
        )
    targets = validation["Target"].to_numpy(dtype=np.int64)
    groups = validation["StudyId"].astype(str).to_numpy()
    gat_probability = validation["GATv2Probability"].to_numpy(dtype=np.float64)
    efficientnet_probability = validation["EfficientNetProbability"].to_numpy(
        dtype=np.float64
    )
    weights = np.linspace(0.0, 1.0, int(args.fusion_weight_steps))

    print("Step 3/7: running five-fold study-grouped cross-fitting", flush=True)
    splitter = StratifiedGroupKFold(
        n_splits=int(args.fusion_crossfit_folds),
        shuffle=True,
        random_state=int(args.seed),
    )
    oof_raw = np.full(len(validation), np.nan, dtype=np.float64)
    oof_calibrated = np.full(len(validation), np.nan, dtype=np.float64)
    fold_rows = []
    for fold, (training_index, heldout_index) in enumerate(
        splitter.split(validation, targets, groups), start=1
    ):
        if set(groups[training_index]) & set(groups[heldout_index]):
            raise RuntimeError(f"Study leakage in fusion cross-fit fold {fold}.")
        gat_train_rank = empirical_reference_rank(
            gat_probability[training_index], gat_probability[training_index]
        )
        efficientnet_train_rank = empirical_reference_rank(
            efficientnet_probability[training_index],
            efficientnet_probability[training_index],
        )
        weight, _ = select_rank_fusion_weight(
            targets[training_index],
            gat_train_rank,
            efficientnet_train_rank,
            weights,
        )
        train_fusion = (
            weight * gat_train_rank
            + (1.0 - weight) * efficientnet_train_rank
        )
        gat_heldout_rank = empirical_reference_rank(
            gat_probability[heldout_index], gat_probability[training_index]
        )
        efficientnet_heldout_rank = empirical_reference_rank(
            efficientnet_probability[heldout_index],
            efficientnet_probability[training_index],
        )
        heldout_fusion = (
            weight * gat_heldout_rank
            + (1.0 - weight) * efficientnet_heldout_rank
        )
        parameters = fit_platt_on_rank_scores(
            train_fusion, targets[training_index], int(args.seed) + fold
        )
        oof_raw[heldout_index] = heldout_fusion
        oof_calibrated[heldout_index] = apply_platt_to_rank_scores(
            heldout_fusion, parameters
        )
        fold_rows.append(
            {
                "Fold": fold,
                "TrainingPairs": int(len(training_index)),
                "HeldoutPairs": int(len(heldout_index)),
                "TrainingPositives": int(targets[training_index].sum()),
                "HeldoutPositives": int(targets[heldout_index].sum()),
                "TrainingStudies": int(len(set(groups[training_index]))),
                "HeldoutStudies": int(len(set(groups[heldout_index]))),
                "StudyOverlap": 0,
                "GATv2Weight": weight,
                "EfficientNetWeight": 1.0 - weight,
                "PlattCoefficient": parameters["coefficient"],
                "PlattIntercept": parameters["intercept"],
            }
        )
        print(
            f"  Fold {fold}: held out {len(heldout_index)} pairs; "
            f"GATv2 weight={weight:.2f}",
            flush=True,
        )
    if not np.isfinite(oof_raw).all() or not np.isfinite(oof_calibrated).all():
        raise RuntimeError("Cross-fitting did not produce exactly one score per pair.")
    oof_raw_metrics = probability_metrics(targets, oof_raw)
    oof_platt_metrics = probability_metrics(targets, oof_calibrated)
    calibration_method = (
        "platt"
        if oof_platt_metrics["log_loss"] < oof_raw_metrics["log_loss"]
        else "identity"
    )

    print("Step 4/7: fitting final fusion and calibrator on all validation data", flush=True)
    gat_reference = np.sort(gat_probability)
    efficientnet_reference = np.sort(efficientnet_probability)
    gat_rank = empirical_reference_rank(gat_probability, gat_reference)
    efficientnet_rank = empirical_reference_rank(
        efficientnet_probability, efficientnet_reference
    )
    selected_weight, candidates = select_rank_fusion_weight(
        targets, gat_rank, efficientnet_rank, weights
    )
    candidates.to_csv(
        output_dir / "fusion_weight_candidates.csv", index=False, encoding="utf-8-sig"
    )
    equal_rank_score = 0.5 * (gat_rank + efficientnet_rank)
    adaptive_rank_score = (
        selected_weight * gat_rank
        + (1.0 - selected_weight) * efficientnet_rank
    )
    platt_parameters = fit_platt_on_rank_scores(
        adaptive_rank_score, targets, int(args.seed)
    )
    if calibration_method == "platt":
        selected_probability = apply_platt_to_rank_scores(
            adaptive_rank_score, platt_parameters
        )
    else:
        selected_probability = adaptive_rank_score.copy()
    threshold = maximum_f2_threshold(targets, selected_probability)
    selected_type = (
        "efficientnet_only"
        if np.isclose(selected_weight, 0.0)
        else "gatv2_only"
        if np.isclose(selected_weight, 1.0)
        else "two_component_fusion"
    )

    print("Step 5/7: freezing parameters and validation outputs", flush=True)
    validation["GATv2ReferenceRank"] = gat_rank
    validation["EfficientNetReferenceRank"] = efficientnet_rank
    validation["EqualRankFusionScore"] = equal_rank_score
    validation["AdaptiveRankFusionScore"] = adaptive_rank_score
    validation["SelectedCalibratedProbability"] = selected_probability
    validation["FrozenThreshold"] = threshold
    validation["Prediction"] = (selected_probability >= threshold).astype(int)
    validation.to_csv(
        output_dir / "validation_fusion_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    crossfit = validation[key_columns].copy()
    crossfit["OOFUncalibratedRankFusion"] = oof_raw
    crossfit["OOFPlattProbability"] = oof_calibrated
    crossfit.to_csv(
        output_dir / "crossfit_predictions.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(fold_rows).to_csv(
        output_dir / "crossfit_fold_parameters.csv",
        index=False,
        encoding="utf-8-sig",
    )
    configuration = {
        "fusion": "validation-reference rank-normalized convex score fusion",
        "selection_metric": "validation PR-AUC",
        "weight_grid_points": int(args.fusion_weight_steps),
        "crossfit_folds": int(args.fusion_crossfit_folds),
        "crossfit_group": "StudyId",
        "calibration_gate": "use Platt only when grouped-OOF log loss improves",
        "threshold_policy": "maximum F2 on validation",
        "seed": int(args.seed),
        "test_data_used": False,
    }
    write_json(output_dir / "step7_configuration.json", configuration)
    frozen = {
        "artifact_version": 1,
        "fitted_on": "VinDr validation predictions only",
        "test_data_used": False,
        "rank_mapping": "mid-rank empirical CDF against frozen validation reference",
        "gatv2_reference_sorted": gat_reference.tolist(),
        "efficientnet_reference_sorted": efficientnet_reference.tolist(),
        "gatv2_weight": float(selected_weight),
        "efficientnet_weight": float(1.0 - selected_weight),
        "selected_model_type": selected_type,
        "calibration_method": calibration_method,
        "platt_coefficient": float(platt_parameters["coefficient"]),
        "platt_intercept": float(platt_parameters["intercept"]),
        "decision_threshold": float(threshold),
        "threshold_policy": "maximum F2 on validation",
        "step6_input_hashes": input_hashes,
    }
    write_json(output_dir / "frozen_fusion_calibration.json", frozen)

    print("Step 6/7: calculating diagnostics and integrity checks", flush=True)
    metrics = {
        "validation_pairs": int(len(validation)),
        "validation_positives": int(targets.sum()),
        "gatv2": probability_metrics(targets, gat_probability),
        "efficientnet": probability_metrics(targets, efficientnet_probability),
        "equal_50_50_rank_fusion": probability_metrics(targets, equal_rank_score),
        "adaptive_rank_fusion": probability_metrics(targets, adaptive_rank_score),
        "selected_calibrated": probability_metrics(targets, selected_probability),
        "selected_threshold_metrics": threshold_metrics(
            targets, selected_probability, threshold
        ),
        "crossfit_uncalibrated": oof_raw_metrics,
        "crossfit_platt": oof_platt_metrics,
        "selected_gatv2_weight": float(selected_weight),
        "selected_efficientnet_weight": float(1.0 - selected_weight),
        "selected_model_type": selected_type,
        "selected_calibration_method": calibration_method,
        "validation_metrics_are_selection_apparent_not_independent_test_estimates": True,
    }
    write_json(output_dir / "step7_metrics.json", metrics)
    save_step7_figure(
        output_dir,
        candidates,
        selected_weight,
        targets,
        efficientnet_probability,
        gat_probability,
        equal_rank_score,
        adaptive_rank_score,
        oof_raw,
        oof_calibrated,
    )
    inputs_unchanged = all(
        sha256_file(path) == digest
        for path, digest in (
            (integrity_path, input_hashes[integrity_path.name + "@" + integrity_path.parent.name]),
            (gat_path, input_hashes[gat_path.name + "@" + gat_path.parent.name]),
            (efficientnet_path, input_hashes[efficientnet_path.name + "@" + efficientnet_path.parent.name]),
            (gat_checkpoint, input_hashes[gat_checkpoint.name + "@" + gat_checkpoint.parent.name]),
            (efficientnet_checkpoint, input_hashes[efficientnet_checkpoint.name + "@" + efficientnet_checkpoint.parent.name]),
        )
    )
    integrity = {
        "passed": bool(inputs_unchanged),
        "step6_inputs_unchanged": bool(inputs_unchanged),
        "validation_pairs": int(len(validation)),
        "validation_positives": int(targets.sum()),
        "unique_pair_keys": int(validation["PairKey"].nunique()),
        "crossfit_predictions_complete": bool(
            np.isfinite(oof_raw).all() and np.isfinite(oof_calibrated).all()
        ),
        "crossfit_study_overlap_all_folds": 0,
        "fusion_fitted_on_validation_only": True,
        "calibration_fitted_on_validation_only": True,
        "threshold_selected_on_validation_only": True,
        "locked_test_manifest_opened": False,
        "locked_test_images_opened": False,
        "test_used_for_method_selection": False,
        "parameters_frozen_for_step8": True,
    }
    if not integrity["passed"]:
        raise RuntimeError("Step 6 inputs changed during Step 7.")
    write_json(output_dir / "step7_integrity.json", integrity)

    print("Step 7/7: writing the human-readable summary", flush=True)
    warning = (
        "Validation selected a boundary weight; the weaker component did not improve "
        "validation PR-AUC. Both component and equal-fusion test results must still be reported."
        if selected_type != "two_component_fusion"
        else "Validation selected a genuine two-component fusion."
    )
    lines = [
        "VINDR TRANSFER LEARNING - STEP 7 FUSION AND CALIBRATION",
        "=" * 67,
        f"Aligned validation pairs/positives: {len(validation):,} / {int(targets.sum()):,}",
        "Official test manifest/images opened: NO / NO",
        "Fusion, calibration, and threshold selection data: validation only",
        f"Cross-fitting: {int(args.fusion_crossfit_folds)}-fold, grouped by StudyId",
        "",
        f"GATv2 validation PR-AUC: {metrics['gatv2']['pr_auc']:.4f}",
        f"EfficientNet validation PR-AUC: {metrics['efficientnet']['pr_auc']:.4f}",
        f"Equal 50/50 rank-fusion validation PR-AUC: {metrics['equal_50_50_rank_fusion']['pr_auc']:.4f}",
        f"Selected GATv2/EfficientNet weights: {selected_weight:.2f} / {1.0 - selected_weight:.2f}",
        f"Adaptive rank-fusion validation PR-AUC: {metrics['adaptive_rank_fusion']['pr_auc']:.4f}",
        f"OOF log loss before/after Platt: {oof_raw_metrics['log_loss']:.4f} / {oof_platt_metrics['log_loss']:.4f}",
        f"Selected calibration: {calibration_method}",
        f"Frozen maximum-F2 threshold: {threshold:.6f}",
        warning,
        "Validation metrics are selection/apparent results, not independent test estimates.",
        "",
        "STEP 7 STATUS: PASSED",
        "Next step: open the locked official test once and evaluate all frozen methods.",
    ]
    summary = "\n".join(lines) + "\n"
    (output_dir / "step7_summary.txt").write_text(summary, encoding="utf-8")
    print(summary, flush=True)
    print(f"Step 7 outputs: {output_dir}", flush=True)


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    temporary.replace(path)


def grouped_bootstrap_intervals(
    frame: pd.DataFrame,
    score_column: str,
    threshold: float,
    replicates: int,
    seed: int,
) -> pd.DataFrame:
    study_groups = {
        str(study_id): group.index.to_numpy(dtype=np.int64)
        for study_id, group in frame.groupby("StudyId", sort=True)
    }
    study_ids = np.asarray(sorted(study_groups), dtype=object)
    rng = np.random.default_rng(int(seed))
    metric_names = (
        "roc_auc",
        "pr_auc",
        "sensitivity",
        "specificity",
        "precision",
        "f1",
        "f2",
        "mcc",
    )
    samples = {name: [] for name in metric_names}
    for _ in range(int(replicates)):
        sampled_studies = rng.choice(study_ids, size=len(study_ids), replace=True)
        indices = np.concatenate([study_groups[str(study)] for study in sampled_studies])
        targets = frame.loc[indices, "Target"].to_numpy(dtype=np.int64)
        scores = frame.loc[indices, score_column].to_numpy(dtype=np.float64)
        if np.unique(targets).size != 2:
            continue
        ranking = probability_metrics(targets, scores)
        classification = threshold_metrics(targets, scores, threshold)
        values = {**ranking, **classification}
        for name in metric_names:
            samples[name].append(float(values[name]))
    rows = []
    for name in metric_names:
        values = np.asarray(samples[name], dtype=np.float64)
        if values.size < max(100, int(replicates * 0.9)):
            raise RuntimeError(f"Too few valid bootstrap replicates for {name}.")
        rows.append(
            {
                "Metric": name,
                "BootstrapReplicates": int(values.size),
                "CI95Lower": float(np.quantile(values, 0.025)),
                "CI95Upper": float(np.quantile(values, 0.975)),
            }
        )
    return pd.DataFrame(rows)


def save_step8_figure(
    output_dir: Path,
    predictions: pd.DataFrame,
    methods: list[tuple[str, str, float]],
) -> None:
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import (
        ConfusionMatrixDisplay,
        confusion_matrix,
        precision_recall_curve,
        roc_curve,
    )

    targets = predictions["Target"].to_numpy(dtype=np.int64)
    figure, axes = plt.subplots(2, 2, figsize=(12, 9))
    for name, column, _ in methods:
        scores = predictions[column].to_numpy(dtype=np.float64)
        false_positive, true_positive, _ = roc_curve(targets, scores)
        axes[0, 0].plot(
            false_positive,
            true_positive,
            label=f"{name} ({roc_auc_score(targets, scores):.3f})",
        )
        precision, recall, _ = precision_recall_curve(targets, scores)
        axes[0, 1].plot(
            recall,
            precision,
            label=f"{name} ({average_precision_score(targets, scores):.3f})",
        )
    axes[0, 0].plot([0, 1], [0, 1], color="gray", linestyle="--")
    axes[0, 0].set_xlabel("False-positive rate")
    axes[0, 0].set_ylabel("True-positive rate")
    axes[0, 0].set_title("Locked-test ROC curves")
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].axhline(targets.mean(), color="gray", linestyle="--")
    axes[0, 1].set_xlabel("Recall")
    axes[0, 1].set_ylabel("Precision")
    axes[0, 1].set_title("Locked-test precision-recall curves")
    axes[0, 1].legend(fontsize=8)

    axes[1, 0].plot([0, 1], [0, 1], color="gray", linestyle="--", label="Ideal")
    for name, column, _ in methods:
        observed, predicted = calibration_curve(
            targets,
            predictions[column].to_numpy(dtype=np.float64),
            n_bins=8,
            strategy="quantile",
        )
        axes[1, 0].plot(predicted, observed, marker="o", label=name)
    axes[1, 0].set_xlabel("Mean predicted probability/score")
    axes[1, 0].set_ylabel("Observed positive fraction")
    axes[1, 0].set_title("Locked-test calibration diagnostic")
    axes[1, 0].legend(fontsize=8)

    selected_name, selected_column, selected_threshold = methods[-1]
    selected_predictions = (
        predictions[selected_column].to_numpy(dtype=np.float64) >= selected_threshold
    ).astype(np.int64)
    matrix = confusion_matrix(targets, selected_predictions, labels=[0, 1])
    ConfusionMatrixDisplay(matrix, display_labels=["BI-RADS 1-2", "BI-RADS 4-5"]).plot(
        ax=axes[1, 1], colorbar=False, cmap="Blues"
    )
    axes[1, 1].set_title(f"{selected_name}\nthreshold={selected_threshold:.4f}")
    for axis in axes.flat[:3]:
        axis.grid(alpha=0.2)
    figure.suptitle(
        "VinDr locked official test: frozen transfer-learning evaluation",
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(output_dir / "step8_locked_test_results.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def run_step8(args: argparse.Namespace) -> None:
    import torch
    from torch.utils.data import DataLoader as TorchDataLoader
    from torch_geometric.loader import DataLoader as GraphDataLoader
    import mammo_tr_complete_research_pipeline as source_pipeline

    split_dir = Path(args.split_dir).resolve()
    step3_dir = Path(args.step3_output_dir).resolve()
    step6_dir = Path(args.step6_output_dir).resolve()
    step7_dir = Path(args.step7_output_dir).resolve()
    output_dir = Path(args.step8_output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Step 1/10: verifying all frozen artifacts before test access", flush=True)
    split_integrity_path = split_dir / "split_integrity.json"
    step3_configuration_path = step3_dir / "graph_cache_configuration.json"
    step6_integrity_path = step6_dir / "step6_integrity.json"
    step6_configuration_path = step6_dir / "step6_configuration.json"
    step7_integrity_path = step7_dir / "step7_integrity.json"
    frozen_path = step7_dir / "frozen_fusion_calibration.json"
    validation_predictions_path = step7_dir / "validation_fusion_predictions.csv"
    gat_checkpoint = step6_dir / "gatv2" / "best_model.pt"
    efficientnet_checkpoint = step6_dir / "efficientnet" / "best_model.pt"
    required = (
        split_integrity_path,
        step3_configuration_path,
        step6_integrity_path,
        step6_configuration_path,
        step7_integrity_path,
        frozen_path,
        validation_predictions_path,
        gat_checkpoint,
        efficientnet_checkpoint,
    )
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    split_integrity = json.loads(split_integrity_path.read_text(encoding="utf-8"))
    step3_configuration = json.loads(
        step3_configuration_path.read_text(encoding="utf-8")
    )
    step6_integrity = json.loads(step6_integrity_path.read_text(encoding="utf-8"))
    step6_configuration = json.loads(
        step6_configuration_path.read_text(encoding="utf-8")
    )
    step7_integrity = json.loads(step7_integrity_path.read_text(encoding="utf-8"))
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    if not step6_integrity.get("passed") or not step7_integrity.get("passed"):
        raise RuntimeError("A prerequisite integrity gate did not pass.")
    if not step7_integrity.get("parameters_frozen_for_step8"):
        raise RuntimeError("Step 7 parameters were not frozen for Step 8.")
    if frozen.get("test_data_used"):
        raise RuntimeError("Frozen Step 7 parameters report test use.")
    frozen_input_hashes = frozen["step6_input_hashes"]
    for path in (gat_checkpoint, efficientnet_checkpoint):
        key = path.name + "@" + path.parent.name
        if sha256_file(path) != frozen_input_hashes[key]:
            raise RuntimeError(f"Frozen Step 6 checkpoint changed: {path}")
    prerequisite_hashes = {str(path): sha256_file(path) for path in required}

    print("Step 2/10: freezing comparison thresholds before opening test", flush=True)
    validation = pd.read_csv(validation_predictions_path, dtype={"StudyId": str})
    validation_targets = validation["Target"].to_numpy(dtype=np.int64)
    comparison_thresholds = {
        "GATv2": maximum_f2_threshold(
            validation_targets,
            validation["GATv2Probability"].to_numpy(dtype=np.float64),
        ),
        "EfficientNetV2-S": maximum_f2_threshold(
            validation_targets,
            validation["EfficientNetProbability"].to_numpy(dtype=np.float64),
        ),
        "Equal 50/50 rank fusion": maximum_f2_threshold(
            validation_targets,
            validation["EqualRankFusionScore"].to_numpy(dtype=np.float64),
        ),
        "Validation-selected calibrated model": float(frozen["decision_threshold"]),
    }
    selected_recomputed = maximum_f2_threshold(
        validation_targets,
        validation["SelectedCalibratedProbability"].to_numpy(dtype=np.float64),
    )
    if not np.isclose(
        selected_recomputed,
        comparison_thresholds["Validation-selected calibrated model"],
        atol=1e-12,
        rtol=0.0,
    ):
        raise RuntimeError("Frozen selected-model threshold is not reproducible.")
    pre_evaluation = {
        "created_before_test_manifest_opened": True,
        "selection_data": "VinDr validation predictions only",
        "threshold_policy": "maximum F2",
        "thresholds": comparison_thresholds,
        "fusion_parameters_sha256": sha256_file(frozen_path),
        "validation_predictions_sha256": sha256_file(validation_predictions_path),
    }
    pre_evaluation_path = output_dir / "pre_evaluation_frozen_protocol.json"
    if pre_evaluation_path.is_file():
        existing_pre_evaluation = json.loads(
            pre_evaluation_path.read_text(encoding="utf-8")
        )
        if existing_pre_evaluation != pre_evaluation:
            raise RuntimeError(
                "The pre-evaluation frozen protocol differs from the first run."
            )
        print("  Preserving the original pre-test frozen protocol.", flush=True)
    else:
        write_json(pre_evaluation_path, pre_evaluation)

    print("Step 3/10: opening and verifying the locked official test manifest", flush=True)
    test_manifest_path = verify_manifest_hash(
        split_dir, "vindr_locked_test_manifest.csv", split_integrity
    )
    test = pd.read_csv(test_manifest_path, dtype={"StudyId": str})
    training_path = verify_manifest_hash(
        split_dir, "vindr_transfer_training_manifest.csv", split_integrity
    )
    validation_manifest_path = verify_manifest_hash(
        split_dir, "vindr_validation_manifest.csv", split_integrity
    )
    training_manifest = pd.read_csv(training_path, dtype={"StudyId": str})
    validation_manifest = pd.read_csv(
        validation_manifest_path, dtype={"StudyId": str}
    )
    if test["PairKey"].duplicated().any():
        raise RuntimeError("Duplicate PairKey in locked test manifest.")
    test_studies = set(test["StudyId"].astype(str))
    if test_studies & set(training_manifest["StudyId"].astype(str)):
        raise RuntimeError("Training-test StudyId leakage detected.")
    if test_studies & set(validation_manifest["StudyId"].astype(str)):
        raise RuntimeError("Validation-test StudyId leakage detected.")
    if int(test["Target"].sum()) <= 0 or test["Target"].nunique() != 2:
        raise RuntimeError("Locked test manifest lacks both target classes.")
    access_record = {
        "authorized_stage": "Step 8 final locked-test evaluation",
        "test_manifest": str(test_manifest_path),
        "test_manifest_sha256": sha256_file(test_manifest_path),
        "pairs": int(len(test)),
        "positives": int(test["Target"].sum()),
        "training_test_study_overlap": 0,
        "validation_test_study_overlap": 0,
        "all_parameters_frozen_before_access": True,
    }
    access_record_path = output_dir / "locked_test_access_record.json"
    if access_record_path.is_file():
        existing_access_record = json.loads(
            access_record_path.read_text(encoding="utf-8")
        )
        if existing_access_record != access_record:
            raise RuntimeError("The locked-test access record changed during resume.")
        print("  Resuming the authorized final-test access record.", flush=True)
    else:
        write_json(access_record_path, access_record)
    print(
        f"  Locked test opened: {len(test):,} pairs, "
        f"{int(test['Target'].sum()):,} positives; overlap=0",
        flush=True,
    )

    print("Step 4/10: building/resuming locked-test graph cache", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))
    torch.backends.cudnn.benchmark = False
    test_images = development_image_table(test)
    encoder, weights, resnet_checkpoint = load_frozen_resnet50_for_graphs(device)
    if sha256_file(resnet_checkpoint) != step3_configuration["resnet_checkpoint_sha256"]:
        raise RuntimeError("Frozen graph-feature ResNet checkpoint changed.")
    graph_configuration = {
        key: step3_configuration[key]
        for key in (
            "clahe_clip_limit",
            "clahe_tile_grid",
            "feature_dimension",
            "geometry",
            "graph_k",
            "minimum_nonzero_patch_percent",
            "orientation",
            "patch_size",
            "patch_stride",
            "resnet_checkpoint_sha256",
            "resnet_weights",
        )
    }
    graph_configuration["test_manifest_sha256"] = sha256_file(test_manifest_path)
    graph_canonical = json.dumps(
        graph_configuration, sort_keys=True, separators=(",", ":")
    )
    graph_signature = hashlib.sha256(graph_canonical.encode("utf-8")).hexdigest()
    graph_configuration["config_signature"] = graph_signature
    write_json(output_dir / "test_graph_configuration.json", graph_configuration)
    test_graph_path = output_dir / "locked_test_graphs.h5"
    extract_graph_cache(
        test_images,
        test_graph_path,
        graph_signature,
        encoder,
        device,
        int(args.patch_batch_size),
    )
    del encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    graph_summary = verify_graph_cache(test_images, test_graph_path, graph_signature)
    atomic_csv(graph_summary, output_dir / "locked_test_graph_summary.csv")
    if len(graph_summary) != 2 * len(test):
        raise RuntimeError("Locked-test graph cache is incomplete.")

    run_signature_payload = {
        "test_manifest_sha256": sha256_file(test_manifest_path),
        "test_graph_signature": graph_signature,
        "gatv2_checkpoint_sha256": sha256_file(gat_checkpoint),
        "efficientnet_checkpoint_sha256": sha256_file(efficientnet_checkpoint),
        "frozen_fusion_sha256": sha256_file(frozen_path),
    }
    run_signature = hashlib.sha256(
        json.dumps(run_signature_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()

    print("Step 5/10: running frozen GATv2 test inference", flush=True)
    gat_prediction_path = output_dir / "gatv2_locked_test_predictions.csv"
    gat_metadata_path = output_dir / "gatv2_inference_metadata.json"
    reuse_gat = False
    if gat_prediction_path.is_file() and gat_metadata_path.is_file():
        metadata = json.loads(gat_metadata_path.read_text(encoding="utf-8"))
        saved = pd.read_csv(gat_prediction_path, dtype={"StudyId": str})
        reuse_gat = bool(
            metadata.get("run_signature") == run_signature
            and len(saved) == len(test)
            and saved["PairKey"].nunique() == len(test)
        )
    if reuse_gat:
        gat_predictions = saved
        print("  Reusing complete hash-matched GATv2 predictions.", flush=True)
    else:
        gat_model = source_pipeline.PairedGATv2(
            input_dimension=2050,
            hidden_dimension=256,
            graph_layers=3,
            fusion_dimension=256,
            heads=4,
            dropout=0.30,
        ).to(device)
        checkpoint = torch.load(gat_checkpoint, map_location=device, weights_only=False)
        gat_model.load_state_dict(checkpoint["model_state"], strict=True)
        gat_dataset = GraphCachePairDataset(test, test_graph_path)
        gat_loader = GraphDataLoader(
            gat_dataset,
            batch_size=int(args.gat_training_batch_size),
            shuffle=False,
            num_workers=0,
        )
        result = evaluate_gatv2_full(
            gat_model,
            gat_loader,
            device,
            float(step6_configuration["positive_weight"]),
        )
        gat_predictions = result["predictions"]
        atomic_csv(gat_predictions, gat_prediction_path)
        write_json(
            gat_metadata_path,
            {
                "run_signature": run_signature,
                "checkpoint_sha256": sha256_file(gat_checkpoint),
                "pairs": int(len(gat_predictions)),
                "optimizer_steps": 0,
            },
        )
        gat_dataset.close()
        del gat_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("Step 6/10: running frozen EfficientNetV2-S test inference", flush=True)
    efficientnet_prediction_path = output_dir / "efficientnet_locked_test_predictions.csv"
    efficientnet_metadata_path = output_dir / "efficientnet_inference_metadata.json"
    reuse_efficientnet = False
    if efficientnet_prediction_path.is_file() and efficientnet_metadata_path.is_file():
        metadata = json.loads(efficientnet_metadata_path.read_text(encoding="utf-8"))
        saved = pd.read_csv(efficientnet_prediction_path, dtype={"StudyId": str})
        reuse_efficientnet = bool(
            metadata.get("run_signature") == run_signature
            and len(saved) == len(test)
            and saved["PairKey"].nunique() == len(test)
        )
    if reuse_efficientnet:
        efficientnet_predictions = saved
        print("  Reusing complete hash-matched EfficientNet predictions.", flush=True)
    else:
        namespace = source_pipeline._build_embedded_efficientnet_namespace()
        efficientnet_model = namespace.DualViewEfficientNetV2S(
            weights=None,
            fusion_dimension=512,
            dropout=0.30,
        ).to(device)
        checkpoint = torch.load(
            efficientnet_checkpoint, map_location=device, weights_only=False
        )
        efficientnet_model.load_state_dict(checkpoint["model_state"], strict=True)
        efficientnet_dataset = EfficientNetSmokeDataset(test)
        efficientnet_loader = TorchDataLoader(
            efficientnet_dataset,
            batch_size=int(args.efficientnet_training_batch_size),
            shuffle=False,
            num_workers=int(args.efficientnet_num_workers),
            pin_memory=device.type == "cuda",
            persistent_workers=int(args.efficientnet_num_workers) > 0,
        )
        result = evaluate_efficientnet_full(
            efficientnet_model,
            efficientnet_loader,
            device,
            float(step6_configuration["positive_weight"]),
        )
        efficientnet_predictions = result["predictions"]
        atomic_csv(efficientnet_predictions, efficientnet_prediction_path)
        write_json(
            efficientnet_metadata_path,
            {
                "run_signature": run_signature,
                "checkpoint_sha256": sha256_file(efficientnet_checkpoint),
                "pairs": int(len(efficientnet_predictions)),
                "optimizer_steps": 0,
            },
        )
        del efficientnet_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("Step 7/10: applying frozen rank fusion, calibration, and thresholds", flush=True)
    keys = ["PairKey", "StudyId", "Laterality", "Target"]
    predictions = test[
        [
            "PairKey",
            "StudyId",
            "Laterality",
            "Target",
            "BreastBirads",
            "DensityName",
        ]
    ].merge(
        gat_predictions.rename(columns={"Probability": "GATv2Probability"})[
            keys + ["GATv2Probability"]
        ],
        on=keys,
        how="inner",
        validate="one_to_one",
    ).merge(
        efficientnet_predictions.rename(
            columns={"Probability": "EfficientNetProbability"}
        )[keys + ["EfficientNetProbability"]],
        on=keys,
        how="inner",
        validate="one_to_one",
    )
    predictions = predictions.sort_values("PairKey").reset_index(drop=True)
    if len(predictions) != len(test) or predictions["PairKey"].nunique() != len(test):
        raise RuntimeError("Frozen model test predictions are incomplete or misaligned.")
    gat_reference = np.asarray(frozen["gatv2_reference_sorted"], dtype=np.float64)
    efficientnet_reference = np.asarray(
        frozen["efficientnet_reference_sorted"], dtype=np.float64
    )
    predictions["GATv2ReferenceRank"] = empirical_reference_rank(
        predictions["GATv2Probability"].to_numpy(dtype=np.float64), gat_reference
    )
    predictions["EfficientNetReferenceRank"] = empirical_reference_rank(
        predictions["EfficientNetProbability"].to_numpy(dtype=np.float64),
        efficientnet_reference,
    )
    predictions["EqualRankFusionScore"] = 0.5 * (
        predictions["GATv2ReferenceRank"]
        + predictions["EfficientNetReferenceRank"]
    )
    predictions["AdaptiveRankFusionScore"] = (
        float(frozen["gatv2_weight"]) * predictions["GATv2ReferenceRank"]
        + float(frozen["efficientnet_weight"])
        * predictions["EfficientNetReferenceRank"]
    )
    if frozen["calibration_method"] == "platt":
        predictions["SelectedCalibratedProbability"] = apply_platt_to_rank_scores(
            predictions["AdaptiveRankFusionScore"].to_numpy(dtype=np.float64),
            {
                "coefficient": float(frozen["platt_coefficient"]),
                "intercept": float(frozen["platt_intercept"]),
            },
        )
    elif frozen["calibration_method"] == "identity":
        predictions["SelectedCalibratedProbability"] = predictions[
            "AdaptiveRankFusionScore"
        ]
    else:
        raise RuntimeError("Unknown frozen calibration method.")
    methods = [
        ("GATv2", "GATv2Probability", comparison_thresholds["GATv2"]),
        (
            "EfficientNetV2-S",
            "EfficientNetProbability",
            comparison_thresholds["EfficientNetV2-S"],
        ),
        (
            "Equal 50/50 rank fusion",
            "EqualRankFusionScore",
            comparison_thresholds["Equal 50/50 rank fusion"],
        ),
        (
            "Validation-selected calibrated model",
            "SelectedCalibratedProbability",
            comparison_thresholds["Validation-selected calibrated model"],
        ),
    ]
    for name, column, threshold in methods:
        safe = (
            name.lower()
            .replace("-", "_")
            .replace("/", "_")
            .replace(" ", "_")
        )
        predictions[f"{safe}_Prediction"] = (
            predictions[column].to_numpy(dtype=np.float64) >= threshold
        ).astype(int)
    atomic_csv(predictions, output_dir / "locked_test_predictions.csv")

    print("Step 8/10: computing final metrics and grouped bootstrap intervals", flush=True)
    targets = predictions["Target"].to_numpy(dtype=np.int64)
    metric_rows = []
    interval_frames = []
    for method_index, (name, column, threshold) in enumerate(methods):
        row = {
            "Method": name,
            "ScoreColumn": column,
            **probability_metrics(
                targets, predictions[column].to_numpy(dtype=np.float64)
            ),
            **threshold_metrics(
                targets,
                predictions[column].to_numpy(dtype=np.float64),
                threshold,
            ),
        }
        metric_rows.append(row)
        intervals = grouped_bootstrap_intervals(
            predictions,
            column,
            threshold,
            int(args.test_bootstrap_replicates),
            int(args.seed) + 1000 * (method_index + 1),
        )
        intervals.insert(0, "Method", name)
        interval_frames.append(intervals)
        print(
            f"  {name}: PR-AUC={row['pr_auc']:.4f}, "
            f"ROC-AUC={row['roc_auc']:.4f}, sensitivity={row['sensitivity']:.4f}",
            flush=True,
        )
    metrics_frame = pd.DataFrame(metric_rows)
    intervals_frame = pd.concat(interval_frames, ignore_index=True)
    atomic_csv(metrics_frame, output_dir / "locked_test_metrics.csv")
    atomic_csv(
        intervals_frame,
        output_dir / "locked_test_bootstrap_confidence_intervals.csv",
    )

    print("Step 9/10: saving final figure and integrity report", flush=True)
    save_step8_figure(output_dir, predictions, methods)
    prerequisites_unchanged = all(
        sha256_file(Path(path)) == digest
        for path, digest in prerequisite_hashes.items()
    )
    integrity = {
        "passed": bool(prerequisites_unchanged),
        "official_test_manifest_opened": True,
        "official_test_images_opened": True,
        "authorized_final_stage": True,
        "test_pairs": int(len(test)),
        "test_positives": int(targets.sum()),
        "unique_pair_keys": int(predictions["PairKey"].nunique()),
        "training_test_study_overlap": 0,
        "validation_test_study_overlap": 0,
        "test_graphs": int(len(graph_summary)),
        "test_graph_cache_complete": bool(len(graph_summary) == 2 * len(test)),
        "gatv2_predictions_complete": bool(len(gat_predictions) == len(test)),
        "efficientnet_predictions_complete": bool(
            len(efficientnet_predictions) == len(test)
        ),
        "all_prerequisite_artifacts_unchanged": bool(prerequisites_unchanged),
        "optimizer_steps": 0,
        "model_training_performed": False,
        "fusion_weight_tuning_after_test_access": False,
        "calibration_fitting_after_test_access": False,
        "threshold_tuning_after_test_access": False,
        "test_labels_used_only_for_final_metrics": True,
        "bootstrap_unit": "StudyId",
        "bootstrap_replicates": int(args.test_bootstrap_replicates),
    }
    if not integrity["passed"]:
        raise RuntimeError("A prerequisite artifact changed during final evaluation.")
    write_json(output_dir / "step8_integrity.json", integrity)

    print("Step 10/10: writing the final human-readable summary", flush=True)
    selected = metrics_frame.loc[
        metrics_frame["Method"].eq("Validation-selected calibrated model")
    ].iloc[0]
    lines = [
        "VINDR TRANSFER LEARNING - STEP 8 LOCKED OFFICIAL TEST",
        "=" * 66,
        f"Locked test pairs/positives: {len(test):,} / {int(targets.sum()):,}",
        "Test opened only after checkpoints, fusion, calibration, and thresholds were frozen: YES",
        "Training or parameter tuning after test access: NO",
        f"Bootstrap: {int(args.test_bootstrap_replicates):,} replicates, grouped by StudyId",
        "",
        metrics_frame[
            [
                "Method",
                "roc_auc",
                "pr_auc",
                "sensitivity",
                "specificity",
                "precision",
                "f1",
                "f2",
                "threshold",
            ]
        ].to_string(index=False, float_format=lambda value: f"{value:.4f}"),
        "",
        f"Selected model ROC-AUC/PR-AUC: {selected['roc_auc']:.4f} / {selected['pr_auc']:.4f}",
        f"Selected model sensitivity/specificity: {selected['sensitivity']:.4f} / {selected['specificity']:.4f}",
        "Target definition: BI-RADS 1-2 negative, BI-RADS 4-5 positive; BI-RADS 3 excluded.",
        "These results evaluate suspicious BI-RADS classification, not pathology-confirmed cancer.",
        "",
        "STEP 8 STATUS: PASSED",
    ]
    summary = "\n".join(lines) + "\n"
    (output_dir / "step8_summary.txt").write_text(summary, encoding="utf-8")
    print(summary, flush=True)
    print(f"Step 8 outputs: {output_dir}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Leakage-controlled VinDr transfer-learning stages."
    )
    parser.add_argument(
        "--stage",
        choices=[
            "split",
            "preprocess-smoke",
            "graph-cache",
            "efficientnet-smoke",
            "gatv2-smoke",
            "fine-tune",
            "fusion-calibration",
            "final-test",
        ],
        default="split",
        help="Transfer-learning stage to run.",
    )
    parser.add_argument(
        "--vindr-root",
        default=os.environ.get("VINDR_DATA_ROOT", str(PROJECT_ROOT / "vindr_data")),
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_ROOT / "step1_split"),
    )
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--initialization-mode",
        choices=["mamnet_transfer", "imagenet_only"],
        default="mamnet_transfer",
        help=(
            "Use the existing MAMNET-TR checkpoints (default) or train the "
            "VinDr-only control from ImageNet/random task-specific weights."
        ),
    )
    parser.add_argument(
        "--split-dir",
        default=str(DEFAULT_OUTPUT_ROOT / "step1_split"),
    )
    parser.add_argument(
        "--step2-output-dir",
        default=str(DEFAULT_OUTPUT_ROOT / "step2_preprocessing_smoke"),
    )
    parser.add_argument(
        "--step3-output-dir",
        default=str(DEFAULT_OUTPUT_ROOT / "step3_graph_cache"),
    )
    parser.add_argument(
        "--patch-batch-size",
        type=int,
        default=32,
        help="Frozen ResNet-50 patch batch size.",
    )
    parser.add_argument(
        "--step4-output-dir",
        default=str(DEFAULT_OUTPUT_ROOT / "step4_efficientnet_smoke"),
    )
    parser.add_argument(
        "--source-efficientnet-checkpoint",
        default=str(
            DEFAULT_CHECKPOINT_ROOT
            / "efficientnetv2s_mammo_experiments"
            / "without_augmentation"
            / "best_model.pt"
        ),
    )
    parser.add_argument("--smoke-batch-size", type=int, default=2)
    parser.add_argument("--smoke-training-pairs-per-group", type=int, default=4)
    parser.add_argument("--smoke-validation-pairs-per-group", type=int, default=2)
    parser.add_argument("--smoke-head-learning-rate", type=float, default=1e-4)
    parser.add_argument("--smoke-weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--step5-output-dir",
        default=str(DEFAULT_OUTPUT_ROOT / "step5_gatv2_smoke"),
    )
    parser.add_argument(
        "--source-gatv2-checkpoint",
        default=str(
            DEFAULT_CHECKPOINT_ROOT
            / "step8_two_way_holdout"
            / "checkpoints"
            / "gatv2_weighted_bce_mild_augmentation"
            / "best_model.pt"
        ),
    )
    parser.add_argument("--gat-smoke-batch-size", type=int, default=4)
    parser.add_argument("--gat-smoke-head-learning-rate", type=float, default=1e-4)
    parser.add_argument(
        "--step6-output-dir",
        default=str(DEFAULT_OUTPUT_ROOT / "step6_fine_tuning"),
    )
    parser.add_argument("--training-weight-decay", type=float, default=1e-4)
    parser.add_argument("--training-gradient-clip", type=float, default=5.0)
    parser.add_argument("--training-minimum-delta", type=float, default=1e-4)
    parser.add_argument("--training-scheduler-patience", type=int, default=2)
    parser.add_argument("--gat-training-batch-size", type=int, default=8)
    parser.add_argument("--gat-head-epochs", type=int, default=3)
    parser.add_argument("--gat-finetune-epochs", type=int, default=25)
    parser.add_argument("--gat-patience", type=int, default=6)
    parser.add_argument("--gat-head-learning-rate", type=float, default=1e-4)
    parser.add_argument("--gat-finetune-head-learning-rate", type=float, default=5e-5)
    parser.add_argument("--gat-encoder-learning-rate", type=float, default=1e-5)
    parser.add_argument("--efficientnet-training-batch-size", type=int, default=2)
    parser.add_argument("--efficientnet-num-workers", type=int, default=2)
    parser.add_argument("--efficientnet-head-epochs", type=int, default=3)
    parser.add_argument("--efficientnet-finetune-epochs", type=int, default=20)
    parser.add_argument("--efficientnet-patience", type=int, default=5)
    parser.add_argument("--efficientnet-head-learning-rate", type=float, default=1e-4)
    parser.add_argument(
        "--efficientnet-finetune-head-learning-rate", type=float, default=5e-5
    )
    parser.add_argument("--efficientnet-backbone-learning-rate", type=float, default=1e-5)
    parser.add_argument(
        "--step7-output-dir",
        default=str(DEFAULT_OUTPUT_ROOT / "step7_fusion_calibration"),
    )
    parser.add_argument("--fusion-weight-steps", type=int, default=101)
    parser.add_argument("--fusion-crossfit-folds", type=int, default=5)
    parser.add_argument(
        "--step8-output-dir",
        default=str(DEFAULT_OUTPUT_ROOT / "step8_locked_test"),
    )
    parser.add_argument("--test-bootstrap-replicates", type=int, default=2000)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.stage == "split":
        run_step1(args)
    elif args.stage == "preprocess-smoke":
        run_step2(args)
    elif args.stage == "graph-cache":
        if args.patch_batch_size < 1:
            raise ValueError("--patch-batch-size must be positive.")
        run_step3(args)
    elif args.stage == "efficientnet-smoke":
        if args.smoke_batch_size < 1:
            raise ValueError("--smoke-batch-size must be positive.")
        if args.smoke_training_pairs_per_group < 1:
            raise ValueError("--smoke-training-pairs-per-group must be positive.")
        if args.smoke_validation_pairs_per_group < 1:
            raise ValueError("--smoke-validation-pairs-per-group must be positive.")
        run_step4(args)
    elif args.stage == "gatv2-smoke":
        if args.gat_smoke_batch_size < 1:
            raise ValueError("--gat-smoke-batch-size must be positive.")
        if args.smoke_training_pairs_per_group < 1:
            raise ValueError("--smoke-training-pairs-per-group must be positive.")
        if args.smoke_validation_pairs_per_group < 1:
            raise ValueError("--smoke-validation-pairs-per-group must be positive.")
        run_step5(args)
    elif args.stage == "fine-tune":
        positive_integer_names = (
            "gat_training_batch_size",
            "gat_head_epochs",
            "gat_finetune_epochs",
            "gat_patience",
            "efficientnet_training_batch_size",
            "efficientnet_head_epochs",
            "efficientnet_finetune_epochs",
            "efficientnet_patience",
            "training_scheduler_patience",
        )
        for name in positive_integer_names:
            if int(getattr(args, name)) < 1:
                raise ValueError(f"--{name.replace('_', '-')} must be positive.")
        if args.efficientnet_num_workers < 0:
            raise ValueError("--efficientnet-num-workers cannot be negative.")
        run_step6(args)
    elif args.stage == "fusion-calibration":
        if args.fusion_weight_steps < 2:
            raise ValueError("--fusion-weight-steps must be at least 2.")
        if args.fusion_crossfit_folds < 2:
            raise ValueError("--fusion-crossfit-folds must be at least 2.")
        run_step7(args)
    elif args.stage == "final-test":
        if args.patch_batch_size < 1:
            raise ValueError("--patch-batch-size must be positive.")
        if args.test_bootstrap_replicates < 100:
            raise ValueError("--test-bootstrap-replicates must be at least 100.")
        if args.efficientnet_training_batch_size < 1:
            raise ValueError("--efficientnet-training-batch-size must be positive.")
        if args.efficientnet_num_workers < 0:
            raise ValueError("--efficientnet-num-workers cannot be negative.")
        run_step8(args)


if __name__ == "__main__":
    main()
