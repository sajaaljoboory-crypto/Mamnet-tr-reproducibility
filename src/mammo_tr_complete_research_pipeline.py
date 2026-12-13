"""PRIMARY PROJECT SOURCE: complete Mammo-TR workflow in one Python file.

The core Steps 1-9.3 plus the final Step 11 and Step 12.1 workflows cover the
dataset audit, representative CLAHE evaluation,
a leakage-safe hold-out split, orientation and patch checks, frozen ResNet-50
feature extraction, spatial graph construction, paired GraphSAGE/GATv2
validation, single-run training, internal evaluation, GIN, GraphGPS, and
Graphormer architecture experiments, final five-fold GATv2/EfficientNetV2-S
ensemble evaluation, probability calibration, adaptive fusion-weight and
threshold diagnostics, and result reporting.  The EfficientNetV2-S, Step 11,
and Step 12.1 implementations are embedded below, so this file has no project-
source dependency on separate Python scripts.

This is the primary coding file for all approved future development. Keep this
file synchronized whenever the experimental workflow is changed.

Safety decisions for the primary workflow:
  * Original PNG files are never overwritten.
  * BI-RADS 0 is excluded from the modeling cohort.
  * StudyId grouping is preserved in both the 80/20 experiments and the final
    five-fold four-training-fold/one-shared-validation-test evaluation.
  * Full preprocessed mammograms and individual patch images are not saved.
  * Each stage can be run independently from the command line.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from skimage.metrics import structural_similarity
from sklearn.model_selection import GroupShuffleSplit


# =============================================================================
# GLOBAL CONFIGURATION (future steps will remain in this same Python file)
# =============================================================================
SCRIPT_ROOT = Path(__file__).resolve().parent
# The overrides make it possible to smoke-test this script from a separate,
# writable worktree while reading the retained dataset in place.
ROOT = Path(os.environ.get("MAMMO_DATA_ROOT", SCRIPT_ROOT)).resolve()
CSV_PATH = ROOT / "Mammo_tr.csv"
IMAGE_ROOT = ROOT / "Mammo_tr_images"
STEP1_DIR = ROOT / "results" / "step1_dataset_audit"
STEP2_DIR = ROOT / "results" / "step2_clahe_evaluation"
STEP3_DIR = ROOT / "results" / "step3_holdout_split"
STEP4_DIR = ROOT / "results" / "step4_combined_preprocessing"
STEP5_DIR = Path(
    os.environ.get(
        "MAMMO_STEP5_DIR",
        str(ROOT / "results" / "step5_feature_extraction"),
    )
).resolve()

# Step 2 compares these settings only on representative eligible images.
# No setting is applied to the complete cohort at this stage.
CLAHE_TILE_GRID = (8, 16)
CLAHE_CLIP_LIMITS = (1.0, 1.5, 2.0)

RANDOM_SEED = 42
HOLDOUT_TRAIN_FRACTION = 0.60
HOLDOUT_VALIDATION_FRACTION = 0.20
HOLDOUT_TEST_FRACTION = 0.20
# These fixed split seeds were selected using cohort size and class counts only,
# before model training: 2,238/745/745 pairs and 57/19/19 positives.
HOLDOUT_TRAIN_SPLIT_SEED = 126
HOLDOUT_VALIDATION_TEST_SPLIT_SEED = 70

APPROVED_CLAHE_CLIP_LIMIT = 1.0
PATCH_SIZE = 224
PATCH_STRIDE = 224
MIN_NONZERO_PATCH_PERCENT = 1.0
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]

STEP5_EXTRACTOR = "resnet50"
STEP5_WEIGHTS = "IMAGENET1K_V2"
STEP5_FEATURE_DIM = 2048
STEP5_DEFAULT_BATCH_SIZE = 32
STEP5_DEFAULT_FEATURE_DTYPE = "float16"

REQUIRED_COLUMNS = [
    "StudyId",
    "ImageId",
    "Width",
    "Height",
    "Laterality",
    "ViewPosition",
    "BreastBirads",
    "DensityName",
    "FindingCategories",
]

# Supervisor-approved cohort rule. BI-RADS 0 remains in the audit but is excluded
# from every future training/validation/test cohort.
EXCLUDED_BIRADS = {"BI-RADS 0"}
TARGET_MAP = {
    "BI-RADS 1": 0,
    "BI-RADS 2": 0,
    "BI-RADS 4": 1,
    "BI-RADS 5": 1,
}
TARGET_NAME = {
    0: "BI-RADS 1-2 (negative/benign assessment)",
    1: "BI-RADS 4-5 (suspicious assessment)",
}


def image_path(study_id: str, image_id: str) -> Path:
    """Return the expected source path without modifying the image."""
    return IMAGE_ROOT / str(study_id) / str(image_id)


def save_series_table(series: pd.Series, name: str, index_name: str) -> None:
    table = series.rename("count").rename_axis(index_name).reset_index()
    table["percentage"] = 100.0 * table["count"] / table["count"].sum()
    table.to_csv(STEP1_DIR / name, index=False, encoding="utf-8-sig")


def make_breast_pair_table(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Create one row per (StudyId, Laterality), containing its CC and MLO image."""
    rows: list[dict] = []
    bad_view_count = 0
    inconsistent_birads = 0
    inconsistent_density = 0
    inconsistent_findings = 0

    for (study_id, laterality), group in df.groupby(
        ["StudyId", "Laterality"], sort=False
    ):
        cc = group.loc[group["ViewPosition"] == "CC"]
        mlo = group.loc[group["ViewPosition"] == "MLO"]
        valid_pair = len(group) == 2 and len(cc) == 1 and len(mlo) == 1
        if not valid_pair:
            bad_view_count += 1
            continue

        if group["BreastBirads"].nunique() != 1:
            inconsistent_birads += 1
        if group["DensityName"].nunique() != 1:
            inconsistent_density += 1
        if group["FindingCategories"].nunique() != 1:
            inconsistent_findings += 1

        first = group.iloc[0]
        rows.append(
            {
                "StudyId": study_id,
                "Laterality": laterality,
                "BreastBirads": first["BreastBirads"],
                "DensityName": first["DensityName"],
                "FindingCategories": first["FindingCategories"],
                "CC_ImageId": cc.iloc[0]["ImageId"],
                "MLO_ImageId": mlo.iloc[0]["ImageId"],
                "CC_Width": int(cc.iloc[0]["Width"]),
                "CC_Height": int(cc.iloc[0]["Height"]),
                "MLO_Width": int(mlo.iloc[0]["Width"]),
                "MLO_Height": int(mlo.iloc[0]["Height"]),
            }
        )

    integrity = {
        "groups_without_exactly_one_CC_and_one_MLO": bad_view_count,
        "pairs_with_inconsistent_birads": inconsistent_birads,
        "pairs_with_inconsistent_density": inconsistent_density,
        "pairs_with_inconsistent_findings": inconsistent_findings,
    }
    return pd.DataFrame(rows), integrity


def select_representative_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    """Select one deterministic raw CC/MLO pair for every available BI-RADS class."""
    selected = []
    for birads in sorted(pairs["BreastBirads"].unique()):
        candidates = pairs.loc[pairs["BreastBirads"] == birads].sort_values(
            ["DensityName", "StudyId", "Laterality"]
        )
        # Choose the middle item rather than always taking the first folder.
        selected.append(candidates.iloc[len(candidates) // 2])
    return pd.DataFrame(selected).reset_index(drop=True)


def inspect_raw_image(path: Path, csv_width: int, csv_height: int) -> tuple[np.ndarray, dict]:
    """Read pixels without modifying them and return raw descriptive statistics."""
    with Image.open(path) as image:
        array = np.asarray(image.convert("L"))

    h, w = array.shape
    edge = max(1, w // 10)
    left_edge_mean = float(array[:, :edge].mean())
    right_edge_mean = float(array[:, -edge:].mean())
    stats = {
        "Path": str(path.relative_to(ROOT)),
        "Mode_used_for_audit": "L",
        "ActualWidth": w,
        "ActualHeight": h,
        "CSVWidth": int(csv_width),
        "CSVHeight": int(csv_height),
        "DimensionsMatchCSV": bool(w == csv_width and h == csv_height),
        "PixelMin": int(array.min()),
        "PixelMax": int(array.max()),
        "PixelMean": float(array.mean()),
        "PixelStd": float(array.std()),
        "ZeroPixelPercentage": float(100.0 * np.mean(array == 0)),
        "Pixel255Percentage": float(100.0 * np.mean(array == 255)),
        "LeftEdgeMean": left_edge_mean,
        "RightEdgeMean": right_edge_mean,
        "BrighterHorizontalEdge": "left" if left_edge_mean >= right_edge_mean else "right",
    }
    return array, stats


def create_raw_contact_sheet(selected: pd.DataFrame) -> pd.DataFrame:
    """Display untouched source pixels; matplotlib only downsamples for visualization."""
    fig, axes = plt.subplots(
        nrows=len(selected), ncols=2, figsize=(9, 4.8 * len(selected)), squeeze=False
    )
    pixel_rows = []

    for row_idx, row in selected.iterrows():
        for col_idx, view in enumerate(("CC", "MLO")):
            path = image_path(row["StudyId"], row[f"{view}_ImageId"])
            array, stats = inspect_raw_image(
                path, int(row[f"{view}_Width"]), int(row[f"{view}_Height"])
            )
            stats.update(
                {
                    "StudyId": row["StudyId"],
                    "Laterality": row["Laterality"],
                    "ViewPosition": view,
                    "BreastBirads": row["BreastBirads"],
                    "DensityName": row["DensityName"],
                    "FindingCategories": row["FindingCategories"],
                }
            )
            pixel_rows.append(stats)

            ax = axes[row_idx, col_idx]
            ax.imshow(array, cmap="gray", vmin=0, vmax=255)
            ax.set_title(
                f"{row['BreastBirads']} | {row['DensityName']} | "
                f"{row['Laterality']} {view}\n{array.shape[1]} x {array.shape[0]} | "
                f"zero pixels {stats['ZeroPixelPercentage']:.1f}%",
                fontsize=10,
            )
            ax.axis("off")

    fig.suptitle(
        "Step 1: Representative ORIGINAL images (no preprocessing)", fontsize=15, y=0.998
    )
    fig.tight_layout()
    fig.savefig(STEP1_DIR / "raw_representative_contact_sheet.png", dpi=160)
    plt.close(fig)
    return pd.DataFrame(pixel_rows)


def create_distribution_figure(df: pd.DataFrame, pairs: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    pairs["BreastBirads"].value_counts().sort_index().plot.bar(
        ax=axes[0, 0], color="#4C78A8"
    )
    axes[0, 0].set_title("Breast-level BI-RADS distribution")
    axes[0, 0].set_xlabel("")
    axes[0, 0].set_ylabel("CC-MLO breast pairs")

    pairs["DensityName"].value_counts().sort_index().plot.bar(
        ax=axes[0, 1], color="#72B7B2"
    )
    axes[0, 1].set_title("Breast-density distribution")
    axes[0, 1].set_xlabel("")
    axes[0, 1].set_ylabel("CC-MLO breast pairs")

    axes[1, 0].hist(df["Width"], bins=40, alpha=0.75, label="Width")
    axes[1, 0].hist(df["Height"], bins=40, alpha=0.65, label="Height")
    axes[1, 0].set_title("Image dimensions from CSV")
    axes[1, 0].set_xlabel("Pixels")
    axes[1, 0].set_ylabel("Images")
    axes[1, 0].legend()

    cohort_counts = pd.Series(
        {
            "Excluded BI-RADS 0": int(pairs["BreastBirads"].isin(EXCLUDED_BIRADS).sum()),
            "Target 0: BI-RADS 1-2": int(pairs["BreastBirads"].isin(["BI-RADS 1", "BI-RADS 2"]).sum()),
            "Target 1: BI-RADS 4-5": int(pairs["BreastBirads"].isin(["BI-RADS 4", "BI-RADS 5"]).sum()),
        }
    )
    cohort_counts.plot.bar(ax=axes[1, 1], color=["#BAB0AC", "#59A14F", "#E15759"])
    axes[1, 1].set_title("Supervisor-approved modeling cohort rule")
    axes[1, 1].set_xlabel("")
    axes[1, 1].set_ylabel("CC-MLO breast pairs")
    axes[1, 1].tick_params(axis="x", rotation=18)

    fig.tight_layout()
    fig.savefig(STEP1_DIR / "dataset_distributions.png", dpi=160)
    plt.close(fig)


def run_step1_dataset_audit() -> None:
    print("=" * 78)
    print("STEP 1 - READ-ONLY DATASET AUDIT")
    print("No image preprocessing or training is being performed.")
    print("=" * 78)

    if not CSV_PATH.is_file():
        raise FileNotFoundError(f"CSV not found: {CSV_PATH}")
    if not IMAGE_ROOT.is_dir():
        raise FileNotFoundError(f"Image directory not found: {IMAGE_ROOT}")
    STEP1_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CSV_PATH, dtype={"StudyId": str, "ImageId": str})
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required CSV columns: {missing_columns}")
    df["Width"] = pd.to_numeric(df["Width"], errors="raise").astype(int)
    df["Height"] = pd.to_numeric(df["Height"], errors="raise").astype(int)

    missing_values = df[REQUIRED_COLUMNS].isna().sum().rename("missing_count")
    missing_values.to_csv(STEP1_DIR / "missing_values.csv", encoding="utf-8-sig")

    source_pngs = list(IMAGE_ROOT.rglob("*.png"))
    expected_relpaths = {
        (str(row.StudyId).casefold(), str(row.ImageId).casefold())
        for row in df[["StudyId", "ImageId"]].itertuples(index=False)
    }
    actual_relpaths = {
        (path.parent.name.casefold(), path.name.casefold()) for path in source_pngs
    }
    missing_png_keys = sorted(expected_relpaths - actual_relpaths)
    unlisted_png_keys = sorted(actual_relpaths - expected_relpaths)
    pd.DataFrame(missing_png_keys, columns=["StudyId", "ImageId"]).to_csv(
        STEP1_DIR / "csv_rows_missing_png.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(unlisted_png_keys, columns=["StudyId", "ImageId"]).to_csv(
        STEP1_DIR / "png_files_not_listed_in_csv.csv", index=False, encoding="utf-8-sig"
    )

    pairs, pair_integrity = make_breast_pair_table(df)
    if pairs.empty:
        raise RuntimeError("No valid CC-MLO breast pairs were found.")

    pairs["Target"] = pairs["BreastBirads"].map(TARGET_MAP)
    pairs["CohortStatus"] = np.where(
        pairs["BreastBirads"].isin(EXCLUDED_BIRADS),
        "EXCLUDED_BIRADS_0",
        np.where(pairs["Target"].notna(), "ELIGIBLE", "UNMAPPED_LABEL"),
    )
    eligible = pairs.loc[pairs["CohortStatus"] == "ELIGIBLE"].copy()
    eligible["Target"] = eligible["Target"].astype(int)

    # Audit tables: these contain metadata/path references, never altered images.
    pairs.to_csv(STEP1_DIR / "all_breast_pairs_audit.csv", index=False, encoding="utf-8-sig")
    eligible.to_csv(
        STEP1_DIR / "birads0_excluded_modeling_cohort.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.crosstab(pairs["BreastBirads"], pairs["DensityName"]).to_csv(
        STEP1_DIR / "birads_by_density_breast_level.csv", encoding="utf-8-sig"
    )
    pd.crosstab(pairs["BreastBirads"], pairs["Laterality"]).to_csv(
        STEP1_DIR / "birads_by_laterality_breast_level.csv", encoding="utf-8-sig"
    )
    pd.crosstab(eligible["Target"], eligible["DensityName"]).to_csv(
        STEP1_DIR / "eligible_target_by_density.csv", encoding="utf-8-sig"
    )
    pd.crosstab(eligible["Target"], eligible["Laterality"]).to_csv(
        STEP1_DIR / "eligible_target_by_laterality.csv", encoding="utf-8-sig"
    )
    save_series_table(
        pairs["BreastBirads"].value_counts().sort_index(),
        "breast_level_birads_distribution.csv",
        "BreastBirads",
    )
    save_series_table(
        pairs["DensityName"].value_counts().sort_index(),
        "breast_level_density_distribution.csv",
        "DensityName",
    )
    save_series_table(
        df["ViewPosition"].value_counts().sort_index(),
        "image_level_view_distribution.csv",
        "ViewPosition",
    )
    save_series_table(
        df["Laterality"].value_counts().sort_index(),
        "image_level_laterality_distribution.csv",
        "Laterality",
    )

    finding_counter: Counter[str] = Counter()
    for value in pairs["FindingCategories"].astype(str):
        finding_counter.update(part.strip() for part in value.split(",") if part.strip())
    findings = pd.DataFrame(
        finding_counter.most_common(), columns=["FindingCategory", "breast_pair_count"]
    )
    findings["percentage_of_pairs"] = 100.0 * findings["breast_pair_count"] / len(pairs)
    findings.to_csv(
        STEP1_DIR / "breast_level_individual_finding_distribution.csv",
        index=False,
        encoding="utf-8-sig",
    )

    dimensions = df[["Width", "Height"]].describe(percentiles=[0.25, 0.5, 0.75]).T
    dimensions["aspect_ratio_mean"] = [
        float((df["Width"] / df["Height"]).mean()),
        float((df["Height"] / df["Width"]).mean()),
    ]
    dimensions.to_csv(STEP1_DIR / "dimension_statistics.csv", encoding="utf-8-sig")

    selected = select_representative_pairs(pairs)
    selected.to_csv(
        STEP1_DIR / "representative_pairs.csv", index=False, encoding="utf-8-sig"
    )
    raw_pixel_stats = create_raw_contact_sheet(selected)
    raw_pixel_stats.to_csv(
        STEP1_DIR / "representative_raw_pixel_statistics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    create_distribution_figure(df, pairs)

    target_counts = eligible["Target"].value_counts().sort_index()
    positive_count = int(target_counts.get(1, 0))
    breasts_per_study = pairs.groupby("StudyId").size().value_counts()
    summary = {
        "step": 1,
        "audit_is_read_only": True,
        "preprocessing_applied": False,
        "csv_rows_images": int(len(df)),
        "csv_columns": list(df.columns),
        "unique_study_ids": int(df["StudyId"].nunique()),
        "unique_csv_image_ids": int(df["ImageId"].nunique()),
        "png_files_on_disk": int(len(source_pngs)),
        "csv_records_without_png": int(len(missing_png_keys)),
        "png_files_not_listed_in_csv": int(len(unlisted_png_keys)),
        "duplicate_csv_image_ids": int(df["ImageId"].duplicated().sum()),
        "total_missing_metadata_values": int(missing_values.sum()),
        "breast_level_cc_mlo_pairs": int(len(pairs)),
        "studies_with_one_breast_pair": int(breasts_per_study.get(1, 0)),
        "studies_with_two_breast_pairs": int(breasts_per_study.get(2, 0)),
        **pair_integrity,
        "birads0_pairs_excluded": int(pairs["BreastBirads"].isin(EXCLUDED_BIRADS).sum()),
        "eligible_breast_pairs_after_birads0_exclusion": int(len(eligible)),
        "target0_birads1_2_pairs": int(target_counts.get(0, 0)),
        "target1_birads4_5_pairs": positive_count,
        "positive_prevalence_percent_in_eligible_cohort": float(
            100.0 * positive_count / len(eligible)
        ),
        "birads_is_radiological_assessment_not_pathology_in_this_csv": True,
        "output_directory": str(STEP1_DIR),
    }
    with (STEP1_DIR / "dataset_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    summary_lines = [
        "STEP 1 DATASET AUDIT SUMMARY",
        "============================",
        "Original images modified: NO",
        "Preprocessing applied: NO",
        f"CSV image records: {summary['csv_rows_images']:,}",
        f"PNG files on disk: {summary['png_files_on_disk']:,}",
        f"Unique StudyId values: {summary['unique_study_ids']:,}",
        f"Complete breast-level CC-MLO pairs: {summary['breast_level_cc_mlo_pairs']:,}",
        f"Studies with one breast represented: {summary['studies_with_one_breast_pair']:,}",
        f"Studies with both breasts represented: {summary['studies_with_two_breast_pairs']:,}",
        f"Missing metadata values: {summary['total_missing_metadata_values']:,}",
        f"CSV records without PNG: {summary['csv_records_without_png']:,}",
        f"PNGs not listed in CSV: {summary['png_files_not_listed_in_csv']:,}",
        "",
        "SUPERVISOR-APPROVED COHORT",
        f"BI-RADS 0 pairs excluded: {summary['birads0_pairs_excluded']:,}",
        f"Eligible pairs: {summary['eligible_breast_pairs_after_birads0_exclusion']:,}",
        f"Target 0, BI-RADS 1-2: {summary['target0_birads1_2_pairs']:,}",
        f"Target 1, BI-RADS 4-5: {summary['target1_birads4_5_pairs']:,}",
        f"Target-1 prevalence: {summary['positive_prevalence_percent_in_eligible_cohort']:.2f}%",
        "",
        "IMPORTANT: The CSV contains BI-RADS assessments but no pathology column.",
        "BI-RADS 4-5 is therefore named suspicious assessment, not proven malignancy.",
    ]
    summary_text = "\n".join(summary_lines)
    (STEP1_DIR / "dataset_summary.txt").write_text(summary_text, encoding="utf-8")
    print(summary_text)
    print(f"\nAll Step 1 outputs saved in:\n{STEP1_DIR}")


# =============================================================================
# STEP 2 - REPRESENTATIVE CLAHE SAFETY EVALUATION (NOT FULL-DATA PROCESSING)
# =============================================================================
def apply_clahe_preserving_original_zeros(
    original: np.ndarray, clip_limit: float
) -> np.ndarray:
    """Apply CLAHE to uint8 pixels and keep pre-existing zero background at zero."""
    if original.dtype != np.uint8 or original.ndim != 2:
        raise ValueError("CLAHE expects a two-dimensional uint8 grayscale image.")
    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit), tileGridSize=CLAHE_TILE_GRID
    )
    enhanced = clahe.apply(original)
    enhanced[original == 0] = 0
    return enhanced


def masked_entropy(image: np.ndarray, mask: np.ndarray) -> float:
    """Shannon entropy measured only over originally nonzero source pixels."""
    counts = np.bincount(image[mask].ravel(), minlength=256).astype(np.float64)
    probabilities = counts[counts > 0] / counts.sum()
    return float(-(probabilities * np.log2(probabilities)).sum())


def calculate_clahe_statistics(
    original: np.ndarray, processed: np.ndarray
) -> dict[str, float | bool]:
    """Descriptive QC metrics; these do not replace downstream validation metrics."""
    tissue_proxy = original > 0  # Measurement only; not a segmentation operation.
    values = processed[tissue_proxy]
    original_values = original[tissue_proxy]
    laplacian = cv2.Laplacian(processed, cv2.CV_64F)
    return {
        "Mean_nonzero_source_region": float(values.mean()),
        "Std_nonzero_source_region": float(values.std()),
        "Entropy_nonzero_source_region": masked_entropy(processed, tissue_proxy),
        "Laplacian_variance_nonzero_source_region": float(
            laplacian[tissue_proxy].var()
        ),
        "Zero_pixel_percentage": float(100.0 * np.mean(processed == 0)),
        "Pixel255_percentage_nonzero_source_region": float(
            100.0 * np.mean(values == 255)
        ),
        "Mean_absolute_change_nonzero_source_region": float(
            np.mean(np.abs(values.astype(np.float32) - original_values.astype(np.float32)))
        ),
        "SSIM_vs_original": float(
            structural_similarity(original, processed, data_range=255)
        ),
        "Original_zero_pixels_preserved": bool(
            np.all(processed[original == 0] == 0)
        ),
    }


def select_step2_eligible_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    """Select one deterministic pair per eligible BI-RADS class (0 is excluded)."""
    eligible = pairs.loc[pairs["BreastBirads"].isin(TARGET_MAP)].copy()
    selected = []
    for birads in sorted(eligible["BreastBirads"].unique()):
        candidates = eligible.loc[eligible["BreastBirads"] == birads].sort_values(
            ["DensityName", "StudyId", "Laterality"]
        )
        selected.append(candidates.iloc[len(candidates) // 2])
    return pd.DataFrame(selected).reset_index(drop=True)


def save_combined_clahe_comparison(
    selected: pd.DataFrame, image_cache: dict
) -> None:
    """Save CC and MLO comparisons together in one figure to avoid file clutter."""
    settings = ["Original"] + [f"CLAHE {value:.1f}" for value in CLAHE_CLIP_LIMITS]
    display_rows = [
        (row, view)
        for _, row in selected.iterrows()
        for view in ("CC", "MLO")
    ]
    fig, axes = plt.subplots(
        len(display_rows),
        len(settings),
        figsize=(14, 4.2 * len(display_rows)),
        squeeze=False,
    )

    for row_idx, (row, view) in enumerate(display_rows):
        key = (row["StudyId"], row["Laterality"], view)
        variants = image_cache[key]
        for col_idx, setting in enumerate(settings):
            ax = axes[row_idx, col_idx]
            ax.imshow(variants[setting], cmap="gray", vmin=0, vmax=255)
            if row_idx == 0:
                ax.set_title(setting, fontsize=12)
            if col_idx == 0:
                ax.text(
                    -0.08,
                    0.5,
                    f"{row['BreastBirads']}\n{row['DensityName']}\nLaterality {row['Laterality']}\nView {view}",
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=10,
                    fontweight="bold",
                )
            ax.text(
                0.04,
                0.96,
                view,
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=11,
                fontweight="bold",
                color="white",
                bbox={"facecolor": "#1769aa", "edgecolor": "white", "alpha": 0.9},
            )
            ax.axis("off")

    fig.suptitle(
        "Step 2: ORIGINAL versus CLAHE - paired CC and MLO views\n"
        f"Grid {CLAHE_TILE_GRID}; no resize, mask, clipping, or orientation change",
        fontsize=15,
        y=0.998,
    )
    fig.tight_layout()
    fig.savefig(STEP2_DIR / "clahe_comparison_labeled_CC_MLO.png", dpi=170)
    plt.close(fig)

    # These were generated by the earlier two-file layout and are now superseded.
    for old_name in (
        "clahe_comparison_CC.png",
        "clahe_comparison_MLO.png",
        "clahe_comparison_CC_and_MLO.png",
    ):
        old_path = STEP2_DIR / old_name
        if old_path.exists():
            old_path.unlink()


def save_clahe_histograms(histograms: dict[str, np.ndarray]) -> None:
    fig, ax = plt.subplots(figsize=(12, 7))
    colors = {
        "Original": "black",
        "CLAHE 1.0": "#4C78A8",
        "CLAHE 1.5": "#F58518",
        "CLAHE 2.0": "#E45756",
    }
    x = np.arange(256)
    for setting, counts in histograms.items():
        density = counts / max(1.0, counts.sum())
        ax.plot(x, density, label=setting, color=colors[setting], linewidth=1.7)
    ax.set_title("Aggregate intensity distributions over originally nonzero pixels")
    ax.set_xlabel("8-bit intensity")
    ax.set_ylabel("Proportion")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(STEP2_DIR / "intensity_histograms.png", dpi=170)
    plt.close(fig)


def run_step2_clahe_evaluation() -> None:
    print("\n" + "=" * 78)
    print("STEP 2 - REPRESENTATIVE CLAHE SAFETY EVALUATION")
    print("BI-RADS 0 excluded; complete dataset processing is NOT being performed.")
    print("=" * 78)
    STEP2_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CSV_PATH, dtype={"StudyId": str, "ImageId": str})
    df["Width"] = pd.to_numeric(df["Width"], errors="raise").astype(int)
    df["Height"] = pd.to_numeric(df["Height"], errors="raise").astype(int)
    pairs, _ = make_breast_pair_table(df)
    selected = select_step2_eligible_pairs(pairs)
    selected.to_csv(
        STEP2_DIR / "selected_eligible_pairs.csv", index=False, encoding="utf-8-sig"
    )

    settings = ["Original"] + [f"CLAHE {value:.1f}" for value in CLAHE_CLIP_LIMITS]
    histograms = {setting: np.zeros(256, dtype=np.int64) for setting in settings}
    image_cache: dict[tuple, dict[str, np.ndarray]] = {}
    statistic_rows = []

    for _, row in selected.iterrows():
        for view in ("CC", "MLO"):
            path = image_path(row["StudyId"], row[f"{view}_ImageId"])
            with Image.open(path) as pil_image:
                original = np.asarray(pil_image.convert("L"), dtype=np.uint8)

            variants = {"Original": original}
            for clip_limit in CLAHE_CLIP_LIMITS:
                variants[f"CLAHE {clip_limit:.1f}"] = (
                    apply_clahe_preserving_original_zeros(original, clip_limit)
                )
            image_cache[(row["StudyId"], row["Laterality"], view)] = variants

            original_nonzero = original > 0
            for setting, processed in variants.items():
                stats = calculate_clahe_statistics(original, processed)
                stats.update(
                    {
                        "StudyId": row["StudyId"],
                        "Laterality": row["Laterality"],
                        "ViewPosition": view,
                        "BreastBirads": row["BreastBirads"],
                        "DensityName": row["DensityName"],
                        "Setting": setting,
                        "ClipLimit": 0.0
                        if setting == "Original"
                        else float(setting.split()[-1]),
                        "TileGrid": str(CLAHE_TILE_GRID),
                    }
                )
                statistic_rows.append(stats)
                histograms[setting] += np.bincount(
                    processed[original_nonzero].ravel(), minlength=256
                )

    statistics = pd.DataFrame(statistic_rows)
    statistics.to_csv(STEP2_DIR / "clahe_statistics.csv", index=False, encoding="utf-8-sig")
    numeric_columns = [
        "Mean_nonzero_source_region",
        "Std_nonzero_source_region",
        "Entropy_nonzero_source_region",
        "Laplacian_variance_nonzero_source_region",
        "Zero_pixel_percentage",
        "Pixel255_percentage_nonzero_source_region",
        "Mean_absolute_change_nonzero_source_region",
        "SSIM_vs_original",
    ]
    aggregate = statistics.groupby("Setting")[numeric_columns].mean().reindex(settings)
    aggregate.to_csv(
        STEP2_DIR / "clahe_aggregate_statistics.csv", encoding="utf-8-sig"
    )

    save_combined_clahe_comparison(selected, image_cache)
    save_clahe_histograms(histograms)

    all_zeros_preserved = bool(statistics["Original_zero_pixels_preserved"].all())
    summary_lines = [
        "STEP 2 CLAHE SAFETY EVALUATION",
        "===============================",
        f"Eligible representative breast pairs: {len(selected)}",
        f"Representative images: {2 * len(selected)}",
        "Included BI-RADS: " + ", ".join(sorted(selected["BreastBirads"].unique())),
        "BI-RADS 0 included: NO",
        f"CLAHE tile grid: {CLAHE_TILE_GRID}",
        "CLAHE clip limits: " + ", ".join(map(str, CLAHE_CLIP_LIMITS)),
        f"Originally zero pixels preserved in every comparison: {all_zeros_preserved}",
        "Original PNG files modified: NO",
        "Full eligible dataset processed: NO",
        "Resizing/padding/stretching: NO",
        "Foreground segmentation/percentile clipping: NO",
        "",
        "Aggregate descriptive statistics:",
        aggregate.round(4).to_string(),
        "",
        "These image statistics cannot determine clinical/model superiority alone.",
        "The visual comparison is used for safety; final benefit requires validation",
        "against a no-CLAHE baseline without using the test set.",
    ]
    summary_text = "\n".join(summary_lines)
    (STEP2_DIR / "step2_summary.txt").write_text(summary_text, encoding="utf-8")
    print(summary_text)
    print(f"\nAll Step 2 outputs saved in:\n{STEP2_DIR}")


# =============================================================================
# STEP 3 - LEAKAGE-SAFE 60/20/20 HOLD-OUT SPLIT (NO IMAGE PROCESSING)
# =============================================================================
def synchronize_cached_holdout_labels(modeling: pd.DataFrame) -> list[str]:
    """Relabel reusable Step 5/6 metadata without recomputing image features."""
    mapping = modeling[["StudyId", "Laterality", "Fold", "SplitRole"]].copy()
    mapping["StudyId"] = mapping["StudyId"].astype(str)
    mapping["Laterality"] = mapping["Laterality"].astype(str)
    mapping["SplitRole"] = mapping["SplitRole"].astype(str)
    if mapping.duplicated(["StudyId", "Laterality"]).any():
        raise RuntimeError("Duplicate breast key in hold-out mapping.")
    lookup = {
        (row.StudyId, row.Laterality): (int(row.Fold), str(row.SplitRole))
        for row in mapping.itertuples(index=False)
    }
    updated: list[str] = []
    csv_paths = [
        STEP5_DIR / "image_manifest.csv",
        STEP5_DIR / "image_qc.csv",
        STEP5_DIR / "patch_index.csv",
        ROOT / "results" / "step6_graph_construction" / "graph_manifest.csv",
        ROOT / "results" / "step6_graph_construction" / "breast_pair_manifest.csv",
    ]
    for path in csv_paths:
        if not path.exists():
            continue
        frame = pd.read_csv(path, dtype={"StudyId": str})
        if not {"StudyId", "Laterality"}.issubset(frame.columns):
            continue
        keys = list(zip(frame["StudyId"].astype(str), frame["Laterality"].astype(str)))
        missing = [key for key in keys if key not in lookup]
        if missing:
            raise RuntimeError(f"Cached metadata contains unknown breast keys: {path}")
        frame["Fold"] = [lookup[key][0] for key in keys]
        frame["SplitRole"] = [lookup[key][1] for key in keys]
        frame.to_csv(path, index=False, encoding="utf-8-sig")
        updated.append(str(path))

    feature_path = STEP5_DIR / "features.h5"
    if feature_path.exists():
        import h5py

        with h5py.File(feature_path, "r+") as features:
            for group in features["images"].values():
                key = (str(group.attrs["StudyId"]), str(group.attrs["Laterality"]))
                if key not in lookup:
                    raise RuntimeError(f"Feature cache contains unknown breast key: {key}")
                group.attrs["Fold"] = lookup[key][0]
                group.attrs["SplitRole"] = lookup[key][1]
        updated.append(str(feature_path) + " (metadata only)")

    image_qc_path = STEP5_DIR / "image_qc.csv"
    if image_qc_path.exists():
        image_qc = pd.read_csv(image_qc_path)
        patch_summary = (
            image_qc.groupby(["SplitRole", "Fold", "Target", "View", "Laterality"])
            .agg(
                Images=("ImageKey", "count"),
                CandidatePatches=("CandidatePatches", "sum"),
                RetainedPatches=("RetainedPatches", "sum"),
                RejectedPatches=("RejectedPatches", "sum"),
            )
            .reset_index()
        )
        patch_summary.to_csv(
            STEP5_DIR / "patch_count_summary.csv", index=False, encoding="utf-8-sig"
        )
        updated.append(str(STEP5_DIR / "patch_count_summary.csv"))

    step6_dir = ROOT / "results" / "step6_graph_construction"
    graph_manifest_path = step6_dir / "graph_manifest.csv"
    if graph_manifest_path.exists():
        save_graph_statistics(pd.read_csv(graph_manifest_path), step6_dir)
        updated.append(str(step6_dir / "graph_statistics.csv"))
    for summary_path in (
        STEP5_DIR / "step5_summary.txt",
        step6_dir / "step6_summary.txt",
    ):
        if summary_path.exists():
            text = summary_path.read_text(encoding="utf-8")
            text = text.replace("across folds", "across hold-out roles")
            text = text.replace("modeling folds", "hold-out split")
            summary_path.write_text(text, encoding="utf-8")
    return updated


def run_step3_holdout_split() -> None:
    """Create one fixed StudyId-grouped train/validation/test split."""
    print("\n" + "=" * 78)
    print("STEP 3 - LEAKAGE-SAFE 60/20/20 HOLD-OUT SPLIT")
    print("BI-RADS 0 excluded; no image preprocessing or model training.")
    print("=" * 78)
    STEP3_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CSV_PATH, dtype={"StudyId": str, "ImageId": str})
    df["Width"] = pd.to_numeric(df["Width"], errors="raise").astype(int)
    df["Height"] = pd.to_numeric(df["Height"], errors="raise").astype(int)
    pairs, pair_integrity = make_breast_pair_table(df)

    modeling = pairs.loc[pairs["BreastBirads"].isin(TARGET_MAP)].copy()
    modeling["Target"] = modeling["BreastBirads"].map(TARGET_MAP).astype(int)
    modeling["CC_ImagePath"] = modeling.apply(
        lambda row: str(
            image_path(row["StudyId"], row["CC_ImageId"]).relative_to(ROOT)
        ),
        axis=1,
    )
    modeling["MLO_ImagePath"] = modeling.apply(
        lambda row: str(
            image_path(row["StudyId"], row["MLO_ImageId"]).relative_to(ROOT)
        ),
        axis=1,
    )
    dummy_x = np.zeros((len(modeling), 1), dtype=np.uint8)
    first_split = GroupShuffleSplit(
        n_splits=1,
        train_size=HOLDOUT_TRAIN_FRACTION,
        random_state=HOLDOUT_TRAIN_SPLIT_SEED,
    )
    training_indices, remainder_indices = next(
        first_split.split(dummy_x, modeling["Target"], groups=modeling["StudyId"])
    )
    remainder = modeling.iloc[remainder_indices].copy().reset_index(drop=True)
    second_split = GroupShuffleSplit(
        n_splits=1,
        train_size=0.5,
        random_state=HOLDOUT_VALIDATION_TEST_SPLIT_SEED,
    )
    validation_local, test_local = next(
        second_split.split(
            np.zeros((len(remainder), 1), dtype=np.uint8),
            remainder["Target"],
            groups=remainder["StudyId"],
        )
    )
    validation_indices = remainder_indices[validation_local]
    test_indices = remainder_indices[test_local]
    modeling["SplitRole"] = ""
    modeling["Fold"] = -1  # Internal role code retained by the graph loader.
    for indices, role, code in (
        (training_indices, "Training", 1),
        (validation_indices, "Validation", 2),
        (test_indices, "Test", 3),
    ):
        modeling.iloc[indices, modeling.columns.get_loc("SplitRole")] = role
        modeling.iloc[indices, modeling.columns.get_loc("Fold")] = code
    modeling["Fold"] = modeling["Fold"].astype(int)
    if set(modeling["SplitRole"].unique()) != {"Training", "Validation", "Test"}:
        raise RuntimeError("Hold-out assignment failed: an expected role is missing.")

    # Hard leakage and integrity checks.
    study_role_counts = modeling.groupby("StudyId")["SplitRole"].nunique()
    leaking_studies = study_role_counts.loc[study_role_counts > 1]
    duplicate_breasts = int(modeling.duplicated(["StudyId", "Laterality"]).sum())
    missing_cc_files = int(
        sum(
            not image_path(row.StudyId, row.CC_ImageId).is_file()
            for row in modeling.itertuples(index=False)
        )
    )
    missing_mlo_files = int(
        sum(
            not image_path(row.StudyId, row.MLO_ImageId).is_file()
            for row in modeling.itertuples(index=False)
        )
    )
    if len(leaking_studies) != 0:
        raise RuntimeError(f"Study leakage detected in {len(leaking_studies)} StudyIds.")
    if duplicate_breasts != 0:
        raise RuntimeError(f"Duplicate breast records detected: {duplicate_breasts}")
    if missing_cc_files or missing_mlo_files:
        raise FileNotFoundError(
            f"Missing eligible files: CC={missing_cc_files}, MLO={missing_mlo_files}"
        )

    output_columns = [
        "StudyId",
        "Laterality",
        "CC_ImageId",
        "MLO_ImageId",
        "CC_ImagePath",
        "MLO_ImagePath",
        "BreastBirads",
        "DensityName",
        "FindingCategories",
        "Target",
        "SplitRole",
        "Fold",
    ]
    role_order = pd.CategoricalDtype(
        categories=["Training", "Validation", "Test"], ordered=True
    )
    modeling["SplitRole"] = modeling["SplitRole"].astype(role_order)
    modeling = modeling.sort_values(
        ["SplitRole", "StudyId", "Laterality"]
    ).reset_index(drop=True)
    modeling[output_columns].to_csv(
        STEP3_DIR / "modeling_holdout.csv", index=False, encoding="utf-8-sig"
    )
    updated_caches = synchronize_cached_holdout_labels(modeling)

    split_rows = []
    for role, code in (("Training", 1), ("Validation", 2), ("Test", 3)):
        part = modeling.loc[modeling["SplitRole"] == role]
        split_rows.append(
            {
                "Role": role,
                "InternalCode": code,
                "Studies": int(part["StudyId"].nunique()),
                "BreastPairs": int(len(part)),
                "Images": int(2 * len(part)),
                "Target0_BIRADS1_2": int((part["Target"] == 0).sum()),
                "Target1_BIRADS4_5": int((part["Target"] == 1).sum()),
                "PositivePercent": float(100.0 * part["Target"].mean()),
                "BIRADS1": int((part["BreastBirads"] == "BI-RADS 1").sum()),
                "BIRADS2": int((part["BreastBirads"] == "BI-RADS 2").sum()),
                "BIRADS4": int((part["BreastBirads"] == "BI-RADS 4").sum()),
                "BIRADS5": int((part["BreastBirads"] == "BI-RADS 5").sum()),
                "DensityA": int((part["DensityName"] == "Kategori A").sum()),
                "DensityB": int((part["DensityName"] == "Kategori B").sum()),
                "DensityC": int((part["DensityName"] == "Kategori C").sum()),
                "DensityD": int((part["DensityName"] == "Kategori D").sum()),
                "Left": int((part["Laterality"] == "L").sum()),
                "Right": int((part["Laterality"] == "R").sum()),
            }
        )
    split_summary = pd.DataFrame(split_rows)
    if split_summary["BreastPairs"].tolist() != [2238, 745, 745]:
        raise RuntimeError("Unexpected hold-out pair counts; dataset may have changed.")
    if split_summary["Target1_BIRADS4_5"].tolist() != [57, 19, 19]:
        raise RuntimeError("Unexpected hold-out positive counts; dataset may have changed.")

    mixed_target_studies = int(
        (modeling.groupby("StudyId")["Target"].nunique() > 1).sum()
    )
    negative_count = int((modeling["Target"] == 0).sum())
    positive_count = int((modeling["Target"] == 1).sum())
    summary_lines = [
        "STEP 3 HOLD-OUT SPLIT SUMMARY",
        "================================",
        "Evaluation strategy: one fixed hold-out split (no K-fold rotation)",
        "Requested proportions: training 60%, validation 20%, test 20%",
        f"Group split seeds: {HOLDOUT_TRAIN_SPLIT_SEED} and {HOLDOUT_VALIDATION_TEST_SPLIT_SEED}",
        "Split seeds selected using cohort/class counts only; no model results used.",
        f"Eligible breast pairs: {len(modeling):,}",
        f"Eligible images (CC + MLO): {2 * len(modeling):,}",
        f"Unique StudyId groups: {modeling['StudyId'].nunique():,}",
        f"Target 0, BI-RADS 1-2: {negative_count:,}",
        f"Target 1, BI-RADS 4-5: {positive_count:,}",
        f"Positive prevalence: {100.0 * positive_count / len(modeling):.2f}%",
        "BI-RADS 0 present: NO",
        "",
        "HOLD-OUT DISTRIBUTION",
        split_summary.to_string(index=False, float_format=lambda value: f"{value:.2f}"),
        "",
        "LEAKAGE AND INTEGRITY CHECKS",
        f"StudyIds appearing in more than one role: {len(leaking_studies)}",
        f"Duplicate (StudyId, Laterality) breast records: {duplicate_breasts}",
        f"Missing CC files: {missing_cc_files}",
        f"Missing MLO files: {missing_mlo_files}",
        f"Eligible studies containing both target classes: {mixed_target_studies}",
        f"Invalid CC-MLO groups in source audit: {pair_integrity['groups_without_exactly_one_CC_and_one_MLO']}",
        "",
        "RESULT: Hold-out construction passed all leakage and file-integrity checks.",
        f"Reusable cached metadata files relabeled: {len(updated_caches)}",
        "ResNet feature values and graph edges recomputed: NO",
        "No images were opened or preprocessed, and no model was trained.",
    ]
    summary_text = "\n".join(summary_lines)
    (STEP3_DIR / "step3_summary.txt").write_text(summary_text, encoding="utf-8")
    print(summary_text)
    print(f"\nAll Step 3 outputs saved in:\n{STEP3_DIR}")


# =============================================================================
# STEP 4 - COMBINED PREPROCESSING AND PATCH SAFETY CHECK (REPRESENTATIVE ONLY)
# =============================================================================
def standardize_orientation(image: np.ndarray, laterality: str) -> tuple[np.ndarray, bool]:
    """Keep left breasts unchanged and flip right breasts horizontally."""
    laterality = str(laterality).upper()
    if laterality == "L":
        return image.copy(), False
    if laterality == "R":
        return np.ascontiguousarray(np.fliplr(image)), True
    raise ValueError(f"Unexpected laterality: {laterality!r}")


def patch_axis_starts(length: int, patch_size: int, stride: int) -> list[int]:
    """Cover an axis without padding; align the final patch with the far edge."""
    if length < patch_size:
        raise ValueError(
            f"Image axis length {length} is smaller than patch size {patch_size}."
        )
    starts = list(range(0, length - patch_size + 1, stride))
    final_start = length - patch_size
    if not starts or starts[-1] != final_start:
        starts.append(final_start)
    return starts


def extract_patch_records(
    image: np.ndarray,
    patch_size: int = PATCH_SIZE,
    stride: int = PATCH_STRIDE,
    minimum_nonzero_percent: float = MIN_NONZERO_PATCH_PERCENT,
) -> list[dict]:
    """Describe fixed patches; source pixels are never changed or deleted."""
    height, width = image.shape
    y_starts = patch_axis_starts(height, patch_size, stride)
    x_starts = patch_axis_starts(width, patch_size, stride)
    records = []
    for y in y_starts:
        for x in x_starts:
            patch = image[y : y + patch_size, x : x + patch_size]
            nonzero_percent = float(100.0 * np.mean(patch > 0))
            records.append(
                {
                    "x": x,
                    "y": y,
                    "nonzero_percent": nonzero_percent,
                    "retained": bool(nonzero_percent >= minimum_nonzero_percent),
                    "patch": patch,
                }
            )
    return records


def prepare_patch_for_pretrained_cnn(patch: np.ndarray) -> np.ndarray:
    """Scale grayscale to [0,1], repeat to RGB, then apply ImageNet normalization."""
    scaled = patch.astype(np.float32) / 255.0
    three_channel = np.repeat(scaled[None, :, :], repeats=3, axis=0)
    return (three_channel - IMAGENET_MEAN) / IMAGENET_STD


def select_step4_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    """Select one eligible pair for each available target/laterality combination."""
    eligible = pairs.loc[pairs["BreastBirads"].isin(TARGET_MAP)].copy()
    eligible["Target"] = eligible["BreastBirads"].map(TARGET_MAP).astype(int)
    selected = []
    for target, laterality in ((0, "L"), (0, "R"), (1, "L"), (1, "R")):
        candidates = eligible.loc[
            (eligible["Target"] == target) & (eligible["Laterality"] == laterality)
        ].sort_values(["BreastBirads", "DensityName", "StudyId"])
        if candidates.empty:
            continue
        selected.append(candidates.iloc[len(candidates) // 2])
    return pd.DataFrame(selected).reset_index(drop=True)


def run_step4_combined_preprocessing() -> None:
    print("\n" + "=" * 78)
    print("STEP 4 - COMBINED PREPROCESSING AND PATCH SAFETY CHECK")
    print("Representative images only; no full-dataset processing or training.")
    print("=" * 78)
    STEP4_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CSV_PATH, dtype={"StudyId": str, "ImageId": str})
    df["Width"] = pd.to_numeric(df["Width"], errors="raise").astype(int)
    df["Height"] = pd.to_numeric(df["Height"], errors="raise").astype(int)
    pairs, _ = make_breast_pair_table(df)
    selected = select_step4_pairs(pairs)
    if len(selected) != 4:
        raise RuntimeError(
            "Expected representative pairs for target 0/1 and laterality L/R."
        )

    display_rows = [
        (row, view)
        for _, row in selected.iterrows()
        for view in ("CC", "MLO")
    ]
    fig, axes = plt.subplots(
        len(display_rows), 3, figsize=(13, 4.4 * len(display_rows)), squeeze=False
    )
    statistics_rows = []

    for row_index, (row, view) in enumerate(display_rows):
        path = image_path(row["StudyId"], row[f"{view}_ImageId"])
        with Image.open(path) as pil_image:
            original = np.asarray(pil_image.convert("L"), dtype=np.uint8)

        oriented, was_flipped = standardize_orientation(original, row["Laterality"])
        processed = apply_clahe_preserving_original_zeros(
            oriented, APPROVED_CLAHE_CLIP_LIMIT
        )
        patch_records = extract_patch_records(processed)
        retained = [record for record in patch_records if record["retained"]]
        rejected = [record for record in patch_records if not record["retained"]]
        if not retained:
            raise RuntimeError(f"No tissue patches retained for {path}")

        cnn_example = prepare_patch_for_pretrained_cnn(retained[0]["patch"])
        if cnn_example.shape != (3, PATCH_SIZE, PATCH_SIZE):
            raise RuntimeError(f"Unexpected CNN patch shape: {cnn_example.shape}")

        statistics_rows.append(
            {
                "BreastBirads": row["BreastBirads"],
                "Target": int(row["Target"]),
                "Density": row["DensityName"],
                "Laterality": row["Laterality"],
                "View": view,
                "OriginalShape": f"{original.shape[1]}x{original.shape[0]}",
                "OrientationAction": "horizontal flip" if was_flipped else "unchanged",
                "CandidatePatches": len(patch_records),
                "RetainedPatches": len(retained),
                "RejectedPatches": len(rejected),
                "RetainedPercent": 100.0 * len(retained) / len(patch_records),
                "CNNInputShape": str(cnn_example.shape),
                "CNNNormalizedMin": float(cnn_example.min()),
                "CNNNormalizedMax": float(cnn_example.max()),
            }
        )

        titles = (
            "Original",
            f"Oriented + CLAHE {APPROVED_CLAHE_CLIP_LIMIT:.1f}",
            f"{PATCH_SIZE}x{PATCH_SIZE} patch decisions",
        )
        images = (original, processed, processed)
        for column, (title, displayed_image) in enumerate(zip(titles, images)):
            ax = axes[row_index, column]
            ax.imshow(displayed_image, cmap="gray", vmin=0, vmax=255)
            if row_index == 0:
                ax.set_title(title, fontsize=12)
            ax.text(
                0.03,
                0.97,
                view,
                transform=ax.transAxes,
                ha="left",
                va="top",
                color="white",
                fontweight="bold",
                fontsize=10,
                bbox={"facecolor": "#1769aa", "edgecolor": "white", "alpha": 0.9},
            )
            if column == 0:
                ax.text(
                    -0.08,
                    0.5,
                    f"{row['BreastBirads']} | Target {int(row['Target'])}\n"
                    f"{row['DensityName']} | Laterality {row['Laterality']}\n"
                    f"View {view}",
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=9,
                    fontweight="bold",
                )
            ax.axis("off")

        grid_ax = axes[row_index, 2]
        for record in patch_records:
            color = "#22aa44" if record["retained"] else "#dd3333"
            grid_ax.add_patch(
                Rectangle(
                    (record["x"], record["y"]),
                    PATCH_SIZE,
                    PATCH_SIZE,
                    fill=False,
                    edgecolor=color,
                    linewidth=0.45,
                    alpha=0.75,
                )
            )
        grid_ax.text(
            0.98,
            0.02,
            f"green retained: {len(retained)}\nred rejected: {len(rejected)}",
            transform=grid_ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
            color="white",
            bbox={"facecolor": "black", "edgecolor": "white", "alpha": 0.75},
        )

    fig.suptitle(
        "Step 4: Combined preprocessing safety check\n"
        "Right breasts flipped; CLAHE 1.0; no whole-image resize, padding, or stretching",
        fontsize=15,
        y=0.999,
    )
    fig.tight_layout()
    figure_path = STEP4_DIR / "preprocessing_and_patch_comparison.png"
    fig.savefig(figure_path, dpi=165)
    plt.close(fig)

    statistics = pd.DataFrame(statistics_rows)
    total_candidates = int(statistics["CandidatePatches"].sum())
    total_retained = int(statistics["RetainedPatches"].sum())
    total_rejected = int(statistics["RejectedPatches"].sum())
    table_columns = [
        "BreastBirads",
        "Target",
        "Density",
        "Laterality",
        "View",
        "OriginalShape",
        "OrientationAction",
        "CandidatePatches",
        "RetainedPatches",
        "RejectedPatches",
        "RetainedPercent",
        "CNNInputShape",
    ]
    summary_lines = [
        "STEP 4 COMBINED PREPROCESSING SUMMARY",
        "=====================================",
        f"Representative breast pairs: {len(selected)}",
        f"Representative images: {len(display_rows)}",
        "BI-RADS 0 included: NO",
        "Original PNG files modified: NO",
        "Full dataset processed: NO",
        "",
        "APPROVED/TESTED PIPELINE",
        "Left breasts: unchanged orientation",
        "Right breasts: horizontally flipped",
        f"CLAHE: clipLimit={APPROVED_CLAHE_CLIP_LIMIT}, grid={CLAHE_TILE_GRID}",
        "Original zero pixels after CLAHE: preserved",
        "Intensity scaling for CNN: uint8 [0,255] to float32 [0,1]",
        f"Patch size: {PATCH_SIZE}x{PATCH_SIZE}",
        f"Patch stride: {PATCH_STRIDE}",
        "Boundary handling: final patch aligned to image edge; no padding",
        f"Patch retained when nonzero pixels >= {MIN_NONZERO_PATCH_PERCENT:.1f}%",
        f"CNN input shape per patch: (3, {PATCH_SIZE}, {PATCH_SIZE})",
        "CNN normalization: ImageNet mean/std for pretrained EfficientNetV2-S",
        "",
        "REPRESENTATIVE RESULTS",
        statistics[table_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.2f}",
        ),
        "",
        f"Total candidate patches: {total_candidates}",
        f"Total retained patches: {total_retained}",
        f"Total rejected almost-black patches: {total_rejected}",
        f"Overall retained percentage: {100.0 * total_retained / total_candidates:.2f}%",
        "",
        "Green rectangles in the figure are retained graph-node candidates.",
        "Red rectangles are rejected because fewer than 1% of pixels are nonzero.",
        "Rejecting a patch does not alter the original mammogram.",
        "No augmentation, CNN feature extraction, graph construction, or training occurred.",
    ]
    summary_text = "\n".join(summary_lines)
    (STEP4_DIR / "step4_summary.txt").write_text(summary_text, encoding="utf-8")
    print(summary_text)
    print(f"\nAll Step 4 outputs saved in:\n{STEP4_DIR}")


# =============================================================================
# STEP 5 - FULL PREPROCESSING AND FROZEN RESNET-50 FEATURE EXTRACTION
# =============================================================================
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


def build_step5_image_manifest() -> tuple[pd.DataFrame, list[str]]:
    """Expand the approved hold-out manifest into one row per CC/MLO image."""
    fold_path = STEP3_DIR / "modeling_holdout.csv"
    if not fold_path.exists():
        raise FileNotFoundError(f"Missing approved Step 3 manifest: {fold_path}")
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Missing source CSV: {CSV_PATH}")

    pairs = pd.read_csv(fold_path, dtype=str)
    required = {
        "StudyId",
        "Laterality",
        "CC_ImageId",
        "MLO_ImageId",
        "CC_ImagePath",
        "MLO_ImagePath",
        "BreastBirads",
        "DensityName",
        "FindingCategories",
        "Target",
        "Fold",
    }
    missing = sorted(required.difference(pairs.columns))
    if missing:
        raise RuntimeError(f"Step 3 manifest is missing columns: {missing}")

    pairs["Laterality"] = pairs["Laterality"].str.upper()
    pairs["Target"] = pd.to_numeric(pairs["Target"], errors="raise").astype(int)
    pairs["Fold"] = pd.to_numeric(pairs["Fold"], errors="raise").astype(int)

    if len(pairs) != 3728:
        raise RuntimeError(f"Expected 3,728 breast pairs; found {len(pairs):,}.")
    if pairs.duplicated(["StudyId", "Laterality"]).any():
        raise RuntimeError("Duplicate (StudyId, Laterality) rows found in Step 3 manifest.")
    if not set(pairs["Laterality"]).issubset({"L", "R"}):
        raise RuntimeError("Unexpected laterality value in Step 3 manifest.")
    if not set(pairs["Target"]).issubset({0, 1}):
        raise RuntimeError("Unexpected target value in Step 3 manifest.")
    if pairs["BreastBirads"].eq("BI-RADS 0").any():
        raise RuntimeError("BI-RADS 0 unexpectedly appears in Step 3 manifest.")
    if int((pairs["Target"] == 1).sum()) != 95:
        raise RuntimeError("Expected 95 Target-1 breast pairs in Step 3 manifest.")
    if pairs.groupby("StudyId")["Fold"].nunique().gt(1).any():
        raise RuntimeError("StudyId leakage detected across hold-out roles.")

    source = pd.read_csv(CSV_PATH, dtype={"StudyId": str, "ImageId": str})
    source["Width"] = pd.to_numeric(source["Width"], errors="raise").astype(int)
    source["Height"] = pd.to_numeric(source["Height"], errors="raise").astype(int)
    source_lookup = source.set_index(["StudyId", "ImageId"], drop=False)

    rows = []
    for _, pair in pairs.iterrows():
        for view in ("CC", "MLO"):
            image_id = str(pair[f"{view}_ImageId"])
            key = (str(pair["StudyId"]), image_id)
            if key not in source_lookup.index:
                raise RuntimeError(f"Image metadata missing from source CSV: {key}")
            metadata = source_lookup.loc[key]
            if isinstance(metadata, pd.DataFrame):
                raise RuntimeError(f"Duplicate source CSV image metadata: {key}")
            relative_path = Path(str(pair[f"{view}_ImagePath"]))
            source_path = (ROOT / relative_path).resolve()
            rows.append(
                {
                    "ImageIndex": len(rows),
                    "ImageKey": f"image_{len(rows):06d}",
                    "StudyId": str(pair["StudyId"]),
                    "Laterality": str(pair["Laterality"]),
                    "View": view,
                    "ImageId": image_id,
                    "RelativePath": str(relative_path),
                    "SourcePath": str(source_path),
                    "ExpectedWidth": int(metadata["Width"]),
                    "ExpectedHeight": int(metadata["Height"]),
                    "BreastBirads": str(pair["BreastBirads"]),
                    "DensityName": str(pair["DensityName"]),
                    "FindingCategories": str(pair["FindingCategories"]),
                    "Target": int(pair["Target"]),
                    "Fold": int(pair["Fold"]),
                }
            )

    manifest = pd.DataFrame(rows)
    if len(manifest) != 7456:
        raise RuntimeError(f"Expected 7,456 images; found {len(manifest):,}.")
    if manifest.duplicated(["StudyId", "Laterality", "View"]).any():
        raise RuntimeError("Duplicate breast-view rows detected in expanded manifest.")
    if manifest["ImageId"].duplicated().any():
        raise RuntimeError("Duplicate ImageId values detected in expanded manifest.")

    warnings = []
    patient_columns = [
        column
        for column in ("PatientId", "PatientID", "patient_id", "patientId")
        if column in source.columns
    ]
    if not patient_columns:
        warnings.append(
            "No patient-level identifier is present in Mammo_tr.csv; leakage grouping "
            "is therefore limited to StudyId."
        )
    else:
        patient_column = patient_columns[0]
        study_patient = source[["StudyId", patient_column]].drop_duplicates()
        if study_patient.groupby("StudyId")[patient_column].nunique().gt(1).any():
            raise RuntimeError("One StudyId maps to multiple patient identifiers.")
        patient_folds = pairs[["StudyId", "Fold"]].drop_duplicates().merge(
            study_patient, on="StudyId", how="left", validate="one_to_one"
        )
        crossing = patient_folds.groupby(patient_column)["Fold"].nunique().gt(1)
        if crossing.any():
            raise RuntimeError(
                f"Patient-level leakage detected for {int(crossing.sum())} patients."
            )

    return manifest, warnings


def run_step5_preflight(
    manifest: pd.DataFrame,
    output_dir: Path,
    decode_limit: int | None = None,
) -> dict:
    """Verify source files and fully decode the requested preflight cohort."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output_dir / "image_manifest.csv", index=False, encoding="utf-8-sig")

    missing = []
    size_mismatches = []
    decode_errors = []
    modes = Counter()
    cohort = manifest if decode_limit is None else manifest.iloc[:decode_limit]

    for row in manifest.itertuples(index=False):
        path = Path(row.SourcePath)
        if not path.is_file():
            missing.append(str(path))
    if missing:
        pd.DataFrame({"MissingPath": missing}).to_csv(
            output_dir / "missing_images.csv", index=False, encoding="utf-8-sig"
        )
        raise RuntimeError(f"Missing {len(missing):,} source image files.")

    start = time.perf_counter()
    for position, row in enumerate(cohort.itertuples(index=False), start=1):
        path = Path(row.SourcePath)
        try:
            with Image.open(path) as pil_image:
                modes[str(pil_image.mode)] += 1
                grayscale = np.asarray(pil_image.convert("L"), dtype=np.uint8)
            actual_height, actual_width = grayscale.shape
            if (actual_width, actual_height) != (
                int(row.ExpectedWidth),
                int(row.ExpectedHeight),
            ):
                size_mismatches.append(
                    {
                        "ImageKey": row.ImageKey,
                        "SourcePath": str(path),
                        "ExpectedWidth": int(row.ExpectedWidth),
                        "ExpectedHeight": int(row.ExpectedHeight),
                        "ActualWidth": actual_width,
                        "ActualHeight": actual_height,
                    }
                )
        except Exception as error:
            decode_errors.append(
                {
                    "ImageKey": row.ImageKey,
                    "SourcePath": str(path),
                    "Error": f"{type(error).__name__}: {error}",
                }
            )
        if position % 500 == 0 or position == len(cohort):
            print(f"Preflight decoded {position:,}/{len(cohort):,} images")

    if size_mismatches:
        pd.DataFrame(size_mismatches).to_csv(
            output_dir / "dimension_mismatches.csv", index=False, encoding="utf-8-sig"
        )
    if decode_errors:
        pd.DataFrame(decode_errors).to_csv(
            output_dir / "decode_errors.csv", index=False, encoding="utf-8-sig"
        )

    report = {
        "manifest_images": int(len(manifest)),
        "decoded_images": int(len(cohort)),
        "full_decode_preflight": bool(decode_limit is None),
        "missing_files": int(len(missing)),
        "dimension_mismatches": int(len(size_mismatches)),
        "decode_errors": int(len(decode_errors)),
        "source_modes": dict(modes),
        "elapsed_seconds": float(time.perf_counter() - start),
        "passed": bool(not missing and not size_mismatches and not decode_errors),
    }
    write_json(output_dir / "preflight_report.json", report)
    if not report["passed"]:
        raise RuntimeError(
            "Step 5 preflight failed: "
            f"dimension mismatches={len(size_mismatches)}, decode errors={len(decode_errors)}"
        )
    return report


def step5_config(
    feature_dtype: str,
    batch_size: int,
    warnings: list[str],
) -> dict:
    config = {
        "schema_version": 1,
        "dataset_root": str(ROOT),
        "source_csv": str(CSV_PATH),
        "holdout_manifest": str(STEP3_DIR / "modeling_holdout.csv"),
        "holdout_manifest_sha256": sha256_file(STEP3_DIR / "modeling_holdout.csv"),
        "random_seed": RANDOM_SEED,
        "orientation": {"L": "unchanged", "R": "horizontal_flip"},
        "clahe": {
            "clip_limit": APPROVED_CLAHE_CLIP_LIMIT,
            "tile_grid": list(CLAHE_TILE_GRID),
            "preserve_original_zero_pixels": True,
        },
        "patching": {
            "patch_size": PATCH_SIZE,
            "stride": PATCH_STRIDE,
            "boundary": "align_final_patch_to_image_edge_without_padding",
            "minimum_nonzero_percent": MIN_NONZERO_PATCH_PERCENT,
        },
        "extractor": {
            "framework": "pytorch_torchvision",
            "model": STEP5_EXTRACTOR,
            "weights": STEP5_WEIGHTS,
            "frozen": True,
            "eval_mode": True,
            "gradient_tracking": False,
            "output_dimension": STEP5_FEATURE_DIM,
            "feature_storage_dtype": feature_dtype,
            "batch_size": batch_size,
            "input_shape": [3, PATCH_SIZE, PATCH_SIZE],
            "grayscale_conversion": "repeat_single_channel_three_times",
            "scaling": "uint8_[0,255]_to_float32_[0,1]",
            "normalization_mean": IMAGENET_MEAN[:, 0, 0].tolist(),
            "normalization_std": IMAGENET_STD[:, 0, 0].tolist(),
            "resize_or_center_crop": False,
        },
        "storage": {
            "save_full_preprocessed_images": False,
            "save_individual_patch_images": False,
            "feature_file": "features.h5",
        },
        "warnings": warnings,
    }
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    config["config_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return config


def load_frozen_resnet50(device: str, allow_weight_download: bool):
    import torch
    from torchvision.models import ResNet50_Weights, resnet50

    weights = ResNet50_Weights.IMAGENET1K_V2
    checkpoint_name = Path(urlparse(weights.url).path).name
    checkpoint_path = Path(torch.hub.get_dir()) / "checkpoints" / checkpoint_name
    if not checkpoint_path.exists() and not allow_weight_download:
        raise RuntimeError(
            "ResNet-50 IMAGENET1K_V2 weights are not cached. Re-run with "
            "--allow-weight-download after approving the official weight download. "
            f"Expected cache path: {checkpoint_path}"
        )

    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)
    torch.backends.cudnn.benchmark = False

    encoder = resnet50(weights=weights)
    encoder.fc = torch.nn.Identity()
    for parameter in encoder.parameters():
        parameter.requires_grad = False
    encoder.eval().to(device)
    if any(parameter.requires_grad for parameter in encoder.parameters()):
        raise RuntimeError("Feature extractor was not completely frozen.")
    return encoder, weights, checkpoint_path


def process_step5_image(row, encoder, device: str, batch_size: int) -> dict:
    import torch

    path = Path(row.SourcePath)
    with Image.open(path) as pil_image:
        original = np.asarray(pil_image.convert("L"), dtype=np.uint8)
    if original.shape != (int(row.ExpectedHeight), int(row.ExpectedWidth)):
        raise RuntimeError(
            f"Decoded shape {original.shape} differs from expected "
            f"({row.ExpectedHeight}, {row.ExpectedWidth})."
        )

    oriented, was_flipped = standardize_orientation(original, row.Laterality)
    processed = apply_clahe_preserving_original_zeros(
        oriented, APPROVED_CLAHE_CLIP_LIMIT
    )
    if processed.shape != original.shape:
        raise RuntimeError("Preprocessing changed whole-image dimensions.")
    if not np.array_equal(processed[oriented == 0], oriented[oriented == 0]):
        raise RuntimeError("CLAHE changed original zero-background pixels.")

    candidates = extract_patch_records(processed)
    retained = [record for record in candidates if record["retained"]]
    if not retained:
        raise RuntimeError("No valid tissue patch was retained.")

    feature_batches = []
    for start in range(0, len(retained), batch_size):
        batch_records = retained[start : start + batch_size]
        batch_array = np.stack(
            [prepare_patch_for_pretrained_cnn(record["patch"]) for record in batch_records]
        )
        tensor = torch.from_numpy(batch_array).to(device=device, dtype=torch.float32)
        with torch.inference_mode():
            output = encoder(tensor)
        if output.ndim != 2 or output.shape[1] != STEP5_FEATURE_DIM:
            raise RuntimeError(f"Unexpected ResNet feature shape: {tuple(output.shape)}")
        feature_batches.append(output.detach().cpu().numpy().astype(np.float32))

    features = np.concatenate(feature_batches, axis=0)
    if not np.isfinite(features).all():
        raise RuntimeError("NaN or infinite values found in ResNet features.")

    coordinates = np.asarray([[r["x"], r["y"]] for r in retained], dtype=np.int32)
    centers = coordinates.astype(np.float32) + PATCH_SIZE / 2.0
    normalized = np.column_stack(
        [centers[:, 0] / processed.shape[1], centers[:, 1] / processed.shape[0]]
    ).astype(np.float32)
    nonzero_percent = np.asarray(
        [r["nonzero_percent"] for r in retained], dtype=np.float32
    )
    if not ((normalized >= 0.0) & (normalized <= 1.0)).all():
        raise RuntimeError("Normalized patch coordinates are outside [0, 1].")

    return {
        "features": features,
        "coordinates": coordinates,
        "normalized_coordinates": normalized,
        "nonzero_percent": nonzero_percent,
        "original": original,
        "processed": processed,
        "candidate_count": len(candidates),
        "retained_count": len(retained),
        "rejected_count": len(candidates) - len(retained),
        "was_flipped": was_flipped,
    }


def save_step5_image_group(
    h5,
    row,
    result: dict,
    feature_dtype: str,
) -> None:
    images_group = h5.require_group("images")
    temporary_group = h5.require_group("_temporary")
    key = str(row.ImageKey)
    if key in images_group:
        return
    if key in temporary_group:
        del temporary_group[key]
    group = temporary_group.create_group(key)
    stored_features = result["features"].astype(feature_dtype)
    group.create_dataset(
        "features",
        data=stored_features,
        chunks=(min(64, len(stored_features)), STEP5_FEATURE_DIM),
        compression="lzf",
    )
    group.create_dataset("xy", data=result["coordinates"], compression="lzf")
    group.create_dataset(
        "xy_normalized", data=result["normalized_coordinates"], compression="lzf"
    )
    group.create_dataset(
        "nonzero_percent", data=result["nonzero_percent"], compression="lzf"
    )
    for name in (
        "ImageIndex",
        "ImageKey",
        "StudyId",
        "Laterality",
        "View",
        "ImageId",
        "RelativePath",
        "ExpectedWidth",
        "ExpectedHeight",
        "BreastBirads",
        "DensityName",
        "FindingCategories",
        "Target",
        "Fold",
    ):
        value = getattr(row, name)
        group.attrs[name] = value if isinstance(value, (int, float, np.number)) else str(value)
    group.attrs["WasFlipped"] = bool(result["was_flipped"])
    group.attrs["CandidatePatches"] = int(result["candidate_count"])
    group.attrs["RetainedPatches"] = int(result["retained_count"])
    group.attrs["RejectedPatches"] = int(result["rejected_count"])
    h5.flush()
    h5.move(f"_temporary/{key}", f"images/{key}")
    h5.flush()


def export_step5_indexes(h5_path: Path, output_dir: Path, failures: list[dict]) -> dict:
    import h5py

    image_rows = []
    total_patches = 0
    patch_path = output_dir / "patch_index.csv"
    patch_columns = [
        "PatchIndex",
        "ImageKey",
        "StudyId",
        "Laterality",
        "View",
        "Fold",
        "Target",
        "x",
        "y",
        "x_normalized",
        "y_normalized",
        "nonzero_percent",
        "H5Group",
    ]
    with h5py.File(h5_path, "r") as h5, patch_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=patch_columns)
        writer.writeheader()
        images = h5.get("images", {})
        for key in sorted(images.keys()):
            group = images[key]
            xy = group["xy"][:]
            xy_normalized = group["xy_normalized"][:]
            nonzero = group["nonzero_percent"][:]
            retained = int(group.attrs["RetainedPatches"])
            total_patches += retained
            image_rows.append(
                {
                    "ImageIndex": int(group.attrs["ImageIndex"]),
                    "ImageKey": str(group.attrs["ImageKey"]),
                    "StudyId": str(group.attrs["StudyId"]),
                    "Laterality": str(group.attrs["Laterality"]),
                    "View": str(group.attrs["View"]),
                    "Fold": int(group.attrs["Fold"]),
                    "Target": int(group.attrs["Target"]),
                    "WasFlipped": bool(group.attrs["WasFlipped"]),
                    "CandidatePatches": int(group.attrs["CandidatePatches"]),
                    "RetainedPatches": retained,
                    "RejectedPatches": int(group.attrs["RejectedPatches"]),
                }
            )
            for patch_index in range(retained):
                writer.writerow(
                    {
                        "PatchIndex": patch_index,
                        "ImageKey": str(group.attrs["ImageKey"]),
                        "StudyId": str(group.attrs["StudyId"]),
                        "Laterality": str(group.attrs["Laterality"]),
                        "View": str(group.attrs["View"]),
                        "Fold": int(group.attrs["Fold"]),
                        "Target": int(group.attrs["Target"]),
                        "x": int(xy[patch_index, 0]),
                        "y": int(xy[patch_index, 1]),
                        "x_normalized": float(xy_normalized[patch_index, 0]),
                        "y_normalized": float(xy_normalized[patch_index, 1]),
                        "nonzero_percent": float(nonzero[patch_index]),
                        "H5Group": f"/images/{key}",
                    }
                )

    image_qc = pd.DataFrame(image_rows).sort_values("ImageIndex") if image_rows else pd.DataFrame()
    image_qc.to_csv(output_dir / "image_qc.csv", index=False, encoding="utf-8-sig")
    if failures:
        pd.DataFrame(failures).to_csv(
            output_dir / "failed_images.csv", index=False, encoding="utf-8-sig"
        )
    else:
        pd.DataFrame(columns=["ImageKey", "SourcePath", "Error"]).to_csv(
            output_dir / "failed_images.csv", index=False, encoding="utf-8-sig"
        )

    if not image_qc.empty:
        summary = (
            image_qc.groupby(["Fold", "Target", "View", "Laterality"])
            .agg(
                Images=("ImageKey", "count"),
                CandidatePatches=("CandidatePatches", "sum"),
                RetainedPatches=("RetainedPatches", "sum"),
                RejectedPatches=("RejectedPatches", "sum"),
            )
            .reset_index()
        )
    else:
        summary = pd.DataFrame()
    summary.to_csv(
        output_dir / "patch_count_summary.csv", index=False, encoding="utf-8-sig"
    )
    return {
        "completed_images": int(len(image_qc)),
        "total_retained_patches": int(total_patches),
        "failed_images": int(len(failures)),
    }


def save_step5_qc_montage(manifest: pd.DataFrame, output_dir: Path) -> None:
    selected = (
        manifest.sort_values(["Target", "Laterality", "View", "StudyId"])
        .groupby(["Target", "Laterality", "View"], sort=True)
        .head(1)
        .reset_index(drop=True)
    )
    if selected.empty:
        return
    fig, axes = plt.subplots(
        len(selected), 2, figsize=(9, 4.0 * len(selected)), squeeze=False
    )
    for row_index, row in enumerate(selected.itertuples(index=False)):
        with Image.open(row.SourcePath) as image:
            original = np.asarray(image.convert("L"), dtype=np.uint8)
        oriented, flipped = standardize_orientation(original, row.Laterality)
        processed = apply_clahe_preserving_original_zeros(
            oriented, APPROVED_CLAHE_CLIP_LIMIT
        )
        records = extract_patch_records(processed)
        axes[row_index, 0].imshow(original, cmap="gray", vmin=0, vmax=255)
        axes[row_index, 0].set_title(
            f"Original | {row.Laterality} {row.View} | Target {row.Target}"
        )
        axes[row_index, 0].axis("off")
        axes[row_index, 1].imshow(processed, cmap="gray", vmin=0, vmax=255)
        for record in records:
            color = "#22aa44" if record["retained"] else "#dd3333"
            axes[row_index, 1].add_patch(
                Rectangle(
                    (record["x"], record["y"]),
                    PATCH_SIZE,
                    PATCH_SIZE,
                    fill=False,
                    edgecolor=color,
                    linewidth=0.4,
                    alpha=0.75,
                )
            )
        axes[row_index, 1].set_title(
            f"Processed | {'flipped' if flipped else 'unchanged'} | patch decisions"
        )
        axes[row_index, 1].axis("off")
    fig.suptitle(
        "Step 5 deterministic full-pipeline QC samples", fontsize=15, y=0.998
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.985), h_pad=1.4)
    fig.savefig(output_dir / "qc_montage.png", dpi=150)
    plt.close(fig)


def run_step5_feature_extraction(args) -> None:
    import h5py
    import torch
    import torchvision

    output_dir = Path(args.step5_output).resolve() if args.step5_output else STEP5_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    print("\n" + "=" * 78)
    print("STEP 5 - FULL PREPROCESSING AND FROZEN RESNET-50 FEATURE EXTRACTION")
    print(f"Dataset root: {ROOT}")
    print(f"Output directory: {output_dir}")
    print("=" * 78)

    manifest, warnings = build_step5_image_manifest()
    decode_limit = args.max_images if args.max_images is not None else None
    preflight = run_step5_preflight(manifest, output_dir, decode_limit=decode_limit)
    config = step5_config(args.feature_dtype, args.batch_size, warnings)
    config["software"] = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "h5py": h5py.__version__,
    }
    write_json(output_dir / "preprocessing_config.json", config)
    if args.preflight_only:
        print("Step 5 preflight passed. No feature extraction was requested.")
        return

    free_bytes = shutil.disk_usage(output_dir).free
    if free_bytes < 8 * 1024**3:
        raise RuntimeError(
            f"At least 8 GiB free space is required; found {free_bytes / 1024**3:.2f} GiB."
        )
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    print(f"Feature extraction device: {device}")

    encoder, weights, checkpoint_path = load_frozen_resnet50(
        device, args.allow_weight_download
    )
    config["extractor"]["official_weight_url"] = weights.url
    config["extractor"]["weight_cache_path"] = str(checkpoint_path)
    config["extractor"]["weight_sha256"] = sha256_file(checkpoint_path)
    write_json(output_dir / "preprocessing_config.json", config)

    cohort = manifest if args.max_images is None else manifest.iloc[: args.max_images]
    h5_path = output_dir / "features.h5"
    failures = []
    failure_log_path = output_dir / "failed_images.jsonl"
    start_time = time.perf_counter()
    processed_this_run = 0
    skipped_existing = 0

    with h5py.File(h5_path, "a") as h5:
        existing_hash = h5.attrs.get("config_sha256")
        if existing_hash is not None and str(existing_hash) != config["config_sha256"]:
            raise RuntimeError(
                "Existing features.h5 was created with a different configuration. "
                "Use a new output directory rather than mixing feature settings."
            )
        h5.attrs["config_sha256"] = config["config_sha256"]
        h5.attrs["extractor"] = f"{STEP5_EXTRACTOR}_{STEP5_WEIGHTS}"
        h5.attrs["feature_dimension"] = STEP5_FEATURE_DIM
        h5.attrs["feature_storage_dtype"] = args.feature_dtype
        h5.require_group("images")
        temporary = h5.require_group("_temporary")
        for key in list(temporary.keys()):
            del temporary[key]

        for position, row in enumerate(cohort.itertuples(index=False), start=1):
            if row.ImageKey in h5["images"]:
                skipped_existing += 1
                continue
            image_start = time.perf_counter()
            try:
                result = process_step5_image(row, encoder, device, args.batch_size)
                save_step5_image_group(h5, row, result, args.feature_dtype)
                processed_this_run += 1
            except Exception as error:
                failure = {
                    "ImageKey": row.ImageKey,
                    "SourcePath": row.SourcePath,
                    "Error": f"{type(error).__name__}: {error}",
                    "Traceback": traceback.format_exc(),
                }
                failures.append(failure)
                with failure_log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(failure, ensure_ascii=False) + "\n")
            if position % 25 == 0 or position == len(cohort):
                elapsed = time.perf_counter() - start_time
                rate = position / elapsed if elapsed else 0.0
                remaining = (len(cohort) - position) / rate if rate else float("nan")
                print(
                    f"Step 5 {position:,}/{len(cohort):,} | "
                    f"new={processed_this_run:,} resumed={skipped_existing:,} "
                    f"failed={len(failures):,} | ETA={remaining / 60:.1f} min"
                )
            if "result" in locals():
                del result

    indexes = export_step5_indexes(h5_path, output_dir, failures)
    save_step5_qc_montage(cohort, output_dir)
    expected_images = int(len(cohort))
    complete = indexes["completed_images"] == expected_images and not failures
    summary_lines = [
        "STEP 5 FEATURE-EXTRACTION SUMMARY",
        "=================================",
        f"Requested images: {expected_images:,}",
        f"Completed images in feature store: {indexes['completed_images']:,}",
        f"Failed images in this run: {len(failures):,}",
        f"Total retained patches: {indexes['total_retained_patches']:,}",
        f"Preflight full cohort: {'YES' if preflight['full_decode_preflight'] else 'NO (limited smoke test)'}",
        f"Extraction complete: {'YES' if complete else 'NO'}",
        "",
        "APPROVED PREPROCESSING",
        "Left breasts unchanged; right breasts horizontally flipped.",
        f"CLAHE clipLimit={APPROVED_CLAHE_CLIP_LIMIT}, grid={CLAHE_TILE_GRID}.",
        f"Patch size={PATCH_SIZE}, stride={PATCH_STRIDE}, no padding.",
        f"Patch retained at >= {MIN_NONZERO_PATCH_PERCENT:.1f}% nonzero pixels.",
        "",
        "FEATURE EXTRACTOR",
        f"Frozen torchvision ResNet-50 weights={STEP5_WEIGHTS}.",
        f"Feature dimension={STEP5_FEATURE_DIM}.",
        f"Stored dtype={args.feature_dtype}; graph loader should cast to float32.",
        "No mammogram labels were used by the feature extractor.",
        "",
        "STORAGE",
        "Original PNG files modified: NO",
        "Full preprocessed mammograms saved: NO",
        "Individual patch PNG files saved: NO",
        f"Feature store: {h5_path}",
        f"Elapsed minutes: {(time.perf_counter() - start_time) / 60:.2f}",
    ]
    if warnings:
        summary_lines.extend(["", "WARNINGS", *warnings])
    summary_text = "\n".join(summary_lines)
    (output_dir / "step5_summary.txt").write_text(summary_text, encoding="utf-8")
    print(summary_text)
    if not complete:
        raise RuntimeError("Step 5 did not complete successfully; inspect failed_images.csv.")





# =============================================================================
# STEP 6: SPATIAL GRAPH CONSTRUCTION
"""Step 6: construct deterministic spatial graphs from Step 5 patch features."""


import argparse
import hashlib
import importlib.util
import json
import platform
import shutil
import sys
import time
import traceback
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection


RANDOM_SEED = 42
DEFAULT_K = 8
VISUAL_FEATURE_DIMENSION = 2048
POSITION_DIMENSION = 2
NODE_FEATURE_DIMENSION = VISUAL_FEATURE_DIMENSION + POSITION_DIMENSION
SCHEMA_VERSION = 1


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_hash(value: dict) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")


def build_pair_table(manifest: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    grouped = manifest.groupby(["StudyId", "Laterality"], sort=False)
    ordered_groups = sorted(
        grouped,
        key=lambda item: int(item[1]["ImageIndex"].min()),
    )
    for pair_index, ((study_id, laterality), group) in enumerate(ordered_groups):
        group = group.sort_values("View")
        views = set(group["View"].astype(str))
        if len(group) != 2 or views != {"CC", "MLO"}:
            raise RuntimeError(
                f"Invalid CC/MLO pair for StudyId={study_id}, Laterality={laterality}: "
                f"rows={len(group)}, views={sorted(views)}"
            )
        if group["Fold"].nunique() != 1 or group["Target"].nunique() != 1:
            raise RuntimeError(
                f"Fold/target mismatch inside StudyId={study_id}, Laterality={laterality}."
            )
        cc = group[group["View"].eq("CC")].iloc[0]
        mlo = group[group["View"].eq("MLO")].iloc[0]
        rows.append(
            {
                "PairIndex": pair_index,
                "PairKey": f"breast_{pair_index:06d}",
                "StudyId": str(study_id),
                "Laterality": str(laterality),
                "Fold": int(cc.Fold),
                "Target": int(cc.Target),
                "BreastBirads": str(cc.BreastBirads),
                "DensityName": str(cc.DensityName),
                "CCImageKey": str(cc.ImageKey),
                "MLOImageKey": str(mlo.ImageKey),
            }
        )
    return pd.DataFrame(rows)


def validate_step5_inputs(
    manifest_path: Path, feature_path: Path, step5_config_path: Path
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    if not manifest_path.exists() or not feature_path.exists() or not step5_config_path.exists():
        raise FileNotFoundError("Step 5 manifest, feature store, or configuration is missing.")
    manifest = pd.read_csv(manifest_path)
    required = {
        "ImageIndex",
        "ImageKey",
        "StudyId",
        "Laterality",
        "View",
        "Target",
        "Fold",
        "BreastBirads",
        "DensityName",
    }
    missing = sorted(required - set(manifest.columns))
    if missing:
        raise RuntimeError(f"Step 5 image manifest is missing columns: {missing}")
    if manifest["ImageKey"].duplicated().any():
        raise RuntimeError("Duplicate ImageKey values are present in the Step 5 manifest.")
    if manifest["ImageIndex"].duplicated().any():
        raise RuntimeError("Duplicate ImageIndex values are present in the Step 5 manifest.")
    if not set(manifest["View"].astype(str)).issubset({"CC", "MLO"}):
        raise RuntimeError("Unexpected mammography view is present in the Step 5 manifest.")
    if not set(manifest["Laterality"].astype(str)).issubset({"L", "R"}):
        raise RuntimeError("Unexpected laterality is present in the Step 5 manifest.")
    if (manifest.groupby("StudyId")["Fold"].nunique() > 1).any():
        raise RuntimeError("StudyId leakage across hold-out roles was detected in Step 5 inputs.")

    step5_config = json.loads(step5_config_path.read_text(encoding="utf-8"))
    with h5py.File(feature_path, "r") as features:
        image_groups = set(features["images"].keys())
        manifest_groups = set(manifest["ImageKey"].astype(str))
        if image_groups != manifest_groups:
            raise RuntimeError(
                "Step 5 feature groups do not exactly match the image manifest: "
                f"feature_only={len(image_groups - manifest_groups)}, "
                f"manifest_only={len(manifest_groups - image_groups)}"
            )
        if int(features.attrs.get("feature_dimension", -1)) != VISUAL_FEATURE_DIMENSION:
            raise RuntimeError("Step 5 feature dimension is not 2,048.")
        if len(features.get("_temporary", {})) != 0:
            raise RuntimeError("Step 5 feature store contains unfinished temporary groups.")

    pair_table = build_pair_table(manifest)
    if len(manifest) != 7456 or len(pair_table) != 3728:
        raise RuntimeError(
            f"Unexpected full-cohort counts: images={len(manifest)}, pairs={len(pair_table)}."
        )
    return manifest.sort_values("ImageIndex").reset_index(drop=True), pair_table, step5_config


def build_knn_edge_index(position: np.ndarray, k: int) -> np.ndarray:
    position = np.asarray(position, dtype=np.float32)
    if position.ndim != 2 or position.shape[1] != 2:
        raise ValueError(f"Expected normalized positions shaped (N, 2), got {position.shape}.")
    if not np.isfinite(position).all():
        raise ValueError("Non-finite normalized patch coordinates were found.")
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
        raise ValueError(f"Invalid edge_index shape: {edge_index.shape}")
    if edge_index.size:
        if int(edge_index.min()) < 0 or int(edge_index.max()) >= node_count:
            raise ValueError("An edge endpoint is outside the valid node range.")
        if np.any(edge_index[0] == edge_index[1]):
            raise ValueError("A self-edge was found.")
        pairs = edge_index.T
        if len(np.unique(pairs, axis=0)) != len(pairs):
            raise ValueError("Duplicate directed edges were found.")
        codes = np.sort(
            edge_index[0].astype(np.int64) * node_count + edge_index[1]
        )
        reverse_codes = np.sort(
            edge_index[1].astype(np.int64) * node_count + edge_index[0]
        )
        if not np.array_equal(codes, reverse_codes):
            raise ValueError("The edge set is not symmetric/undirected.")


def save_graph_group(
    edge_h5: h5py.File,
    image_key: str,
    edge_index: np.ndarray,
    node_count: int,
    k: int,
) -> None:
    temporary = edge_h5.require_group("_temporary")
    if image_key in temporary:
        del temporary[image_key]
    group = temporary.create_group(image_key)
    group.create_dataset("edge_index", data=edge_index, compression="lzf")
    group.attrs["NodeCount"] = int(node_count)
    group.attrs["DirectedEdgeCount"] = int(edge_index.shape[1])
    group.attrs["UndirectedEdgeCount"] = int(edge_index.shape[1] // 2)
    group.attrs["K"] = int(min(k, max(0, node_count - 1)))
    edge_h5.flush()
    edge_h5.move(f"_temporary/{image_key}", f"images/{image_key}")
    edge_h5.flush()


def make_graph_manifests(
    cohort: pd.DataFrame,
    pair_table: pd.DataFrame,
    feature_path: Path,
    edge_path: Path,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    pair_lookup = {}
    for pair in pair_table.itertuples(index=False):
        pair_lookup[str(pair.CCImageKey)] = str(pair.PairKey)
        pair_lookup[str(pair.MLOImageKey)] = str(pair.PairKey)

    graph_rows: list[dict] = []
    with h5py.File(feature_path, "r") as features, h5py.File(edge_path, "r") as edges:
        for row in cohort.itertuples(index=False):
            image_key = str(row.ImageKey)
            feature_group = features[f"images/{image_key}"]
            edge_group = edges[f"images/{image_key}"]
            node_count = int(feature_group["features"].shape[0])
            feature_dimension = int(feature_group["features"].shape[1])
            if feature_dimension != VISUAL_FEATURE_DIMENSION:
                raise RuntimeError(f"Unexpected feature width for {image_key}.")
            if feature_group["xy_normalized"].shape != (node_count, 2):
                raise RuntimeError(f"Coordinate/feature mismatch for {image_key}.")
            edge_index = edge_group["edge_index"][:]
            validate_edge_index(edge_index, node_count)
            graph_rows.append(
                {
                    "ImageIndex": int(row.ImageIndex),
                    "ImageKey": image_key,
                    "PairKey": pair_lookup[image_key],
                    "StudyId": str(row.StudyId),
                    "Laterality": str(row.Laterality),
                    "View": str(row.View),
                    "Fold": int(row.Fold),
                    "Target": int(row.Target),
                    "NodeCount": node_count,
                    "DirectedEdgeCount": int(edge_index.shape[1]),
                    "UndirectedEdgeCount": int(edge_index.shape[1] // 2),
                    "VisualFeatureDimension": VISUAL_FEATURE_DIMENSION,
                    "PositionDimension": POSITION_DIMENSION,
                    "NodeFeatureDimensionAtLoad": NODE_FEATURE_DIMENSION,
                    "FeatureH5Group": f"/images/{image_key}",
                    "EdgeH5Group": f"/images/{image_key}",
                }
            )
    graph_manifest = pd.DataFrame(graph_rows).sort_values("ImageIndex")
    graph_manifest.to_csv(output_dir / "graph_manifest.csv", index=False)

    graph_lookup = graph_manifest.set_index("ImageKey")
    pair_rows: list[dict] = []
    for pair in pair_table.itertuples(index=False):
        cc = graph_lookup.loc[str(pair.CCImageKey)]
        mlo = graph_lookup.loc[str(pair.MLOImageKey)]
        pair_rows.append(
            {
                **pair._asdict(),
                "CCNodeCount": int(cc.NodeCount),
                "MLONodeCount": int(mlo.NodeCount),
                "TotalNodeCount": int(cc.NodeCount + mlo.NodeCount),
                "CCDirectedEdgeCount": int(cc.DirectedEdgeCount),
                "MLODirectedEdgeCount": int(mlo.DirectedEdgeCount),
                "TotalDirectedEdgeCount": int(
                    cc.DirectedEdgeCount + mlo.DirectedEdgeCount
                ),
            }
        )
    breast_pairs = pd.DataFrame(pair_rows).sort_values("PairIndex")
    breast_pairs.to_csv(output_dir / "breast_pair_manifest.csv", index=False)
    return graph_manifest, breast_pairs


def save_graph_statistics(graph_manifest: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    grouping = ["Fold", "Target", "View", "Laterality"]
    if "SplitRole" in graph_manifest.columns:
        grouping.insert(0, "SplitRole")
    statistics = (
        graph_manifest.groupby(grouping)
        .agg(
            Graphs=("ImageKey", "count"),
            TotalNodes=("NodeCount", "sum"),
            MeanNodes=("NodeCount", "mean"),
            MinNodes=("NodeCount", "min"),
            MaxNodes=("NodeCount", "max"),
            TotalDirectedEdges=("DirectedEdgeCount", "sum"),
            MeanDirectedEdges=("DirectedEdgeCount", "mean"),
        )
        .reset_index()
    )
    statistics.to_csv(output_dir / "graph_statistics.csv", index=False)
    return statistics


def save_graph_qc(
    graph_manifest: pd.DataFrame,
    feature_path: Path,
    edge_path: Path,
    output_dir: Path,
) -> None:
    selected = (
        graph_manifest.sort_values(["Target", "View", "Laterality", "ImageIndex"])
        .groupby(["Target", "View"], sort=True)
        .head(1)
        .reset_index(drop=True)
    )
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    graph_axes = list(axes[:, :2].ravel())
    with h5py.File(feature_path, "r") as features, h5py.File(edge_path, "r") as edges:
        for axis, row in zip(graph_axes, selected.itertuples(index=False)):
            position = features[f"images/{row.ImageKey}/xy_normalized"][:]
            edge_index = edges[f"images/{row.ImageKey}/edge_index"][:]
            undirected = edge_index[:, edge_index[0] < edge_index[1]]
            segments = np.stack(
                [position[undirected[0]], position[undirected[1]]], axis=1
            )
            axis.add_collection(
                LineCollection(segments, colors="#9bb7c4", linewidths=0.35, alpha=0.55)
            )
            axis.scatter(
                position[:, 0],
                position[:, 1],
                c=position[:, 0],
                cmap="viridis",
                s=12,
                edgecolors="#17324d",
                linewidths=0.2,
                zorder=3,
            )
            axis.set_xlim(-0.03, 1.03)
            axis.set_ylim(1.03, -0.03)
            axis.set_aspect("equal", adjustable="box")
            axis.set_title(
                f"{row.View} | {row.Laterality} | Target {row.Target}\n"
                f"{row.NodeCount} nodes, {row.UndirectedEdgeCount} undirected edges"
            )
            axis.set_xlabel("normalized x")
            axis.set_ylabel("normalized y")

    axes[0, 2].hist(graph_manifest["NodeCount"], bins=30, color="#168a92")
    axes[0, 2].set_title("Nodes per view graph")
    axes[0, 2].set_xlabel("node count")
    axes[0, 2].set_ylabel("graphs")
    axes[1, 2].hist(
        graph_manifest["UndirectedEdgeCount"], bins=30, color="#244c7c"
    )
    axes[1, 2].set_title("Undirected edges per view graph")
    axes[1, 2].set_xlabel("edge count")
    axes[1, 2].set_ylabel("graphs")
    fig.suptitle("Step 6 graph-construction QC", fontsize=16, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=1.4, w_pad=1.2)
    fig.savefig(output_dir / "graph_qc.png", dpi=170)
    plt.close(fig)


def validate_final_outputs(
    graph_manifest: pd.DataFrame,
    breast_pairs: pd.DataFrame,
    full_run: bool,
) -> list[str]:
    errors: list[str] = []
    if graph_manifest["ImageKey"].duplicated().any():
        errors.append("Duplicate graph ImageKey values")
    if breast_pairs["PairKey"].duplicated().any():
        errors.append("Duplicate breast PairKey values")
    if not (graph_manifest["NodeCount"] > 0).all():
        errors.append("At least one empty view graph")
    if graph_manifest["PairKey"].nunique() != len(breast_pairs):
        errors.append("Graph-to-breast-pair mapping mismatch")
    if (graph_manifest.groupby("StudyId")["Fold"].nunique() > 1).any():
        errors.append("StudyId leakage across hold-out roles")
    if not (breast_pairs["CCImageKey"].notna() & breast_pairs["MLOImageKey"].notna()).all():
        errors.append("Missing CC or MLO graph reference")
    if full_run:
        expected = {
            "view_graphs": 7456,
            "pairs": 3728,
            "nodes": 602682,
            "positive_pairs": 95,
        }
        actual = {
            "view_graphs": int(len(graph_manifest)),
            "pairs": int(len(breast_pairs)),
            "nodes": int(graph_manifest["NodeCount"].sum()),
            "positive_pairs": int(breast_pairs["Target"].sum()),
        }
        for name, expected_value in expected.items():
            if actual[name] != expected_value:
                errors.append(f"{name}: expected {expected_value}, got {actual[name]}")
    return errors


def run_step6_graph_construction(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    data_root = Path(args.data_root).resolve()
    step5_dir = (
        Path(args.step5_dir).resolve()
        if args.step5_dir
        else data_root / "results" / "step5_feature_extraction"
    )
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else data_root / "results" / "step6_graph_construction"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = step5_dir / "image_manifest.csv"
    feature_path = step5_dir / "features.h5"
    step5_config_path = step5_dir / "preprocessing_config.json"

    print("=" * 78)
    print("STEP 6 - SPATIAL GRAPH CONSTRUCTION")
    print(f"Step 5 input: {step5_dir}")
    print(f"Output: {output_dir}")
    print("=" * 78)

    manifest, all_pairs, step5_config = validate_step5_inputs(
        manifest_path, feature_path, step5_config_path
    )
    selected_pairs = (
        all_pairs.iloc[: args.max_pairs].copy()
        if args.max_pairs is not None
        else all_pairs.copy()
    )
    selected_keys = set(selected_pairs["CCImageKey"]) | set(selected_pairs["MLOImageKey"])
    cohort = manifest[manifest["ImageKey"].isin(selected_keys)].copy()
    cohort = cohort.sort_values("ImageIndex").reset_index(drop=True)

    base_config = {
        "schema_version": SCHEMA_VERSION,
        "random_seed": RANDOM_SEED,
        "graph_unit": "one spatial graph per mammogram view",
        "sample_unit": "paired CC and MLO graphs for one StudyId and Laterality",
        "edge_rule": "symmetric k-nearest neighbours in normalized patch coordinates",
        "k": int(args.k),
        "self_edges": False,
        "duplicate_edges": False,
        "cross_view_patch_edges": False,
        "visual_feature_dimension": VISUAL_FEATURE_DIMENSION,
        "position_dimension": POSITION_DIMENSION,
        "node_feature_dimension_at_load": NODE_FEATURE_DIMENSION,
        "step5_config_sha256": str(step5_config["config_sha256"]),
        "step5_manifest_sha256": sha256_file(manifest_path),
    }
    graph_config_sha256 = json_hash(base_config)
    graph_config = {
        **base_config,
        "graph_config_sha256": graph_config_sha256,
        "step5_feature_file": str(feature_path),
        "step5_manifest_file": str(manifest_path),
        "graph_edge_file": str(output_dir / "graph_edges.h5"),
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "h5py": h5py.__version__,
            "torch": __import__("torch").__version__,
            "torch_geometric": __import__("torch_geometric").__version__,
        },
    }
    write_json(output_dir / "graph_config.json", graph_config)

    edge_path = output_dir / "graph_edges.h5"
    failures: list[dict] = []
    completed_new = 0
    resumed = 0
    with h5py.File(feature_path, "r") as features, h5py.File(edge_path, "a") as edges:
        existing_hash = edges.attrs.get("graph_config_sha256")
        if existing_hash is not None and str(existing_hash) != graph_config_sha256:
            raise RuntimeError(
                "Existing graph_edges.h5 uses a different configuration. Use a new output directory."
            )
        edges.attrs["graph_config_sha256"] = graph_config_sha256
        edges.attrs["step5_config_sha256"] = str(step5_config["config_sha256"])
        edges.attrs["k"] = int(args.k)
        edges.attrs["edge_semantics"] = "directed storage of symmetric undirected kNN"
        images = edges.require_group("images")
        temporary = edges.require_group("_temporary")
        for key in list(temporary.keys()):
            del temporary[key]

        for position, row in enumerate(cohort.itertuples(index=False), start=1):
            image_key = str(row.ImageKey)
            if image_key in images:
                resumed += 1
                continue
            try:
                feature_group = features[f"images/{image_key}"]
                node_count = int(feature_group["features"].shape[0])
                if feature_group["features"].shape[1] != VISUAL_FEATURE_DIMENSION:
                    raise ValueError("Feature dimension is not 2,048.")
                normalized_position = feature_group["xy_normalized"][:]
                if normalized_position.shape != (node_count, 2):
                    raise ValueError("Feature and coordinate counts do not match.")
                edge_index = build_knn_edge_index(normalized_position, args.k)
                validate_edge_index(edge_index, node_count)
                save_graph_group(edges, image_key, edge_index, node_count, args.k)
                completed_new += 1
            except Exception as error:
                failures.append(
                    {
                        "ImageKey": image_key,
                        "Error": f"{type(error).__name__}: {error}",
                        "Traceback": traceback.format_exc(),
                    }
                )
            if position % 500 == 0 or position == len(cohort):
                print(
                    f"Graphs {position:,}/{len(cohort):,} | new={completed_new:,} "
                    f"resumed={resumed:,} failed={len(failures):,}"
                )

    pd.DataFrame(failures, columns=["ImageKey", "Error", "Traceback"]).to_csv(
        output_dir / "failed_graphs.csv", index=False
    )
    if failures:
        raise RuntimeError(f"Step 6 graph construction failed for {len(failures)} images.")

    graph_manifest, breast_pairs = make_graph_manifests(
        cohort, selected_pairs, feature_path, edge_path, output_dir
    )
    save_graph_statistics(graph_manifest, output_dir)
    save_graph_qc(graph_manifest, feature_path, edge_path, output_dir)
    full_run = args.max_pairs is None
    validation_errors = validate_final_outputs(graph_manifest, breast_pairs, full_run)
    elapsed = time.perf_counter() - started
    summary = [
        "STEP 6 GRAPH-CONSTRUCTION SUMMARY",
        "=================================",
        f"Requested view graphs: {len(cohort):,}",
        f"Completed view graphs: {len(graph_manifest):,}",
        f"CC-MLO breast-pair samples: {len(breast_pairs):,}",
        f"Total nodes: {int(graph_manifest['NodeCount'].sum()):,}",
        f"Total directed edges: {int(graph_manifest['DirectedEdgeCount'].sum()):,}",
        f"Total undirected edges: {int(graph_manifest['UndirectedEdgeCount'].sum()):,}",
        f"k-nearest neighbours: {args.k}",
        f"Visual features per node: {VISUAL_FEATURE_DIMENSION:,}",
        f"Position values appended at load time: {POSITION_DIMENSION}",
        f"Node feature dimension at load time: {NODE_FEATURE_DIMENSION:,}",
        f"Positive breast-pair samples: {int(breast_pairs['Target'].sum()):,}",
        f"Failed graphs: {len(failures):,}",
        f"Full cohort: {'YES' if full_run else 'NO (smoke test)'}",
        f"Validation passed: {'YES' if not validation_errors else 'NO'}",
        "",
        "GRAPH DESIGN",
        "One graph was created per CC or MLO image.",
        "Edges connect spatially nearby patches within the same view only.",
        "CC and MLO graphs are paired at breast level; no naive cross-view patch edges were added.",
        "The Step 5 ResNet-50 features remain in features.h5 and were not duplicated.",
        "",
        "INTEGRITY",
        "Step 5 feature file modified: NO",
        "Original mammogram files opened: NO",
        "Model trained: NO",
        "StudyId leakage across hold-out roles: 0",
        f"Elapsed seconds: {elapsed:.2f}",
    ]
    if validation_errors:
        summary.extend(["", "VALIDATION ERRORS", *validation_errors])
    (output_dir / "step6_summary.txt").write_text(
        "\n".join(summary) + "\n", encoding="utf-8"
    )
    print("\n".join(summary))
    if validation_errors:
        raise RuntimeError("Step 6 validation failed; inspect step6_summary.txt.")





# =============================================================================
# STEP 6/8 SUPPORT: PYTORCH GRAPH DATASET
"""PyTorch Geometric loader for the Step 6 paired mammography graphs.

Each dataset item contains two view-level graphs (CC and MLO) for one breast.
The 2,048 ResNet-50 features remain in the Step 5 HDF5 file; normalized patch
coordinates are appended at load time, giving 2,050 node features.
"""


import json
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data


class MammographyGraphPairDataset(Dataset):
    """Lazily load paired CC/MLO graphs without duplicating Step 5 features."""

    def __init__(
        self,
        step6_dir: str | Path,
        folds: Iterable[int] | None = None,
        targets: Iterable[int] | None = None,
        include_position_in_x: bool = True,
    ) -> None:
        self.step6_dir = Path(step6_dir).resolve()
        self.pairs = pd.read_csv(self.step6_dir / "breast_pair_manifest.csv")
        if folds is not None:
            self.pairs = self.pairs[self.pairs["Fold"].isin(list(folds))]
        if targets is not None:
            self.pairs = self.pairs[self.pairs["Target"].isin(list(targets))]
        self.pairs = self.pairs.reset_index(drop=True)
        self.include_position_in_x = bool(include_position_in_x)

        graph_config = json.loads(
            (self.step6_dir / "graph_config.json").read_text(encoding="utf-8")
        )
        self.feature_h5_path = Path(graph_config["step5_feature_file"])
        self.edge_h5_path = self.step6_dir / "graph_edges.h5"
        self._feature_h5: h5py.File | None = None
        self._edge_h5: h5py.File | None = None

    def __len__(self) -> int:
        return int(len(self.pairs))

    @property
    def node_feature_dimension(self) -> int:
        return 2050 if self.include_position_in_x else 2048

    def _ensure_open(self) -> None:
        if self._feature_h5 is None:
            self._feature_h5 = h5py.File(self.feature_h5_path, "r")
        if self._edge_h5 is None:
            self._edge_h5 = h5py.File(self.edge_h5_path, "r")

    def _load_view(self, image_key: str, view: str) -> Data:
        self._ensure_open()
        assert self._feature_h5 is not None
        assert self._edge_h5 is not None

        feature_group = self._feature_h5[f"images/{image_key}"]
        edge_group = self._edge_h5[f"images/{image_key}"]
        visual_features = feature_group["features"][:].astype(np.float32)
        position = feature_group["xy_normalized"][:].astype(np.float32)
        edge_index = edge_group["edge_index"][:].astype(np.int64)
        node_features = (
            np.concatenate([visual_features, position], axis=1)
            if self.include_position_in_x
            else visual_features
        )
        return Data(
            x=torch.from_numpy(node_features),
            edge_index=torch.from_numpy(edge_index),
            pos=torch.from_numpy(position),
            image_key=str(image_key),
            view=str(view),
        )

    def __getitem__(self, index: int) -> dict:
        row = self.pairs.iloc[int(index)]
        return {
            "cc": self._load_view(str(row.CCImageKey), "CC"),
            "mlo": self._load_view(str(row.MLOImageKey), "MLO"),
            "y": torch.tensor(int(row.Target), dtype=torch.long),
            "fold": torch.tensor(int(row.Fold), dtype=torch.long),
            "pair_key": str(row.PairKey),
            "study_id": str(row.StudyId),
            "laterality": str(row.Laterality),
        }

    def close(self) -> None:
        if self._feature_h5 is not None:
            self._feature_h5.close()
            self._feature_h5 = None
        if self._edge_h5 is not None:
            self._edge_h5.close()
            self._edge_h5 = None

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_feature_h5"] = None
        state["_edge_h5"] = None
        return state

    def __del__(self) -> None:
        self.close()




# =============================================================================
# STEP 7/8 SUPPORT: PAIRED GRAPHSAGE MODEL
"""Paired CC-MLO GraphSAGE classifier for breast-level prediction."""


import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import (
    GATv2Conv,
    GINConv,
    GPSConv,
    SAGEConv,
    global_add_pool,
)
from torch_geometric.utils import degree, softmax, to_dense_batch


class AttentionPool(nn.Module):
    """Attention-weighted graph pooling with accessible node weights."""

    def __init__(self, hidden_dimension: int) -> None:
        super().__init__()
        gate_hidden = max(32, hidden_dimension // 4)
        self.gate = nn.Sequential(
            nn.Linear(hidden_dimension, gate_hidden),
            nn.Tanh(),
            nn.Linear(gate_hidden, 1),
        )

    def forward(
        self, node_features: torch.Tensor, batch: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.gate(node_features).squeeze(-1)
        weights = softmax(logits, batch)
        pooled = global_add_pool(weights.unsqueeze(-1) * node_features, batch)
        return pooled, weights


class SharedViewGraphEncoder(nn.Module):
    """Encode either a CC or MLO patch graph using shared parameters."""

    def __init__(
        self,
        input_dimension: int = 2050,
        hidden_dimension: int = 256,
        layers: int = 3,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        if layers < 2:
            raise ValueError("GraphSAGE requires at least two message-passing layers.")
        self.input_projection = nn.Linear(input_dimension, hidden_dimension)
        self.convolutions = nn.ModuleList(
            [SAGEConv(hidden_dimension, hidden_dimension) for _ in range(layers)]
        )
        self.normalizations = nn.ModuleList(
            [nn.LayerNorm(hidden_dimension) for _ in range(layers)]
        )
        self.dropout = float(dropout)
        self.pool = AttentionPool(hidden_dimension)

    def forward(self, graph) -> tuple[torch.Tensor, torch.Tensor]:
        node_features = F.gelu(self.input_projection(graph.x))
        for convolution, normalization in zip(
            self.convolutions, self.normalizations
        ):
            residual = node_features
            update = convolution(node_features, graph.edge_index)
            node_features = normalization(residual + F.gelu(update))
            node_features = F.dropout(
                node_features, p=self.dropout, training=self.training
            )
        graph_embedding, attention = self.pool(node_features, graph.batch)
        return graph_embedding, attention


class PairedGraphSAGE(nn.Module):
    """Classify one breast from its paired CC and MLO patch graphs."""

    def __init__(
        self,
        input_dimension: int = 2050,
        hidden_dimension: int = 256,
        graph_layers: int = 3,
        fusion_dimension: int = 256,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.encoder = SharedViewGraphEncoder(
            input_dimension=input_dimension,
            hidden_dimension=hidden_dimension,
            layers=graph_layers,
            dropout=dropout,
        )
        fusion_input_dimension = hidden_dimension * 4
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dimension, fusion_dimension),
            nn.LayerNorm(fusion_dimension),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dimension, fusion_dimension // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dimension // 2, 1),
        )

    def forward(
        self, cc_graph, mlo_graph, return_details: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        cc_embedding, cc_attention = self.encoder(cc_graph)
        mlo_embedding, mlo_attention = self.encoder(mlo_graph)
        fused = torch.cat(
            [
                cc_embedding,
                mlo_embedding,
                torch.abs(cc_embedding - mlo_embedding),
                cc_embedding * mlo_embedding,
            ],
            dim=1,
        )
        logits = self.fusion(fused).squeeze(-1)
        if return_details:
            return {
                "logits": logits,
                "cc_embedding": cc_embedding,
                "mlo_embedding": mlo_embedding,
                "cc_attention": cc_attention,
                "mlo_attention": mlo_attention,
            }
        return logits


class SharedViewGATv2Encoder(nn.Module):
    """Encode either mammography view with shared multi-head GATv2 layers."""

    def __init__(
        self,
        input_dimension: int = 2050,
        hidden_dimension: int = 256,
        layers: int = 3,
        heads: int = 4,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        if layers < 2:
            raise ValueError("GATv2 requires at least two message-passing layers.")
        if hidden_dimension % heads != 0:
            raise ValueError("GATv2 hidden dimension must be divisible by heads.")
        self.input_projection = nn.Linear(input_dimension, hidden_dimension)
        head_dimension = hidden_dimension // heads
        self.convolutions = nn.ModuleList(
            [
                GATv2Conv(
                    hidden_dimension,
                    head_dimension,
                    heads=heads,
                    concat=True,
                    dropout=dropout,
                    add_self_loops=True,
                )
                for _ in range(layers)
            ]
        )
        self.normalizations = nn.ModuleList(
            [nn.LayerNorm(hidden_dimension) for _ in range(layers)]
        )
        self.dropout = float(dropout)
        self.pool = AttentionPool(hidden_dimension)

    def forward(self, graph) -> tuple[torch.Tensor, torch.Tensor]:
        node_features = F.gelu(self.input_projection(graph.x))
        for convolution, normalization in zip(
            self.convolutions, self.normalizations
        ):
            residual = node_features
            update = convolution(node_features, graph.edge_index)
            node_features = normalization(residual + F.gelu(update))
            node_features = F.dropout(
                node_features, p=self.dropout, training=self.training
            )
        graph_embedding, attention = self.pool(node_features, graph.batch)
        return graph_embedding, attention


class PairedGATv2(nn.Module):
    """Classify one breast from paired CC and MLO patch graphs using GATv2."""

    def __init__(
        self,
        input_dimension: int = 2050,
        hidden_dimension: int = 256,
        graph_layers: int = 3,
        fusion_dimension: int = 256,
        heads: int = 4,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.encoder = SharedViewGATv2Encoder(
            input_dimension=input_dimension,
            hidden_dimension=hidden_dimension,
            layers=graph_layers,
            heads=heads,
            dropout=dropout,
        )
        fusion_input_dimension = hidden_dimension * 4
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dimension, fusion_dimension),
            nn.LayerNorm(fusion_dimension),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dimension, fusion_dimension // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dimension // 2, 1),
        )

    def forward(
        self, cc_graph, mlo_graph, return_details: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        cc_embedding, cc_attention = self.encoder(cc_graph)
        mlo_embedding, mlo_attention = self.encoder(mlo_graph)
        fused = torch.cat(
            [
                cc_embedding,
                mlo_embedding,
                torch.abs(cc_embedding - mlo_embedding),
                cc_embedding * mlo_embedding,
            ],
            dim=1,
        )
        logits = self.fusion(fused).squeeze(-1)
        if return_details:
            return {
                "logits": logits,
                "cc_embedding": cc_embedding,
                "mlo_embedding": mlo_embedding,
                "cc_attention": cc_attention,
                "mlo_attention": mlo_attention,
            }
        return logits


class SharedViewGINEncoder(nn.Module):
    """Encode either mammography view with shared GIN layers."""

    def __init__(
        self,
        input_dimension: int = 2050,
        hidden_dimension: int = 256,
        layers: int = 3,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        if layers < 2:
            raise ValueError("GIN requires at least two message-passing layers.")
        self.input_projection = nn.Linear(input_dimension, hidden_dimension)
        self.convolutions = nn.ModuleList(
            [
                GINConv(
                    nn.Sequential(
                        nn.Linear(hidden_dimension, hidden_dimension),
                        nn.GELU(),
                        nn.Linear(hidden_dimension, hidden_dimension),
                    ),
                    train_eps=True,
                )
                for _ in range(layers)
            ]
        )
        self.normalizations = nn.ModuleList(
            [nn.LayerNorm(hidden_dimension) for _ in range(layers)]
        )
        self.dropout = float(dropout)
        self.pool = AttentionPool(hidden_dimension)

    def forward(self, graph) -> tuple[torch.Tensor, torch.Tensor]:
        node_features = F.gelu(self.input_projection(graph.x))
        for convolution, normalization in zip(
            self.convolutions, self.normalizations
        ):
            residual = node_features
            update = convolution(node_features, graph.edge_index)
            node_features = normalization(residual + F.gelu(update))
            node_features = F.dropout(
                node_features, p=self.dropout, training=self.training
            )
        graph_embedding, attention = self.pool(node_features, graph.batch)
        return graph_embedding, attention


class PairedGIN(nn.Module):
    """Classify one breast from paired CC and MLO patch graphs using GIN."""

    def __init__(
        self,
        input_dimension: int = 2050,
        hidden_dimension: int = 256,
        graph_layers: int = 3,
        fusion_dimension: int = 256,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.encoder = SharedViewGINEncoder(
            input_dimension=input_dimension,
            hidden_dimension=hidden_dimension,
            layers=graph_layers,
            dropout=dropout,
        )
        fusion_input_dimension = hidden_dimension * 4
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dimension, fusion_dimension),
            nn.LayerNorm(fusion_dimension),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dimension, fusion_dimension // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dimension // 2, 1),
        )

    def forward(
        self, cc_graph, mlo_graph, return_details: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        cc_embedding, cc_attention = self.encoder(cc_graph)
        mlo_embedding, mlo_attention = self.encoder(mlo_graph)
        fused = torch.cat(
            [
                cc_embedding,
                mlo_embedding,
                torch.abs(cc_embedding - mlo_embedding),
                cc_embedding * mlo_embedding,
            ],
            dim=1,
        )
        logits = self.fusion(fused).squeeze(-1)
        if return_details:
            return {
                "logits": logits,
                "cc_embedding": cc_embedding,
                "mlo_embedding": mlo_embedding,
                "cc_attention": cc_attention,
                "mlo_attention": mlo_attention,
            }
        return logits


class SharedViewGraphGPSEncoder(nn.Module):
    """Encode either view using local GIN and global transformer attention."""

    def __init__(
        self,
        input_dimension: int = 2050,
        hidden_dimension: int = 160,
        layers: int = 3,
        heads: int = 4,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        if layers < 2:
            raise ValueError("GraphGPS requires at least two layers.")
        if hidden_dimension % heads != 0:
            raise ValueError(
                "GraphGPS hidden dimension must be divisible by attention heads."
            )
        self.input_projection = nn.Linear(input_dimension, hidden_dimension)
        self.layers = nn.ModuleList()
        for _ in range(layers):
            local_mlp = nn.Sequential(
                nn.Linear(hidden_dimension, hidden_dimension),
                nn.GELU(),
                nn.Linear(hidden_dimension, hidden_dimension),
            )
            local_conv = GINConv(local_mlp, train_eps=True)
            self.layers.append(
                GPSConv(
                    channels=hidden_dimension,
                    conv=local_conv,
                    heads=heads,
                    dropout=dropout,
                    act="gelu",
                    norm="layer_norm",
                    attn_type="multihead",
                )
            )
        self.pool = AttentionPool(hidden_dimension)

    def forward(self, graph) -> tuple[torch.Tensor, torch.Tensor]:
        node_features = F.gelu(self.input_projection(graph.x))
        for layer in self.layers:
            node_features = layer(
                node_features,
                graph.edge_index,
                batch=graph.batch,
            )
        graph_embedding, attention = self.pool(node_features, graph.batch)
        return graph_embedding, attention


class PairedGraphGPS(nn.Module):
    """Classify one breast from paired CC and MLO graphs using GraphGPS."""

    def __init__(
        self,
        input_dimension: int = 2050,
        hidden_dimension: int = 160,
        graph_layers: int = 3,
        fusion_dimension: int = 256,
        heads: int = 4,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.encoder = SharedViewGraphGPSEncoder(
            input_dimension=input_dimension,
            hidden_dimension=hidden_dimension,
            layers=graph_layers,
            heads=heads,
            dropout=dropout,
        )
        fusion_input_dimension = hidden_dimension * 4
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dimension, fusion_dimension),
            nn.LayerNorm(fusion_dimension),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dimension, fusion_dimension // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dimension // 2, 1),
        )

    def forward(
        self, cc_graph, mlo_graph, return_details: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        cc_embedding, cc_attention = self.encoder(cc_graph)
        mlo_embedding, mlo_attention = self.encoder(mlo_graph)
        fused = torch.cat(
            [
                cc_embedding,
                mlo_embedding,
                torch.abs(cc_embedding - mlo_embedding),
                cc_embedding * mlo_embedding,
            ],
            dim=1,
        )
        logits = self.fusion(fused).squeeze(-1)
        if return_details:
            return {
                "logits": logits,
                "cc_embedding": cc_embedding,
                "mlo_embedding": mlo_embedding,
                "cc_attention": cc_attention,
                "mlo_attention": mlo_attention,
            }
        return logits


class GraphormerBlock(nn.Module):
    """Global transformer block with learned graph-distance attention bias."""

    def __init__(
        self,
        hidden_dimension: int,
        heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.heads = int(heads)
        self.attention = nn.MultiheadAttention(
            hidden_dimension,
            heads,
            dropout=dropout,
            batch_first=True,
        )
        self.normalization1 = nn.LayerNorm(hidden_dimension)
        self.normalization2 = nn.LayerNorm(hidden_dimension)
        feedforward_dimension = hidden_dimension * 4
        self.feedforward = nn.Sequential(
            nn.Linear(hidden_dimension, feedforward_dimension),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward_dimension, hidden_dimension),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        dense_features: torch.Tensor,
        valid_mask: torch.Tensor,
        spatial_bias: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, node_count, _ = dense_features.shape
        attention_mask = (
            spatial_bias.permute(0, 3, 1, 2)
            .contiguous()
            .view(batch_size * self.heads, node_count, node_count)
        )
        padding_mask = torch.zeros(
            valid_mask.shape,
            dtype=dense_features.dtype,
            device=dense_features.device,
        )
        padding_mask = padding_mask.masked_fill(~valid_mask, float("-inf"))
        attended, _ = self.attention(
            dense_features,
            dense_features,
            dense_features,
            attn_mask=attention_mask,
            key_padding_mask=padding_mask,
            need_weights=False,
        )
        dense_features = self.normalization1(
            dense_features + self.dropout(attended)
        )
        dense_features = self.normalization2(
            dense_features + self.dropout(self.feedforward(dense_features))
        )
        return dense_features


_GRAPHORMER_SHORTEST_PATH_MEMORY: dict[str, dict[str, torch.Tensor]] = {}


class SharedViewGraphormerEncoder(nn.Module):
    """Encode a view with coordinate, centrality, and shortest-path structure."""

    def __init__(
        self,
        input_dimension: int = 2050,
        hidden_dimension: int = 144,
        layers: int = 3,
        heads: int = 4,
        dropout: float = 0.30,
        maximum_degree: int = 64,
        maximum_spatial_distance: int = 16,
        structural_cache_path: str | Path | None = None,
    ) -> None:
        super().__init__()
        if layers < 2:
            raise ValueError("Graphormer requires at least two layers.")
        if hidden_dimension % heads != 0:
            raise ValueError(
                "Graphormer hidden dimension must be divisible by attention heads."
            )
        if input_dimension < 3:
            raise ValueError("Graphormer expects visual features plus x/y position.")
        self.visual_dimension = input_dimension - 2
        self.maximum_degree = int(maximum_degree)
        self.maximum_spatial_distance = int(maximum_spatial_distance)
        self.heads = int(heads)
        self.structural_cache_path = (
            Path(structural_cache_path).resolve()
            if structural_cache_path is not None
            else None
        )
        cache_key = (
            str(self.structural_cache_path)
            if self.structural_cache_path is not None
            else "__runtime_fallback__"
        )
        self._shortest_path_cache = (
            _GRAPHORMER_SHORTEST_PATH_MEMORY.setdefault(cache_key, {})
        )
        self._structural_h5: h5py.File | None = None
        self.visual_projection = nn.Linear(
            self.visual_dimension,
            hidden_dimension,
        )
        self.coordinate_projection = nn.Sequential(
            nn.Linear(2, hidden_dimension),
            nn.GELU(),
            nn.Linear(hidden_dimension, hidden_dimension),
        )
        self.degree_embedding = nn.Embedding(
            self.maximum_degree + 1,
            hidden_dimension,
        )
        self.spatial_embedding = nn.Embedding(
            self.maximum_spatial_distance + 2,
            heads,
        )
        self.blocks = nn.ModuleList(
            [
                GraphormerBlock(
                    hidden_dimension=hidden_dimension,
                    heads=heads,
                    dropout=dropout,
                )
                for _ in range(layers)
            ]
        )
        self.pool = AttentionPool(hidden_dimension)
    def _shortest_path_matrix(
        self,
        image_key: str,
        node_count: int,
        local_edge_index: torch.Tensor,
    ) -> torch.Tensor:
        cached = self._shortest_path_cache.get(image_key)
        if cached is not None and cached.shape == (node_count, node_count):
            return cached
        if self.structural_cache_path is not None:
            if self._structural_h5 is None:
                self._structural_h5 = h5py.File(
                    self.structural_cache_path,
                    "r",
                )
            dataset_path = f"images/{image_key}/spatial_pos"
            if dataset_path not in self._structural_h5:
                raise RuntimeError(
                    f"Graphormer structural cache is missing {image_key}."
                )
            cached = torch.from_numpy(
                self._structural_h5[dataset_path][:].astype(np.uint8)
            )
            if cached.shape != (node_count, node_count):
                raise RuntimeError(
                    f"Graphormer structural-cache shape mismatch for {image_key}."
                )
            self._shortest_path_cache[image_key] = cached
            return cached
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import shortest_path

        edges = local_edge_index.detach().cpu().numpy()
        adjacency = csr_matrix(
            (
                np.ones(edges.shape[1], dtype=np.uint8),
                (edges[0], edges[1]),
            ),
            shape=(node_count, node_count),
        )
        distances = shortest_path(
            adjacency,
            directed=False,
            unweighted=True,
        )
        unreachable_bucket = self.maximum_spatial_distance + 1
        distances = np.where(
            np.isfinite(distances),
            np.minimum(distances, self.maximum_spatial_distance),
            unreachable_bucket,
        ).astype(np.uint8)
        cached = torch.from_numpy(distances)
        self._shortest_path_cache[image_key] = cached
        return cached

    def __del__(self) -> None:
        if self._structural_h5 is not None:
            self._structural_h5.close()
            self._structural_h5 = None

    def _batch_spatial_positions(
        self,
        graph,
        maximum_nodes: int,
    ) -> torch.Tensor:
        graph_count = int(graph.ptr.numel() - 1)
        image_keys = list(graph.image_key)
        matrices: list[torch.Tensor] = []
        for graph_index in range(graph_count):
            start = int(graph.ptr[graph_index])
            end = int(graph.ptr[graph_index + 1])
            node_count = end - start
            edge_mask = (
                (graph.edge_index[0] >= start)
                & (graph.edge_index[0] < end)
            )
            local_edges = graph.edge_index[:, edge_mask] - start
            matrix = self._shortest_path_matrix(
                str(image_keys[graph_index]),
                node_count,
                local_edges,
            )
            padded = torch.full(
                (maximum_nodes, maximum_nodes),
                self.maximum_spatial_distance + 1,
                dtype=torch.long,
            )
            padded[:node_count, :node_count] = matrix.to(torch.long)
            matrices.append(padded)
        return torch.stack(matrices).to(graph.x.device)

    def forward(self, graph) -> tuple[torch.Tensor, torch.Tensor]:
        centrality = degree(
            graph.edge_index[0],
            num_nodes=graph.x.shape[0],
            dtype=torch.long,
        ).clamp(max=self.maximum_degree)
        coordinates = graph.pos.to(graph.x.dtype)
        node_features = (
            self.visual_projection(graph.x[:, : self.visual_dimension])
            + self.coordinate_projection(coordinates)
            + self.degree_embedding(centrality)
        )
        dense_features, valid_mask = to_dense_batch(
            node_features,
            graph.batch,
        )
        maximum_nodes = int(dense_features.shape[1])
        spatial_positions = self._batch_spatial_positions(
            graph,
            maximum_nodes,
        )
        spatial_bias = self.spatial_embedding(spatial_positions)
        for block in self.blocks:
            dense_features = block(
                dense_features,
                valid_mask,
                spatial_bias,
            )
        node_features = dense_features[valid_mask]
        graph_embedding, attention = self.pool(node_features, graph.batch)
        return graph_embedding, attention


class PairedGraphormer(nn.Module):
    """Classify paired CC/MLO graphs with shared Graphormer encoding."""

    def __init__(
        self,
        input_dimension: int = 2050,
        hidden_dimension: int = 144,
        graph_layers: int = 3,
        fusion_dimension: int = 256,
        heads: int = 4,
        dropout: float = 0.30,
        maximum_spatial_distance: int = 16,
        structural_cache_path: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.encoder = SharedViewGraphormerEncoder(
            input_dimension=input_dimension,
            hidden_dimension=hidden_dimension,
            layers=graph_layers,
            heads=heads,
            dropout=dropout,
            maximum_spatial_distance=maximum_spatial_distance,
            structural_cache_path=structural_cache_path,
        )
        fusion_input_dimension = hidden_dimension * 4
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dimension, fusion_dimension),
            nn.LayerNorm(fusion_dimension),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dimension, fusion_dimension // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dimension // 2, 1),
        )

    def forward(
        self, cc_graph, mlo_graph, return_details: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        cc_embedding, cc_attention = self.encoder(cc_graph)
        mlo_embedding, mlo_attention = self.encoder(mlo_graph)
        fused = torch.cat(
            [
                cc_embedding,
                mlo_embedding,
                torch.abs(cc_embedding - mlo_embedding),
                cc_embedding * mlo_embedding,
            ],
            dim=1,
        )
        logits = self.fusion(fused).squeeze(-1)
        if return_details:
            return {
                "logits": logits,
                "cc_embedding": cc_embedding,
                "mlo_embedding": mlo_embedding,
                "cc_attention": cc_attention,
                "mlo_attention": mlo_attention,
            }
        return logits


def build_step8_graph_model(
    args: argparse.Namespace,
    model_architecture: str,
) -> nn.Module:
    """Build a controlled Step 8 graph architecture with identical fusion."""
    common = {
        "input_dimension": 2050,
        "hidden_dimension": args.hidden_dimension,
        "graph_layers": args.graph_layers,
        "fusion_dimension": args.fusion_dimension,
        "dropout": args.dropout,
    }
    if model_architecture == "graphsage":
        return PairedGraphSAGE(**common)
    if model_architecture == "gatv2":
        return PairedGATv2(**common, heads=4)
    if model_architecture == "gin":
        return PairedGIN(**common)
    if model_architecture == "graphgps":
        graphgps_common = dict(common)
        graphgps_common["hidden_dimension"] = args.graphgps_hidden_dimension
        return PairedGraphGPS(**graphgps_common, heads=args.graphgps_heads)
    if model_architecture == "graphormer":
        graphormer_common = dict(common)
        graphormer_common["hidden_dimension"] = args.graphormer_hidden_dimension
        return PairedGraphormer(
            **graphormer_common,
            heads=args.graphormer_heads,
            maximum_spatial_distance=args.graphormer_maximum_spatial_distance,
            structural_cache_path=args.graphormer_structural_cache,
        )
    raise ValueError(f"Unsupported Step 8 graph architecture: {model_architecture}")





# =============================================================================
# STEP 8: ONE-FOLD TRAINING AND EVALUATION
"""Train the approved hold-out paired CC-MLO GraphSAGE model."""


import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
)
from torch.nn import functional as F
from torch_geometric.loader import DataLoader



HOLDOUT_SPLIT = {
    "training": [1, 2],
    "validation": 3,
    "test": 3,
}

# Separate final experiment.  This constant deliberately does not replace the
# historical two-way Step 8 definition above, so all earlier results remain
# reproducible and cannot be confused with the independent three-way protocol.
MAMMO_TR_INDEPENDENT_HOLDOUT_SPLIT = {
    "experiment_name": "Mammo-tr Independent Three-Way 60/20/20 Hold-out",
    "experiment_code": "mammo_tr_independent_60_20_20_holdout",
    "training": [1],
    "validation": 2,
    "test": 3,
}
# A one-entry mapping is retained only to minimize changes in the training API.
# It is one fixed hold-out experiment; there is no fold rotation or K-fold mean.
HOLDOUT_RUNS = {1: HOLDOUT_SPLIT}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def import_dataset(step6_dir: Path):
    """Return the in-file graph dataset class (step6_dir kept for API compatibility)."""
    return MammographyGraphPairDataset


def make_loader(dataset, batch_size: int, shuffle: bool, device: torch.device):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=device.type == "cuda",
        # Dataset/provenance metadata is useful for auditing but is not a model
        # input. Original graphs do not carry this optional key, so excluding it
        # also keeps mixed original/augmented PyG batches structurally uniform.
        exclude_keys=["feature_variant"],
    )


class PositiveAwareIndexSampler(torch.utils.data.Sampler):
    """Arrange indices so every mini-batch has one positive and the rest negatives."""

    def __init__(
        self,
        targets: np.ndarray,
        batch_size: int,
        seed: int,
    ) -> None:
        targets = np.asarray(targets, dtype=np.int64)
        if targets.ndim != 1:
            raise ValueError("Positive-aware sampler targets must be one-dimensional.")
        if batch_size < 2:
            raise ValueError("Positive-aware batches require batch_size >= 2.")
        self.positive_indices = np.flatnonzero(targets == 1).astype(np.int64)
        self.negative_indices = np.flatnonzero(targets == 0).astype(np.int64)
        if not len(self.positive_indices) or not len(self.negative_indices):
            raise ValueError("Positive-aware sampling requires both target classes.")
        self.batch_size = int(batch_size)
        self.negatives_per_batch = self.batch_size - 1
        self.batch_count = int(
            math.ceil(len(self.negative_indices) / self.negatives_per_batch)
        )
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.batch_count * self.batch_size

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        negatives_needed = self.batch_count * self.negatives_per_batch
        negative_stream: list[np.ndarray] = []
        remaining = negatives_needed
        while remaining > 0:
            permutation = rng.permutation(self.negative_indices)
            take = min(remaining, len(permutation))
            negative_stream.append(permutation[:take])
            remaining -= take
        negatives = np.concatenate(negative_stream)
        positives = rng.choice(
            self.positive_indices,
            size=self.batch_count,
            replace=self.batch_count > len(self.positive_indices),
        )
        ordered: list[int] = []
        for batch_index in range(self.batch_count):
            batch = [int(positives[batch_index])]
            start = batch_index * self.negatives_per_batch
            batch.extend(
                map(
                    int,
                    negatives[start : start + self.negatives_per_batch],
                )
            )
            rng.shuffle(batch)
            ordered.extend(batch)
        return iter(ordered)


def make_positive_aware_loader(
    dataset,
    batch_size: int,
    device: torch.device,
    seed: int,
):
    sampler = PositiveAwareIndexSampler(
        dataset.pairs["Target"].to_numpy(dtype=np.int64),
        batch_size=batch_size,
        seed=seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
        exclude_keys=["feature_variant"],
    )
    return loader, sampler


def class_balanced_binary_weights(
    negatives: int,
    positives: int,
    beta: float,
) -> tuple[float, float]:
    """Return normalized negative/positive weights from effective sample counts."""
    if negatives <= 0 or positives <= 0:
        raise ValueError("Both classes are required for class-balanced weights.")
    if not 0.0 <= beta < 1.0:
        raise ValueError("Class-balance beta must satisfy 0 <= beta < 1.")
    raw_negative = (1.0 - beta) / (1.0 - beta**negatives)
    raw_positive = (1.0 - beta) / (1.0 - beta**positives)
    normalization = 2.0 / (raw_negative + raw_positive)
    return (
        float(raw_negative * normalization),
        float(raw_positive * normalization),
    )


def binary_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float,
    negative_weight: float,
    positive_weight: float,
) -> torch.Tensor:
    """Numerically stable binary focal loss with explicit class weights."""
    targets = targets.float()
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probabilities = torch.sigmoid(logits)
    probability_true_class = (
        targets * probabilities + (1.0 - targets) * (1.0 - probabilities)
    )
    class_weights = (
        targets * float(positive_weight)
        + (1.0 - targets) * float(negative_weight)
    )
    focal_factor = (1.0 - probability_true_class).clamp_min(0.0).pow(gamma)
    return (class_weights * focal_factor * bce).mean()


def move_batch(batch: dict, device: torch.device) -> tuple:
    return (
        batch["cc"].to(device, non_blocking=True),
        batch["mlo"].to(device, non_blocking=True),
        batch["y"].to(device, non_blocking=True).float(),
    )


def choose_validation_threshold(targets: np.ndarray, probabilities: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(targets, probabilities)
    if thresholds.size == 0:
        return 0.5
    f1_values = 2 * precision[:-1] * recall[:-1] / (
        precision[:-1] + recall[:-1] + 1e-12
    )
    return float(thresholds[int(np.nanargmax(f1_values))])


def classification_metrics(
    targets: np.ndarray, probabilities: np.ndarray, threshold: float
) -> dict:
    predictions = (probabilities >= threshold).astype(np.int64)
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
        "roc_auc": float(roc_auc_score(targets, probabilities)),
        "pr_auc": float(average_precision_score(targets, probabilities)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(targets, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "precision": float(precision),
        "f1": float(f1_score(targets, predictions, zero_division=0)),
        "f2": float(f2),
        "mcc": float(matthews_corrcoef(targets, predictions)),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def choose_validation_threshold_policies(
    targets: np.ndarray,
    probabilities: np.ndarray,
    minimum_specificity: float = 0.90,
) -> dict[str, dict]:
    """Select all Step 9 policies using validation labels and scores only."""
    targets = np.asarray(targets, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=float)
    if targets.shape != probabilities.shape or targets.ndim != 1:
        raise ValueError("Validation targets and probabilities must be matching 1-D arrays.")
    if targets.size == 0 or not np.isfinite(probabilities).all():
        raise ValueError("Validation probabilities must be non-empty and finite.")
    if not 0.0 <= minimum_specificity <= 1.0:
        raise ValueError("minimum_specificity must be between 0 and 1.")

    # Unique scores cover every distinct classification. The value above the
    # maximum also represents the valid all-negative operating point.
    thresholds = np.append(
        np.unique(probabilities),
        np.nextafter(float(np.max(probabilities)), math.inf),
    )
    candidates: list[dict] = []
    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(np.int64)
        tn, fp, fn, tp = confusion_matrix(
            targets, predictions, labels=[0, 1]
        ).ravel()
        precision = tp / (tp + fp) if tp + fp else 0.0
        sensitivity = tp / (tp + fn) if tp + fn else 0.0
        specificity = tn / (tn + fp) if tn + fp else 0.0
        f1 = (
            2.0 * precision * sensitivity / (precision + sensitivity)
            if precision + sensitivity
            else 0.0
        )
        f2 = (
            5.0 * precision * sensitivity / (4.0 * precision + sensitivity)
            if precision + sensitivity
            else 0.0
        )
        candidates.append(
            {
                "threshold": float(threshold),
                "precision": float(precision),
                "sensitivity": float(sensitivity),
                "specificity": float(specificity),
                "f1": float(f1),
                "f2": float(f2),
            }
        )

    # Clinical tie-breaks prefer sensitivity first, then specificity.
    maximum_f1 = max(
        candidates,
        key=lambda row: (
            row["f1"],
            row["sensitivity"],
            row["specificity"],
            -row["threshold"],
        ),
    )
    maximum_f2 = max(
        candidates,
        key=lambda row: (
            row["f2"],
            row["sensitivity"],
            row["specificity"],
            -row["threshold"],
        ),
    )
    feasible = [
        row for row in candidates if row["specificity"] >= minimum_specificity
    ]
    maximum_sensitivity = max(
        feasible,
        key=lambda row: (
            row["sensitivity"],
            row["specificity"],
            row["precision"],
            -row["threshold"],
        ),
    )
    return {
        "maximum_f1": maximum_f1,
        "maximum_f2": maximum_f2,
        "maximum_sensitivity_at_minimum_specificity": maximum_sensitivity,
    }


@torch.no_grad()
def evaluate(model, loader, device: torch.device, pos_weight: torch.Tensor) -> dict:
    model.eval()
    losses: list[float] = []
    all_targets: list[np.ndarray] = []
    all_probabilities: list[np.ndarray] = []
    all_pair_keys: list[str] = []
    for batch in loader:
        cc_graph, mlo_graph, targets = move_batch(batch, device)
        logits = model(cc_graph, mlo_graph)
        loss = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=pos_weight
        )
        losses.append(float(loss.item()) * int(targets.numel()))
        all_targets.append(targets.detach().cpu().numpy().astype(np.int64))
        all_probabilities.append(torch.sigmoid(logits).detach().cpu().numpy())
        pair_keys = batch["pair_key"]
        all_pair_keys.extend(
            [str(pair_keys)] if isinstance(pair_keys, str) else map(str, pair_keys)
        )
    targets = np.concatenate(all_targets)
    probabilities = np.concatenate(all_probabilities)
    return {
        "loss": float(sum(losses) / len(targets)),
        "targets": targets,
        "probabilities": probabilities,
        "pair_keys": all_pair_keys,
        "roc_auc": float(roc_auc_score(targets, probabilities)),
        "pr_auc": float(average_precision_score(targets, probabilities)),
    }


@torch.no_grad()
def evaluate_focal(
    model,
    loader,
    device: torch.device,
    gamma: float,
    negative_weight: float,
    positive_weight: float,
) -> dict:
    model.eval()
    losses: list[float] = []
    all_targets: list[np.ndarray] = []
    all_probabilities: list[np.ndarray] = []
    all_pair_keys: list[str] = []
    for batch in loader:
        cc_graph, mlo_graph, targets = move_batch(batch, device)
        logits = model(cc_graph, mlo_graph)
        loss = binary_focal_loss(
            logits,
            targets,
            gamma=gamma,
            negative_weight=negative_weight,
            positive_weight=positive_weight,
        )
        losses.append(float(loss.item()) * int(targets.numel()))
        all_targets.append(targets.detach().cpu().numpy().astype(np.int64))
        all_probabilities.append(torch.sigmoid(logits).detach().cpu().numpy())
        pair_keys = batch["pair_key"]
        all_pair_keys.extend(
            [str(pair_keys)] if isinstance(pair_keys, str) else map(str, pair_keys)
        )
    targets = np.concatenate(all_targets)
    probabilities = np.concatenate(all_probabilities)
    return {
        "loss": float(sum(losses) / len(targets)),
        "targets": targets,
        "probabilities": probabilities,
        "pair_keys": all_pair_keys,
        "roc_auc": float(roc_auc_score(targets, probabilities)),
        "pr_auc": float(average_precision_score(targets, probabilities)),
    }


def train_step8_run(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    data_root = Path(args.data_root).resolve()
    step6_dir = (
        Path(args.step6_dir).resolve()
        if args.step6_dir
        else data_root / "results" / "step6_graph_construction"
    )
    run_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else data_root / "results" / "step8_holdout_gnn_training" / f"run_{args.run}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    role = HOLDOUT_RUNS[args.run]
    Dataset = import_dataset(step6_dir)
    train_dataset = Dataset(step6_dir, folds=role["training"])
    validation_dataset = Dataset(step6_dir, folds=[role["validation"]])
    test_dataset = Dataset(step6_dir, folds=[role["test"]])

    train_targets = train_dataset.pairs["Target"].to_numpy(dtype=np.int64)
    positives = int(train_targets.sum())
    negatives = int(len(train_targets) - positives)
    if positives == 0:
        raise RuntimeError("The training split contains no positive samples.")
    device = torch.device(
        args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    pos_weight = torch.tensor(negatives / positives, dtype=torch.float32, device=device)
    train_loader = make_loader(train_dataset, args.batch_size, True, device)
    validation_loader = make_loader(
        validation_dataset, args.batch_size, False, device
    )
    test_loader = make_loader(test_dataset, args.batch_size, False, device)

    model = PairedGraphSAGE(
        input_dimension=2050,
        hidden_dimension=args.hidden_dimension,
        graph_layers=args.graph_layers,
        fusion_dimension=args.fusion_dimension,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5, min_lr=1e-6
    )
    best_path = run_dir / "best_model.pt"
    last_path = run_dir / "last_checkpoint.pt"
    best_pr_auc = -math.inf
    epochs_without_improvement = 0
    history: list[dict] = []
    started = time.perf_counter()
    first_epoch = 1

    if args.resume and last_path.exists():
        resume_checkpoint = torch.load(
            last_path, map_location=device, weights_only=False
        )
        model.load_state_dict(resume_checkpoint["model_state"])
        optimizer.load_state_dict(resume_checkpoint["optimizer_state"])
        scheduler.load_state_dict(resume_checkpoint["scheduler_state"])
        best_pr_auc = float(resume_checkpoint["best_pr_auc"])
        epochs_without_improvement = int(
            resume_checkpoint["epochs_without_improvement"]
        )
        history_path = run_dir / "training_history.csv"
        if history_path.exists():
            history = pd.read_csv(history_path).to_dict("records")
        first_epoch = int(resume_checkpoint["epoch"]) + 1
        print(f"Resuming run {args.run} from epoch {first_epoch}.")

    for epoch in range(first_epoch, args.max_epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_count = 0
        for batch in train_loader:
            cc_graph, mlo_graph, targets = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(cc_graph, mlo_graph)
            loss = F.binary_cross_entropy_with_logits(
                logits, targets, pos_weight=pos_weight
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
            optimizer.step()
            train_loss_sum += float(loss.item()) * int(targets.numel())
            train_count += int(targets.numel())

        validation = evaluate(model, validation_loader, device, pos_weight)
        scheduler.step(validation["pr_auc"])
        row = {
            "epoch": epoch,
            "train_loss": train_loss_sum / train_count,
            "validation_loss": validation["loss"],
            "validation_roc_auc": validation["roc_auc"],
            "validation_pr_auc": validation["pr_auc"],
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(
            f"Epoch {epoch:03d} | train_loss={row['train_loss']:.5f} | "
            f"val_loss={row['validation_loss']:.5f} | "
            f"val_PR_AUC={row['validation_pr_auc']:.5f}"
        )
        if validation["pr_auc"] > best_pr_auc + args.minimum_delta:
            best_pr_auc = validation["pr_auc"]
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "validation_pr_auc": best_pr_auc,
                    "run": args.run,
                    "split_role": role,
                    "pos_weight": float(pos_weight.item()),
                },
                best_path,
            )
        else:
            epochs_without_improvement += 1
        pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)
        torch.save(
            {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "epoch": epoch,
                "best_pr_auc": best_pr_auc,
                "epochs_without_improvement": epochs_without_improvement,
                "run": args.run,
                "split_role": role,
            },
            last_path,
        )
        if epochs_without_improvement >= args.patience:
            print(f"Early stopping at epoch {epoch}.")
            break

    if not best_path.exists():
        raise RuntimeError("No best-model checkpoint was created.")
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    validation = evaluate(model, validation_loader, device, pos_weight)
    threshold = choose_validation_threshold(
        validation["targets"], validation["probabilities"]
    )
    validation_metrics = classification_metrics(
        validation["targets"], validation["probabilities"], threshold
    )
    test = evaluate(model, test_loader, device, pos_weight)
    test_metrics = classification_metrics(
        test["targets"], test["probabilities"], threshold
    )
    pd.DataFrame(
        {
            "PairKey": validation["pair_keys"],
            "Target": validation["targets"],
            "Probability": validation["probabilities"],
            "Prediction": (validation["probabilities"] >= threshold).astype(int),
        }
    ).to_csv(run_dir / "validation_predictions.csv", index=False)
    pd.DataFrame(
        {
            "PairKey": test["pair_keys"],
            "Target": test["targets"],
            "Probability": test["probabilities"],
            "Prediction": (test["probabilities"] >= threshold).astype(int),
        }
    ).to_csv(run_dir / "test_predictions.csv", index=False)
    result = {
        "run": args.run,
        "split_role": role,
        "seed": args.seed,
        "device": str(device),
        "training_pairs": len(train_dataset),
        "validation_pairs": len(validation_dataset),
        "test_pairs": len(test_dataset),
        "training_positive_pairs": positives,
        "training_negative_pairs": negatives,
        "positive_class_weight": float(pos_weight.item()),
        "best_epoch": int(checkpoint["epoch"]),
        "selection_metric": "validation_pr_auc",
        "threshold_selected_from": "validation_set_only",
        "validation": validation_metrics,
        "test": test_metrics,
        "elapsed_minutes": (time.perf_counter() - started) / 60.0,
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    train_dataset.close()
    validation_dataset.close()
    test_dataset.close()
    print(json.dumps(result, indent=2))





# =============================================================================
# STEP 8: HOLD-OUT RESULT REPORTING
"""Report the independent Step 8 hold-out test evaluation."""


import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


TEST_METRICS = [
    "roc_auc",
    "pr_auc",
    "accuracy",
    "balanced_accuracy",
    "f1",
    "mcc",
    "sensitivity",
    "specificity",
]


def pooled_metrics(predictions: pd.DataFrame) -> dict:
    targets = predictions["Target"].to_numpy(dtype=np.int64)
    probabilities = predictions["Probability"].to_numpy(dtype=float)
    labels = predictions["Prediction"].to_numpy(dtype=np.int64)
    tn, fp, fn, tp = confusion_matrix(targets, labels, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(targets, probabilities)),
        "pr_auc": float(average_precision_score(targets, probabilities)),
        "accuracy": float(accuracy_score(targets, labels)),
        "balanced_accuracy": float(balanced_accuracy_score(targets, labels)),
        "f1": float(f1_score(targets, labels, zero_division=0)),
        "mcc": float(matthews_corrcoef(targets, labels)),
        "sensitivity": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def save_training_curves(output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for run in sorted(HOLDOUT_RUNS):
        history = pd.read_csv(output_dir / f"run_{run}" / "training_history.csv")
        axes[0].plot(history.Epoch if "Epoch" in history else history.epoch, history.train_loss, label=f"Run {run}")
        axes[1].plot(history.epoch, history.validation_loss, label=f"Run {run}")
        axes[2].plot(history.epoch, history.validation_pr_auc, label=f"Run {run}")
    axes[0].set_title("Training loss")
    axes[1].set_title("Validation loss")
    axes[2].set_title("Validation PR-AUC")
    for axis in axes:
        axis.set_xlabel("epoch")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("weighted BCE")
    axes[1].set_ylabel("weighted BCE")
    axes[2].set_ylabel("PR-AUC")
    axes[2].legend(loc="best")
    fig.suptitle("Step 8 hold-out training history", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output_dir / "training_curves.png", dpi=170)
    plt.close(fig)


def save_roc_pr_curves(output_dir: Path, all_predictions: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for run, group in all_predictions.groupby("Run"):
        target = group.Target.to_numpy()
        probability = group.Probability.to_numpy()
        fpr, tpr, _ = roc_curve(target, probability)
        precision, recall, _ = precision_recall_curve(target, probability)
        axes[0].plot(fpr, tpr, alpha=0.75, label=f"Run {run}: {roc_auc_score(target, probability):.3f}")
        axes[1].plot(recall, precision, alpha=0.75, label=f"Run {run}: {average_precision_score(target, probability):.3f}")
    target = all_predictions.Target.to_numpy()
    probability = all_predictions.Probability.to_numpy()
    fpr, tpr, _ = roc_curve(target, probability)
    precision, recall, _ = precision_recall_curve(target, probability)
    axes[0].plot(fpr, tpr, color="black", linewidth=2.5, label=f"Pooled: {roc_auc_score(target, probability):.3f}")
    axes[1].plot(recall, precision, color="black", linewidth=2.5, label=f"Pooled: {average_precision_score(target, probability):.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
    axes[0].set_title("Independent test ROC curves")
    axes[1].set_title("Independent test precision-recall curves")
    axes[0].set_xlabel("false-positive rate")
    axes[0].set_ylabel("true-positive rate")
    axes[1].set_xlabel("recall")
    axes[1].set_ylabel("precision")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "test_roc_pr_curves.png", dpi=170)
    plt.close(fig)


def save_confusion_matrices(output_dir: Path, all_predictions: pd.DataFrame) -> None:
    fig, axis = plt.subplots(1, 1, figsize=(5.5, 5))
    matrix = confusion_matrix(
        all_predictions.Target, all_predictions.Prediction, labels=[0, 1]
    )
    axis.imshow(matrix, cmap="Blues")
    for row in range(2):
        for column in range(2):
            axis.text(column, row, f"{matrix[row, column]:,}", ha="center", va="center", fontsize=13)
    axis.set_title("Independent hold-out test set")
    axis.set_xticks([0, 1], ["Pred 0", "Pred 1"])
    axis.set_yticks([0, 1], ["True 0", "True 1"])
    fig.tight_layout()
    fig.savefig(output_dir / "test_confusion_matrices.png", dpi=170)
    plt.close(fig)


def aggregate(output_dir: Path) -> None:
    metric_rows: list[dict] = []
    prediction_frames: list[pd.DataFrame] = []
    for run in sorted(HOLDOUT_RUNS):
        run_dir = output_dir / f"run_{run}"
        required = [
            run_dir / "metrics.json",
            run_dir / "test_predictions.csv",
            run_dir / "training_history.csv",
        ]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Run {run} is incomplete: {missing}")
        result = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        row = {
            "Run": run,
            "TrainingSplitCode": result["split_role"]["training"][0],
            "ValidationSplitCode": result["split_role"]["validation"],
            "TestSplitCode": result["split_role"]["test"],
            "BestEpoch": result["best_epoch"],
            "PositiveClassWeight": result["positive_class_weight"],
            **{name: result["test"][name] for name in TEST_METRICS},
            **{name: result["test"][name] for name in ("tn", "fp", "fn", "tp")},
        }
        metric_rows.append(row)
        predictions = pd.read_csv(run_dir / "test_predictions.csv")
        predictions.insert(0, "Run", run)
        predictions.insert(1, "TestSplitCode", result["split_role"]["test"])
        prediction_frames.append(predictions)

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(output_dir / "holdout_test_metrics.csv", index=False)
    all_predictions = pd.concat(prediction_frames, ignore_index=True)
    if len(all_predictions) != 745 or all_predictions["PairKey"].nunique() != 745:
        raise RuntimeError(
            "The fixed hold-out test set must contain 745 unique breast pairs."
        )
    if int(all_predictions["Target"].sum()) != 19:
        raise RuntimeError("The fixed hold-out test set must contain 19 positives.")
    all_predictions.to_csv(output_dir / "holdout_test_predictions.csv", index=False)
    pooled = pooled_metrics(all_predictions)
    (output_dir / "pooled_test_metrics.json").write_text(
        json.dumps(pooled, indent=2), encoding="utf-8"
    )
    save_training_curves(output_dir)
    save_roc_pr_curves(output_dir, all_predictions)
    save_confusion_matrices(output_dir, all_predictions)

    summary = [
        "STEP 8 HOLD-OUT GNN TRAINING SUMMARY",
        "=====================================",
        "Model: PairedGraphSAGE",
        "Evaluation strategy: one fixed 60/20/20 hold-out split",
        "Independent test set: 745 breast pairs",
        "Positive test cases: 19",
        "",
        "INDEPENDENT HOLD-OUT TEST RESULTS",
    ]
    for name in TEST_METRICS:
        summary.append(f"{name}: {pooled[name]:.6f}")
    summary.extend(
        [
            "",
            f"Confusion matrix: TN={pooled['tn']}, FP={pooled['fp']}, FN={pooled['fn']}, TP={pooled['tp']}",
            "",
            "LEAKAGE POLICY",
            "Class weight computed from the training set only.",
            "Early stopping used the validation set only.",
            "Decision threshold selected from the validation set only.",
            "The test set was evaluated after model and threshold selection.",
        ]
    )
    (output_dir / "step8_summary.txt").write_text(
        "\n".join(summary) + "\n", encoding="utf-8"
    )
    print("\n".join(summary))


# =============================================================================
# STEP 9: VALIDATION-ONLY DECISION-THRESHOLD COMPARISON
# =============================================================================

STEP9_POLICIES = (
    "maximum_f1",
    "maximum_f2",
    "maximum_sensitivity_at_minimum_specificity",
)
STEP9_METRICS = (
    "threshold",
    "sensitivity",
    "specificity",
    "precision",
    "f1",
    "f2",
    "accuracy",
    "balanced_accuracy",
    "mcc",
    "roc_auc",
    "pr_auc",
)


def run_step9_threshold_comparison(args: argparse.Namespace) -> None:
    """Compare frozen validation-selected thresholds without retraining."""
    root = Path(args.data_root).resolve()
    step8_dir = (
        Path(args.step8_output).resolve()
        if args.step8_output
        else root / "results" / "step8_holdout_gnn_training"
    )
    output_dir = (
        Path(args.step9_output).resolve()
        if args.step9_output
        else root / "results" / "step9_holdout_threshold_comparison"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_runs = [args.run] if args.run is not None else sorted(HOLDOUT_RUNS)
    minimum_specificity = 0.90
    run_results: list[dict] = []

    for run in selected_runs:
        run_dir = step8_dir / f"run_{run}"
        validation_path = run_dir / "validation_predictions.csv"
        test_path = run_dir / "test_predictions.csv"
        missing = [
            str(path)
            for path in (validation_path, test_path)
            if not path.exists()
        ]
        if missing:
            raise FileNotFoundError(
                f"Step 8 Run {run} predictions are incomplete: {missing}"
            )

        validation_frame = pd.read_csv(validation_path)
        test_frame = pd.read_csv(test_path)
        validation_targets = validation_frame["Target"].to_numpy(dtype=np.int64)
        validation_probabilities = validation_frame["Probability"].to_numpy(
            dtype=float
        )
        test_targets = test_frame["Target"].to_numpy(dtype=np.int64)
        test_probabilities = test_frame["Probability"].to_numpy(dtype=float)
        selected = choose_validation_threshold_policies(
            validation_targets,
            validation_probabilities,
            minimum_specificity=minimum_specificity,
        )

        policies: dict[str, dict] = {}
        for policy in STEP9_POLICIES:
            threshold = selected[policy]["threshold"]
            policies[policy] = {
                "threshold_selected_from": "validation_set_only",
                "validation": classification_metrics(
                    validation_targets, validation_probabilities, threshold
                ),
                "test": classification_metrics(
                    test_targets, test_probabilities, threshold
                ),
            }
        run_results.append(
            {
                "run": run,
                "holdout_role": HOLDOUT_RUNS[run],
                "policies": policies,
            }
        )

    summary_by_policy: dict[str, dict] = {}
    for policy in STEP9_POLICIES:
        policy_summary: dict[str, dict] = {}
        for metric in STEP9_METRICS:
            values = np.asarray(
                [row["policies"][policy]["test"][metric] for row in run_results],
                dtype=float,
            )
            policy_summary[metric] = {
                "mean": float(values.mean()),
                "standard_deviation": (
                    float(values.std(ddof=1)) if len(values) > 1 else 0.0
                ),
            }
        policy_summary["total_confusion_matrix"] = {
            name: int(
                sum(row["policies"][policy]["test"][name] for row in run_results)
            )
            for name in ("tn", "fp", "fn", "tp")
        }
        summary_by_policy[policy] = policy_summary

    result = {
        "step": 9,
        "purpose": "validation-only decision-threshold comparison",
        "retraining_performed": False,
        "minimum_validation_specificity": minimum_specificity,
        "selection_policy": (
            "Every threshold is selected independently on its run's validation "
            "set, frozen, and then applied once to the independent test set."
        ),
        "test_data_used_for_threshold_selection": False,
        "runs": run_results,
        "test_summary_by_policy": summary_by_policy,
    }
    output_path = output_dir / "threshold_comparison.json"
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    policy_labels = {
        "maximum_f1": "Maximum F1",
        "maximum_f2": "Maximum F2",
        "maximum_sensitivity_at_minimum_specificity": (
            "Maximum sensitivity at validation specificity >= 90%"
        ),
    }
    summary_lines = [
        "STEP 9 VALIDATION-ONLY THRESHOLD COMPARISON",
        "================================================",
        f"Runs: {', '.join(map(str, selected_runs))}",
        "Retraining performed: NO",
        "Test data used for threshold selection: NO",
        "Each threshold was selected on the validation set and then frozen.",
        "",
        "PER-RUN VALIDATION-SELECTED THRESHOLDS",
    ]
    for row in run_results:
        thresholds = row["policies"]
        summary_lines.append(
            f"Run {row['run']}: "
            f"maximum F1={thresholds['maximum_f1']['test']['threshold']:.6f}, "
            f"maximum F2={thresholds['maximum_f2']['test']['threshold']:.6f}, "
            "maximum sensitivity at specificity >= 90%="
            f"{thresholds['maximum_sensitivity_at_minimum_specificity']['test']['threshold']:.6f}"
        )
    summary_lines.extend(["", "INDEPENDENT HOLD-OUT TEST RESULTS"])
    for policy in STEP9_POLICIES:
        summary = summary_by_policy[policy]
        matrix = summary["total_confusion_matrix"]
        summary_lines.extend(
            [
                "",
                policy_labels[policy],
                f"  Sensitivity: {summary['sensitivity']['mean']:.6f}",
                f"  Specificity: {summary['specificity']['mean']:.6f}",
                f"  Precision:   {summary['precision']['mean']:.6f}",
                f"  F1:          {summary['f1']['mean']:.6f}",
                f"  F2:          {summary['f2']['mean']:.6f}",
                "  Total confusion matrix: "
                f"TN={matrix['tn']}, FP={matrix['fp']}, "
                f"FN={matrix['fn']}, TP={matrix['tp']}",
            ]
        )
    summary_lines.extend(
        [
            "",
            "ROC-AUC and PR-AUC do not change between threshold policies.",
            "Detailed per-run validation and test metrics are in threshold_comparison.json.",
        ]
    )
    summary_path = output_dir / "step9_summary.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print("\n".join(summary_lines))
    print(f"Saved detailed results: {output_path}")
    print(f"Saved readable summary: {summary_path}")


# =============================================================================
# STEP 9.2-9.4: FOCAL-LOSS AND POSITIVE-AWARE TRAINING COMPARISON
# =============================================================================

STEP9_FOCAL_METHODS = (
    "class_balanced_focal",
    "positive_aware_focal",
)
STEP9_COMPARISON_METHODS = (
    "weighted_bce_baseline",
    *STEP9_FOCAL_METHODS,
)
STEP9_COMPARISON_METRICS = (
    "roc_auc",
    "pr_auc",
    "accuracy",
    "balanced_accuracy",
    "precision",
    "f1",
    "f2",
    "mcc",
    "sensitivity",
    "specificity",
)


def step9_focal_objective(
    method: str,
    negatives: int,
    positives: int,
    gamma: float,
    beta: float,
) -> dict:
    if method == "class_balanced_focal":
        negative_weight, positive_weight = class_balanced_binary_weights(
            negatives=negatives,
            positives=positives,
            beta=beta,
        )
        sampling = "ordinary_random"
    elif method == "positive_aware_focal":
        negative_weight, positive_weight = 1.0, 1.0
        sampling = "one_positive_and_batch_size_minus_one_negatives"
    else:
        raise ValueError(f"Unsupported Step 9 focal method: {method}")
    return {
        "method": method,
        "loss": "binary_focal_loss",
        "gamma": float(gamma),
        "class_balance_beta": float(beta) if method == "class_balanced_focal" else None,
        "negative_weight": float(negative_weight),
        "positive_weight": float(positive_weight),
        "sampling": sampling,
        "full_step8_pos_weight_used": False,
    }


def train_step9_focal_run(
    args: argparse.Namespace,
    method: str,
    output_root: Path,
) -> None:
    """Train one leakage-safe focal-loss hold-out run and test it once."""
    set_seed(args.seed)
    data_root = Path(args.data_root).resolve()
    step6_dir = (
        Path(args.step6_output).resolve()
        if args.step6_output
        else data_root / "results" / "step6_graph_construction"
    )
    run_dir = output_root / method / f"run_{args.run}"
    run_dir.mkdir(parents=True, exist_ok=True)
    role = HOLDOUT_RUNS[args.run]
    Dataset = import_dataset(step6_dir)
    train_dataset = Dataset(step6_dir, folds=role["training"])
    validation_dataset = Dataset(step6_dir, folds=[role["validation"]])
    test_dataset = Dataset(step6_dir, folds=[role["test"]])

    train_targets = train_dataset.pairs["Target"].to_numpy(dtype=np.int64)
    positives = int(train_targets.sum())
    negatives = int(len(train_targets) - positives)
    objective = step9_focal_objective(
        method,
        negatives=negatives,
        positives=positives,
        gamma=args.focal_gamma,
        beta=args.class_balance_beta,
    )
    device = torch.device(
        args.device
        if args.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if method == "positive_aware_focal":
        train_loader, train_sampler = make_positive_aware_loader(
            train_dataset,
            batch_size=args.gnn_batch_size,
            device=device,
            seed=args.seed,
        )
    else:
        train_loader = make_loader(
            train_dataset, args.gnn_batch_size, True, device
        )
        train_sampler = None
    validation_loader = make_loader(
        validation_dataset, args.gnn_batch_size, False, device
    )
    test_loader = make_loader(
        test_dataset, args.gnn_batch_size, False, device
    )

    model = PairedGraphSAGE(
        input_dimension=2050,
        hidden_dimension=args.hidden_dimension,
        graph_layers=args.graph_layers,
        fusion_dimension=args.fusion_dimension,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5, min_lr=1e-6
    )
    best_path = run_dir / "best_model.pt"
    last_path = run_dir / "last_checkpoint.pt"
    history_path = run_dir / "training_history.csv"
    best_pr_auc = -math.inf
    epochs_without_improvement = 0
    history: list[dict] = []
    first_epoch = 1
    started = time.perf_counter()

    if not args.no_resume and last_path.exists():
        resume_checkpoint = torch.load(
            last_path, map_location=device, weights_only=False
        )
        if resume_checkpoint.get("method") != method:
            raise RuntimeError("Step 9 checkpoint method does not match requested method.")
        model.load_state_dict(resume_checkpoint["model_state"])
        optimizer.load_state_dict(resume_checkpoint["optimizer_state"])
        scheduler.load_state_dict(resume_checkpoint["scheduler_state"])
        best_pr_auc = float(resume_checkpoint["best_pr_auc"])
        epochs_without_improvement = int(
            resume_checkpoint["epochs_without_improvement"]
        )
        if history_path.exists():
            history = pd.read_csv(history_path).to_dict("records")
        first_epoch = int(resume_checkpoint["epoch"]) + 1
        print(
            f"Resuming Step 9 {method} run {args.run} from epoch {first_epoch}."
        )

    for epoch in range(first_epoch, args.max_epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        train_loss_sum = 0.0
        train_count = 0
        train_positive_count = 0
        for batch in train_loader:
            cc_graph, mlo_graph, targets = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(cc_graph, mlo_graph)
            loss = binary_focal_loss(
                logits,
                targets,
                gamma=objective["gamma"],
                negative_weight=objective["negative_weight"],
                positive_weight=objective["positive_weight"],
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.gradient_clip
            )
            optimizer.step()
            count = int(targets.numel())
            train_loss_sum += float(loss.item()) * count
            train_count += count
            train_positive_count += int(targets.sum().item())

        validation = evaluate_focal(
            model,
            validation_loader,
            device,
            gamma=objective["gamma"],
            negative_weight=objective["negative_weight"],
            positive_weight=objective["positive_weight"],
        )
        scheduler.step(validation["pr_auc"])
        row = {
            "epoch": epoch,
            "train_loss": train_loss_sum / train_count,
            "training_samples_seen": train_count,
            "training_positive_samples_seen": train_positive_count,
            "validation_loss": validation["loss"],
            "validation_roc_auc": validation["roc_auc"],
            "validation_pr_auc": validation["pr_auc"],
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        if validation["pr_auc"] > best_pr_auc + args.minimum_delta:
            best_pr_auc = validation["pr_auc"]
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "validation_pr_auc": best_pr_auc,
                    "run": args.run,
                    "split_role": role,
                    "method": method,
                    "objective": objective,
                },
                best_path,
            )
        else:
            epochs_without_improvement += 1
        bar_width = 30
        completed_width = min(
            bar_width, int(round(bar_width * epoch / args.max_epochs))
        )
        progress_bar = "#" * completed_width + "-" * (bar_width - completed_width)
        print(
            f"[{progress_bar}] {epoch:03d}/{args.max_epochs:03d} | "
            f"{method} | hold-out run 1/1 | "
            f"train_loss={row['train_loss']:.5f} | "
            f"val_loss={row['validation_loss']:.5f} | "
            f"val_PR_AUC={row['validation_pr_auc']:.5f} | "
            f"best={best_pr_auc:.5f} | "
            f"early-stop={epochs_without_improvement}/{args.patience}",
            flush=True,
        )
        pd.DataFrame(history).to_csv(history_path, index=False)
        torch.save(
            {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "epoch": epoch,
                "best_pr_auc": best_pr_auc,
                "epochs_without_improvement": epochs_without_improvement,
                "run": args.run,
                "split_role": role,
                "method": method,
                "objective": objective,
            },
            last_path,
        )
        if epochs_without_improvement >= args.patience:
            print(f"Early stopping at epoch {epoch}.")
            break

    if not best_path.exists():
        raise RuntimeError("No Step 9 best-model checkpoint was created.")
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    validation = evaluate_focal(
        model,
        validation_loader,
        device,
        gamma=objective["gamma"],
        negative_weight=objective["negative_weight"],
        positive_weight=objective["positive_weight"],
    )
    threshold_policies = choose_validation_threshold_policies(
        validation["targets"], validation["probabilities"]
    )
    threshold = float(threshold_policies["maximum_f2"]["threshold"])
    validation_metrics = classification_metrics(
        validation["targets"], validation["probabilities"], threshold
    )

    # The test set is first evaluated only after checkpoint and threshold freeze.
    test = evaluate_focal(
        model,
        test_loader,
        device,
        gamma=objective["gamma"],
        negative_weight=objective["negative_weight"],
        positive_weight=objective["positive_weight"],
    )
    test_metrics = classification_metrics(
        test["targets"], test["probabilities"], threshold
    )
    validation_frame = pd.DataFrame(
        {
            "Method": method,
            "Run": args.run,
            "Fold": role["validation"],
            "PairKey": validation["pair_keys"],
            "Target": validation["targets"],
            "Probability": validation["probabilities"],
            "Threshold": threshold,
            "Prediction": (
                validation["probabilities"] >= threshold
            ).astype(int),
        }
    )
    test_frame = pd.DataFrame(
        {
            "Method": method,
            "Run": args.run,
            "Fold": role["test"],
            "PairKey": test["pair_keys"],
            "Target": test["targets"],
            "Probability": test["probabilities"],
            "Threshold": threshold,
            "Prediction": (test["probabilities"] >= threshold).astype(int),
        }
    )
    validation_frame.to_csv(
        run_dir / "validation_predictions.csv", index=False
    )
    test_frame.to_csv(run_dir / "test_predictions.csv", index=False)
    result = {
        "step": "9.2-9.4",
        "method": method,
        "run": args.run,
        "split_role": role,
        "seed": args.seed,
        "device": str(device),
        "training_pairs": len(train_dataset),
        "validation_pairs": len(validation_dataset),
        "test_pairs": len(test_dataset),
        "training_positive_pairs": positives,
        "training_negative_pairs": negatives,
        "objective": objective,
        "best_epoch": int(checkpoint["epoch"]),
        "selection_metric": "validation_pr_auc",
        "threshold_policy": "maximum_f2_on_validation_set",
        "test_used_during_training_or_selection": False,
        "validation": validation_metrics,
        "test": test_metrics,
        "elapsed_minutes": (time.perf_counter() - started) / 60.0,
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    if last_path.exists():
        last_path.unlink()
    train_dataset.close()
    validation_dataset.close()
    test_dataset.close()
    print(json.dumps(result, indent=2))


def step9_baseline_run_record(root: Path, run: int) -> tuple[dict, pd.DataFrame]:
    run_dir = root / "results" / "step8_holdout_gnn_training" / f"run_{run}"
    validation_frame = pd.read_csv(run_dir / "validation_predictions.csv")
    test_frame = pd.read_csv(run_dir / "test_predictions.csv")
    validation_targets = validation_frame["Target"].to_numpy(dtype=np.int64)
    validation_probabilities = validation_frame["Probability"].to_numpy(float)
    test_targets = test_frame["Target"].to_numpy(dtype=np.int64)
    test_probabilities = test_frame["Probability"].to_numpy(float)
    selected = choose_validation_threshold_policies(
        validation_targets, validation_probabilities
    )["maximum_f2"]
    threshold = float(selected["threshold"])
    validation_metrics = classification_metrics(
        validation_targets, validation_probabilities, threshold
    )
    test_metrics = classification_metrics(
        test_targets, test_probabilities, threshold
    )
    oof = pd.DataFrame(
        {
            "Method": "weighted_bce_baseline",
            "Run": run,
            "SplitCode": HOLDOUT_RUNS[run]["test"],
            "PairKey": test_frame["PairKey"].astype(str),
            "Target": test_targets,
            "Probability": test_probabilities,
            "Threshold": threshold,
            "Prediction": (test_probabilities >= threshold).astype(int),
        }
    )
    return (
        {
            "method": "weighted_bce_baseline",
            "run": run,
            "holdout_role": HOLDOUT_RUNS[run],
            "validation": validation_metrics,
            "test": test_metrics,
        },
        oof,
    )


def save_step9_focal_figures(
    comparison: pd.DataFrame,
    predictions: pd.DataFrame,
    output_dir: Path,
) -> None:
    labels = {
        "weighted_bce_baseline": "Weighted BCE",
        "class_balanced_focal": "Class-balanced focal",
        "positive_aware_focal": "Positive-aware focal",
    }
    methods = list(STEP9_COMPARISON_METHODS)
    x = np.arange(len(methods))
    metrics = ("pr_auc", "sensitivity", "specificity", "f2")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    width = 0.18
    for offset_index, metric in enumerate(metrics):
        values = [
            float(
                comparison.loc[comparison.Method.eq(method), f"{metric}_mean"].iloc[0]
            )
            for method in methods
        ]
        axes[0].bar(
            x + (offset_index - 1.5) * width,
            values,
            width=width,
            label=metric.replace("_", " ").upper(),
        )
    axes[0].set_xticks(x, [labels[method] for method in methods], rotation=12)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Hold-out test value")
    axes[0].set_title("Step 9 method comparison")
    axes[0].legend(fontsize=8)
    validation_values = [
        float(
            comparison.loc[
                comparison.Method.eq(method), "validation_pr_auc_mean"
            ].iloc[0]
        )
        for method in methods
    ]
    axes[1].bar(
        [labels[method] for method in methods],
        validation_values,
        color=["#6c757d", "#1f77b4", "#00897b"],
    )
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("Validation PR-AUC")
    axes[1].set_title("Selection metric (test not used)")
    axes[1].tick_params(axis="x", rotation=12)
    fig.tight_layout()
    fig.savefig(output_dir / "metric_comparison.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for axis, method in zip(axes, methods):
        frame = predictions[predictions.Method.eq(method)]
        matrix = confusion_matrix(
            frame.Target.to_numpy(dtype=int),
            frame.Prediction.to_numpy(dtype=int),
            labels=[0, 1],
        )
        axis.imshow(matrix, cmap="Blues")
        for row in range(2):
            for column in range(2):
                axis.text(
                    column,
                    row,
                    f"{matrix[row, column]:,}",
                    ha="center",
                    va="center",
                    fontsize=13,
                )
        axis.set_xticks([0, 1], ["Pred 0", "Pred 1"])
        axis.set_yticks([0, 1], ["True 0", "True 1"])
        axis.set_title(labels[method])
    fig.suptitle("Step 9 maximum-F2 test confusion matrices")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix_comparison.png", dpi=180)
    plt.close(fig)


def aggregate_step9_focal_comparison(
    root: Path,
    output_dir: Path,
) -> None:
    records_by_method: dict[str, list[dict]] = {
        method: [] for method in STEP9_COMPARISON_METHODS
    }
    prediction_frames: list[pd.DataFrame] = []
    for run in sorted(HOLDOUT_RUNS):
        baseline_record, baseline_predictions = step9_baseline_run_record(
            root, run
        )
        records_by_method["weighted_bce_baseline"].append(baseline_record)
        prediction_frames.append(baseline_predictions)
        for method in STEP9_FOCAL_METHODS:
            run_dir = output_dir / method / f"run_{run}"
            metrics = json.loads(
                (run_dir / "metrics.json").read_text(encoding="utf-8")
            )
            records_by_method[method].append(metrics)
            prediction_frames.append(pd.read_csv(run_dir / "test_predictions.csv"))

    all_predictions = pd.concat(prediction_frames, ignore_index=True)
    expected_pair_keys: set[str] | None = None
    expected_targets: dict[str, int] | None = None
    for method in STEP9_COMPARISON_METHODS:
        frame = all_predictions[all_predictions.Method.eq(method)].copy()
        if len(frame) != 745 or frame.PairKey.nunique() != 745:
            raise RuntimeError(
                f"{method} does not contain exactly 745 unique hold-out test pairs."
            )
        if int(frame.Target.sum()) != 19:
            raise RuntimeError(f"{method} does not contain all 19 test positives.")
        if not np.isfinite(frame.Probability.to_numpy(float)).all():
            raise RuntimeError(f"{method} contains non-finite probabilities.")
        pair_keys = set(frame.PairKey.astype(str))
        targets = dict(zip(frame.PairKey.astype(str), frame.Target.astype(int)))
        if expected_pair_keys is None:
            expected_pair_keys = pair_keys
            expected_targets = targets
        elif pair_keys != expected_pair_keys or targets != expected_targets:
            raise RuntimeError(f"{method} test cohort differs from the baseline.")

    summary_rows: list[dict] = []
    validation_pr_auc_means: dict[str, float] = {}
    for method in STEP9_COMPARISON_METHODS:
        records = records_by_method[method]
        row: dict[str, object] = {"Method": method}
        validation_values = np.asarray(
            [record["validation"]["pr_auc"] for record in records],
            dtype=float,
        )
        row["validation_pr_auc_mean"] = float(validation_values.mean())
        row["validation_pr_auc_sd"] = 0.0
        validation_pr_auc_means[method] = float(validation_values.mean())
        for metric in STEP9_COMPARISON_METRICS:
            values = np.asarray(
                [record["test"][metric] for record in records], dtype=float
            )
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_sd"] = 0.0
        for name in ("tn", "fp", "fn", "tp"):
            row[name] = int(sum(record["test"][name] for record in records))
        summary_rows.append(row)

    selected_method = max(
        STEP9_COMPARISON_METHODS,
        key=lambda method: validation_pr_auc_means[method],
    )
    comparison = pd.DataFrame(summary_rows)
    comparison["SelectedByValidationPRAUC"] = comparison.Method.eq(
        selected_method
    )
    comparison.to_csv(output_dir / "method_comparison.csv", index=False)
    all_predictions.to_csv(output_dir / "holdout_test_predictions.csv", index=False)
    detailed = {
        "step": "9.2-9.4",
        "candidate_selection_metric": "holdout_validation_pr_auc",
        "selected_method": selected_method,
        "test_data_used_for_method_selection": False,
        "threshold_policy": "maximum_f2_selected_on_validation_set",
        "methods": records_by_method,
        "integrity": {
            "test_pairs_per_method": 745,
            "positive_test_pairs_per_method": 19,
            "fixed_holdout_test_set": True,
            "cohorts_and_targets_match_between_methods": True,
        },
    }
    (output_dir / "step9_detailed_results.json").write_text(
        json.dumps(detailed, indent=2), encoding="utf-8"
    )
    save_step9_focal_figures(comparison, all_predictions, output_dir)

    labels = {
        "weighted_bce_baseline": "Weighted BCE baseline",
        "class_balanced_focal": "Class-balanced focal loss",
        "positive_aware_focal": "Positive-aware focal loss",
    }
    summary = [
        "STEP 9.2-9.4 FOCAL-LOSS MODEL-IMPROVEMENT SUMMARY",
        "====================================================",
        "Candidate methods: weighted BCE baseline, class-balanced focal, positive-aware focal",
        "GNN architecture changed: NO",
        "Step 5 features or Step 6 graphs changed: NO",
        "Checkpoint selection: validation PR-AUC only",
        "Threshold policy: maximum F2 on the validation set",
        "Test data used for training, checkpoint selection, threshold selection, or method selection: NO",
        f"Selected method by validation PR-AUC: {labels[selected_method]}",
        "",
        "INDEPENDENT HOLD-OUT TEST RESULTS",
    ]
    for method in STEP9_COMPARISON_METHODS:
        row = comparison[comparison.Method.eq(method)].iloc[0]
        summary.extend(
            [
                "",
                labels[method],
                f"  Validation PR-AUC: {row.validation_pr_auc_mean:.6f}",
                f"  Test PR-AUC:       {row.pr_auc_mean:.6f}",
                f"  Test ROC-AUC:      {row.roc_auc_mean:.6f}",
                f"  Sensitivity:       {row.sensitivity_mean:.6f}",
                f"  Specificity:       {row.specificity_mean:.6f}",
                f"  F2:                {row.f2_mean:.6f}",
                f"  MCC:               {row.mcc_mean:.6f}",
                f"  Total confusion: TN={int(row.tn)}, FP={int(row.fp)}, FN={int(row.fn)}, TP={int(row.tp)}",
            ]
        )
    summary.extend(
        [
            "",
            "INTEGRITY",
            "Each method tested the same 745 hold-out breast pairs: YES",
            "All 19 positive hold-out breast pairs present for every method: YES",
            "Test cohorts and targets identical between methods: YES",
            "Augmentation performed: NO",
            "TTA performed: NO",
        ]
    )
    (output_dir / "step9_summary.txt").write_text(
        "\n".join(summary) + "\n", encoding="utf-8"
    )
    print("\n".join(summary))


def run_step9_focal_comparison(args: argparse.Namespace) -> None:
    root = Path(args.data_root).resolve()
    output_dir = (
        Path(args.step9_model_output).resolve()
        if args.step9_model_output
        else root / "results" / "step9_holdout_model_improvement"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    methods = (
        list(STEP9_FOCAL_METHODS)
        if args.step9_method == "all"
        else [args.step9_method]
    )
    runs = [args.run] if args.run is not None else sorted(HOLDOUT_RUNS)
    config = {
        "step": "9.2-9.4",
        "methods": methods,
        "runs": runs,
        "seed": args.seed,
        "batch_size": args.gnn_batch_size,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "focal_gamma": args.focal_gamma,
        "class_balance_beta": args.class_balance_beta,
        "checkpoint_selection": "validation_pr_auc",
        "threshold_policy": "maximum_f2_on_validation",
        "resume": not args.no_resume,
    }
    (output_dir / "step9_run_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    for method in methods:
        for run in runs:
            metrics_path = output_dir / method / f"run_{run}" / "metrics.json"
            if metrics_path.exists():
                print(f"Step 9 {method} run {run} already complete; skipping.")
                continue
            run_args = argparse.Namespace(**vars(args))
            run_args.run = run
            print(f"\nStarting Step 9 {method} Run {run}")
            train_step9_focal_run(run_args, method, output_dir)

    complete = all(
        (output_dir / method / f"run_{run}" / "metrics.json").exists()
        for method in STEP9_FOCAL_METHODS
        for run in sorted(HOLDOUT_RUNS)
    )
    if complete:
        aggregate_step9_focal_comparison(root, output_dir)
    else:
        print(
            "Partial Step 9 focal run complete. Aggregation waits until both "
            "methods have completed the fixed hold-out run."
        )





# =============================================================================
# STEP 7: MODEL-DESIGN VALIDATION
"""Prepare and validate the Step 7 paired GNN model and training procedure."""


import argparse
import hashlib
import json
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch_geometric
from torch.nn import functional as F
from torch_geometric.data import Batch
from torch_geometric.nn import global_add_pool



def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_step7_model_design(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    root = Path(args.data_root).resolve()
    step6_dir = (
        Path(args.step6_dir).resolve()
        if args.step6_dir
        else root / "results" / "step6_graph_construction"
    )
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else root / "results" / "step7_gnn_model_design"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    required = [
        step6_dir / "graph_edges.h5",
        step6_dir / "breast_pair_manifest.csv",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing Step 6 inputs: {missing}")

    dataset = MammographyGraphPairDataset(step6_dir)
    if len(dataset) != 3728:
        raise RuntimeError(f"Expected 3,728 breast pairs, found {len(dataset)}.")
    negative_index = int(dataset.pairs.index[dataset.pairs.Target.eq(0)][0])
    positive_index = int(dataset.pairs.index[dataset.pairs.Target.eq(1)][0])
    negative = dataset[negative_index]
    positive = dataset[positive_index]
    cc_batch = Batch.from_data_list([negative["cc"], positive["cc"]])
    mlo_batch = Batch.from_data_list([negative["mlo"], positive["mlo"]])
    targets = torch.tensor([0.0, 1.0], dtype=torch.float32)
    device = torch.device(
        args.device
        if args.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = PairedGraphSAGE().to(device)
    cc_batch = cc_batch.to(device)
    mlo_batch = mlo_batch.to(device)
    targets = targets.to(device)
    model.train()
    details = model(cc_batch, mlo_batch, return_details=True)
    full_pos_weight = float(3633 / 95)
    loss = F.binary_cross_entropy_with_logits(
        details["logits"],
        targets,
        pos_weight=torch.tensor(full_pos_weight, device=device),
    )
    loss.backward()
    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.grad is not None
    ]
    gradients_finite = all(torch.isfinite(gradient).all() for gradient in gradients)
    nonzero_gradient_tensors = sum(bool(torch.any(gradient != 0)) for gradient in gradients)
    cc_attention_sums = global_add_pool(
        details["cc_attention"].unsqueeze(-1), cc_batch.batch
    ).squeeze(-1)
    mlo_attention_sums = global_add_pool(
        details["mlo_attention"].unsqueeze(-1), mlo_batch.batch
    ).squeeze(-1)
    attention_valid = bool(
        torch.allclose(cc_attention_sums, torch.ones_like(cc_attention_sums), atol=1e-5)
        and torch.allclose(
            mlo_attention_sums, torch.ones_like(mlo_attention_sums), atol=1e-5
        )
    )
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameter_count = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    smoke = {
        "passed": bool(
            details["logits"].shape == (2,)
            and torch.isfinite(details["logits"]).all()
            and torch.isfinite(loss)
            and gradients_finite
            and nonzero_gradient_tensors > 0
            and attention_valid
        ),
        "device": str(device),
        "batch_pairs": 2,
        "batch_targets": [0, 1],
        "cc_nodes": int(cc_batch.num_nodes),
        "mlo_nodes": int(mlo_batch.num_nodes),
        "cc_node_feature_shape": list(cc_batch.x.shape),
        "mlo_node_feature_shape": list(mlo_batch.x.shape),
        "logit_shape": list(details["logits"].shape),
        "logits_finite": bool(torch.isfinite(details["logits"]).all()),
        "loss": float(loss.detach().cpu()),
        "loss_finite": bool(torch.isfinite(loss)),
        "gradient_tensors": len(gradients),
        "nonzero_gradient_tensors": nonzero_gradient_tensors,
        "gradients_finite": gradients_finite,
        "attention_sums_equal_one": attention_valid,
        "parameter_count": int(parameter_count),
        "trainable_parameter_count": int(trainable_parameter_count),
    }
    if not smoke["passed"]:
        raise RuntimeError(f"Step 7 forward/backward smoke test failed: {smoke}")

    model_config = {
        "schema_version": 1,
        "model": "PairedGraphSAGE",
        "prediction_unit": "one StudyId-Laterality breast represented by paired CC and MLO graphs",
        "input": {
            "visual_features": 2048,
            "normalized_position_features": 2,
            "node_feature_dimension": 2050,
        },
        "shared_view_encoder": {
            "shared_weights_for_cc_and_mlo": True,
            "type": "GraphSAGE",
            "layers": 3,
            "hidden_dimension": 256,
            "residual_connections": True,
            "normalization": "LayerNorm",
            "activation": "GELU",
            "dropout": 0.30,
            "graph_pooling": "learned node-attention weighted sum",
        },
        "view_fusion": {
            "components": ["CC", "MLO", "absolute_difference", "elementwise_product"],
            "concatenated_dimension": 1024,
            "fusion_hidden_dimension": 256,
        },
        "output": "one breast-level binary logit",
        "training_procedure": {
            "loss": "BCEWithLogitsLoss with positive weight computed from the training set only",
            "optimizer": "AdamW",
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "batch_size": 8,
            "maximum_epochs": 100,
            "early_stopping_metric": "validation PR-AUC",
            "early_stopping_patience": 15,
            "gradient_clip_norm": 5.0,
            "decision_threshold": "selected on the validation set by maximum F1",
            "test_set_usage": "evaluated once after model and threshold selection",
        },
        "data_policy": {
            "augmentation": "none in Step 7 design",
            "feature_extractor_training": False,
            "graph_model_training_in_step7": False,
            "study_grouped_holdout_preserved": True,
        },
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "torch": torch.__version__,
            "torch_geometric": torch_geometric.__version__,
        },
    }
    (output_dir / "model_config.json").write_text(
        json.dumps(model_config, indent=2), encoding="utf-8"
    )
    (output_dir / "smoke_test.json").write_text(
        json.dumps(smoke, indent=2), encoding="utf-8"
    )
    split_rows = []
    for run, role in HOLDOUT_RUNS.items():
        training_pairs = dataset.pairs[dataset.pairs["Fold"].isin(role["training"])]
        validation_pairs = dataset.pairs[
            dataset.pairs["Fold"].eq(role["validation"])
        ]
        test_pairs = dataset.pairs[dataset.pairs["Fold"].eq(role["test"])]
        training_positives = int(training_pairs["Target"].sum())
        training_negatives = int(len(training_pairs) - training_positives)
        split_rows.append(
            {
                "Run": run,
                "TrainingSplitCode": role["training"][0],
                "ValidationSplitCode": role["validation"],
                "TestSplitCode": role["test"],
                "TrainingPairs": len(training_pairs),
                "TrainingPositivePairs": training_positives,
                "TrainingNegativePairs": training_negatives,
                "TrainingPositiveWeight": training_negatives / training_positives,
                "ValidationPairs": len(validation_pairs),
                "ValidationPositivePairs": int(validation_pairs["Target"].sum()),
                "TestPairs": len(test_pairs),
                "TestPositivePairs": int(test_pairs["Target"].sum()),
            }
        )
    pd.DataFrame(split_rows).to_csv(output_dir / "holdout_split.csv", index=False)

    architecture = """PAIRED CC-MLO GRAPHSAGE ARCHITECTURE
======================================

CC graph  (nodes: 2,050 values) أ¢â€‌â‚¬أ¢â€‌ع¯
                                 أ¢â€‌إ“أ¢â€‌â‚¬ Shared 3-layer GraphSAGE encoder
MLO graph (nodes: 2,050 values) أ¢â€‌â‚¬أ¢â€‌ع©

For each view:
Input projection 2,050 -> 256
GraphSAGE + residual + LayerNorm + GELU + dropout (three layers)
Learned node-attention pooling -> one 256-value view embedding

Fusion:
[CC, MLO, |CC-MLO|, CC*MLO] -> 1,024 values
MLP 1,024 -> 256 -> 128 -> 1 binary logit

The shared encoder is trainable during GNN training.
The frozen Step 5 ResNet-50 remains unchanged.
"""
    (output_dir / "model_architecture.txt").write_text(
        architecture, encoding="utf-8"
    )
    summary = [
        "STEP 7 PAIRED-GNN MODEL-DESIGN SUMMARY",
        "======================================",
        "Model: PairedGraphSAGE",
        "Prediction unit: one CC-MLO breast pair",
        "Shared CC/MLO GraphSAGE encoder: YES",
        "GraphSAGE layers: 3",
        "Node input dimension: 2,050",
        "Hidden dimension: 256",
        "Pooling: learned node attention",
        "Fusion: CC + MLO + absolute difference + elementwise product",
        "Output: one binary logit",
        f"Trainable parameters: {trainable_parameter_count:,}",
        "Class imbalance: training-set-only positive weighting",
        "Model selection: validation PR-AUC",
        "Decision threshold: validation set only",
        "Test set used during model selection: NO",
        "",
        "SMOKE TEST",
        f"Device: {device}",
        "Real Step 6 breast pairs used: one negative + one positive",
        "Forward pass: PASSED",
        "Weighted BCE loss: PASSED",
        "Backward gradients finite and nonzero: PASSED",
        "CC/MLO attention weights sum to one: PASSED",
        "",
        "WHAT STEP 7 DID NOT DO",
        "No full hold-out run was trained.",
        "No test-set predictions were produced.",
        "No Step 5 features or Step 6 graphs were modified.",
        f"Elapsed seconds: {time.perf_counter() - started:.2f}",
    ]
    (output_dir / "step7_summary.txt").write_text(
        "\n".join(summary) + "\n", encoding="utf-8"
    )
    dataset.close()
    print("\n".join(summary))




# =============================================================================
# STEP 13 - VINDR EXTERNAL-VALIDATION PREFLIGHT (NO MODEL INFERENCE)
# =============================================================================

VINDR_REQUIRED_COLUMNS = {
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


def _vindr_image_path(image_root: Path, study_id: str, image_id: str) -> Path:
    """Return the converted VinDr PNG path without copying or modifying it."""
    return image_root / str(study_id) / f"{image_id}.png"


def _step13_stage(stage: int, total: int, message: str) -> None:
    width = 24
    completed = int(round(width * stage / total))
    bar = "#" * completed + "-" * (width - completed)
    print(f"[{bar}] Step 13 stage {stage}/{total} | {message}", flush=True)


def _select_vindr_qc_pairs(manifest: pd.DataFrame) -> pd.DataFrame:
    """Choose deterministic left/right examples spanning all eligible BI-RADS."""
    requested = [
        ("BI-RADS 1", "L"),
        ("BI-RADS 2", "R"),
        ("BI-RADS 4", "L"),
        ("BI-RADS 5", "R"),
    ]
    selected: list[pd.Series] = []
    used: set[tuple[str, str]] = set()
    for birads, preferred_laterality in requested:
        candidates = manifest.loc[
            (manifest["BreastBirads"] == birads)
            & (manifest["Laterality"] == preferred_laterality)
        ].sort_values(["StudyId", "Laterality"])
        if candidates.empty:
            candidates = manifest.loc[
                manifest["BreastBirads"] == birads
            ].sort_values(["StudyId", "Laterality"])
        if candidates.empty:
            continue
        choice = candidates.iloc[len(candidates) // 2]
        key = (str(choice["StudyId"]), str(choice["Laterality"]))
        if key not in used:
            selected.append(choice)
            used.add(key)
    if not selected:
        raise RuntimeError("No eligible VinDr pairs were available for visual QC.")
    return pd.DataFrame(selected).reset_index(drop=True)


def _create_vindr_preprocessing_qc(
    representatives: pd.DataFrame,
    output_dir: Path,
) -> pd.DataFrame:
    """Show raw and approved preprocessing for representative CC/MLO pairs."""
    row_count = len(representatives)
    figure, axes = plt.subplots(
        row_count,
        4,
        figsize=(16, max(4.2 * row_count, 7)),
        squeeze=False,
    )
    records: list[dict] = []
    column_titles = ["Original CC", "Standardized CC", "Original MLO", "Standardized MLO"]
    for column, title in enumerate(column_titles):
        axes[0, column].set_title(title, fontsize=12, fontweight="bold")

    for row_number, row in representatives.iterrows():
        view_payload: dict[str, tuple[np.ndarray, np.ndarray, bool]] = {}
        for view in ("CC", "MLO"):
            path = Path(str(row[f"{view}_Path"]))
            with Image.open(path) as image:
                original = np.asarray(image.convert("L"), dtype=np.uint8)
            oriented, flipped = standardize_orientation(
                original, str(row["Laterality"])
            )
            processed = apply_clahe_preserving_original_zeros(
                oriented, APPROVED_CLAHE_CLIP_LIMIT
            )
            zero_preserved = bool(np.all(processed[oriented == 0] == 0))
            if processed.shape != original.shape:
                raise RuntimeError(f"Preprocessing changed image shape: {path}")
            if not zero_preserved:
                raise RuntimeError(f"CLAHE changed original zero pixels: {path}")
            view_payload[view] = (original, processed, flipped)
            records.append(
                {
                    "StudyId": row["StudyId"],
                    "Laterality": row["Laterality"],
                    "BreastBirads": row["BreastBirads"],
                    "Target": int(row["Target"]),
                    "View": view,
                    "Path": str(path),
                    "OriginalWidth": int(original.shape[1]),
                    "OriginalHeight": int(original.shape[0]),
                    "ProcessedWidth": int(processed.shape[1]),
                    "ProcessedHeight": int(processed.shape[0]),
                    "HorizontalFlipApplied": bool(flipped),
                    "OriginalZeroPixelsPreserved": zero_preserved,
                    "OriginalMinimum": int(original.min()),
                    "OriginalMaximum": int(original.max()),
                    "ProcessedMinimum": int(processed.min()),
                    "ProcessedMaximum": int(processed.max()),
                }
            )

        panels = [
            view_payload["CC"][0],
            view_payload["CC"][1],
            view_payload["MLO"][0],
            view_payload["MLO"][1],
        ]
        for column, panel in enumerate(panels):
            axes[row_number, column].imshow(panel, cmap="gray", vmin=0, vmax=255)
            axes[row_number, column].axis("off")
        axes[row_number, 0].set_ylabel(
            f"{row['BreastBirads']} | {row['Laterality']}\nTarget {int(row['Target'])}",
            fontsize=10,
        )

    figure.suptitle(
        "Step 13 VinDr external preflight: original PNG versus Mammo-tr preprocessing\n"
        "Left unchanged; right horizontally flipped; CLAHE 1.0; no additional resize",
        fontsize=15,
        fontweight="bold",
        y=0.998,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.965))
    figure.savefig(
        output_dir / "preprocessing_qc.png",
        dpi=170,
        bbox_inches="tight",
    )
    plt.close(figure)
    return pd.DataFrame(records)


def run_step13_vindr_external_preflight(args: argparse.Namespace) -> None:
    """Audit the predefined VinDr test cohort and create representative QC only."""
    total_stages = 6
    mammo_root = Path(args.data_root).resolve()
    if not args.vindr_root:
        raise ValueError("Step 13 requires --vindr-root.")
    vindr_root = Path(args.vindr_root).resolve()
    annotation_path = vindr_root / "breast-level_annotations.csv"
    finding_path = vindr_root / "finding_annotations.csv"
    metadata_path = vindr_root / "metadata.csv"
    image_root = vindr_root / "images_png"
    output_dir = Path(
        args.step13_output
        if args.step13_output
        else vindr_root / "results" / "step13_vindr_external_validation"
    ).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    _step13_stage(1, total_stages, "verify source files and read official annotations")
    if not annotation_path.is_file():
        raise FileNotFoundError(f"Missing VinDr annotations: {annotation_path}")
    if not image_root.is_dir():
        raise FileNotFoundError(f"Missing VinDr image directory: {image_root}")
    annotations = pd.read_csv(annotation_path, dtype=str)
    missing_columns = sorted(VINDR_REQUIRED_COLUMNS - set(annotations.columns))
    if missing_columns:
        raise ValueError(f"VinDr annotations lack columns: {missing_columns}")
    for column in (
        "study_id",
        "series_id",
        "image_id",
        "laterality",
        "view_position",
        "breast_birads",
        "breast_density",
        "split",
    ):
        annotations[column] = annotations[column].astype(str).str.strip()
    annotations["laterality"] = annotations["laterality"].str.upper()
    annotations["view_position"] = annotations["view_position"].str.upper()
    annotations["split"] = annotations["split"].str.lower()
    annotations["width"] = pd.to_numeric(annotations["width"], errors="raise").astype(int)
    annotations["height"] = pd.to_numeric(annotations["height"], errors="raise").astype(int)

    split_counts = (
        annotations.groupby("split")
        .agg(Images=("image_id", "size"), Studies=("study_id", "nunique"))
        .reset_index()
    )
    split_counts.to_csv(
        output_dir / "official_split_counts.csv", index=False, encoding="utf-8-sig"
    )
    test = annotations.loc[annotations["split"] == "test"].copy()
    if test.empty:
        raise RuntimeError("No rows with split=test were found in VinDr annotations.")

    _step13_stage(2, total_stages, "construct leakage-free CC-MLO breast-pair manifest")
    invalid_groups: list[dict] = []
    pair_rows: list[dict] = []
    for (study_id, laterality), group in test.groupby(
        ["study_id", "laterality"], sort=True
    ):
        views = sorted(group["view_position"].unique().tolist())
        birads_values = sorted(group["breast_birads"].unique().tolist())
        density_values = sorted(group["breast_density"].unique().tolist())
        cc = group.loc[group["view_position"] == "CC"]
        mlo = group.loc[group["view_position"] == "MLO"]
        valid = (
            len(group) == 2
            and len(cc) == 1
            and len(mlo) == 1
            and len(birads_values) == 1
            and len(density_values) == 1
        )
        if not valid:
            invalid_groups.append(
                {
                    "StudyId": study_id,
                    "Laterality": laterality,
                    "Rows": len(group),
                    "Views": "+".join(views),
                    "BiradsValues": "+".join(birads_values),
                    "DensityValues": "+".join(density_values),
                }
            )
            continue
        birads = birads_values[0]
        if birads not in TARGET_MAP:
            continue
        cc_row = cc.iloc[0]
        mlo_row = mlo.iloc[0]
        cc_path = _vindr_image_path(image_root, study_id, cc_row["image_id"])
        mlo_path = _vindr_image_path(image_root, study_id, mlo_row["image_id"])
        pair_rows.append(
            {
                "StudyId": study_id,
                "Laterality": laterality,
                "BreastBirads": birads,
                "DensityName": density_values[0],
                "Target": int(TARGET_MAP[birads]),
                "SourceSplit": "test",
                "CC_ImageId": cc_row["image_id"],
                "MLO_ImageId": mlo_row["image_id"],
                "CC_Path": str(cc_path),
                "MLO_Path": str(mlo_path),
                "CC_CSVWidth": int(cc_row["width"]),
                "CC_CSVHeight": int(cc_row["height"]),
                "MLO_CSVWidth": int(mlo_row["width"]),
                "MLO_CSVHeight": int(mlo_row["height"]),
            }
        )
    manifest = pd.DataFrame(pair_rows).sort_values(
        ["StudyId", "Laterality"]
    ).reset_index(drop=True)
    if manifest.empty:
        raise RuntimeError("No eligible VinDr external breast pairs were found.")
    pd.DataFrame(invalid_groups).to_csv(
        output_dir / "invalid_test_pairs.csv", index=False, encoding="utf-8-sig"
    )

    _step13_stage(3, total_stages, "verify all eligible PNG paths and image headers")
    missing_paths: list[str] = []
    corrupt_paths: list[str] = []
    modes: Counter = Counter()
    actual_sizes: Counter = Counter()
    dimension_mismatches = 0
    aspect_relative_errors: list[float] = []
    for pair_index, row in manifest.iterrows():
        for view in ("CC", "MLO"):
            path = Path(str(row[f"{view}_Path"]))
            if not path.is_file():
                missing_paths.append(str(path))
                continue
            try:
                with Image.open(path) as image:
                    actual_width, actual_height = image.size
                    mode = str(image.mode)
                    image.verify()
            except Exception as error:
                corrupt_paths.append(f"{path}: {type(error).__name__}: {error}")
                continue
            manifest.loc[pair_index, f"{view}_ActualWidth"] = actual_width
            manifest.loc[pair_index, f"{view}_ActualHeight"] = actual_height
            manifest.loc[pair_index, f"{view}_Mode"] = mode
            csv_width = int(row[f"{view}_CSVWidth"])
            csv_height = int(row[f"{view}_CSVHeight"])
            dimensions_match = actual_width == csv_width and actual_height == csv_height
            manifest.loc[pair_index, f"{view}_DimensionsMatchCSV"] = dimensions_match
            source_ratio = csv_width / csv_height
            actual_ratio = actual_width / actual_height
            relative_error = abs(actual_ratio - source_ratio) / source_ratio
            manifest.loc[pair_index, f"{view}_AspectRatioRelativeError"] = relative_error
            modes[mode] += 1
            actual_sizes[f"{actual_width}x{actual_height}"] += 1
            dimension_mismatches += int(not dimensions_match)
            aspect_relative_errors.append(float(relative_error))
        if (pair_index + 1) % 500 == 0:
            print(
                f"  verified {2 * (pair_index + 1):,}/{2 * len(manifest):,} eligible PNGs",
                flush=True,
            )
    manifest.to_csv(
        output_dir / "vindr_external_test_manifest.csv",
        index=False,
        encoding="utf-8-sig",
    )
    (output_dir / "missing_images.txt").write_text(
        "\n".join(missing_paths) + ("\n" if missing_paths else ""),
        encoding="utf-8",
    )
    (output_dir / "corrupt_images.txt").write_text(
        "\n".join(corrupt_paths) + ("\n" if corrupt_paths else ""),
        encoding="utf-8",
    )

    _step13_stage(4, total_stages, "create representative orientation and CLAHE QC")
    representatives = _select_vindr_qc_pairs(manifest)
    representative_qc = _create_vindr_preprocessing_qc(
        representatives, output_dir
    )
    representative_qc.to_csv(
        output_dir / "representative_image_qc.csv",
        index=False,
        encoding="utf-8-sig",
    )

    _step13_stage(5, total_stages, "freeze external-validation protocol")
    eligible_studies = int(manifest["StudyId"].nunique())
    benign_pairs = int((manifest["Target"] == 0).sum())
    malignant_pairs = int((manifest["Target"] == 1).sum())
    eligible_images = int(2 * len(manifest))
    positive_prevalence = float(100.0 * malignant_pairs / len(manifest))
    maximum_aspect_error = float(max(aspect_relative_errors, default=0.0))
    mean_aspect_error = float(np.mean(aspect_relative_errors)) if aspect_relative_errors else 0.0
    strict_geometry_match = dimension_mismatches == 0
    paths_complete = not missing_paths and not corrupt_paths
    pairing_complete = len(invalid_groups) == 0
    grayscale_only = set(modes) == {"L"}
    ready_for_inference = bool(
        paths_complete and pairing_complete and grayscale_only and strict_geometry_match
    )

    gat_checkpoint = (
        mammo_root
        / "results"
        / "step8_two_way_holdout"
        / "checkpoints"
        / "gatv2_weighted_bce_mild_augmentation"
        / "best_model.pt"
    )
    efficientnet_checkpoint = (
        mammo_root
        / "results"
        / "efficientnetv2s_mammo_experiments"
        / "without_augmentation"
        / "best_model.pt"
    )
    fusion_root = (
        mammo_root
        / "results"
        / "step10_complementary_model_fusion"
        / "10_2_score_fusion"
    )
    fusion_comparison = fusion_root / "fusion_comparison.csv"
    fusion_reference = fusion_root / "fusion_predictions.csv"
    required_frozen_files = [
        gat_checkpoint,
        efficientnet_checkpoint,
        fusion_comparison,
        fusion_reference,
    ]
    frozen_files = {
        str(path): {
            "exists": path.is_file(),
            "sha256": sha256_file(path) if path.is_file() else None,
        }
        for path in required_frozen_files
    }
    protocol = {
        "step": "13 VinDr cross-dataset external-validation preflight",
        "preflight_only": True,
        "model_inference_performed": False,
        "model_training_or_finetuning_performed": False,
        "vindr_root": str(vindr_root),
        "source_images": "converted PNG files",
        "official_subset": "split=test",
        "metadata_csv_available": metadata_path.is_file(),
        "finding_annotations_available": finding_path.is_file(),
        "target_definition": {
            "0": ["BI-RADS 1", "BI-RADS 2"],
            "1": ["BI-RADS 4", "BI-RADS 5"],
            "excluded": ["BI-RADS 3"],
        },
        "eligible_cohort": {
            "studies": eligible_studies,
            "breast_pairs": int(len(manifest)),
            "images": eligible_images,
            "benign_pairs": benign_pairs,
            "malignant_pairs": malignant_pairs,
            "positive_prevalence_percent": positive_prevalence,
        },
        "preprocessing_frozen_from_mammo_tr": {
            "orientation": "left unchanged; right horizontal flip",
            "clahe_clip_limit": APPROVED_CLAHE_CLIP_LIMIT,
            "clahe_tile_grid": list(CLAHE_TILE_GRID),
            "additional_resize_in_preflight": False,
            "save_preprocessed_images": False,
        },
        "source_geometry_audit": {
            "csv_vs_png_dimension_mismatches": dimension_mismatches,
            "mean_aspect_ratio_relative_error": mean_aspect_error,
            "maximum_aspect_ratio_relative_error": maximum_aspect_error,
            "actual_size_counts": dict(actual_sizes),
            "image_mode_counts": dict(modes),
            "strict_source_geometry_match": strict_geometry_match,
        },
        "frozen_models_and_references": frozen_files,
        "future_fusion": {
            "gatv2_weight": 0.5,
            "efficientnetv2s_weight": 0.5,
            "score_transformation": (
                "fixed empirical-rank reference from Mammo-tr fusion_predictions.csv; "
                "do not rank VinDr within its own cohort"
            ),
            "threshold": 0.9661073825503356,
            "threshold_tuning_on_vindr": False,
        },
        "integrity": {
            "invalid_cc_mlo_groups": len(invalid_groups),
            "missing_eligible_images": len(missing_paths),
            "corrupt_eligible_images": len(corrupt_paths),
            "all_required_frozen_files_present": all(
                path.is_file() for path in required_frozen_files
            ),
        },
        "ready_for_frozen_model_inference": ready_for_inference,
        "readiness_rule": (
            "Requires complete valid pairs, readable grayscale files, and PNG dimensions "
            "matching official source geometry. A mismatch requires review before inference."
        ),
    }
    write_json(output_dir / "external_validation_protocol.json", protocol)

    _step13_stage(6, total_stages, "save audit summary")
    birads_counts = manifest["BreastBirads"].value_counts().sort_index()
    summary_lines = [
        "STEP 13 VINDR EXTERNAL-VALIDATION PREFLIGHT",
        "=" * 52,
        f"VinDr root: {vindr_root}",
        "Official subset selected: test",
        f"Official test studies before eligibility filtering: {test['study_id'].nunique():,}",
        f"Official test images before eligibility filtering: {len(test):,}",
        "",
        "ELIGIBLE EXTERNAL COHORT",
        f"Eligible StudyIds: {eligible_studies:,}",
        f"Eligible breast pairs: {len(manifest):,}",
        f"Eligible images (CC + MLO): {eligible_images:,}",
        f"Benign pairs (BI-RADS 1-2): {benign_pairs:,}",
        f"Malignant pairs (BI-RADS 4-5): {malignant_pairs:,}",
        f"Positive prevalence: {positive_prevalence:.2f}%",
        *[f"{name}: {int(value):,} breast pairs" for name, value in birads_counts.items()],
        "",
        "INTEGRITY",
        f"Invalid test CC-MLO groups: {len(invalid_groups):,}",
        f"Missing eligible PNG files: {len(missing_paths):,}",
        f"Corrupt eligible PNG files: {len(corrupt_paths):,}",
        f"Image modes: {dict(modes)}",
        f"Actual PNG sizes: {dict(actual_sizes)}",
        "",
        "SOURCE-GEOMETRY CHECK",
        f"PNG dimensions differing from official CSV dimensions: {dimension_mismatches:,}/{eligible_images:,}",
        f"Mean aspect-ratio relative difference: {100.0 * mean_aspect_error:.2f}%",
        f"Maximum aspect-ratio relative difference: {100.0 * maximum_aspect_error:.2f}%",
        "",
        "PROCESSING PERFORMED",
        "Representative orientation + CLAHE visual check: YES",
        "Full-dataset feature extraction: NO",
        "Model inference: NO",
        "Model training or fine-tuning: NO",
        "Source images modified: NO",
        "Preprocessed image copies saved: NO",
        "",
        f"READY FOR FROZEN EXTERNAL INFERENCE: {'YES' if ready_for_inference else 'NO - REVIEW REQUIRED'}",
    ]
    if not strict_geometry_match:
        summary_lines.extend(
            [
                "Reason: the downloaded PNG derivative does not retain the official source dimensions.",
                "Do not begin external inference until the conversion geometry is scientifically reviewed.",
            ]
        )
    summary = "\n".join(summary_lines) + "\n"
    (output_dir / "vindr_dataset_audit.txt").write_text(summary, encoding="utf-8")
    print(summary, flush=True)
    print(f"Step 13 preflight outputs: {output_dir}", flush=True)


# =============================================================================
# STEP 13.1 - VINDR CONVERTED-PNG GEOMETRY SENSITIVITY ANALYSIS
# =============================================================================

STEP131_BRANCHES = ("uncorrected_png", "geometry_corrected_png")
STEP131_GAT_THRESHOLD = 0.928395450115204
STEP131_EFFICIENTNET_THRESHOLD = 0.0062637329101562
STEP131_FUSION_THRESHOLD = 0.9661073825503356
STEP131_IMAGE_SIZE = 384
STEP131_GRAPH_K = 8


def _step131_geometry_correct(
    image: np.ndarray,
    official_width: int,
    official_height: int,
) -> np.ndarray:
    """Restore the official width/height ratio while retaining PNG height."""
    if image.dtype != np.uint8 or image.ndim != 2:
        raise ValueError("Geometry correction expects a 2-D uint8 image.")
    if official_width <= 0 or official_height <= 0:
        raise ValueError("Official VinDr width and height must be positive.")
    current_height = int(image.shape[0])
    target_width = max(
        1,
        int(round(current_height * float(official_width) / float(official_height))),
    )
    if target_width == image.shape[1]:
        return np.ascontiguousarray(image)
    interpolation = cv2.INTER_CUBIC if target_width > image.shape[1] else cv2.INTER_AREA
    corrected = cv2.resize(
        image,
        (target_width, current_height),
        interpolation=interpolation,
    )
    return np.ascontiguousarray(corrected, dtype=np.uint8)


def _step131_preprocess_image(
    path: Path,
    laterality: str,
    official_width: int,
    official_height: int,
    branch: str,
) -> tuple[np.ndarray, dict]:
    """Decode one converted PNG and apply one predeclared geometry branch."""
    if branch not in STEP131_BRANCHES:
        raise ValueError(f"Unknown Step 13.1 branch: {branch}")
    with Image.open(path) as image:
        downloaded = np.asarray(image.convert("L"), dtype=np.uint8)
    geometry_input = (
        downloaded
        if branch == "uncorrected_png"
        else _step131_geometry_correct(downloaded, official_width, official_height)
    )
    oriented, flipped = standardize_orientation(geometry_input, laterality)
    processed = apply_clahe_preserving_original_zeros(
        oriented, APPROVED_CLAHE_CLIP_LIMIT
    )
    if processed.shape != geometry_input.shape:
        raise RuntimeError("Step 13.1 preprocessing changed geometry unexpectedly.")
    if not np.all(processed[oriented == 0] == 0):
        raise RuntimeError("Step 13.1 CLAHE changed original zero pixels.")
    information = {
        "downloaded_width": int(downloaded.shape[1]),
        "downloaded_height": int(downloaded.shape[0]),
        "processed_width": int(processed.shape[1]),
        "processed_height": int(processed.shape[0]),
        "official_width": int(official_width),
        "official_height": int(official_height),
        "flipped": bool(flipped),
    }
    return processed, information


def _step131_resize_and_pad(image: np.ndarray, output_size: int) -> np.ndarray:
    """Match the saved EfficientNet aspect-preserving, left-aligned policy."""
    height, width = image.shape
    scale = min(float(output_size) / height, float(output_size) / width)
    resized_height = max(1, min(output_size, int(round(height * scale))))
    resized_width = max(1, min(output_size, int(round(width * scale))))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(
        image,
        (resized_width, resized_height),
        interpolation=interpolation,
    )
    canvas = np.zeros((output_size, output_size), dtype=np.uint8)
    y_start = (output_size - resized_height) // 2
    canvas[y_start : y_start + resized_height, :resized_width] = resized
    return canvas


def _step131_image_table(pairs: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for pair in pairs.itertuples(index=False):
        for view in ("CC", "MLO"):
            rows.append(
                {
                    "ImageId": str(getattr(pair, f"{view}_ImageId")),
                    "StudyId": str(pair.StudyId),
                    "Laterality": str(pair.Laterality),
                    "View": view,
                    "Target": int(pair.Target),
                    "Path": str(getattr(pair, f"{view}_Path")),
                    "OfficialWidth": int(getattr(pair, f"{view}_CSVWidth")),
                    "OfficialHeight": int(getattr(pair, f"{view}_CSVHeight")),
                }
            )
    frame = pd.DataFrame(rows)
    if frame["ImageId"].duplicated().any():
        raise RuntimeError("Duplicate VinDr ImageId values in Step 13.1 cohort.")
    return frame.sort_values(["StudyId", "Laterality", "View"]).reset_index(drop=True)


def _step131_extract_feature_store(
    image_table: pd.DataFrame,
    branch: str,
    branch_dir: Path,
    encoder,
    device: torch.device,
    patch_batch_size: int,
    signature: str,
) -> Path:
    """Create a resumable ResNet feature/edge store for one geometry branch."""
    from tqdm.auto import tqdm

    feature_path = branch_dir / "features_and_edges.h5"
    branch_dir.mkdir(parents=True, exist_ok=True)
    mode = "r+" if feature_path.exists() else "w"
    summary_rows: list[dict] = []
    with h5py.File(feature_path, mode) as store:
        existing_signature = str(store.attrs.get("config_signature", ""))
        if existing_signature and existing_signature != signature:
            raise RuntimeError(
                f"Existing Step 13.1 feature store has different settings: {feature_path}"
            )
        store.attrs["config_signature"] = signature
        store.attrs["branch"] = branch
        store.attrs["feature_dimension"] = STEP5_FEATURE_DIM
        store.attrs["patch_size"] = PATCH_SIZE
        store.attrs["graph_k"] = STEP131_GRAPH_K
        images_group = store.require_group("images")
        temporary_group = store.require_group("_temporary")
        for key in list(temporary_group.keys()):
            del temporary_group[key]

        progress = tqdm(
            image_table.itertuples(index=False),
            total=len(image_table),
            desc=f"{branch}: ResNet patches",
            dynamic_ncols=True,
        )
        for row in progress:
            key = str(row.ImageId)
            if key not in images_group:
                processed, geometry = _step131_preprocess_image(
                    Path(row.Path),
                    str(row.Laterality),
                    int(row.OfficialWidth),
                    int(row.OfficialHeight),
                    branch,
                )
                candidates = extract_patch_records(processed)
                retained = [record for record in candidates if record["retained"]]
                if not retained:
                    raise RuntimeError(f"No tissue patch retained for {row.Path}")
                feature_batches: list[np.ndarray] = []
                for start in range(0, len(retained), patch_batch_size):
                    records = retained[start : start + patch_batch_size]
                    batch_array = np.stack(
                        [prepare_patch_for_pretrained_cnn(item["patch"]) for item in records]
                    )
                    tensor = torch.from_numpy(batch_array).to(
                        device=device, dtype=torch.float32
                    )
                    with torch.inference_mode():
                        output = encoder(tensor)
                    feature_batches.append(
                        output.detach().cpu().numpy().astype(np.float32)
                    )
                features = np.concatenate(feature_batches, axis=0)
                coordinates = np.asarray(
                    [[item["x"], item["y"]] for item in retained], dtype=np.int32
                )
                centers = coordinates.astype(np.float32) + PATCH_SIZE / 2.0
                normalized = np.column_stack(
                    [
                        centers[:, 0] / processed.shape[1],
                        centers[:, 1] / processed.shape[0],
                    ]
                ).astype(np.float32)
                edges = build_knn_edge_index(normalized, STEP131_GRAPH_K)
                group = temporary_group.create_group(key)
                group.create_dataset(
                    "features", data=features.astype(np.float16), compression="lzf"
                )
                group.create_dataset("xy_normalized", data=normalized, compression="lzf")
                group.create_dataset("edge_index", data=edges, compression="lzf")
                group.attrs["candidate_patches"] = len(candidates)
                group.attrs["retained_patches"] = len(retained)
                group.attrs["processed_width"] = geometry["processed_width"]
                group.attrs["processed_height"] = geometry["processed_height"]
                group.attrs["downloaded_width"] = geometry["downloaded_width"]
                group.attrs["downloaded_height"] = geometry["downloaded_height"]
                store.flush()
                store.move(f"_temporary/{key}", f"images/{key}")
                store.flush()
            saved = images_group[key]
            summary_rows.append(
                {
                    "ImageId": key,
                    "StudyId": str(row.StudyId),
                    "Laterality": str(row.Laterality),
                    "View": str(row.View),
                    "Target": int(row.Target),
                    "DownloadedWidth": int(saved.attrs["downloaded_width"]),
                    "DownloadedHeight": int(saved.attrs["downloaded_height"]),
                    "ProcessedWidth": int(saved.attrs["processed_width"]),
                    "ProcessedHeight": int(saved.attrs["processed_height"]),
                    "CandidatePatches": int(saved.attrs["candidate_patches"]),
                    "RetainedNodes": int(saved.attrs["retained_patches"]),
                    "DirectedEdges": int(saved["edge_index"].shape[1]),
                }
            )
            progress.set_postfix(nodes=int(saved.attrs["retained_patches"]))
    pd.DataFrame(summary_rows).to_csv(
        branch_dir / "image_graph_summary.csv", index=False, encoding="utf-8-sig"
    )
    return feature_path


def _step131_load_gatv2(checkpoint_path: Path, device: torch.device) -> PairedGATv2:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if checkpoint.get("model_architecture") != "gatv2":
        raise RuntimeError("The frozen graph checkpoint is not GATv2.")
    model = PairedGATv2(
        input_dimension=2050,
        hidden_dimension=256,
        graph_layers=3,
        fusion_dimension=256,
        heads=4,
        dropout=0.30,
    ).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    return model


def _step131_graph_data(group) -> Data:
    features = group["features"][:].astype(np.float32)
    positions = group["xy_normalized"][:].astype(np.float32)
    edges = group["edge_index"][:].astype(np.int64)
    node_features = np.concatenate([features, positions], axis=1)
    return Data(
        x=torch.from_numpy(node_features),
        edge_index=torch.from_numpy(edges),
        pos=torch.from_numpy(positions),
    )


def _step131_gat_inference(
    model: PairedGATv2,
    pairs: pd.DataFrame,
    feature_path: Path,
    device: torch.device,
    batch_size: int,
    output_path: Path,
) -> pd.DataFrame:
    from tqdm.auto import tqdm

    if output_path.is_file():
        existing = pd.read_csv(output_path, dtype={"StudyId": str})
        expected_keys = set(
            zip(pairs["StudyId"].astype(str), pairs["Laterality"].astype(str))
        )
        existing_keys = set(
            zip(existing["StudyId"].astype(str), existing["Laterality"].astype(str))
        )
        if len(existing) == len(pairs) and existing_keys == expected_keys:
            print(f"Reusing completed GATv2 predictions: {output_path}", flush=True)
            return existing
    rows: list[dict] = []
    with h5py.File(feature_path, "r") as store:
        progress = tqdm(
            range(0, len(pairs), batch_size),
            desc="Frozen GATv2 inference",
            dynamic_ncols=True,
        )
        for start in progress:
            batch_pairs = pairs.iloc[start : start + batch_size]
            cc_graphs = [
                _step131_graph_data(store[f"images/{image_id}"])
                for image_id in batch_pairs["CC_ImageId"].astype(str)
            ]
            mlo_graphs = [
                _step131_graph_data(store[f"images/{image_id}"])
                for image_id in batch_pairs["MLO_ImageId"].astype(str)
            ]
            cc_batch = Batch.from_data_list(cc_graphs).to(device)
            mlo_batch = Batch.from_data_list(mlo_graphs).to(device)
            with torch.inference_mode():
                probabilities = torch.sigmoid(model(cc_batch, mlo_batch)).cpu().numpy()
            for (_, pair), probability in zip(batch_pairs.iterrows(), probabilities):
                rows.append(
                    {
                        "StudyId": str(pair.StudyId),
                        "Laterality": str(pair.Laterality),
                        "Target": int(pair.Target),
                        "GATv2Probability": float(probability),
                    }
                )
    predictions = pd.DataFrame(rows)
    predictions.to_csv(output_path, index=False, encoding="utf-8-sig")
    return predictions


class Step131EfficientNetDataset(torch.utils.data.Dataset):
    def __init__(self, pairs: pd.DataFrame, branch: str) -> None:
        self.pairs = pairs.reset_index(drop=True)
        self.branch = branch

    def __len__(self) -> int:
        return len(self.pairs)

    def _tensor(self, row: pd.Series, view: str) -> torch.Tensor:
        processed, _ = _step131_preprocess_image(
            Path(str(row[f"{view}_Path"])),
            str(row["Laterality"]),
            int(row[f"{view}_CSVWidth"]),
            int(row[f"{view}_CSVHeight"]),
            self.branch,
        )
        square = _step131_resize_and_pad(processed, STEP131_IMAGE_SIZE)
        scaled = square.astype(np.float32) / 255.0
        channels = np.repeat(scaled[None, :, :], repeats=3, axis=0)
        normalized = (channels - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(np.ascontiguousarray(normalized, dtype=np.float32))

    def __getitem__(self, index: int) -> dict:
        row = self.pairs.iloc[int(index)]
        return {
            "cc": self._tensor(row, "CC"),
            "mlo": self._tensor(row, "MLO"),
            "target": int(row.Target),
            "study_id": str(row.StudyId),
            "laterality": str(row.Laterality),
        }


def _step131_load_efficientnet(checkpoint_path: Path, device: torch.device):
    pipeline = _build_embedded_efficientnet_namespace()
    model = pipeline.DualViewEfficientNetV2S(
        weights=None,
        fusion_dimension=512,
        dropout=0.30,
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if checkpoint.get("candidate_name") != "without_augmentation":
        raise RuntimeError("Unexpected EfficientNet checkpoint candidate.")
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    return model


def _step131_efficientnet_inference(
    model,
    pairs: pd.DataFrame,
    branch: str,
    device: torch.device,
    batch_size: int,
    output_path: Path,
) -> pd.DataFrame:
    from tqdm.auto import tqdm

    if output_path.is_file():
        existing = pd.read_csv(output_path, dtype={"StudyId": str})
        expected_keys = set(
            zip(pairs["StudyId"].astype(str), pairs["Laterality"].astype(str))
        )
        existing_keys = set(
            zip(existing["StudyId"].astype(str), existing["Laterality"].astype(str))
        )
        if len(existing) == len(pairs) and existing_keys == expected_keys:
            print(f"Reusing completed EfficientNet predictions: {output_path}", flush=True)
            return existing
    dataset = Step131EfficientNetDataset(pairs, branch)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    rows: list[dict] = []
    progress = tqdm(loader, desc="Frozen EfficientNetV2-S inference", dynamic_ncols=True)
    for batch in progress:
        cc = batch["cc"].to(device, non_blocking=True)
        mlo = batch["mlo"].to(device, non_blocking=True)
        with torch.inference_mode(), torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ):
            probabilities = torch.sigmoid(model(cc, mlo)).float().cpu().numpy()
        for study_id, laterality, target, probability in zip(
            batch["study_id"],
            batch["laterality"],
            batch["target"].numpy(),
            probabilities,
        ):
            rows.append(
                {
                    "StudyId": str(study_id),
                    "Laterality": str(laterality),
                    "Target": int(target),
                    "EfficientNetProbability": float(probability),
                }
            )
    predictions = pd.DataFrame(rows)
    predictions.to_csv(output_path, index=False, encoding="utf-8-sig")
    return predictions


def _step131_fixed_reference_rank(
    values: np.ndarray,
    reference: np.ndarray,
) -> np.ndarray:
    """Map new scores to fixed Mammo-tr mid-ranks without ranking VinDr itself."""
    reference = np.sort(np.asarray(reference, dtype=np.float64))
    values = np.asarray(values, dtype=np.float64)
    left = np.searchsorted(reference, values, side="left")
    right = np.searchsorted(reference, values, side="right")
    ranks = (left + right + 1.0) / (2.0 * len(reference))
    return np.clip(ranks, 0.5 / len(reference), 1.0)


def _step131_metrics_row(
    branch: str,
    method: str,
    targets: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict:
    values = classification_metrics(targets, probabilities, threshold)
    return {
        "Branch": branch,
        "Role": "Primary" if branch == "geometry_corrected_png" else "Sensitivity comparator",
        "Method": method,
        "Threshold": values["threshold"],
        "ROC_AUC": values["roc_auc"],
        "PR_AUC": values["pr_auc"],
        "Accuracy": values["accuracy"],
        "Balanced_Accuracy": values["balanced_accuracy"],
        "Sensitivity": values["sensitivity"],
        "Specificity": values["specificity"],
        "Precision": values["precision"],
        "F1": values["f1"],
        "F2": values["f2"],
        "MCC": values["mcc"],
        "TP": values["tp"],
        "FN": values["fn"],
        "TN": values["tn"],
        "FP": values["fp"],
    }


def _step131_combine_predictions(
    pairs: pd.DataFrame,
    gat: pd.DataFrame,
    efficientnet: pd.DataFrame,
    branch: str,
    reference_path: Path,
    branch_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = ["StudyId", "Laterality", "Target"]
    predictions = pairs[["StudyId", "Laterality", "Target", "BreastBirads"]].copy()
    predictions["StudyId"] = predictions["StudyId"].astype(str)
    predictions = predictions.merge(gat, on=keys, how="inner", validate="one_to_one")
    predictions = predictions.merge(
        efficientnet, on=keys, how="inner", validate="one_to_one"
    )
    if len(predictions) != len(pairs):
        raise RuntimeError("Step 13.1 component predictions did not align one-to-one.")
    reference = pd.read_csv(reference_path)
    gat_rank = _step131_fixed_reference_rank(
        predictions["GATv2Probability"].to_numpy(),
        reference["GATv2Probability"].to_numpy(),
    )
    efficientnet_rank = _step131_fixed_reference_rank(
        predictions["EfficientNetProbability"].to_numpy(),
        reference["EfficientNetNoAugProbability"].to_numpy(),
    )
    predictions["GATv2ReferenceRank"] = gat_rank
    predictions["EfficientNetReferenceRank"] = efficientnet_rank
    predictions["FusionProbability"] = 0.5 * gat_rank + 0.5 * efficientnet_rank
    predictions["GATv2Prediction"] = (
        predictions["GATv2Probability"] >= STEP131_GAT_THRESHOLD
    ).astype(int)
    predictions["EfficientNetPrediction"] = (
        predictions["EfficientNetProbability"] >= STEP131_EFFICIENTNET_THRESHOLD
    ).astype(int)
    predictions["FusionPrediction"] = (
        predictions["FusionProbability"] >= STEP131_FUSION_THRESHOLD
    ).astype(int)
    predictions.to_csv(
        branch_dir / "external_predictions.csv", index=False, encoding="utf-8-sig"
    )
    targets = predictions["Target"].to_numpy(dtype=np.int64)
    rows = [
        _step131_metrics_row(
            branch,
            "GATv2",
            targets,
            predictions["GATv2Probability"].to_numpy(),
            STEP131_GAT_THRESHOLD,
        ),
        _step131_metrics_row(
            branch,
            "EfficientNetV2-S",
            targets,
            predictions["EfficientNetProbability"].to_numpy(),
            STEP131_EFFICIENTNET_THRESHOLD,
        ),
        _step131_metrics_row(
            branch,
            "50/50 frozen fusion",
            targets,
            predictions["FusionProbability"].to_numpy(),
            STEP131_FUSION_THRESHOLD,
        ),
    ]
    metrics = pd.DataFrame(rows)
    metrics.to_csv(branch_dir / "external_metrics.csv", index=False, encoding="utf-8-sig")
    return predictions, metrics


def _step131_geometry_qc(pairs: pd.DataFrame, output_dir: Path) -> None:
    representatives = _select_vindr_qc_pairs(pairs)
    figure, axes = plt.subplots(len(representatives), 4, figsize=(16, 4.2 * len(representatives)))
    if len(representatives) == 1:
        axes = np.asarray([axes])
    titles = [
        "Downloaded PNG",
        "Geometry corrected",
        "Uncorrected + orientation + CLAHE",
        "Corrected + orientation + CLAHE",
    ]
    for column, title in enumerate(titles):
        axes[0, column].set_title(title, fontweight="bold")
    for row_number, row in representatives.iterrows():
        path = Path(str(row.CC_Path))
        with Image.open(path) as image:
            downloaded = np.asarray(image.convert("L"), dtype=np.uint8)
        corrected = _step131_geometry_correct(
            downloaded, int(row.CC_CSVWidth), int(row.CC_CSVHeight)
        )
        uncorrected_processed, _ = _step131_preprocess_image(
            path,
            str(row.Laterality),
            int(row.CC_CSVWidth),
            int(row.CC_CSVHeight),
            "uncorrected_png",
        )
        corrected_processed, _ = _step131_preprocess_image(
            path,
            str(row.Laterality),
            int(row.CC_CSVWidth),
            int(row.CC_CSVHeight),
            "geometry_corrected_png",
        )
        panels = [downloaded, corrected, uncorrected_processed, corrected_processed]
        for column, panel in enumerate(panels):
            axes[row_number, column].imshow(panel, cmap="gray", vmin=0, vmax=255)
            axes[row_number, column].axis("off")
            axes[row_number, column].text(
                0.02,
                0.02,
                f"{panel.shape[1]}x{panel.shape[0]}",
                transform=axes[row_number, column].transAxes,
                color="white",
                fontsize=9,
                bbox={"facecolor": "black", "alpha": 0.6, "pad": 2},
            )
        axes[row_number, 0].set_ylabel(
            f"{row.BreastBirads} | {row.Laterality}", fontsize=10
        )
    figure.suptitle(
        "Step 13.1 VinDr converted-PNG geometry sensitivity analysis\n"
        "Geometry correction restores CSV aspect ratio but cannot restore lost detail",
        fontsize=15,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(output_dir / "geometry_correction_qc.png", dpi=170, bbox_inches="tight")
    plt.close(figure)


def run_step131_vindr_geometry_sensitivity(args: argparse.Namespace) -> None:
    """Run frozen GATv2, EfficientNet and fusion on two VinDr PNG geometries."""
    if not args.vindr_root:
        raise ValueError("Step 13.1 requires --vindr-root.")
    vindr_root = Path(args.vindr_root).resolve()
    mammo_root = Path(args.data_root).resolve()
    preflight_root = vindr_root / "results" / "step13_vindr_external_validation"
    manifest_path = preflight_root / "vindr_external_test_manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Run Step 13 preflight first; manifest is missing: {manifest_path}"
        )
    pairs = pd.read_csv(manifest_path, dtype={"StudyId": str})
    if args.step131_max_pairs is not None:
        limit = int(args.step131_max_pairs)
        if limit < 4:
            raise ValueError("--step131-max-pairs must be at least 4.")
        positives = pairs[pairs["Target"].eq(1)].head(max(1, limit // 4))
        negatives = pairs[pairs["Target"].eq(0)].head(limit - len(positives))
        pairs = pd.concat([positives, negatives], ignore_index=True).sort_values(
            ["StudyId", "Laterality"]
        ).reset_index(drop=True)
    output_root = Path(
        args.step131_output
        if args.step131_output
        else preflight_root / "13_1_png_geometry_sensitivity"
    ).resolve()
    if args.step131_max_pairs is not None and not args.step131_output:
        output_root = output_root / f"smoke_test_{int(args.step131_max_pairs)}"
    output_root.mkdir(parents=True, exist_ok=True)

    branches = (
        list(STEP131_BRANCHES)
        if args.step131_branch == "all"
        else [str(args.step131_branch)]
    )
    gat_checkpoint = (
        mammo_root
        / "results"
        / "step8_two_way_holdout"
        / "checkpoints"
        / "gatv2_weighted_bce_mild_augmentation"
        / "best_model.pt"
    )
    efficientnet_checkpoint = (
        mammo_root
        / "results"
        / "efficientnetv2s_mammo_experiments"
        / "without_augmentation"
        / "best_model.pt"
    )
    reference_path = (
        mammo_root
        / "results"
        / "step10_complementary_model_fusion"
        / "10_2_score_fusion"
        / "fusion_predictions.csv"
    )
    for path in (gat_checkpoint, efficientnet_checkpoint, reference_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    device = torch.device(
        args.device
        if args.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    config = {
        "step": "13.1 VinDr converted-PNG geometry sensitivity analysis",
        "primary_branch": "geometry_corrected_png",
        "sensitivity_comparator": "uncorrected_png",
        "branches_requested": branches,
        "cohort_pairs": int(len(pairs)),
        "cohort_studies": int(pairs["StudyId"].nunique()),
        "cohort_positives": int(pairs["Target"].sum()),
        "training_or_finetuning": False,
        "threshold_tuning_on_vindr": False,
        "tta": False,
        "geometry_correction": (
            "target height equals downloaded PNG height; target width equals "
            "height multiplied by official CSV width/height; bicubic interpolation"
        ),
        "gatv2": {
            "checkpoint": str(gat_checkpoint),
            "checkpoint_sha256": sha256_file(gat_checkpoint),
            "patch_size": PATCH_SIZE,
            "threshold": STEP131_GAT_THRESHOLD,
        },
        "efficientnetv2s": {
            "checkpoint": str(efficientnet_checkpoint),
            "checkpoint_sha256": sha256_file(efficientnet_checkpoint),
            "input_size": STEP131_IMAGE_SIZE,
            "threshold": STEP131_EFFICIENTNET_THRESHOLD,
        },
        "fusion": {
            "gat_weight": 0.5,
            "efficientnet_weight": 0.5,
            "fixed_reference_predictions": str(reference_path),
            "reference_sha256": sha256_file(reference_path),
            "threshold": STEP131_FUSION_THRESHOLD,
        },
        "device": str(device),
        "seed": int(args.seed),
        "full_preprocessed_images_saved": False,
    }
    cohort_key_text = pairs[["StudyId", "Laterality", "Target"]].to_csv(index=False)
    config["cohort_key_sha256"] = hashlib.sha256(cohort_key_text.encode()).hexdigest()
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    config["config_signature"] = hashlib.sha256(canonical.encode()).hexdigest()
    write_json(output_root / "step13_1_config.json", config)
    _step131_geometry_qc(pairs, output_root)

    image_table = _step131_image_table(pairs)
    print("=" * 78, flush=True)
    print("STEP 13.1 VINDR PNG GEOMETRY SENSITIVITY ANALYSIS", flush=True)
    print(f"Pairs: {len(pairs):,} | Images: {len(image_table):,} | Positives: {int(pairs.Target.sum()):,}", flush=True)
    print(f"Device: {device} | Branches: {', '.join(branches)}", flush=True)
    print("Training: NO | Threshold tuning: NO | TTA: NO", flush=True)
    print("=" * 78, flush=True)

    print("[###---------------------] Stage 1/7 | load frozen ResNet-50", flush=True)
    encoder, _, _ = load_frozen_resnet50(str(device), args.allow_weight_download)
    feature_paths: dict[str, Path] = {}
    for branch in branches:
        branch_dir = output_root / branch
        branch_dir.mkdir(parents=True, exist_ok=True)
        branch_signature_payload = {
            "branch": branch,
            "cohort_key_sha256": config["cohort_key_sha256"],
            "resnet_weights": STEP5_WEIGHTS,
            "patch_size": PATCH_SIZE,
            "patch_stride": PATCH_STRIDE,
            "minimum_nonzero_patch_percent": MIN_NONZERO_PATCH_PERCENT,
            "clahe_clip_limit": APPROVED_CLAHE_CLIP_LIMIT,
            "clahe_tile_grid": list(CLAHE_TILE_GRID),
            "graph_k": STEP131_GRAPH_K,
        }
        branch_signature = hashlib.sha256(
            json.dumps(
                branch_signature_payload,
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        print(f"[######------------------] Stage 2/7 | {branch}: extract/resume graph features", flush=True)
        feature_paths[branch] = _step131_extract_feature_store(
            image_table,
            branch,
            branch_dir,
            encoder,
            device,
            int(args.batch_size),
            branch_signature,
        )
    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("[##########--------------] Stage 3/7 | load frozen GATv2", flush=True)
    gat_model = _step131_load_gatv2(gat_checkpoint, device)
    gat_predictions: dict[str, pd.DataFrame] = {}
    for branch in branches:
        gat_predictions[branch] = _step131_gat_inference(
            gat_model,
            pairs,
            feature_paths[branch],
            device,
            int(args.gnn_batch_size),
            output_root / branch / "gatv2_predictions.csv",
        )
    del gat_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("[##############----------] Stage 4/7 | load frozen EfficientNetV2-S", flush=True)
    efficientnet_model = _step131_load_efficientnet(efficientnet_checkpoint, device)
    efficientnet_predictions: dict[str, pd.DataFrame] = {}
    for branch in branches:
        print(f"[#################-------] Stage 5/7 | {branch}: EfficientNet inference", flush=True)
        efficientnet_predictions[branch] = _step131_efficientnet_inference(
            efficientnet_model,
            pairs,
            branch,
            device,
            int(args.efficientnet_batch_size),
            output_root / branch / "efficientnetv2s_predictions.csv",
        )
    del efficientnet_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("[####################----] Stage 6/7 | fixed-reference fusion and metrics", flush=True)
    metric_frames: list[pd.DataFrame] = []
    for branch in branches:
        _, metrics = _step131_combine_predictions(
            pairs,
            gat_predictions[branch],
            efficientnet_predictions[branch],
            branch,
            reference_path,
            output_root / branch,
        )
        metric_frames.append(metrics)
    comparison = pd.concat(metric_frames, ignore_index=True)
    comparison.to_csv(
        output_root / "geometry_sensitivity_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    figure_metrics = ["ROC_AUC", "PR_AUC", "Sensitivity", "Specificity", "Precision", "F2", "MCC"]
    fusion_rows = comparison[comparison["Method"].eq("50/50 frozen fusion")]
    if not fusion_rows.empty:
        plot_frame = fusion_rows.set_index("Branch")[figure_metrics].T
        axis = plot_frame.plot(kind="bar", figsize=(13, 6), ylim=(0, 1.05))
        axis.set_title("VinDr frozen-fusion geometry sensitivity comparison")
        axis.set_ylabel("Metric value")
        axis.grid(axis="y", alpha=0.25)
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(output_root / "geometry_sensitivity_comparison.png", dpi=180)
        plt.close()

    print("[########################] Stage 7/7 | save compact report", flush=True)
    lines = [
        "STEP 13.1 VINDR CONVERTED-PNG GEOMETRY SENSITIVITY ANALYSIS",
        "=" * 68,
        "Primary branch: geometry-corrected PNG",
        "Sensitivity comparator: uncorrected 912x1520 PNG",
        "Training/fine-tuning: NO",
        "VinDr threshold or fusion-weight tuning: NO",
        "",
    ]
    for row in comparison.itertuples(index=False):
        lines.append(
            f"{row.Branch} | {row.Method}: ROC-AUC={row.ROC_AUC:.4f}, "
            f"PR-AUC={row.PR_AUC:.4f}, sensitivity={100*row.Sensitivity:.2f}%, "
            f"specificity={100*row.Specificity:.2f}%, precision={100*row.Precision:.2f}%, "
            f"F2={row.F2:.4f}, MCC={row.MCC:.4f}, "
            f"TP={row.TP}, FN={row.FN}, TN={row.TN}, FP={row.FP}"
        )
    (output_root / "step13_1_summary.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\n".join(lines), flush=True)
    print(f"Step 13.1 outputs: {output_root}", flush=True)


# =============================================================================
# STEP 13.2 - VINDR EXTERNAL RELIABILITY AND DOMAIN-SHIFT AUDIT
# =============================================================================

STEP132_BOOTSTRAP_METRICS = (
    "roc_auc",
    "pr_auc",
    "accuracy",
    "balanced_accuracy",
    "sensitivity",
    "specificity",
    "precision",
    "f1",
    "f2",
    "mcc",
    "tp",
    "fn",
    "tn",
    "fp",
)


def _step132_method_specifications() -> tuple[tuple[str, str, float], ...]:
    return (
        ("GATv2", "GATv2Probability", STEP131_GAT_THRESHOLD),
        (
            "EfficientNetV2-S",
            "EfficientNetProbability",
            STEP131_EFFICIENTNET_THRESHOLD,
        ),
        (
            "50/50 frozen fusion",
            "FusionProbability",
            STEP131_FUSION_THRESHOLD,
        ),
    )


def _step132_validate_predictions(
    geometry_root: Path,
) -> dict[str, pd.DataFrame]:
    branches: dict[str, pd.DataFrame] = {}
    required = {
        "StudyId",
        "Laterality",
        "Target",
        "GATv2Probability",
        "EfficientNetProbability",
        "FusionProbability",
    }
    for branch in STEP131_BRANCHES:
        path = geometry_root / branch / "external_predictions.csv"
        if not path.is_file():
            raise FileNotFoundError(
                f"Step 13.2 requires the completed Step 13.1 predictions: {path}"
            )
        frame = pd.read_csv(path, dtype={"StudyId": str})
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise RuntimeError(f"{path} is missing columns: {missing}")
        frame["Laterality"] = frame["Laterality"].astype(str).str.upper()
        frame["Target"] = pd.to_numeric(frame["Target"], errors="raise").astype(int)
        if frame.duplicated(["StudyId", "Laterality"]).any():
            raise RuntimeError(f"Duplicate breast keys in {path}")
        frame = frame.sort_values(["StudyId", "Laterality"]).reset_index(drop=True)
        branches[branch] = frame
    key_columns = ["StudyId", "Laterality", "Target"]
    if not branches[STEP131_BRANCHES[0]][key_columns].equals(
        branches[STEP131_BRANCHES[1]][key_columns]
    ):
        raise RuntimeError("Step 13.1 branch predictions are not paired one-to-one.")
    return branches


def _step132_bootstrap_confidence_intervals(
    branch_frames: dict[str, pd.DataFrame],
    repetitions: int,
    seed: int,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cluster-bootstrap metrics and paired geometry differences by StudyId."""
    corrected = branch_frames["geometry_corrected_png"]
    unique_studies = corrected["StudyId"].drop_duplicates().to_numpy(dtype=str)
    study_indices = {
        study_id: np.flatnonzero(corrected["StudyId"].to_numpy(dtype=str) == study_id)
        for study_id in unique_studies
    }
    rng = np.random.default_rng(seed)
    stored: dict[tuple[str, str, str], list[float]] = {
        (branch, method, metric): []
        for branch in STEP131_BRANCHES
        for method, _, _ in _step132_method_specifications()
        for metric in STEP132_BOOTSTRAP_METRICS
    }
    print(
        f"StudyId bootstrap: {repetitions:,} repetitions over "
        f"{len(unique_studies):,} StudyIds",
        flush=True,
    )
    report_every = max(1, repetitions // 10)
    for repetition in range(repetitions):
        sampled_studies = rng.choice(
            unique_studies, size=len(unique_studies), replace=True
        )
        sampled_indices = np.concatenate(
            [study_indices[study_id] for study_id in sampled_studies]
        )
        for branch, frame in branch_frames.items():
            sampled = frame.iloc[sampled_indices]
            targets = sampled["Target"].to_numpy(dtype=np.int64)
            for method, score_column, threshold in _step132_method_specifications():
                values = classification_metrics(
                    targets,
                    sampled[score_column].to_numpy(dtype=np.float64),
                    threshold,
                )
                for metric in STEP132_BOOTSTRAP_METRICS:
                    stored[(branch, method, metric)].append(float(values[metric]))
        completed = repetition + 1
        if completed % report_every == 0 or completed == repetitions:
            filled = int(round(24 * completed / repetitions))
            print(
                f"[{'#' * filled}{'-' * (24 - filled)}] bootstrap "
                f"{completed:,}/{repetitions:,}",
                flush=True,
            )

    ci_rows: list[dict] = []
    point_metrics: dict[tuple[str, str], dict] = {}
    for branch, frame in branch_frames.items():
        targets = frame["Target"].to_numpy(dtype=np.int64)
        for method, score_column, threshold in _step132_method_specifications():
            point = classification_metrics(
                targets,
                frame[score_column].to_numpy(dtype=np.float64),
                threshold,
            )
            point_metrics[(branch, method)] = point
            for metric in STEP132_BOOTSTRAP_METRICS:
                samples = np.asarray(stored[(branch, method, metric)], dtype=np.float64)
                valid = samples[np.isfinite(samples)]
                lower, upper = np.quantile(valid, [0.025, 0.975])
                ci_rows.append(
                    {
                        "Branch": branch,
                        "Role": (
                            "Primary"
                            if branch == "geometry_corrected_png"
                            else "Sensitivity comparator"
                        ),
                        "Method": method,
                        "Metric": metric,
                        "PointEstimate": float(point[metric]),
                        "CI95_Lower": float(lower),
                        "CI95_Upper": float(upper),
                        "ValidRepetitions": int(len(valid)),
                    }
                )
    ci_table = pd.DataFrame(ci_rows)
    ci_table.to_csv(
        output_dir / "studyid_bootstrap_95ci.csv",
        index=False,
        encoding="utf-8-sig",
    )

    delta_rows: list[dict] = []
    for method, _, _ in _step132_method_specifications():
        for metric in STEP132_BOOTSTRAP_METRICS:
            corrected_values = np.asarray(
                stored[("geometry_corrected_png", method, metric)], dtype=np.float64
            )
            uncorrected_values = np.asarray(
                stored[("uncorrected_png", method, metric)], dtype=np.float64
            )
            differences = corrected_values - uncorrected_values
            valid = differences[np.isfinite(differences)]
            lower, upper = np.quantile(valid, [0.025, 0.975])
            point_difference = (
                float(point_metrics[("geometry_corrected_png", method)][metric])
                - float(point_metrics[("uncorrected_png", method)][metric])
            )
            delta_rows.append(
                {
                    "Comparison": "geometry_corrected_minus_uncorrected",
                    "Method": method,
                    "Metric": metric,
                    "PointDifference": point_difference,
                    "CI95_Lower": float(lower),
                    "CI95_Upper": float(upper),
                    "ProbabilityCorrectedGreater": float(np.mean(valid > 0.0)),
                    "ValidRepetitions": int(len(valid)),
                }
            )
    delta_table = pd.DataFrame(delta_rows)
    delta_table.to_csv(
        output_dir / "paired_geometry_bootstrap_differences.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return ci_table, delta_table


def _step132_numeric_summary(
    frame: pd.DataFrame,
    group_columns: list[str],
    value_columns: list[str],
) -> pd.DataFrame:
    rows: list[dict] = []
    group_argument = group_columns[0] if len(group_columns) == 1 else group_columns
    for group_key, group in frame.groupby(group_argument, dropna=False, sort=True):
        keys = (group_key,) if len(group_columns) == 1 else tuple(group_key)
        base = dict(zip(group_columns, keys))
        for value_column in value_columns:
            values = pd.to_numeric(group[value_column], errors="coerce").dropna()
            if values.empty:
                continue
            rows.append(
                {
                    **base,
                    "Measurement": value_column,
                    "N": int(len(values)),
                    "Mean": float(values.mean()),
                    "SD": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    "Q1": float(values.quantile(0.25)),
                    "Median": float(values.median()),
                    "Q3": float(values.quantile(0.75)),
                    "Minimum": float(values.min()),
                    "Maximum": float(values.max()),
                }
            )
    return pd.DataFrame(rows)


def _step132_image_geometry_tables(
    mammo_root: Path,
    vindr_manifest: pd.DataFrame,
    output_dir: Path,
) -> pd.DataFrame:
    mammo_path = mammo_root / "results" / "step5_feature_extraction" / "image_manifest.csv"
    if not mammo_path.is_file():
        raise FileNotFoundError(mammo_path)
    mammo = pd.read_csv(mammo_path, dtype={"StudyId": str})
    mammo_geometry = pd.DataFrame(
        {
            "DatasetRepresentation": "Mammo-tr source PNG",
            "Width": pd.to_numeric(mammo["ExpectedWidth"], errors="raise"),
            "Height": pd.to_numeric(mammo["ExpectedHeight"], errors="raise"),
        }
    )
    vindr_rows: list[dict] = []
    for row in vindr_manifest.itertuples(index=False):
        for view in ("CC", "MLO"):
            actual_width = int(getattr(row, f"{view}_ActualWidth"))
            actual_height = int(getattr(row, f"{view}_ActualHeight"))
            official_width = int(getattr(row, f"{view}_CSVWidth"))
            official_height = int(getattr(row, f"{view}_CSVHeight"))
            corrected_width = int(
                round(actual_height * float(official_width) / float(official_height))
            )
            vindr_rows.extend(
                [
                    {
                        "DatasetRepresentation": "VinDr downloaded PNG",
                        "Width": actual_width,
                        "Height": actual_height,
                    },
                    {
                        "DatasetRepresentation": "VinDr geometry-corrected input",
                        "Width": corrected_width,
                        "Height": actual_height,
                    },
                    {
                        "DatasetRepresentation": "VinDr official CSV geometry",
                        "Width": official_width,
                        "Height": official_height,
                    },
                ]
            )
    geometry = pd.concat(
        [mammo_geometry, pd.DataFrame(vindr_rows)], ignore_index=True
    )
    geometry["AspectRatioWidthHeight"] = geometry["Width"] / geometry["Height"]
    geometry["PixelArea"] = geometry["Width"] * geometry["Height"]
    summary = _step132_numeric_summary(
        geometry,
        ["DatasetRepresentation"],
        ["Width", "Height", "AspectRatioWidthHeight", "PixelArea"],
    )
    summary.to_csv(
        output_dir / "image_geometry_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return summary


def _step132_graph_size_table(
    mammo_root: Path,
    geometry_root: Path,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    mammo_path = mammo_root / "results" / "step5_feature_extraction" / "image_qc.csv"
    if not mammo_path.is_file():
        raise FileNotFoundError(mammo_path)
    mammo = pd.read_csv(mammo_path)
    frames = [
        pd.DataFrame(
            {
                "DatasetRepresentation": "Mammo-tr",
                "Target": pd.to_numeric(mammo["Target"], errors="raise").astype(int),
                "View": mammo["View"].astype(str),
                "RetainedNodes": pd.to_numeric(
                    mammo["RetainedPatches"], errors="raise"
                ),
            }
        )
    ]
    for branch in STEP131_BRANCHES:
        path = geometry_root / branch / "image_graph_summary.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path)
        frames.append(
            pd.DataFrame(
                {
                    "DatasetRepresentation": f"VinDr {branch}",
                    "Target": pd.to_numeric(frame["Target"], errors="raise").astype(int),
                    "View": frame["View"].astype(str),
                    "RetainedNodes": pd.to_numeric(
                        frame["RetainedNodes"], errors="raise"
                    ),
                }
            )
        )
    graph_values = pd.concat(frames, ignore_index=True)
    summary = _step132_numeric_summary(
        graph_values,
        ["DatasetRepresentation", "Target", "View"],
        ["RetainedNodes"],
    )
    summary.to_csv(
        output_dir / "graph_node_distribution_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return summary, graph_values


def _step132_select_intensity_sample(
    images: pd.DataFrame,
    sample_size: int,
    seed: int,
) -> pd.DataFrame:
    selected: list[pd.DataFrame] = []
    per_target = max(1, sample_size // 2)
    for target in (0, 1):
        part = images.loc[images["Target"].eq(target)]
        count = min(per_target, len(part))
        if count:
            selected.append(part.sample(n=count, random_state=seed + target))
    result = pd.concat(selected, ignore_index=True)
    if len(result) < sample_size:
        used = set(result["SampleKey"].astype(str))
        remainder = images.loc[~images["SampleKey"].astype(str).isin(used)]
        add = min(sample_size - len(result), len(remainder))
        if add:
            result = pd.concat(
                [result, remainder.sample(n=add, random_state=seed + 17)],
                ignore_index=True,
            )
    return result.sort_values("SampleKey").reset_index(drop=True)


def _step132_intensity_record(
    dataset: str,
    sample_key: str,
    target: int,
    image: np.ndarray,
) -> dict:
    tissue = image[image > 0]
    values = tissue if tissue.size else image.ravel()
    return {
        "Dataset": dataset,
        "SampleKey": sample_key,
        "Target": int(target),
        "Width": int(image.shape[1]),
        "Height": int(image.shape[0]),
        "NonzeroFraction": float(np.mean(image > 0)),
        "TissueMean": float(np.mean(values)),
        "TissueSD": float(np.std(values)),
        "TissueP10": float(np.quantile(values, 0.10)),
        "TissueMedian": float(np.median(values)),
        "TissueP90": float(np.quantile(values, 0.90)),
    }


def _step132_intensity_audit(
    mammo_root: Path,
    vindr_manifest: pd.DataFrame,
    sample_size: int,
    seed: int,
    output_dir: Path,
) -> pd.DataFrame:
    mammo_manifest = pd.read_csv(
        mammo_root / "results" / "step5_feature_extraction" / "image_manifest.csv",
        dtype={"StudyId": str},
    )
    mammo_images = pd.DataFrame(
        {
            "SampleKey": "mammo_" + mammo_manifest["ImageId"].astype(str),
            "Target": pd.to_numeric(mammo_manifest["Target"], errors="raise").astype(int),
            "Path": mammo_manifest["SourcePath"].astype(str),
            "Laterality": mammo_manifest["Laterality"].astype(str),
        }
    )
    vindr_image_rows: list[dict] = []
    for row in vindr_manifest.itertuples(index=False):
        for view in ("CC", "MLO"):
            image_id = str(getattr(row, f"{view}_ImageId"))
            vindr_image_rows.append(
                {
                    "SampleKey": "vindr_" + image_id,
                    "Target": int(row.Target),
                    "Path": str(getattr(row, f"{view}_Path")),
                    "Laterality": str(row.Laterality),
                    "OfficialWidth": int(getattr(row, f"{view}_CSVWidth")),
                    "OfficialHeight": int(getattr(row, f"{view}_CSVHeight")),
                }
            )
    vindr_images = pd.DataFrame(vindr_image_rows)
    mammo_sample = _step132_select_intensity_sample(mammo_images, sample_size, seed)
    vindr_sample = _step132_select_intensity_sample(vindr_images, sample_size, seed)
    rows: list[dict] = []
    print(
        f"Intensity audit: {len(mammo_sample):,} Mammo-tr and "
        f"{len(vindr_sample):,} VinDr images",
        flush=True,
    )
    for dataset, sample in (("Mammo-tr", mammo_sample), ("VinDr corrected", vindr_sample)):
        for position, row in enumerate(sample.itertuples(index=False), start=1):
            path = Path(str(row.Path))
            if dataset == "Mammo-tr":
                with Image.open(path) as image_handle:
                    decoded = np.asarray(image_handle.convert("L"), dtype=np.uint8)
                oriented, _ = standardize_orientation(decoded, str(row.Laterality))
                processed = apply_clahe_preserving_original_zeros(
                    oriented, APPROVED_CLAHE_CLIP_LIMIT
                )
            else:
                processed, _ = _step131_preprocess_image(
                    path,
                    str(row.Laterality),
                    int(row.OfficialWidth),
                    int(row.OfficialHeight),
                    "geometry_corrected_png",
                )
            rows.append(
                _step132_intensity_record(
                    dataset,
                    str(row.SampleKey),
                    int(row.Target),
                    processed,
                )
            )
            if position % 100 == 0 or position == len(sample):
                print(
                    f"  {dataset}: {position:,}/{len(sample):,} images",
                    flush=True,
                )
    image_metrics = pd.DataFrame(rows)
    image_metrics.to_csv(
        output_dir / "intensity_sample_image_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary = _step132_numeric_summary(
        image_metrics,
        ["Dataset", "Target"],
        [
            "NonzeroFraction",
            "TissueMean",
            "TissueSD",
            "TissueP10",
            "TissueMedian",
            "TissueP90",
        ],
    )
    summary.to_csv(
        output_dir / "intensity_distribution_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return image_metrics


def _step132_cohort_and_score_tables(
    mammo_root: Path,
    vindr_manifest: pd.DataFrame,
    branch_frames: dict[str, pd.DataFrame],
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    mammo_pairs = pd.read_csv(
        mammo_root / "results" / "step3_holdout_split" / "modeling_holdout.csv",
        dtype={"StudyId": str},
    )
    mammo_reference = pd.read_csv(
        mammo_root
        / "results"
        / "step10_complementary_model_fusion"
        / "10_2_score_fusion"
        / "fusion_predictions.csv",
        dtype={"StudyId": str},
    )
    cohort_rows = []
    for name, frame in (
        ("Mammo-tr eligible cohort", mammo_pairs),
        ("Mammo-tr internal score reference", mammo_reference),
        ("VinDr external cohort", vindr_manifest),
    ):
        targets = pd.to_numeric(frame["Target"], errors="raise").astype(int)
        cohort_rows.append(
            {
                "Cohort": name,
                "StudyIds": int(frame["StudyId"].nunique()),
                "BreastPairs": int(len(frame)),
                "BenignPairs": int((targets == 0).sum()),
                "PositivePairs": int((targets == 1).sum()),
                "PositivePrevalence": float(targets.mean()),
            }
        )
    cohort_table = pd.DataFrame(cohort_rows)
    cohort_table.to_csv(
        output_dir / "cohort_comparison.csv", index=False, encoding="utf-8-sig"
    )

    categorical_rows: list[dict] = []
    for dataset, frame in (
        ("Mammo-tr", mammo_pairs),
        ("VinDr", vindr_manifest),
    ):
        for variable in ("BreastBirads", "DensityName", "Laterality"):
            counts = frame[variable].fillna("Missing").astype(str).value_counts()
            for category, count in counts.items():
                categorical_rows.append(
                    {
                        "Dataset": dataset,
                        "Variable": variable,
                        "Category": category,
                        "Count": int(count),
                        "Percentage": float(100.0 * count / len(frame)),
                    }
                )
    categorical_table = pd.DataFrame(categorical_rows)
    categorical_table.to_csv(
        output_dir / "clinical_distribution_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )

    score_frames = [
        pd.DataFrame(
            {
                "DatasetRepresentation": "Mammo-tr internal reference",
                "Target": pd.to_numeric(
                    mammo_reference["Target"], errors="raise"
                ).astype(int),
                "GATv2": pd.to_numeric(
                    mammo_reference["GATv2Probability"], errors="raise"
                ),
                "EfficientNetV2-S": pd.to_numeric(
                    mammo_reference["EfficientNetNoAugProbability"], errors="raise"
                ),
                "Fusion": pd.to_numeric(
                    mammo_reference["PrimaryAlpha50Score"], errors="raise"
                ),
            }
        )
    ]
    for branch, frame in branch_frames.items():
        score_frames.append(
            pd.DataFrame(
                {
                    "DatasetRepresentation": f"VinDr {branch}",
                    "Target": frame["Target"].astype(int),
                    "GATv2": frame["GATv2Probability"].astype(float),
                    "EfficientNetV2-S": frame["EfficientNetProbability"].astype(float),
                    "Fusion": frame["FusionProbability"].astype(float),
                }
            )
        )
    score_values = pd.concat(score_frames, ignore_index=True)
    score_summary = _step132_numeric_summary(
        score_values,
        ["DatasetRepresentation", "Target"],
        ["GATv2", "EfficientNetV2-S", "Fusion"],
    )
    score_summary.to_csv(
        output_dir / "model_score_distribution_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return cohort_table, categorical_table, score_values


def _step132_error_audit(
    vindr_manifest: pd.DataFrame,
    branch_frames: dict[str, pd.DataFrame],
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    corrected = branch_frames["geometry_corrected_png"].merge(
        vindr_manifest[
            ["StudyId", "Laterality", "DensityName", "BreastBirads"]
        ],
        on=["StudyId", "Laterality", "BreastBirads"],
        how="left",
        validate="one_to_one",
    )
    corrected["Correct"] = corrected["FusionPrediction"].eq(corrected["Target"])
    corrected["ErrorType"] = np.select(
        [
            corrected["Target"].eq(1) & corrected["FusionPrediction"].eq(0),
            corrected["Target"].eq(0) & corrected["FusionPrediction"].eq(1),
        ],
        ["False negative", "False positive"],
        default="Correct",
    )
    errors = corrected.loc[~corrected["Correct"]].copy()
    errors.to_csv(
        output_dir / "primary_corrected_fusion_error_cases.csv",
        index=False,
        encoding="utf-8-sig",
    )
    subgroup_rows: list[dict] = []
    for variable in ("Laterality", "DensityName", "BreastBirads"):
        for category, group in corrected.groupby(variable, dropna=False, sort=True):
            target = group["Target"].to_numpy(dtype=np.int64)
            prediction = group["FusionPrediction"].to_numpy(dtype=np.int64)
            tp = int(np.sum((target == 1) & (prediction == 1)))
            fn = int(np.sum((target == 1) & (prediction == 0)))
            tn = int(np.sum((target == 0) & (prediction == 0)))
            fp = int(np.sum((target == 0) & (prediction == 1)))
            subgroup_rows.append(
                {
                    "Variable": variable,
                    "Category": str(category),
                    "Pairs": int(len(group)),
                    "Positives": int(np.sum(target == 1)),
                    "Negatives": int(np.sum(target == 0)),
                    "Sensitivity": float(tp / (tp + fn)) if tp + fn else np.nan,
                    "Specificity": float(tn / (tn + fp)) if tn + fp else np.nan,
                    "Precision": float(tp / (tp + fp)) if tp + fp else np.nan,
                    "TP": tp,
                    "FN": fn,
                    "TN": tn,
                    "FP": fp,
                }
            )
    subgroup_table = pd.DataFrame(subgroup_rows)
    subgroup_table.to_csv(
        output_dir / "primary_corrected_fusion_subgroup_errors.csv",
        index=False,
        encoding="utf-8-sig",
    )

    keys = ["StudyId", "Laterality", "Target"]
    agreement = branch_frames["uncorrected_png"][keys + ["FusionPrediction"]].merge(
        branch_frames["geometry_corrected_png"][keys + ["FusionPrediction"]],
        on=keys,
        suffixes=("_Uncorrected", "_Corrected"),
        validate="one_to_one",
    )
    agreement["UncorrectedCorrect"] = agreement["FusionPrediction_Uncorrected"].eq(
        agreement["Target"]
    )
    agreement["CorrectedCorrect"] = agreement["FusionPrediction_Corrected"].eq(
        agreement["Target"]
    )
    agreement["Relationship"] = np.select(
        [
            agreement["UncorrectedCorrect"] & agreement["CorrectedCorrect"],
            ~agreement["UncorrectedCorrect"] & ~agreement["CorrectedCorrect"],
            agreement["UncorrectedCorrect"] & ~agreement["CorrectedCorrect"],
        ],
        ["Correct by both", "Wrong by both", "Correct only uncorrected"],
        default="Correct only geometry-corrected",
    )
    agreement_table = (
        agreement.groupby(["Target", "Relationship"], sort=True)
        .size()
        .rename("Pairs")
        .reset_index()
    )
    agreement_table.to_csv(
        output_dir / "geometry_branch_case_agreement.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return subgroup_table, agreement_table


def _step132_domain_shift_figure(
    cohort_table: pd.DataFrame,
    geometry_summary: pd.DataFrame,
    graph_values: pd.DataFrame,
    score_values: pd.DataFrame,
    output_dir: Path,
) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(15, 10))
    prevalence = cohort_table.loc[
        cohort_table["Cohort"].isin(
            ["Mammo-tr eligible cohort", "VinDr external cohort"]
        )
    ].copy()
    axes[0, 0].bar(
        ["Mammo-tr", "VinDr"],
        100.0 * prevalence["PositivePrevalence"].to_numpy(),
        color=["#1f4e79", "#2a9d8f"],
    )
    axes[0, 0].set_title("A. Positive prevalence")
    axes[0, 0].set_ylabel("Positive breast pairs (%)")
    axes[0, 0].grid(axis="y", alpha=0.25)

    aspect = geometry_summary.loc[
        geometry_summary["Measurement"].eq("AspectRatioWidthHeight")
        & geometry_summary["DatasetRepresentation"].isin(
            [
                "Mammo-tr source PNG",
                "VinDr downloaded PNG",
                "VinDr geometry-corrected input",
            ]
        )
    ]
    axes[0, 1].bar(
        ["Mammo-tr", "VinDr\ndownloaded", "VinDr\ncorrected"],
        aspect["Median"].to_numpy(),
        color=["#1f4e79", "#e76f51", "#2a9d8f"],
    )
    axes[0, 1].set_title("B. Median image aspect ratio")
    axes[0, 1].set_ylabel("Width / height")
    axes[0, 1].grid(axis="y", alpha=0.25)

    node_groups = [
        graph_values.loc[
            graph_values["DatasetRepresentation"].eq(label), "RetainedNodes"
        ].to_numpy()
        for label in (
            "Mammo-tr",
            "VinDr uncorrected_png",
            "VinDr geometry_corrected_png",
        )
    ]
    axes[1, 0].boxplot(
        node_groups,
        tick_labels=["Mammo-tr", "VinDr\nuncorrected", "VinDr\ncorrected"],
        showfliers=False,
    )
    axes[1, 0].set_title("C. Graph nodes per image")
    axes[1, 0].set_ylabel("Retained nodes")
    axes[1, 0].grid(axis="y", alpha=0.25)

    labels = []
    values = []
    for dataset_label, short_label in (
        ("Mammo-tr internal reference", "Mammo-tr"),
        ("VinDr geometry_corrected_png", "VinDr corrected"),
    ):
        for target in (0, 1):
            labels.append(f"{short_label}\nT{target}")
            values.append(
                score_values.loc[
                    score_values["DatasetRepresentation"].eq(dataset_label)
                    & score_values["Target"].eq(target),
                    "Fusion",
                ].to_numpy()
            )
    axes[1, 1].boxplot(values, tick_labels=labels, showfliers=False)
    axes[1, 1].axhline(
        STEP131_FUSION_THRESHOLD,
        color="#e76f51",
        linestyle="--",
        label=f"Frozen threshold {STEP131_FUSION_THRESHOLD:.3f}",
    )
    axes[1, 1].set_title("D. Frozen-fusion score distributions")
    axes[1, 1].set_ylabel("Fusion score")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(axis="y", alpha=0.25)

    figure.suptitle(
        "Step 13.2 VinDr external domain-shift overview",
        fontsize=16,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(output_dir / "domain_shift_overview.png", dpi=180)
    plt.close(figure)


def _step132_bootstrap_figure(
    ci_table: pd.DataFrame,
    output_dir: Path,
) -> None:
    metrics = ["roc_auc", "pr_auc", "sensitivity", "specificity", "precision", "f2", "mcc"]
    frame = ci_table.loc[
        ci_table["Branch"].eq("geometry_corrected_png")
        & ci_table["Metric"].isin(metrics)
    ].copy()
    figure, axes = plt.subplots(1, 3, figsize=(17, 5.5), sharey=True)
    for axis, (method, _, _) in zip(axes, _step132_method_specifications()):
        part = frame.loc[frame["Method"].eq(method)].set_index("Metric").loc[metrics]
        point = part["PointEstimate"].to_numpy()
        lower = point - part["CI95_Lower"].to_numpy()
        upper = part["CI95_Upper"].to_numpy() - point
        axis.errorbar(
            point,
            np.arange(len(metrics)),
            xerr=np.vstack([lower, upper]),
            fmt="o",
            capsize=4,
            color="#1f4e79",
        )
        axis.set_yticks(np.arange(len(metrics)), metrics)
        axis.set_xlim(-0.05, 1.05)
        axis.set_title(method)
        axis.grid(axis="x", alpha=0.25)
        axis.invert_yaxis()
    figure.suptitle(
        "Geometry-corrected VinDr performance with StudyId-level bootstrap 95% CIs",
        fontsize=14,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    figure.savefig(output_dir / "studyid_bootstrap_95ci.png", dpi=180)
    plt.close(figure)


def run_step132_vindr_reliability_domain_shift(args: argparse.Namespace) -> None:
    """Audit external uncertainty and Mammo-tr-to-VinDr domain shift."""
    if not args.vindr_root:
        raise ValueError("Step 13.2 requires --vindr-root.")
    start = time.perf_counter()
    mammo_root = Path(args.data_root).resolve()
    vindr_root = Path(args.vindr_root).resolve()
    preflight_root = vindr_root / "results" / "step13_vindr_external_validation"
    geometry_root = preflight_root / "13_1_png_geometry_sensitivity"
    output_dir = Path(
        args.step132_output
        if args.step132_output
        else preflight_root / "13_2_external_reliability_domain_shift_audit"
    ).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = preflight_root / "vindr_external_test_manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    vindr_manifest = pd.read_csv(manifest_path, dtype={"StudyId": str})
    branch_frames = _step132_validate_predictions(geometry_root)
    expected_keys = vindr_manifest[["StudyId", "Laterality", "Target"]].copy()
    expected_keys["StudyId"] = expected_keys["StudyId"].astype(str)
    expected_keys["Target"] = expected_keys["Target"].astype(int)
    expected_keys = expected_keys.sort_values(["StudyId", "Laterality"]).reset_index(drop=True)
    observed_keys = branch_frames["geometry_corrected_png"][
        ["StudyId", "Laterality", "Target"]
    ]
    if not expected_keys.equals(observed_keys):
        raise RuntimeError("Step 13.2 predictions do not match the locked VinDr manifest.")

    print("=" * 78, flush=True)
    print("STEP 13.2 VINDR EXTERNAL RELIABILITY AND DOMAIN-SHIFT AUDIT", flush=True)
    print(
        f"Studies: {vindr_manifest.StudyId.nunique():,} | "
        f"Pairs: {len(vindr_manifest):,} | Positives: {int(vindr_manifest.Target.sum()):,}",
        flush=True,
    )
    print("Training: NO | threshold tuning: NO | previous results overwritten: NO", flush=True)
    print("=" * 78, flush=True)

    print("[####--------------------] Stage 1/6 | paired StudyId bootstrap", flush=True)
    ci_table, delta_table = _step132_bootstrap_confidence_intervals(
        branch_frames,
        int(args.step132_bootstrap_repetitions),
        int(args.seed),
        output_dir,
    )
    _step132_bootstrap_figure(ci_table, output_dir)

    print("[########----------------] Stage 2/6 | cohort and score distributions", flush=True)
    cohort_table, _, score_values = _step132_cohort_and_score_tables(
        mammo_root, vindr_manifest, branch_frames, output_dir
    )

    print("[############------------] Stage 3/6 | image geometry comparison", flush=True)
    geometry_summary = _step132_image_geometry_tables(
        mammo_root, vindr_manifest, output_dir
    )

    print("[################--------] Stage 4/6 | graph-node and intensity audit", flush=True)
    _, graph_values = _step132_graph_size_table(
        mammo_root, geometry_root, output_dir
    )
    _step132_intensity_audit(
        mammo_root,
        vindr_manifest,
        int(args.step132_intensity_sample_per_dataset),
        int(args.seed),
        output_dir,
    )

    print("[####################----] Stage 5/6 | subgroup and paired error audit", flush=True)
    subgroup_table, agreement_table = _step132_error_audit(
        vindr_manifest, branch_frames, output_dir
    )
    _step132_domain_shift_figure(
        cohort_table,
        geometry_summary,
        graph_values,
        score_values,
        output_dir,
    )

    print("[########################] Stage 6/6 | compact report and provenance", flush=True)
    fusion_metrics = ci_table.loc[
        ci_table["Branch"].eq("geometry_corrected_png")
        & ci_table["Method"].eq("50/50 frozen fusion")
        & ci_table["Metric"].isin(
            ["roc_auc", "pr_auc", "sensitivity", "specificity", "precision", "f2", "mcc"]
        )
    ].set_index("Metric")
    fusion_deltas = delta_table.loc[
        delta_table["Method"].eq("50/50 frozen fusion")
        & delta_table["Metric"].isin(
            ["roc_auc", "pr_auc", "sensitivity", "specificity", "precision", "f2", "mcc"]
        )
    ].set_index("Metric")
    elapsed_minutes = (time.perf_counter() - start) / 60.0
    config = {
        "step": "13.2 VinDr external reliability and domain-shift audit",
        "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "mammo_root": str(mammo_root),
        "vindr_root": str(vindr_root),
        "locked_manifest": str(manifest_path),
        "geometry_sensitivity_source": str(geometry_root),
        "studyid_bootstrap_repetitions": int(args.step132_bootstrap_repetitions),
        "bootstrap_seed": int(args.seed),
        "bootstrap_unit": "StudyId; all breast pairs for a sampled StudyId remain together",
        "intensity_sample_per_dataset": int(args.step132_intensity_sample_per_dataset),
        "primary_branch": "geometry_corrected_png",
        "training_or_finetuning": False,
        "probability_calibration": False,
        "threshold_tuning": False,
        "fusion_weight_tuning": False,
        "previous_result_files_modified": False,
        "elapsed_minutes": elapsed_minutes,
    }
    write_json(output_dir / "step13_2_config.json", config)
    lines = [
        "STEP 13.2 VINDR EXTERNAL RELIABILITY AND DOMAIN-SHIFT AUDIT",
        "=" * 72,
        f"StudyIds: {vindr_manifest.StudyId.nunique():,}",
        f"Breast pairs: {len(vindr_manifest):,}",
        f"Positive breast pairs: {int(vindr_manifest.Target.sum()):,}",
        f"StudyId bootstrap repetitions: {int(args.step132_bootstrap_repetitions):,}",
        "Training/fine-tuning: NO",
        "Probability calibration: NO",
        "Threshold or fusion-weight tuning: NO",
        "Previous results overwritten: NO",
        "",
        "PRIMARY GEOMETRY-CORRECTED FUSION: POINT ESTIMATE (95% CI)",
    ]
    for metric in ("roc_auc", "pr_auc", "sensitivity", "specificity", "precision", "f2", "mcc"):
        row = fusion_metrics.loc[metric]
        lines.append(
            f"{metric}: {row.PointEstimate:.4f} "
            f"({row.CI95_Lower:.4f} to {row.CI95_Upper:.4f})"
        )
    lines.extend(["", "CORRECTED MINUS UNCORRECTED FUSION: PAIRED DIFFERENCE (95% CI)"])
    for metric in ("roc_auc", "pr_auc", "sensitivity", "specificity", "precision", "f2", "mcc"):
        row = fusion_deltas.loc[metric]
        lines.append(
            f"{metric}: {row.PointDifference:+.4f} "
            f"({row.CI95_Lower:+.4f} to {row.CI95_Upper:+.4f}); "
            f"P(corrected > uncorrected)={row.ProbabilityCorrectedGreater:.3f}"
        )
    lines.extend(
        [
            "",
            "INTERPRETATION RULES",
            "A 95% CI describes sampling uncertainty; it does not improve performance.",
            "A paired-difference CI crossing zero does not establish a stable branch advantage.",
            "This audit diagnoses external domain shift; it is not model retraining.",
            "External performance remains the reported result and was not retuned.",
            "",
            f"Elapsed minutes: {elapsed_minutes:.2f}",
        ]
    )
    summary = "\n".join(lines) + "\n"
    (output_dir / "step13_2_summary.txt").write_text(summary, encoding="utf-8")
    print(summary, flush=True)
    print(f"Step 13.2 outputs: {output_dir}", flush=True)


# =============================================================================
# CONSOLIDATED COMMAND-LINE INTERFACE
# =============================================================================

def configure_data_root(data_root: str | Path) -> Path:
    """Point all Step 1-5 global paths at the selected dataset root."""
    global ROOT, CSV_PATH, IMAGE_ROOT
    global STEP1_DIR, STEP2_DIR, STEP3_DIR, STEP4_DIR, STEP5_DIR
    ROOT = Path(data_root).resolve()
    CSV_PATH = ROOT / "Mammo_tr.csv"
    IMAGE_ROOT = ROOT / "Mammo_tr_images"
    STEP1_DIR = ROOT / "results" / "step1_dataset_audit"
    STEP2_DIR = ROOT / "results" / "step2_clahe_evaluation"
    STEP3_DIR = ROOT / "results" / "step3_holdout_split"
    STEP4_DIR = ROOT / "results" / "step4_combined_preprocessing"
    STEP5_DIR = Path(
        os.environ.get(
            "MAMMO_STEP5_DIR",
            str(ROOT / "results" / "step5_feature_extraction"),
        )
    ).resolve()
    return ROOT


def make_step6_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        data_root=str(Path(args.data_root).resolve()),
        step5_dir=args.step5_output,
        output_dir=args.step6_output,
        k=args.graph_k,
        max_pairs=args.max_pairs,
    )


def make_step7_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        data_root=str(Path(args.data_root).resolve()),
        step6_dir=args.step6_output,
        output_dir=args.step7_output,
        device=args.device,
    )


def make_step8_run_args(
    args: argparse.Namespace, run: int, output_dir: Path
) -> argparse.Namespace:
    root = Path(args.data_root).resolve()
    step6_dir = (
        Path(args.step6_output).resolve()
        if args.step6_output
        else root / "results" / "step6_graph_construction"
    )
    return argparse.Namespace(
        data_root=str(root),
        step6_dir=str(step6_dir),
        output_dir=str(output_dir / f"run_{run}"),
        run=run,
        seed=args.seed,
        batch_size=args.gnn_batch_size,
        max_epochs=args.max_epochs,
        patience=args.patience,
        minimum_delta=args.minimum_delta,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        gradient_clip=args.gradient_clip,
        hidden_dimension=args.hidden_dimension,
        graph_layers=args.graph_layers,
        fusion_dimension=args.fusion_dimension,
        dropout=args.dropout,
        device=args.device,
        resume=not args.no_resume,
    )


def terminal_progress_bar(current: int, total: int, width: int = 30) -> str:
    """Return a fixed-width terminal progress bar."""
    total = max(1, int(total))
    current = min(max(0, int(current)), total)
    filled = min(width, int(round(width * current / total)))
    return "#" * filled + "-" * (width - filled)


class VariantMammographyGraphPairDataset(MammographyGraphPairDataset):
    """Load original graphs plus optional pixel-derived augmented ResNet features."""

    def __init__(
        self,
        step6_dir: str | Path,
        folds: Iterable[int],
        augmented_feature_path: str | Path | None = None,
        positive_variants: Iterable[str] | None = None,
        fixed_variant: str | None = None,
    ) -> None:
        super().__init__(step6_dir, folds=folds)
        base_pairs = self.pairs.copy()
        frames: list[pd.DataFrame] = []
        if fixed_variant is None:
            original = base_pairs.copy()
            original["FeatureVariant"] = "original"
            frames.append(original)
            for variant in positive_variants or []:
                augmented = base_pairs[base_pairs["Target"].eq(1)].copy()
                augmented["FeatureVariant"] = str(variant)
                augmented["PairKey"] = (
                    augmented["PairKey"].astype(str) + "__" + str(variant)
                )
                frames.append(augmented)
        else:
            variant_frame = base_pairs.copy()
            variant_frame["FeatureVariant"] = str(fixed_variant)
            frames.append(variant_frame)
        self.pairs = pd.concat(frames, ignore_index=True)
        self.augmented_feature_path = (
            Path(augmented_feature_path).resolve()
            if augmented_feature_path is not None
            else None
        )
        self._augmented_h5: h5py.File | None = None

    def _ensure_augmented_open(self) -> None:
        if self.augmented_feature_path is None:
            raise RuntimeError("An augmented feature file is required for this variant.")
        if self._augmented_h5 is None:
            self._augmented_h5 = h5py.File(self.augmented_feature_path, "r")

    def _load_variant_view(self, image_key: str, view: str, variant: str) -> Data:
        if variant == "original":
            return self._load_view(image_key, view)
        self._ensure_open()
        self._ensure_augmented_open()
        assert self._feature_h5 is not None
        assert self._edge_h5 is not None
        assert self._augmented_h5 is not None
        original_group = self._feature_h5[f"images/{image_key}"]
        edge_group = self._edge_h5[f"images/{image_key}"]
        variant_group = self._augmented_h5[
            f"variants/{variant}/images/{image_key}"
        ]
        visual_features = variant_group["features"][:].astype(np.float32)
        position = original_group["xy_normalized"][:].astype(np.float32)
        edge_index = edge_group["edge_index"][:].astype(np.int64)
        if len(visual_features) != len(position):
            raise RuntimeError(
                f"Variant feature count mismatch for {variant}/{image_key}."
            )
        node_features = np.concatenate([visual_features, position], axis=1)
        return Data(
            x=torch.from_numpy(node_features),
            edge_index=torch.from_numpy(edge_index),
            pos=torch.from_numpy(position),
            image_key=str(image_key),
            view=str(view),
            feature_variant=str(variant),
        )

    def __getitem__(self, index: int) -> dict:
        row = self.pairs.iloc[int(index)]
        variant = str(row.FeatureVariant)
        return {
            "cc": self._load_variant_view(str(row.CCImageKey), "CC", variant),
            "mlo": self._load_variant_view(str(row.MLOImageKey), "MLO", variant),
            "y": torch.tensor(int(row.Target), dtype=torch.long),
            "fold": torch.tensor(int(row.Fold), dtype=torch.long),
            "pair_key": str(row.PairKey),
            "study_id": str(row.StudyId),
            "laterality": str(row.Laterality),
        }

    def close(self) -> None:
        super().close()
        if self._augmented_h5 is not None:
            self._augmented_h5.close()
            self._augmented_h5 = None


def affine_mammogram_variant(
    image: np.ndarray,
    angle_degrees: float,
    zoom: float,
) -> np.ndarray:
    """Apply a mild, same-size affine transform with a zero-valued border."""
    height, width = image.shape
    matrix = cv2.getRotationMatrix2D(
        (float(width - 1) / 2.0, float(height - 1) / 2.0),
        float(angle_degrees),
        float(zoom),
    )
    transformed = cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return np.ascontiguousarray(transformed, dtype=np.uint8)


def generate_step8_variant_features(
    image_keys: Iterable[str],
    variants: dict[str, dict[str, float]],
    output_path: Path,
    args: argparse.Namespace,
    stage_label: str,
) -> dict:
    """Extract transformed frozen-ResNet features without saving transformed pixels."""
    import torch

    root = Path(args.data_root).resolve()
    step5_dir = (
        Path(args.step5_output).resolve()
        if args.step5_output
        else root / "results" / "step5_feature_extraction"
    )
    manifest = pd.read_csv(step5_dir / "image_manifest.csv", dtype={"StudyId": str})
    manifest["ImageKey"] = manifest["ImageKey"].astype(str)
    manifest = manifest.set_index("ImageKey", drop=False)
    requested_keys = sorted(set(map(str, image_keys)))
    missing = sorted(set(requested_keys).difference(manifest.index))
    if missing:
        raise RuntimeError(f"Missing image keys for Step 8 variants: {missing[:5]}")
    device_name = (
        args.device
        if args.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    encoder, _, _ = load_frozen_resnet50(device_name, False)
    source_feature_path = step5_dir / "features.h5"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    completed = 0
    resumed = 0
    total = len(requested_keys) * len(variants)
    with h5py.File(source_feature_path, "r") as source_features, h5py.File(
        output_path, "a"
    ) as output:
        output.attrs["pixel_images_saved"] = False
        output.attrs["extractor"] = "frozen_resnet50_IMAGENET1K_V2"
        output.attrs["orientation_rule"] = "L unchanged; R horizontal flip"
        output.attrs["clahe_clip_limit"] = APPROVED_CLAHE_CLIP_LIMIT
        for variant_name, transform in variants.items():
            variant_root = output.require_group(f"variants/{variant_name}/images")
            for image_key in requested_keys:
                completed += 1
                source_group = source_features[f"images/{image_key}"]
                expected_count = int(source_group["features"].shape[0])
                if image_key in variant_root:
                    existing = variant_root[image_key]
                    if existing["features"].shape == (
                        expected_count,
                        STEP5_FEATURE_DIM,
                    ):
                        resumed += 1
                        bar = terminal_progress_bar(completed, total)
                        if completed % 10 == 0 or completed == total:
                            print(
                                f"[{bar}] {completed:04d}/{total:04d} | {stage_label} | "
                                f"variant={variant_name} | resumed={resumed}",
                                flush=True,
                            )
                        continue
                    del variant_root[image_key]
                row = manifest.loc[image_key]
                with Image.open(Path(row.SourcePath)) as pil_image:
                    original = np.asarray(pil_image.convert("L"), dtype=np.uint8)
                oriented, _ = standardize_orientation(original, str(row.Laterality))
                processed = apply_clahe_preserving_original_zeros(
                    oriented, APPROVED_CLAHE_CLIP_LIMIT
                )
                transformed = affine_mammogram_variant(
                    processed,
                    angle_degrees=float(transform["angle"]),
                    zoom=float(transform["zoom"]),
                )
                coordinates = source_group["xy"][:].astype(np.int32)
                feature_batches: list[np.ndarray] = []
                for start in range(0, len(coordinates), args.batch_size):
                    coordinate_batch = coordinates[start : start + args.batch_size]
                    patches = [
                        transformed[
                            int(y) : int(y) + PATCH_SIZE,
                            int(x) : int(x) + PATCH_SIZE,
                        ]
                        for x, y in coordinate_batch
                    ]
                    if any(patch.shape != (PATCH_SIZE, PATCH_SIZE) for patch in patches):
                        raise RuntimeError(f"Invalid transformed patch for {image_key}.")
                    batch_array = np.stack(
                        [prepare_patch_for_pretrained_cnn(patch) for patch in patches]
                    )
                    tensor = torch.from_numpy(batch_array).to(
                        device=device_name, dtype=torch.float32
                    )
                    with torch.inference_mode():
                        features = encoder(tensor)
                    feature_batches.append(
                        features.detach().cpu().numpy().astype(np.float16)
                    )
                all_features = np.concatenate(feature_batches, axis=0)
                if all_features.shape != (expected_count, STEP5_FEATURE_DIM):
                    raise RuntimeError(f"Unexpected transformed feature shape: {image_key}")
                group = variant_root.create_group(image_key)
                group.create_dataset(
                    "features",
                    data=all_features,
                    compression="lzf",
                    chunks=(min(64, expected_count), STEP5_FEATURE_DIM),
                )
                group.attrs["angle_degrees"] = float(transform["angle"])
                group.attrs["zoom"] = float(transform["zoom"])
                group.attrs["source_pixels_saved"] = False
                bar = terminal_progress_bar(completed, total)
                if completed % 10 == 0 or completed == total:
                    print(
                        f"[{bar}] {completed:04d}/{total:04d} | {stage_label} | "
                        f"variant={variant_name} | image={image_key}",
                        flush=True,
                    )
        output.flush()
    del encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "images": len(requested_keys),
        "variants": list(variants),
        "variant_image_jobs": total,
        "resumed": resumed,
        "output": str(output_path),
    }


def step8_candidate_objective(
    loss_method: str,
    targets: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> dict:
    positives = int(targets.sum())
    negatives = int(len(targets) - positives)
    if positives <= 0 or negatives <= 0:
        raise RuntimeError("Step 8 training requires both target classes.")
    if loss_method == "weighted_bce":
        return {
            "loss_method": loss_method,
            "positive_weight": float(negatives / positives),
            "negative_weight": 1.0,
            "gamma": 0.0,
            "sampling": "ordinary_random",
        }
    focal_method = (
        "positive_aware_focal"
        if loss_method == "positive_aware_focal"
        else "class_balanced_focal"
    )
    objective = step9_focal_objective(
        focal_method,
        negatives=negatives,
        positives=positives,
        gamma=args.focal_gamma,
        beta=args.class_balance_beta,
    )
    objective["loss_method"] = loss_method
    return objective


def evaluate_step8_candidate(
    model,
    loader,
    device: torch.device,
    objective: dict,
) -> dict:
    if objective["loss_method"] == "weighted_bce":
        pos_weight = torch.tensor(
            objective["positive_weight"], dtype=torch.float32, device=device
        )
        return evaluate(model, loader, device, pos_weight)
    return evaluate_focal(
        model,
        loader,
        device,
        gamma=float(objective["gamma"]),
        negative_weight=float(objective["negative_weight"]),
        positive_weight=float(objective["positive_weight"]),
    )


def step8_training_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    objective: dict,
    device: torch.device,
) -> torch.Tensor:
    if objective["loss_method"] == "weighted_bce":
        return F.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=torch.tensor(
                objective["positive_weight"], dtype=torch.float32, device=device
            ),
        )
    return binary_focal_loss(
        logits,
        targets,
        gamma=float(objective["gamma"]),
        negative_weight=float(objective["negative_weight"]),
        positive_weight=float(objective["positive_weight"]),
    )


def train_step8_candidate(
    args: argparse.Namespace,
    output_root: Path,
    candidate_name: str,
    loss_method: str,
    augmented_feature_path: Path | None = None,
    positive_variants: Iterable[str] | None = None,
    model_architecture: str = "graphsage",
    workflow_label: str = "Step 8",
    result_step: int | str = 8,
    l1_lambda: float = 0.0,
) -> dict:
    """Train one graph candidate with terminal progress and resumable checkpoints."""
    if l1_lambda < 0:
        raise ValueError("l1_lambda must be non-negative.")
    set_seed(args.seed)
    root = Path(args.data_root).resolve()
    step6_dir = (
        Path(args.step6_output).resolve()
        if args.step6_output
        else root / "results" / "step6_graph_construction"
    )
    candidate_dir = output_root / "checkpoints" / candidate_name
    candidate_dir.mkdir(parents=True, exist_ok=True)
    train_dataset = VariantMammographyGraphPairDataset(
        step6_dir,
        folds=HOLDOUT_SPLIT["training"],
        augmented_feature_path=augmented_feature_path,
        positive_variants=positive_variants,
    )
    evaluation_dataset = VariantMammographyGraphPairDataset(
        step6_dir,
        folds=[HOLDOUT_SPLIT["validation"]],
    )
    targets_array = train_dataset.pairs["Target"].to_numpy(dtype=np.int64)
    device = torch.device(
        args.device
        if args.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    objective = step8_candidate_objective(loss_method, targets_array, args, device)
    objective["regularization"] = {
        "l1_lambda": float(l1_lambda),
        "l2_weight_decay": float(args.weight_decay),
        "l1_applied_to": "trainable weight tensors with ndim > 1",
    }
    if loss_method == "positive_aware_focal":
        train_loader, train_sampler = make_positive_aware_loader(
            train_dataset,
            batch_size=args.gnn_batch_size,
            device=device,
            seed=args.seed,
        )
    else:
        train_loader = make_loader(
            train_dataset, args.gnn_batch_size, True, device
        )
        train_sampler = None
    evaluation_loader = make_loader(
        evaluation_dataset, args.gnn_batch_size, False, device
    )
    model = build_step8_graph_model(args, model_architecture).to(device)
    model_parameter_count = int(
        sum(parameter.numel() for parameter in model.parameters())
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5, min_lr=1e-6
    )
    best_path = candidate_dir / "best_model.pt"
    last_path = candidate_dir / "last_checkpoint.pt"
    history_path = candidate_dir / "training_history.csv"
    metrics_path = candidate_dir / "metrics.json"
    predictions_path = candidate_dir / "evaluation_predictions.csv"
    if metrics_path.exists():
        result = json.loads(metrics_path.read_text(encoding="utf-8"))
        stored_architecture = result.get("model_architecture", "graphsage")
        if stored_architecture != model_architecture:
            raise RuntimeError(
                f"Step 8 {candidate_name} architecture mismatch: "
                f"stored={stored_architecture}, requested={model_architecture}."
            )
        train_dataset.close()
        evaluation_dataset.close()
        print(f"{workflow_label} {candidate_name} already complete; skipping.", flush=True)
        return result

    best_pr_auc = -math.inf
    epochs_without_improvement = 0
    first_epoch = 1
    history: list[dict] = []
    started = time.perf_counter()
    if not args.no_resume and last_path.exists():
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        if checkpoint.get("candidate_name") != candidate_name:
            raise RuntimeError("Step 8 checkpoint candidate name mismatch.")
        if checkpoint.get("model_architecture", "graphsage") != model_architecture:
            raise RuntimeError("Step 8 checkpoint architecture mismatch.")
        stored_l1_lambda = float(checkpoint.get("l1_lambda", 0.0))
        if not math.isclose(stored_l1_lambda, float(l1_lambda), abs_tol=1e-12):
            raise RuntimeError(
                "Step 8 checkpoint L1 regularization mismatch: "
                f"stored={stored_l1_lambda}, requested={l1_lambda}."
            )
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        best_pr_auc = float(checkpoint["best_pr_auc"])
        epochs_without_improvement = int(checkpoint["epochs_without_improvement"])
        first_epoch = int(checkpoint["epoch"]) + 1
        if history_path.exists():
            history = pd.read_csv(history_path).to_dict("records")
        print(
            f"Resuming {workflow_label} {candidate_name} from epoch {first_epoch}.",
            flush=True,
        )

    for epoch in range(first_epoch, args.max_epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        loss_sum = 0.0
        optimization_loss_sum = 0.0
        l1_penalty_sum = 0.0
        sample_count = 0
        positive_seen = 0
        for batch in train_loader:
            cc_graph, mlo_graph, targets = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(cc_graph, mlo_graph)
            data_loss = step8_training_loss(logits, targets, objective, device)
            if l1_lambda > 0:
                l1_norm = torch.stack(
                    [
                        parameter.abs().sum()
                        for parameter in model.parameters()
                        if parameter.requires_grad and parameter.ndim > 1
                    ]
                ).sum()
                l1_penalty = float(l1_lambda) * l1_norm
                loss = data_loss + l1_penalty
            else:
                l1_penalty = torch.zeros((), device=device)
                loss = data_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
            optimizer.step()
            count = int(targets.numel())
            loss_sum += float(data_loss.item()) * count
            optimization_loss_sum += float(loss.item()) * count
            l1_penalty_sum += float(l1_penalty.item()) * count
            sample_count += count
            positive_seen += int(targets.sum().item())
        evaluation = evaluate_step8_candidate(
            model, evaluation_loader, device, objective
        )
        scheduler.step(evaluation["pr_auc"])
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / sample_count,
            "training_objective_loss": optimization_loss_sum / sample_count,
            "l1_penalty": l1_penalty_sum / sample_count,
            "training_samples_seen": sample_count,
            "training_positive_samples_seen": positive_seen,
            "validation_loss": evaluation["loss"],
            "validation_roc_auc": evaluation["roc_auc"],
            "validation_pr_auc": evaluation["pr_auc"],
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        if evaluation["pr_auc"] > best_pr_auc + args.minimum_delta:
            best_pr_auc = float(evaluation["pr_auc"])
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "validation_pr_auc": best_pr_auc,
                    "candidate_name": candidate_name,
                    "loss_method": loss_method,
                    "model_architecture": model_architecture,
                    "objective": objective,
                    "l1_lambda": float(l1_lambda),
                    "positive_variants": list(positive_variants or []),
                },
                best_path,
            )
        else:
            epochs_without_improvement += 1
        bar = terminal_progress_bar(epoch, args.max_epochs)
        print(
            f"[{bar}] {epoch:03d}/{args.max_epochs:03d} | {workflow_label} | "
            f"{candidate_name} | train_loss={row['train_loss']:.5f} | "
            f"L1={row['l1_penalty']:.5f} | "
            f"val_PR_AUC={row['validation_pr_auc']:.5f} | "
            f"best={best_pr_auc:.5f} | "
            f"early-stop={epochs_without_improvement}/{args.patience}",
            flush=True,
        )
        pd.DataFrame(history).to_csv(history_path, index=False)
        torch.save(
            {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "epoch": epoch,
                "best_pr_auc": best_pr_auc,
                "epochs_without_improvement": epochs_without_improvement,
                "candidate_name": candidate_name,
                "loss_method": loss_method,
                "model_architecture": model_architecture,
                "objective": objective,
                "l1_lambda": float(l1_lambda),
            },
            last_path,
        )
        if epochs_without_improvement >= args.patience:
            print(
                f"{workflow_label} {candidate_name}: early stopping at epoch {epoch}.",
                flush=True,
            )
            break

    if not best_path.exists():
        raise RuntimeError(f"No best checkpoint created for {candidate_name}.")
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    evaluation = evaluate_step8_candidate(model, evaluation_loader, device, objective)
    policies = choose_validation_threshold_policies(
        evaluation["targets"], evaluation["probabilities"]
    )
    threshold = float(policies["maximum_f2"]["threshold"])
    selected_metrics = classification_metrics(
        evaluation["targets"], evaluation["probabilities"], threshold
    )
    fixed_metrics = classification_metrics(
        evaluation["targets"], evaluation["probabilities"], 0.5
    )
    pd.DataFrame(
        {
            "PairKey": evaluation["pair_keys"],
            "Target": evaluation["targets"],
            "Probability": evaluation["probabilities"],
            "Threshold": threshold,
            "Prediction": (evaluation["probabilities"] >= threshold).astype(int),
        }
    ).to_csv(predictions_path, index=False)
    result = {
        "step": result_step,
        "candidate_name": candidate_name,
        "model_architecture": model_architecture,
        "model_parameter_count": model_parameter_count,
        "loss_method": loss_method,
        "split": {
            "training_codes": HOLDOUT_SPLIT["training"],
            "validation_test_code": HOLDOUT_SPLIT["validation"],
            "validation_and_test_are_same_subset": True,
            "independent_test_set_present": False,
        },
        "training_pairs_including_augmented_copies": int(len(train_dataset)),
        "training_original_pairs": 2983,
        "training_positive_samples_including_augmented_copies": int(
            targets_array.sum()
        ),
        "validation_test_pairs": int(len(evaluation_dataset)),
        "validation_test_positives": int(evaluation_dataset.pairs.Target.sum()),
        "objective": objective,
        "regularization": {
            "l1_lambda": float(l1_lambda),
            "l2_weight_decay": float(args.weight_decay),
            "l1_applied_to": "trainable weight tensors with ndim > 1",
        },
        "positive_variants": list(positive_variants or []),
        "best_epoch": int(checkpoint["epoch"]),
        "selection_metric": "validation_test_pr_auc",
        "threshold_policy": "maximum_f2_on_validation_test_subset",
        "evaluation_maximum_f2": selected_metrics,
        "evaluation_fixed_0_5": fixed_metrics,
        "elapsed_minutes": (time.perf_counter() - started) / 60.0,
    }
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    train_dataset.close()
    evaluation_dataset.close()
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(json.dumps(result, indent=2), flush=True)
    return result


def print_step8_stage(stage: int, total: int, label: str) -> None:
    bar = terminal_progress_bar(stage, total, width=24)
    print(f"[{bar}] Step 8 stage {stage}/{total} | {label}", flush=True)


def prepare_step8_two_way_split(root: Path, output_dir: Path) -> dict:
    """Merge the former training+validation partitions into one 80% training set."""
    step6_dir = root / "results" / "step6_graph_construction"
    pair_path = step6_dir / "breast_pair_manifest.csv"
    pairs = pd.read_csv(pair_path, dtype={"StudyId": str})
    pairs["TwoWayRole"] = np.where(
        pairs["Fold"].isin(HOLDOUT_SPLIT["training"]),
        "Training",
        "ValidationTest",
    )
    training = pairs[pairs["TwoWayRole"].eq("Training")]
    evaluation = pairs[pairs["TwoWayRole"].eq("ValidationTest")]
    overlap = set(training.StudyId.astype(str)).intersection(
        evaluation.StudyId.astype(str)
    )
    checks = {
        "training_pairs": int(len(training)),
        "training_positive_pairs": int(training.Target.sum()),
        "validation_test_pairs": int(len(evaluation)),
        "validation_test_positive_pairs": int(evaluation.Target.sum()),
        "training_studies": int(training.StudyId.nunique()),
        "validation_test_studies": int(evaluation.StudyId.nunique()),
        "study_overlap": int(len(overlap)),
        "validation_and_test_are_same_subset": True,
        "independent_test_set_present": False,
    }
    expected = {
        "training_pairs": 2983,
        "training_positive_pairs": 76,
        "validation_test_pairs": 745,
        "validation_test_positive_pairs": 19,
        "study_overlap": 0,
    }
    for name, value in expected.items():
        if checks[name] != value:
            raise RuntimeError(
                f"Step 8 two-way split check failed for {name}: "
                f"expected {value}, got {checks[name]}."
            )

    compact_manifest = pairs[
        ["PairKey", "StudyId", "Laterality", "Target", "TwoWayRole"]
    ].copy()
    split_manifest_path = output_dir / "split_manifest.csv"
    if split_manifest_path.exists():
        prepared = pd.read_csv(split_manifest_path, dtype={"StudyId": str})
        if len(prepared) != len(compact_manifest):
            raise RuntimeError(
                "The existing Step 8 split manifest is incomplete; remove it and "
                "rerun Step 8 preparation."
            )
        print(
            "Step 8 split metadata is already prepared; skipping cache relabel.",
            flush=True,
        )
    else:
        # Relabel reusable metadata once. Feature values and graph edges are unchanged.
        mapping = pairs[["StudyId", "Laterality", "Fold"]].copy()
        mapping["SplitRole"] = pairs["TwoWayRole"]
        synchronize_cached_holdout_labels(mapping)
        technical_manifest = STEP3_DIR / "modeling_holdout.csv"
        if technical_manifest.exists():
            frame = pd.read_csv(technical_manifest, dtype={"StudyId": str})
            frame["SplitRole"] = np.where(
                frame["Fold"].isin(HOLDOUT_SPLIT["training"]),
                "Training",
                "ValidationTest",
            )
            frame.to_csv(technical_manifest, index=False, encoding="utf-8-sig")
        compact_manifest.to_csv(split_manifest_path, index=False)
    return checks


def evaluate_step8_tta(
    args: argparse.Namespace,
    output_root: Path,
    selected_candidate: str,
    selected_loss_method: str,
    augmented_feature_path: Path,
    tta_variants: Iterable[str],
) -> dict:
    """Average original and transformed probabilities using a frozen threshold."""
    tta_variants = tuple(tta_variants)
    root = Path(args.data_root).resolve()
    step6_dir = (
        Path(args.step6_output).resolve()
        if args.step6_output
        else root / "results" / "step6_graph_construction"
    )
    candidate_dir = output_root / "checkpoints" / selected_candidate
    candidate_metrics = json.loads(
        (candidate_dir / "metrics.json").read_text(encoding="utf-8")
    )
    checkpoint = torch.load(
        candidate_dir / "best_model.pt",
        map_location="cpu",
        weights_only=False,
    )
    device = torch.device(
        args.device
        if args.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = PairedGraphSAGE(
        input_dimension=2050,
        hidden_dimension=args.hidden_dimension,
        graph_layers=args.graph_layers,
        fusion_dimension=args.fusion_dimension,
        dropout=args.dropout,
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    objective = checkpoint["objective"]
    original_dataset = VariantMammographyGraphPairDataset(
        step6_dir, folds=[HOLDOUT_SPLIT["validation"]]
    )
    original_loader = make_loader(
        original_dataset, args.gnn_batch_size, False, device
    )
    original = evaluate_step8_candidate(model, original_loader, device, objective)
    probability_columns = {"OriginalProbability": original["probabilities"]}
    for position, variant in enumerate(tta_variants, start=1):
        dataset = VariantMammographyGraphPairDataset(
            step6_dir,
            folds=[HOLDOUT_SPLIT["validation"]],
            augmented_feature_path=augmented_feature_path,
            fixed_variant=str(variant),
        )
        loader = make_loader(dataset, args.gnn_batch_size, False, device)
        evaluated = evaluate_step8_candidate(model, loader, device, objective)
        if evaluated["pair_keys"] != original["pair_keys"]:
            raise RuntimeError("TTA pair order differs from original evaluation order.")
        probability_columns[f"{variant}Probability"] = evaluated["probabilities"]
        dataset.close()
        bar = terminal_progress_bar(position, len(tta_variants))
        print(
            f"[{bar}] TTA prediction {position}/{len(tta_variants)} | "
            f"variant={variant}",
            flush=True,
        )
    stacked = np.vstack(list(probability_columns.values()))
    tta_probability = stacked.mean(axis=0)
    frozen_threshold = float(
        candidate_metrics["evaluation_maximum_f2"]["threshold"]
    )
    tta_metrics = classification_metrics(
        original["targets"], tta_probability, frozen_threshold
    )
    prediction_frame = pd.DataFrame(
        {
            "PairKey": original["pair_keys"],
            "Target": original["targets"],
            **probability_columns,
            "TTAProbability": tta_probability,
            "FrozenThreshold": frozen_threshold,
            "TTAPrediction": (tta_probability >= frozen_threshold).astype(int),
        }
    )
    prediction_frame.to_csv(
        output_root / "checkpoints" / "tta_evaluation_predictions.csv", index=False
    )
    result = {
        "step": "8.5",
        "selected_candidate": selected_candidate,
        "loss_method": selected_loss_method,
        "tta_variants": ["original", *tta_variants],
        "probability_aggregation": "arithmetic_mean",
        "threshold_reoptimized_after_tta": False,
        "frozen_threshold": frozen_threshold,
        "validation_and_test_are_same_subset": True,
        "independent_test_set_present": False,
        "evaluation_fixed_threshold": tta_metrics,
    }
    (output_root / "checkpoints" / "tta_metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    original_dataset.close()
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def save_step8_two_way_report(
    output_dir: Path,
    split_checks: dict,
    candidate_results: dict[str, dict],
    tta_result: dict,
    selected_loss_candidate: str,
    selected_pre_tta_candidate: str,
) -> None:
    rows: list[dict] = []
    merged_predictions: pd.DataFrame | None = None
    for candidate, result in candidate_results.items():
        metrics = result["evaluation_maximum_f2"]
        rows.append(
            {
                "Method": candidate,
                "ValidationPRAUC": metrics["pr_auc"],
                "ValidationROCAUC": metrics["roc_auc"],
                "Sensitivity": metrics["sensitivity"],
                "Specificity": metrics["specificity"],
                "Precision": metrics["precision"],
                "F1": metrics["f1"],
                "F2": metrics["f2"],
                "MCC": metrics["mcc"],
                "Threshold": metrics["threshold"],
                "TN": metrics["tn"],
                "FP": metrics["fp"],
                "FN": metrics["fn"],
                "TP": metrics["tp"],
                "IsTTA": False,
            }
        )
        path = output_dir / "checkpoints" / candidate / "evaluation_predictions.csv"
        frame = pd.read_csv(path)[["PairKey", "Target", "Probability"]]
        frame = frame.rename(columns={"Probability": f"{candidate}_Probability"})
        merged_predictions = (
            frame
            if merged_predictions is None
            else merged_predictions.merge(frame, on=["PairKey", "Target"], validate="one_to_one")
        )
    tta_metrics = tta_result["evaluation_fixed_threshold"]
    tta_candidate = str(tta_result["selected_candidate"])
    rows.append(
        {
            "Method": f"{tta_candidate}_TTA",
            "ValidationPRAUC": tta_metrics["pr_auc"],
            "ValidationROCAUC": tta_metrics["roc_auc"],
            "Sensitivity": tta_metrics["sensitivity"],
            "Specificity": tta_metrics["specificity"],
            "Precision": tta_metrics["precision"],
            "F1": tta_metrics["f1"],
            "F2": tta_metrics["f2"],
            "MCC": tta_metrics["mcc"],
            "Threshold": tta_metrics["threshold"],
            "TN": tta_metrics["tn"],
            "FP": tta_metrics["fp"],
            "FN": tta_metrics["fn"],
            "TP": tta_metrics["tp"],
            "IsTTA": True,
        }
    )
    comparison = pd.DataFrame(rows)
    comparison.to_csv(output_dir / "method_comparison.csv", index=False)
    if merged_predictions is not None:
        tta_predictions = pd.read_csv(
            output_dir / "checkpoints" / "tta_evaluation_predictions.csv"
        )[["PairKey", "TTAProbability"]]
        merged_predictions = merged_predictions.merge(
            tta_predictions, on="PairKey", validate="one_to_one"
        )
        merged_predictions.to_csv(
            output_dir / "evaluation_predictions.csv", index=False
        )

    training_candidates = list(candidate_results)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for candidate in training_candidates:
        history = pd.read_csv(
            output_dir / "checkpoints" / candidate / "training_history.csv"
        )
        axes[0].plot(history.epoch, history.train_loss, label=candidate)
        axes[1].plot(history.epoch, history.validation_pr_auc, label=candidate)
    axes[0].set_title("Training loss")
    axes[1].set_title("Validation/test PR-AUC")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=170)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(comparison))
    width = 0.25
    axis.bar(x - width, comparison.ValidationPRAUC, width, label="PR-AUC")
    axis.bar(x, comparison.Sensitivity, width, label="Sensitivity")
    axis.bar(x + width, comparison.F2, width, label="F2")
    axis.set_xticks(x, comparison.Method, rotation=18, ha="right")
    axis.set_ylim(0, 1)
    axis.set_title("Step 8 two-way hold-out method comparison")
    axis.legend()
    axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "method_comparison.png", dpi=170)
    plt.close(fig)

    final_tta_row = comparison.iloc[-1]
    best_non_tta_row = (
        comparison[comparison.IsTTA.eq(False)]
        .sort_values("ValidationPRAUC", ascending=False)
        .iloc[0]
    )
    summary = [
        "STEP 8 TWO-WAY HOLD-OUT TRAINING AND IMPROVEMENT SUMMARY",
        "========================================================",
        "Split: 80% training / 20% validation-testing",
        f"Training pairs: {split_checks['training_pairs']:,} ({split_checks['training_positive_pairs']} malignant)",
        f"Validation/testing pairs: {split_checks['validation_test_pairs']:,} ({split_checks['validation_test_positive_pairs']} malignant)",
        f"StudyId overlap: {split_checks['study_overlap']}",
        "Supervisor protocol: the same 20% subset was used for validation and testing.",
        "Independent test set present: NO",
        "Therefore all reported metrics are internal validation/evaluation results.",
        "",
        "METHODS",
        "Weighted BCE baseline: completed",
        "Class-balanced focal loss: completed",
        "Positive-aware focal loss: completed",
        "Positive-aware focal loss with mild augmentation: completed",
        "GATv2 weighted-BCE controlled baseline: completed",
        "GATv2 weighted-BCE with mild augmentation: completed",
        f"Selected loss candidate by validation PR-AUC: {selected_loss_candidate}",
        f"Best non-TTA candidate by validation PR-AUC: {selected_pre_tta_candidate}",
        "Mild augmentation: positive training breasts only; rotations +/-5 degrees and zoom 0.97/1.03",
        f"TTA evaluated candidate: {tta_candidate}",
        "TTA: original plus rotations -3 and +3 degrees; probabilities averaged",
        "TTA threshold reoptimized: NO (selected model threshold frozen)",
        "",
        "BEST NON-TTA INTERNAL EVALUATION",
        f"Method: {best_non_tta_row.Method}",
        f"PR-AUC: {best_non_tta_row.ValidationPRAUC:.6f}",
        f"ROC-AUC: {best_non_tta_row.ValidationROCAUC:.6f}",
        f"Sensitivity: {best_non_tta_row.Sensitivity:.6f}",
        f"Specificity: {best_non_tta_row.Specificity:.6f}",
        f"Precision: {best_non_tta_row.Precision:.6f}",
        f"F1: {best_non_tta_row.F1:.6f}",
        f"F2: {best_non_tta_row.F2:.6f}",
        f"MCC: {best_non_tta_row.MCC:.6f}",
        f"Confusion matrix: TN={int(best_non_tta_row.TN)}, FP={int(best_non_tta_row.FP)}, FN={int(best_non_tta_row.FN)}, TP={int(best_non_tta_row.TP)}",
        "",
        "FINAL TTA INTERNAL EVALUATION",
        f"PR-AUC: {final_tta_row.ValidationPRAUC:.6f}",
        f"ROC-AUC: {final_tta_row.ValidationROCAUC:.6f}",
        f"Sensitivity: {final_tta_row.Sensitivity:.6f}",
        f"Specificity: {final_tta_row.Specificity:.6f}",
        f"Precision: {final_tta_row.Precision:.6f}",
        f"F1: {final_tta_row.F1:.6f}",
        f"F2: {final_tta_row.F2:.6f}",
        f"MCC: {final_tta_row.MCC:.6f}",
        f"Confusion matrix: TN={int(final_tta_row.TN)}, FP={int(final_tta_row.FP)}, FN={int(final_tta_row.FN)}, TP={int(final_tta_row.TP)}",
    ]
    (output_dir / "step8_summary.txt").write_text(
        "\n".join(summary) + "\n", encoding="utf-8"
    )


def run_step8_all(args: argparse.Namespace) -> None:
    """Run the accepted Step 8 loss, augmentation, TTA, and GATv2 comparisons."""
    root = Path(args.data_root).resolve()
    output_dir = (
        Path(args.step8_output).resolve()
        if args.step8_output
        else root / "results" / "step8_two_way_holdout"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    print_step8_stage(1, 10, "prepare and verify 80/20 StudyId split")
    split_checks = prepare_step8_two_way_split(root, output_dir)
    run_config = {
        "step": 8,
        "data_root": str(root),
        "output_dir": str(output_dir),
        "design": "two_way_80_20_holdout",
        "training_partition_codes": HOLDOUT_SPLIT["training"],
        "validation_test_partition_code": HOLDOUT_SPLIT["validation"],
        "validation_and_test_are_same_subset": True,
        "independent_test_set_present": False,
        "seed": args.seed,
        "batch_size": args.gnn_batch_size,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "minimum_delta": args.minimum_delta,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "gradient_clip": args.gradient_clip,
        "hidden_dimension": args.hidden_dimension,
        "graph_layers": args.graph_layers,
        "fusion_dimension": args.fusion_dimension,
        "dropout": args.dropout,
        "device": args.device,
        "resume": not args.no_resume,
        "candidate_losses": [
            "weighted_bce",
            "class_balanced_focal",
            "positive_aware_focal",
        ],
        "controlled_additional_candidate": {
            "name": "positive_aware_focal_mild_augmentation",
            "loss": "positive_aware_focal",
            "positive_aware_sampling": True,
            "mild_positive_only_augmentation": True,
            "tta_applied": False,
        },
        "controlled_gatv2_candidate": {
            "name": "gatv2_weighted_bce",
            "architecture": "gatv2",
            "attention_heads": 4,
            "loss": "weighted_bce",
            "mild_augmentation": False,
            "tta_applied": False,
        },
        "controlled_gatv2_augmented_candidate": {
            "name": "gatv2_weighted_bce_mild_augmentation",
            "architecture": "gatv2",
            "attention_heads": 4,
            "loss": "weighted_bce",
            "mild_positive_only_augmentation": True,
            "tta_applied": False,
        },
        "mild_augmentation": {
            "training_positive_pairs_only": True,
            "variants": {
                "train_rot_minus5_zoom097": {"angle": -5.0, "zoom": 0.97},
                "train_rot_plus5_zoom103": {"angle": 5.0, "zoom": 1.03},
            },
        },
        "tta": {
            "variants": {
                "tta_rot_minus3": {"angle": -3.0, "zoom": 1.0},
                "tta_rot_plus3": {"angle": 3.0, "zoom": 1.0},
            },
            "probability_aggregation": "arithmetic_mean",
            "threshold_reoptimization": False,
            "applied_to_candidate": "weighted_bce_mild_augmentation",
        },
    }
    (output_dir / "step8_config.json").write_text(
        json.dumps(run_config, indent=2), encoding="utf-8"
    )
    candidate_results: dict[str, dict] = {}
    print_step8_stage(2, 10, "train weighted-BCE baseline")
    candidate_results["weighted_bce"] = train_step8_candidate(
        args, output_dir, "weighted_bce", "weighted_bce"
    )
    print_step8_stage(3, 10, "train class-balanced focal loss")
    candidate_results["class_balanced_focal"] = train_step8_candidate(
        args,
        output_dir,
        "class_balanced_focal",
        "class_balanced_focal",
    )
    print_step8_stage(4, 10, "train positive-aware focal loss")
    candidate_results["positive_aware_focal"] = train_step8_candidate(
        args,
        output_dir,
        "positive_aware_focal",
        "positive_aware_focal",
    )
    base_candidates = (
        "weighted_bce",
        "class_balanced_focal",
        "positive_aware_focal",
    )
    selected_loss_candidate = max(
        base_candidates,
        key=lambda name: candidate_results[name]["evaluation_maximum_f2"][
            "pr_auc"
        ],
    )
    selected_loss_method = candidate_results[selected_loss_candidate]["loss_method"]

    print_step8_stage(5, 10, "reuse mild positive-only variants and weighted-BCE result")
    step6_dir = (
        Path(args.step6_output).resolve()
        if args.step6_output
        else root / "results" / "step6_graph_construction"
    )
    pair_manifest = pd.read_csv(step6_dir / "breast_pair_manifest.csv")
    positive_training = pair_manifest[
        pair_manifest["Fold"].isin(HOLDOUT_SPLIT["training"])
        & pair_manifest["Target"].eq(1)
    ]
    positive_image_keys = set(positive_training.CCImageKey.astype(str)) | set(
        positive_training.MLOImageKey.astype(str)
    )
    variant_feature_path = output_dir / "checkpoints" / "variant_features.h5"
    augmentation_variants = run_config["mild_augmentation"]["variants"]
    generate_step8_variant_features(
        positive_image_keys,
        augmentation_variants,
        variant_feature_path,
        args,
        stage_label="positive-only augmentation",
    )
    augmented_candidate = f"{selected_loss_candidate}_mild_augmentation"
    candidate_results[augmented_candidate] = train_step8_candidate(
        args,
        output_dir,
        augmented_candidate,
        selected_loss_method,
        augmented_feature_path=variant_feature_path,
        positive_variants=list(augmentation_variants),
    )

    print_step8_stage(
        6,
        10,
        "train positive-aware focal loss with mild augmentation",
    )
    positive_aware_augmented_candidate = (
        "positive_aware_focal_mild_augmentation"
    )
    candidate_results[positive_aware_augmented_candidate] = train_step8_candidate(
        args,
        output_dir,
        positive_aware_augmented_candidate,
        "positive_aware_focal",
        augmented_feature_path=variant_feature_path,
        positive_variants=list(augmentation_variants),
    )

    print_step8_stage(
        7,
        10,
        "train controlled GATv2 weighted-BCE baseline",
    )
    gatv2_candidate = "gatv2_weighted_bce"
    candidate_results[gatv2_candidate] = train_step8_candidate(
        args,
        output_dir,
        gatv2_candidate,
        "weighted_bce",
        model_architecture="gatv2",
    )

    print_step8_stage(
        8,
        10,
        "train GATv2 weighted-BCE with mild augmentation",
    )
    gatv2_augmented_candidate = "gatv2_weighted_bce_mild_augmentation"
    candidate_results[gatv2_augmented_candidate] = train_step8_candidate(
        args,
        output_dir,
        gatv2_augmented_candidate,
        "weighted_bce",
        augmented_feature_path=variant_feature_path,
        positive_variants=list(augmentation_variants),
        model_architecture="gatv2",
    )
    selected_pre_tta_candidate = max(
        tuple(candidate_results),
        key=lambda name: candidate_results[name]["evaluation_maximum_f2"][
            "pr_auc"
        ],
    )

    print_step8_stage(9, 10, "reuse the existing TTA ablation for reporting")
    tta_candidate = augmented_candidate
    tta_variants = run_config["tta"]["variants"]
    tta_metrics_path = output_dir / "checkpoints" / "tta_metrics.json"
    if tta_metrics_path.exists():
        cached_tta = json.loads(tta_metrics_path.read_text(encoding="utf-8"))
    else:
        cached_tta = None
    if (
        cached_tta is not None
        and cached_tta.get("selected_candidate") == tta_candidate
    ):
        tta_result = cached_tta
        print(
            f"Step 8 TTA for {tta_candidate} already complete; reusing it.",
            flush=True,
        )
    else:
        evaluation_pairs = pair_manifest[
            pair_manifest["Fold"].eq(HOLDOUT_SPLIT["validation"])
        ]
        evaluation_image_keys = set(
            evaluation_pairs.CCImageKey.astype(str)
        ) | set(evaluation_pairs.MLOImageKey.astype(str))
        generate_step8_variant_features(
            evaluation_image_keys,
            tta_variants,
            variant_feature_path,
            args,
            stage_label="test-time augmentation",
        )
        tta_result = evaluate_step8_tta(
            args,
            output_dir,
            tta_candidate,
            candidate_results[tta_candidate]["loss_method"],
            variant_feature_path,
            tuple(tta_variants),
        )

    print_step8_stage(10, 10, "aggregate compact reports and figures")
    save_step8_two_way_report(
        output_dir,
        split_checks,
        candidate_results,
        tta_result,
        selected_loss_candidate,
        selected_pre_tta_candidate,
    )
    print(
        f"Step 8 complete. Compact results saved in: {output_dir}",
        flush=True,
    )


def print_step91_stage(stage: int, total: int, label: str) -> None:
    """Show the Step 9.1 workflow stage as a terminal progress bar."""
    bar = terminal_progress_bar(stage, total, width=24)
    print(f"[{bar}] Step 9.1 stage {stage}/{total} | {label}", flush=True)


def step91_variant_cache_is_complete(
    path: Path,
    image_keys: Iterable[str],
    variant_names: Iterable[str],
) -> bool:
    """Return whether an existing HDF5 cache has every requested variant image."""
    if not path.exists():
        return False
    requested_keys = tuple(sorted(set(map(str, image_keys))))
    try:
        with h5py.File(path, "r") as features:
            for variant_name in variant_names:
                group_path = f"variants/{variant_name}/images"
                if group_path not in features:
                    return False
                group = features[group_path]
                for image_key in requested_keys:
                    if image_key not in group:
                        return False
                    if group[image_key]["features"].shape[1] != STEP5_FEATURE_DIM:
                        return False
    except (OSError, KeyError, ValueError):
        return False
    return True


def step91_result_row(
    method: str,
    architecture: str,
    augmentation: str,
    result: dict,
    history_path: Path,
) -> dict:
    """Convert one saved candidate result into a compact comparison row."""
    metrics = result["evaluation_maximum_f2"]
    parameter_count = result.get("model_parameter_count")
    if parameter_count is None:
        # Early Step 8 GraphSAGE metrics predate the parameter-count field.
        # Recover it from the saved state dictionary so reporting remains
        # backward-compatible and no model needs to be retrained.
        checkpoint_path = history_path.parent / "best_model.pt"
        if checkpoint_path.exists():
            checkpoint = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=False,
            )
            parameter_count = sum(
                int(tensor.numel())
                for tensor in checkpoint["model_state"].values()
            )
        else:
            parameter_count = 0
    stopping_epoch = (
        int(pd.read_csv(history_path).epoch.max())
        if history_path.exists()
        else None
    )
    return {
        "Method": method,
        "Architecture": architecture,
        "Augmentation": augmentation,
        "Parameters": int(parameter_count),
        "BestEpoch": int(result["best_epoch"]),
        "StoppingEpoch": stopping_epoch,
        "PRAUC": float(metrics["pr_auc"]),
        "ROCAUC": float(metrics["roc_auc"]),
        "Threshold": float(metrics["threshold"]),
        "Accuracy": float(metrics["accuracy"]),
        "BalancedAccuracy": float(metrics["balanced_accuracy"]),
        "Sensitivity": float(metrics["sensitivity"]),
        "Specificity": float(metrics["specificity"]),
        "Precision": float(metrics["precision"]),
        "F1": float(metrics["f1"]),
        "F2": float(metrics["f2"]),
        "MCC": float(metrics["mcc"]),
        "TN": int(metrics["tn"]),
        "FP": int(metrics["fp"]),
        "FN": int(metrics["fn"]),
        "TP": int(metrics["tp"]),
    }


def save_step91_gin_report(
    root: Path,
    output_dir: Path,
    split_checks: dict,
    gin_results: dict[str, dict],
) -> None:
    """Save compact GIN results and controlled architecture comparisons."""
    specifications = [
        (
            "GraphSAGE + Weighted BCE",
            "GraphSAGE",
            "No",
            root
            / "results"
            / "step8_two_way_holdout"
            / "checkpoints"
            / "weighted_bce",
        ),
        (
            "GATv2 + Weighted BCE",
            "GATv2",
            "No",
            root
            / "results"
            / "step8_two_way_holdout"
            / "checkpoints"
            / "gatv2_weighted_bce",
        ),
        (
            "GIN + Weighted BCE",
            "GIN",
            "No",
            output_dir / "checkpoints" / "gin_weighted_bce",
        ),
        (
            "GraphSAGE + Weighted BCE + augmentation",
            "GraphSAGE",
            "Mild positive-only",
            root
            / "results"
            / "step8_two_way_holdout"
            / "checkpoints"
            / "weighted_bce_mild_augmentation",
        ),
        (
            "GATv2 + Weighted BCE + augmentation",
            "GATv2",
            "Mild positive-only",
            root
            / "results"
            / "step8_two_way_holdout"
            / "checkpoints"
            / "gatv2_weighted_bce_mild_augmentation",
        ),
        (
            "GIN + Weighted BCE + augmentation",
            "GIN",
            "Mild positive-only",
            output_dir
            / "checkpoints"
            / "gin_weighted_bce_mild_augmentation",
        ),
    ]
    rows: list[dict] = []
    for method, architecture, augmentation, candidate_dir in specifications:
        metrics_path = candidate_dir / "metrics.json"
        if not metrics_path.exists():
            continue
        result = json.loads(metrics_path.read_text(encoding="utf-8"))
        rows.append(
            step91_result_row(
                method,
                architecture,
                augmentation,
                result,
                candidate_dir / "training_history.csv",
            )
        )
    comparison = pd.DataFrame(rows)
    comparison.to_csv(output_dir / "method_comparison.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for candidate in gin_results:
        history = pd.read_csv(
            output_dir / "checkpoints" / candidate / "training_history.csv"
        )
        label = candidate.replace("gin_", "").replace("_", " ")
        axes[0].plot(history.epoch, history.train_loss, label=label)
        axes[1].plot(history.epoch, history.validation_pr_auc, label=label)
    axes[0].set_title("GIN training loss")
    axes[1].set_title("GIN internal validation PR-AUC")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=170)
    plt.close(fig)

    gin_table = comparison[comparison.Architecture.eq("GIN")].copy()
    best_pr = gin_table.sort_values("PRAUC", ascending=False).iloc[0]
    best_f2 = gin_table.sort_values("F2", ascending=False).iloc[0]
    summary = [
        "STEP 9.1 CONTROLLED GIN EXPERIMENT",
        "==================================",
        "Architecture tested: Graph Isomorphism Network (GIN)",
        "Loss: Weighted BCE",
        "Experiments: without augmentation and with mild positive-only augmentation",
        "Frozen ResNet-50 features reused: YES",
        "Existing Step 6 graphs reused: YES",
        "Existing GraphSAGE/GATv2 results modified: NO",
        "",
        "INTERNAL HOLD-OUT PROTOCOL",
        f"Training pairs: {split_checks['training_pairs']:,} ({split_checks['training_positive_pairs']} malignant)",
        f"Validation/testing pairs: {split_checks['validation_test_pairs']:,} ({split_checks['validation_test_positive_pairs']} malignant)",
        f"StudyId overlap: {split_checks['study_overlap']}",
        "The same 20% subset was used for validation, threshold selection, and internal testing.",
        "Independent test set present: NO",
        "",
        "BEST GIN BY PR-AUC",
        f"Method: {best_pr.Method}",
        f"PR-AUC: {best_pr.PRAUC:.6f}",
        f"ROC-AUC: {best_pr.ROCAUC:.6f}",
        f"Threshold: {best_pr.Threshold:.6f}",
        f"Sensitivity: {best_pr.Sensitivity:.6f}",
        f"Specificity: {best_pr.Specificity:.6f}",
        f"Precision: {best_pr.Precision:.6f}",
        f"F1: {best_pr.F1:.6f}",
        f"F2: {best_pr.F2:.6f}",
        f"MCC: {best_pr.MCC:.6f}",
        f"Confusion matrix: TN={int(best_pr.TN)}, FP={int(best_pr.FP)}, FN={int(best_pr.FN)}, TP={int(best_pr.TP)}",
        "",
        "BEST GIN BY MAXIMUM-F2 OPERATING POINT",
        f"Method: {best_f2.Method}",
        f"F2: {best_f2.F2:.6f}",
        f"PR-AUC: {best_f2.PRAUC:.6f}",
        f"Sensitivity: {best_f2.Sensitivity:.6f}",
        f"Specificity: {best_f2.Specificity:.6f}",
        f"Confusion matrix: TN={int(best_f2.TN)}, FP={int(best_f2.FP)}, FN={int(best_f2.FN)}, TP={int(best_f2.TP)}",
        "",
        "REFERENCE TARGETS FROM STEP 8",
        "Highest previous PR-AUC: 0.8098 (augmented GraphSAGE)",
        "Highest previous F2: 0.8163 (augmented GATv2)",
        "Highest previous MCC: 0.7765 (augmented GATv2)",
        "",
        "FILES",
        "method_comparison.csv: GIN plus matching GraphSAGE/GATv2 controls",
        "training_curves.png: GIN loss and PR-AUC by epoch",
        "checkpoints/<candidate>/metrics.json: complete candidate metrics",
        "checkpoints/<candidate>/evaluation_predictions.csv: internal predictions",
    ]
    (output_dir / "step9_1_summary.txt").write_text(
        "\n".join(summary) + "\n", encoding="utf-8"
    )


def run_step91_gin(args: argparse.Namespace) -> None:
    """Run GIN with and without mild positive-only augmentation."""
    root = Path(args.data_root).resolve()
    output_dir = (
        Path(args.step9_output).resolve()
        if args.step9_output
        else root / "results" / "step9_1_gin"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print_step91_stage(1, 5, "verify the accepted 80/20 StudyId split")
    step8_reference_dir = root / "results" / "step8_two_way_holdout"
    split_checks = prepare_step8_two_way_split(root, step8_reference_dir)
    shutil.copy2(
        step8_reference_dir / "split_manifest.csv",
        output_dir / "split_manifest.csv",
    )
    run_config = {
        "step": "9.1",
        "experiment": "controlled_gin_architecture_comparison",
        "data_root": str(root),
        "output_dir": str(output_dir),
        "architecture": "gin",
        "loss": "weighted_bce",
        "experiments": [
            "gin_weighted_bce",
            "gin_weighted_bce_mild_augmentation",
        ],
        "training_partition_codes": HOLDOUT_SPLIT["training"],
        "validation_test_partition_code": HOLDOUT_SPLIT["validation"],
        "validation_and_test_are_same_subset": True,
        "independent_test_set_present": False,
        "seed": args.seed,
        "batch_size": args.gnn_batch_size,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "hidden_dimension": args.hidden_dimension,
        "graph_layers": args.graph_layers,
        "fusion_dimension": args.fusion_dimension,
        "dropout": args.dropout,
        "device": args.device,
        "threshold_policy": "maximum_f2_on_validation_test_subset",
        "augmentation": {
            "positive_training_pairs_only": True,
            "variants": {
                "train_rot_minus5_zoom097": {"angle": -5.0, "zoom": 0.97},
                "train_rot_plus5_zoom103": {"angle": 5.0, "zoom": 1.03},
            },
        },
    }
    (output_dir / "step9_1_config.json").write_text(
        json.dumps(run_config, indent=2), encoding="utf-8"
    )

    print_step91_stage(2, 5, "train GIN weighted-BCE baseline")
    gin_results: dict[str, dict] = {}
    baseline_name = "gin_weighted_bce"
    gin_results[baseline_name] = train_step8_candidate(
        args,
        output_dir,
        baseline_name,
        "weighted_bce",
        model_architecture="gin",
        workflow_label="Step 9.1",
        result_step="9.1",
    )

    print_step91_stage(3, 5, "prepare or reuse mild augmentation features")
    step6_dir = (
        Path(args.step6_output).resolve()
        if args.step6_output
        else root / "results" / "step6_graph_construction"
    )
    pair_manifest = pd.read_csv(step6_dir / "breast_pair_manifest.csv")
    positive_training = pair_manifest[
        pair_manifest["Fold"].isin(HOLDOUT_SPLIT["training"])
        & pair_manifest["Target"].eq(1)
    ]
    positive_image_keys = set(positive_training.CCImageKey.astype(str)) | set(
        positive_training.MLOImageKey.astype(str)
    )
    variants = run_config["augmentation"]["variants"]
    step8_variant_path = (
        step8_reference_dir / "checkpoints" / "variant_features.h5"
    )
    if step91_variant_cache_is_complete(
        step8_variant_path, positive_image_keys, variants
    ):
        variant_feature_path = step8_variant_path
        print(
            "[########################] Step 9.1 augmentation features | "
            "reusing the complete Step 8 frozen-ResNet variant cache",
            flush=True,
        )
    else:
        variant_feature_path = checkpoint_dir / "variant_features.h5"
        generate_step8_variant_features(
            positive_image_keys,
            variants,
            variant_feature_path,
            args,
            stage_label="Step 9.1 positive-only augmentation",
        )

    print_step91_stage(4, 5, "train GIN with mild positive-only augmentation")
    augmented_name = "gin_weighted_bce_mild_augmentation"
    gin_results[augmented_name] = train_step8_candidate(
        args,
        output_dir,
        augmented_name,
        "weighted_bce",
        augmented_feature_path=variant_feature_path,
        positive_variants=list(variants),
        model_architecture="gin",
        workflow_label="Step 9.1",
        result_step="9.1",
    )

    print_step91_stage(5, 5, "save compact GIN and architecture comparisons")
    save_step91_gin_report(root, output_dir, split_checks, gin_results)
    print(
        f"Step 9.1 complete. GIN results saved in: {output_dir}",
        flush=True,
    )


def print_step92_stage(stage: int, total: int, label: str) -> None:
    """Show the Step 9.2 workflow stage as a terminal progress bar."""
    bar = terminal_progress_bar(stage, total, width=24)
    print(f"[{bar}] Step 9.2 stage {stage}/{total} | {label}", flush=True)


def save_step92_graphgps_report(
    root: Path,
    output_dir: Path,
    split_checks: dict,
    graphgps_results: dict[str, dict],
) -> None:
    """Save GraphGPS results and comparisons with prior architectures."""
    specifications = [
        (
            "GraphSAGE + Weighted BCE",
            "GraphSAGE",
            "No",
            root
            / "results"
            / "step8_two_way_holdout"
            / "checkpoints"
            / "weighted_bce",
        ),
        (
            "GATv2 + Weighted BCE",
            "GATv2",
            "No",
            root
            / "results"
            / "step8_two_way_holdout"
            / "checkpoints"
            / "gatv2_weighted_bce",
        ),
        (
            "GIN + Weighted BCE",
            "GIN",
            "No",
            root
            / "results"
            / "step9_1_gin"
            / "checkpoints"
            / "gin_weighted_bce",
        ),
        (
            "GraphGPS + Weighted BCE",
            "GraphGPS",
            "No",
            output_dir / "checkpoints" / "graphgps_weighted_bce",
        ),
        (
            "GraphSAGE + Weighted BCE + augmentation",
            "GraphSAGE",
            "Mild positive-only",
            root
            / "results"
            / "step8_two_way_holdout"
            / "checkpoints"
            / "weighted_bce_mild_augmentation",
        ),
        (
            "GATv2 + Weighted BCE + augmentation",
            "GATv2",
            "Mild positive-only",
            root
            / "results"
            / "step8_two_way_holdout"
            / "checkpoints"
            / "gatv2_weighted_bce_mild_augmentation",
        ),
        (
            "GIN + Weighted BCE + augmentation",
            "GIN",
            "Mild positive-only",
            root
            / "results"
            / "step9_1_gin"
            / "checkpoints"
            / "gin_weighted_bce_mild_augmentation",
        ),
        (
            "GraphGPS + Weighted BCE + augmentation",
            "GraphGPS",
            "Mild positive-only",
            output_dir
            / "checkpoints"
            / "graphgps_weighted_bce_mild_augmentation",
        ),
    ]
    rows: list[dict] = []
    for method, architecture, augmentation, candidate_dir in specifications:
        metrics_path = candidate_dir / "metrics.json"
        if not metrics_path.exists():
            continue
        result = json.loads(metrics_path.read_text(encoding="utf-8"))
        rows.append(
            step91_result_row(
                method,
                architecture,
                augmentation,
                result,
                candidate_dir / "training_history.csv",
            )
        )
    comparison = pd.DataFrame(rows)
    comparison.to_csv(output_dir / "method_comparison.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for candidate in graphgps_results:
        history = pd.read_csv(
            output_dir / "checkpoints" / candidate / "training_history.csv"
        )
        label = candidate.replace("graphgps_", "").replace("_", " ")
        axes[0].plot(history.epoch, history.train_loss, label=label)
        axes[1].plot(history.epoch, history.validation_pr_auc, label=label)
    axes[0].set_title("GraphGPS training loss")
    axes[1].set_title("GraphGPS internal validation PR-AUC")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=170)
    plt.close(fig)

    graphgps_table = comparison[
        comparison.Architecture.eq("GraphGPS")
    ].copy()
    best_pr = graphgps_table.sort_values("PRAUC", ascending=False).iloc[0]
    best_f2 = graphgps_table.sort_values("F2", ascending=False).iloc[0]
    summary = [
        "STEP 9.2 CONTROLLED GRAPHGPS EXPERIMENT",
        "=======================================",
        "Architecture tested: GraphGPS",
        "Local message passing: GIN",
        "Global attention: multi-head self-attention",
        "Loss: Weighted BCE",
        "Experiments: without augmentation and with mild positive-only augmentation",
        "Frozen ResNet-50 features reused: YES",
        "Existing Step 6 graphs reused: YES",
        "Existing GraphSAGE/GATv2/GIN results modified: NO",
        "",
        "INTERNAL HOLD-OUT PROTOCOL",
        f"Training pairs: {split_checks['training_pairs']:,} ({split_checks['training_positive_pairs']} malignant)",
        f"Validation/testing pairs: {split_checks['validation_test_pairs']:,} ({split_checks['validation_test_positive_pairs']} malignant)",
        f"StudyId overlap: {split_checks['study_overlap']}",
        "The same 20% subset was used for validation, threshold selection, and internal testing.",
        "Independent test set present: NO",
        "",
        "BEST GRAPHGPS BY PR-AUC",
        f"Method: {best_pr.Method}",
        f"Parameters: {int(best_pr.Parameters):,}",
        f"Best epoch: {int(best_pr.BestEpoch)}",
        f"PR-AUC: {best_pr.PRAUC:.6f}",
        f"ROC-AUC: {best_pr.ROCAUC:.6f}",
        f"Threshold: {best_pr.Threshold:.6f}",
        f"Sensitivity: {best_pr.Sensitivity:.6f}",
        f"Specificity: {best_pr.Specificity:.6f}",
        f"Precision: {best_pr.Precision:.6f}",
        f"F1: {best_pr.F1:.6f}",
        f"F2: {best_pr.F2:.6f}",
        f"MCC: {best_pr.MCC:.6f}",
        f"Confusion matrix: TN={int(best_pr.TN)}, FP={int(best_pr.FP)}, FN={int(best_pr.FN)}, TP={int(best_pr.TP)}",
        "",
        "BEST GRAPHGPS BY MAXIMUM-F2 OPERATING POINT",
        f"Method: {best_f2.Method}",
        f"F2: {best_f2.F2:.6f}",
        f"PR-AUC: {best_f2.PRAUC:.6f}",
        f"Sensitivity: {best_f2.Sensitivity:.6f}",
        f"Specificity: {best_f2.Specificity:.6f}",
        f"Confusion matrix: TN={int(best_f2.TN)}, FP={int(best_f2.FP)}, FN={int(best_f2.FN)}, TP={int(best_f2.TP)}",
        "",
        "REFERENCE TARGETS",
        "Highest previous PR-AUC: 0.8098 (augmented GraphSAGE)",
        "Highest previous F2: 0.8163 (augmented GATv2)",
        "Highest previous MCC: 0.7765 (augmented GATv2)",
        "",
        "FILES",
        "method_comparison.csv: GraphGPS plus GraphSAGE/GATv2/GIN controls",
        "training_curves.png: GraphGPS loss and PR-AUC by epoch",
        "checkpoints/<candidate>/metrics.json: complete candidate metrics",
        "checkpoints/<candidate>/evaluation_predictions.csv: internal predictions",
    ]
    (output_dir / "step9_2_summary.txt").write_text(
        "\n".join(summary) + "\n", encoding="utf-8"
    )


def run_step92_graphgps(args: argparse.Namespace) -> None:
    """Run GraphGPS with and without mild positive-only augmentation."""
    root = Path(args.data_root).resolve()
    output_dir = (
        Path(args.step9_output).resolve()
        if args.step9_output
        else root / "results" / "step9_2_graphgps"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print_step92_stage(1, 5, "verify the accepted 80/20 StudyId split")
    step8_reference_dir = root / "results" / "step8_two_way_holdout"
    split_checks = prepare_step8_two_way_split(root, step8_reference_dir)
    shutil.copy2(
        step8_reference_dir / "split_manifest.csv",
        output_dir / "split_manifest.csv",
    )
    run_config = {
        "step": "9.2",
        "experiment": "controlled_graphgps_architecture_comparison",
        "data_root": str(root),
        "output_dir": str(output_dir),
        "architecture": "graphgps",
        "local_message_passing": "gin",
        "global_attention": "multihead",
        "attention_heads": args.graphgps_heads,
        "loss": "weighted_bce",
        "experiments": [
            "graphgps_weighted_bce",
            "graphgps_weighted_bce_mild_augmentation",
        ],
        "training_partition_codes": HOLDOUT_SPLIT["training"],
        "validation_test_partition_code": HOLDOUT_SPLIT["validation"],
        "validation_and_test_are_same_subset": True,
        "independent_test_set_present": False,
        "seed": args.seed,
        "batch_size": args.gnn_batch_size,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "hidden_dimension": args.graphgps_hidden_dimension,
        "graph_layers": args.graph_layers,
        "fusion_dimension": args.fusion_dimension,
        "dropout": args.dropout,
        "device": args.device,
        "threshold_policy": "maximum_f2_on_validation_test_subset",
        "augmentation": {
            "positive_training_pairs_only": True,
            "variants": {
                "train_rot_minus5_zoom097": {"angle": -5.0, "zoom": 0.97},
                "train_rot_plus5_zoom103": {"angle": 5.0, "zoom": 1.03},
            },
        },
    }
    (output_dir / "step9_2_config.json").write_text(
        json.dumps(run_config, indent=2), encoding="utf-8"
    )

    print_step92_stage(2, 5, "train GraphGPS weighted-BCE baseline")
    graphgps_results: dict[str, dict] = {}
    baseline_name = "graphgps_weighted_bce"
    graphgps_results[baseline_name] = train_step8_candidate(
        args,
        output_dir,
        baseline_name,
        "weighted_bce",
        model_architecture="graphgps",
        workflow_label="Step 9.2",
        result_step="9.2",
    )

    print_step92_stage(3, 5, "prepare or reuse mild augmentation features")
    step6_dir = (
        Path(args.step6_output).resolve()
        if args.step6_output
        else root / "results" / "step6_graph_construction"
    )
    pair_manifest = pd.read_csv(step6_dir / "breast_pair_manifest.csv")
    positive_training = pair_manifest[
        pair_manifest["Fold"].isin(HOLDOUT_SPLIT["training"])
        & pair_manifest["Target"].eq(1)
    ]
    positive_image_keys = set(positive_training.CCImageKey.astype(str)) | set(
        positive_training.MLOImageKey.astype(str)
    )
    variants = run_config["augmentation"]["variants"]
    step8_variant_path = (
        step8_reference_dir / "checkpoints" / "variant_features.h5"
    )
    if step91_variant_cache_is_complete(
        step8_variant_path, positive_image_keys, variants
    ):
        variant_feature_path = step8_variant_path
        print(
            "[########################] Step 9.2 augmentation features | "
            "reusing the complete Step 8 frozen-ResNet variant cache",
            flush=True,
        )
    else:
        variant_feature_path = checkpoint_dir / "variant_features.h5"
        generate_step8_variant_features(
            positive_image_keys,
            variants,
            variant_feature_path,
            args,
            stage_label="Step 9.2 positive-only augmentation",
        )

    print_step92_stage(4, 5, "train GraphGPS with mild positive-only augmentation")
    augmented_name = "graphgps_weighted_bce_mild_augmentation"
    graphgps_results[augmented_name] = train_step8_candidate(
        args,
        output_dir,
        augmented_name,
        "weighted_bce",
        augmented_feature_path=variant_feature_path,
        positive_variants=list(variants),
        model_architecture="graphgps",
        workflow_label="Step 9.2",
        result_step="9.2",
    )

    print_step92_stage(5, 5, "save GraphGPS and architecture comparisons")
    save_step92_graphgps_report(
        root,
        output_dir,
        split_checks,
        graphgps_results,
    )
    print(
        f"Step 9.2 complete. GraphGPS results saved in: {output_dir}",
        flush=True,
    )


def print_step93_stage(stage: int, total: int, label: str) -> None:
    """Show the Step 9.3 workflow stage as a terminal progress bar."""
    bar = terminal_progress_bar(stage, total, width=24)
    print(f"[{bar}] Step 9.3 stage {stage}/{total} | {label}", flush=True)


def generate_graphormer_structural_cache(
    step6_dir: Path,
    output_path: Path,
    maximum_spatial_distance: int,
) -> dict:
    """Precompute resumable shortest-path buckets without changing Step 6."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import shortest_path

    graph_config = json.loads(
        (step6_dir / "graph_config.json").read_text(encoding="utf-8")
    )
    graph_hash = str(graph_config["graph_config_sha256"])
    manifest = pd.read_csv(step6_dir / "graph_manifest.csv")
    manifest["ImageKey"] = manifest["ImageKey"].astype(str)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    completed_new = 0
    resumed = 0
    with h5py.File(step6_dir / "graph_edges.h5", "r") as edges, h5py.File(
        output_path,
        "a",
    ) as output:
        existing_hash = output.attrs.get("graph_config_sha256")
        existing_maximum = output.attrs.get("maximum_spatial_distance")
        if existing_hash is not None and str(existing_hash) != graph_hash:
            raise RuntimeError(
                "Existing Graphormer structural cache uses different Step 6 graphs."
            )
        if (
            existing_maximum is not None
            and int(existing_maximum) != int(maximum_spatial_distance)
        ):
            raise RuntimeError(
                "Existing Graphormer structural cache uses a different distance limit."
            )
        output.attrs["graph_config_sha256"] = graph_hash
        output.attrs["maximum_spatial_distance"] = int(
            maximum_spatial_distance
        )
        output.attrs["encoding"] = (
            "unweighted shortest-path distance; clipped; unreachable in final bucket"
        )
        images = output.require_group("images")
        total = int(len(manifest))
        for position, row in enumerate(
            manifest.itertuples(index=False),
            start=1,
        ):
            image_key = str(row.ImageKey)
            node_count = int(row.NodeCount)
            dataset_path = f"{image_key}/spatial_pos"
            if dataset_path in images:
                existing = images[dataset_path]
                if existing.shape == (node_count, node_count):
                    resumed += 1
                    if position % 100 == 0 or position == total:
                        bar = terminal_progress_bar(position, total)
                        print(
                            f"[{bar}] {position:04d}/{total:04d} | "
                            f"Graphormer shortest paths | resumed={resumed}",
                            flush=True,
                        )
                    continue
                del images[image_key]
            edge_index = edges[f"images/{image_key}/edge_index"][:]
            adjacency = csr_matrix(
                (
                    np.ones(edge_index.shape[1], dtype=np.uint8),
                    (edge_index[0], edge_index[1]),
                ),
                shape=(node_count, node_count),
            )
            distances = shortest_path(
                adjacency,
                directed=False,
                unweighted=True,
            )
            unreachable_bucket = int(maximum_spatial_distance) + 1
            distances = np.where(
                np.isfinite(distances),
                np.minimum(distances, maximum_spatial_distance),
                unreachable_bucket,
            ).astype(np.uint8)
            group = images.create_group(image_key)
            group.create_dataset(
                "spatial_pos",
                data=distances,
                compression="lzf",
            )
            completed_new += 1
            if position % 50 == 0 or position == total:
                bar = terminal_progress_bar(position, total)
                print(
                    f"[{bar}] {position:04d}/{total:04d} | "
                    f"Graphormer shortest paths | new={completed_new} "
                    f"resumed={resumed}",
                    flush=True,
                )
        output.flush()
    return {
        "graphs": int(len(manifest)),
        "new": completed_new,
        "resumed": resumed,
        "output": str(output_path),
        "maximum_spatial_distance": int(maximum_spatial_distance),
    }


def save_step93_graphormer_report(
    root: Path,
    output_dir: Path,
    split_checks: dict,
    graphormer_results: dict[str, dict],
) -> None:
    """Save Graphormer results and comparisons with all prior architectures."""
    specifications = [
        (
            "GraphSAGE + Weighted BCE",
            "GraphSAGE",
            "No",
            root / "results" / "step8_two_way_holdout" / "checkpoints" / "weighted_bce",
        ),
        (
            "GATv2 + Weighted BCE",
            "GATv2",
            "No",
            root / "results" / "step8_two_way_holdout" / "checkpoints" / "gatv2_weighted_bce",
        ),
        (
            "GIN + Weighted BCE",
            "GIN",
            "No",
            root / "results" / "step9_1_gin" / "checkpoints" / "gin_weighted_bce",
        ),
        (
            "GraphGPS + Weighted BCE",
            "GraphGPS",
            "No",
            root / "results" / "step9_2_graphgps" / "checkpoints" / "graphgps_weighted_bce",
        ),
        (
            "Graphormer + Weighted BCE",
            "Graphormer",
            "No",
            output_dir / "checkpoints" / "graphormer_weighted_bce",
        ),
        (
            "GraphSAGE + Weighted BCE + augmentation",
            "GraphSAGE",
            "Mild positive-only",
            root / "results" / "step8_two_way_holdout" / "checkpoints" / "weighted_bce_mild_augmentation",
        ),
        (
            "GATv2 + Weighted BCE + augmentation",
            "GATv2",
            "Mild positive-only",
            root / "results" / "step8_two_way_holdout" / "checkpoints" / "gatv2_weighted_bce_mild_augmentation",
        ),
        (
            "GIN + Weighted BCE + augmentation",
            "GIN",
            "Mild positive-only",
            root / "results" / "step9_1_gin" / "checkpoints" / "gin_weighted_bce_mild_augmentation",
        ),
        (
            "GraphGPS + Weighted BCE + augmentation",
            "GraphGPS",
            "Mild positive-only",
            root / "results" / "step9_2_graphgps" / "checkpoints" / "graphgps_weighted_bce_mild_augmentation",
        ),
        (
            "Graphormer + Weighted BCE + augmentation",
            "Graphormer",
            "Mild positive-only",
            output_dir / "checkpoints" / "graphormer_weighted_bce_mild_augmentation",
        ),
    ]
    rows: list[dict] = []
    for method, architecture, augmentation, candidate_dir in specifications:
        metrics_path = candidate_dir / "metrics.json"
        if not metrics_path.exists():
            continue
        result = json.loads(metrics_path.read_text(encoding="utf-8"))
        rows.append(
            step91_result_row(
                method,
                architecture,
                augmentation,
                result,
                candidate_dir / "training_history.csv",
            )
        )
    comparison = pd.DataFrame(rows)
    comparison.to_csv(output_dir / "method_comparison.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for candidate in graphormer_results:
        history = pd.read_csv(
            output_dir / "checkpoints" / candidate / "training_history.csv"
        )
        label = candidate.replace("graphormer_", "").replace("_", " ")
        axes[0].plot(history.epoch, history.train_loss, label=label)
        axes[1].plot(history.epoch, history.validation_pr_auc, label=label)
    axes[0].set_title("Graphormer training loss")
    axes[1].set_title("Graphormer internal validation PR-AUC")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=170)
    plt.close(fig)

    graphormer_table = comparison[
        comparison.Architecture.eq("Graphormer")
    ].copy()
    best_pr = graphormer_table.sort_values("PRAUC", ascending=False).iloc[0]
    best_f2 = graphormer_table.sort_values("F2", ascending=False).iloc[0]
    summary = [
        "STEP 9.3 CONTROLLED GRAPHORMER EXPERIMENT",
        "=========================================",
        "Architecture tested: Graphormer",
        "Structural encoding: node degree/centrality plus shortest-path attention bias",
        "Position encoding: dedicated normalized x/y coordinate MLP",
        "Edge encoding: omitted because Step 6 kNN edges have no categorical edge types",
        "Loss: Weighted BCE",
        "Experiments: without augmentation and with mild positive-only augmentation",
        "Frozen ResNet-50 features reused: YES",
        "Existing Step 6 graphs reused unchanged: YES",
        "Existing GraphSAGE/GATv2/GIN/GraphGPS results modified: NO",
        "",
        "INTERNAL HOLD-OUT PROTOCOL",
        f"Training pairs: {split_checks['training_pairs']:,} ({split_checks['training_positive_pairs']} malignant)",
        f"Validation/testing pairs: {split_checks['validation_test_pairs']:,} ({split_checks['validation_test_positive_pairs']} malignant)",
        f"StudyId overlap: {split_checks['study_overlap']}",
        "The same 20% subset was used for validation, threshold selection, and internal testing.",
        "Independent test set present: NO",
        "",
        "BEST GRAPHORMER BY PR-AUC",
        f"Method: {best_pr.Method}",
        f"Parameters: {int(best_pr.Parameters):,}",
        f"Best epoch: {int(best_pr.BestEpoch)}",
        f"PR-AUC: {best_pr.PRAUC:.6f}",
        f"ROC-AUC: {best_pr.ROCAUC:.6f}",
        f"Threshold: {best_pr.Threshold:.6f}",
        f"Sensitivity: {best_pr.Sensitivity:.6f}",
        f"Specificity: {best_pr.Specificity:.6f}",
        f"Precision: {best_pr.Precision:.6f}",
        f"F1: {best_pr.F1:.6f}",
        f"F2: {best_pr.F2:.6f}",
        f"MCC: {best_pr.MCC:.6f}",
        f"Confusion matrix: TN={int(best_pr.TN)}, FP={int(best_pr.FP)}, FN={int(best_pr.FN)}, TP={int(best_pr.TP)}",
        "",
        "BEST GRAPHORMER BY MAXIMUM-F2 OPERATING POINT",
        f"Method: {best_f2.Method}",
        f"F2: {best_f2.F2:.6f}",
        f"PR-AUC: {best_f2.PRAUC:.6f}",
        f"Sensitivity: {best_f2.Sensitivity:.6f}",
        f"Specificity: {best_f2.Specificity:.6f}",
        f"Confusion matrix: TN={int(best_f2.TN)}, FP={int(best_f2.FP)}, FN={int(best_f2.FN)}, TP={int(best_f2.TP)}",
        "",
        "REFERENCE TARGETS",
        "Highest previous PR-AUC: 0.8098 (augmented GraphSAGE)",
        "Highest previous F2: 0.8163 (augmented GATv2)",
        "Highest previous MCC: 0.7765 (augmented GATv2)",
        "",
        "FILES",
        "method_comparison.csv: Graphormer plus prior architecture controls",
        "training_curves.png: Graphormer loss and PR-AUC by epoch",
        "checkpoints/graphormer_structural_cache.h5: reusable shortest-path buckets",
        "checkpoints/<candidate>/metrics.json: complete candidate metrics",
        "checkpoints/<candidate>/evaluation_predictions.csv: internal predictions",
    ]
    (output_dir / "step9_3_summary.txt").write_text(
        "\n".join(summary) + "\n", encoding="utf-8"
    )


def run_step93_graphormer(args: argparse.Namespace) -> None:
    """Run Graphormer with and without mild positive-only augmentation."""
    root = Path(args.data_root).resolve()
    output_dir = (
        Path(args.step9_output).resolve()
        if args.step9_output
        else root / "results" / "step9_3_graphormer"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print_step93_stage(1, 6, "verify the accepted 80/20 StudyId split")
    step8_reference_dir = root / "results" / "step8_two_way_holdout"
    split_checks = prepare_step8_two_way_split(root, step8_reference_dir)
    shutil.copy2(
        step8_reference_dir / "split_manifest.csv",
        output_dir / "split_manifest.csv",
    )
    step6_dir = (
        Path(args.step6_output).resolve()
        if args.step6_output
        else root / "results" / "step6_graph_construction"
    )

    print_step93_stage(2, 6, "prepare or resume shortest-path structural encodings")
    structural_cache_path = (
        Path(args.graphormer_structural_cache).resolve()
        if args.graphormer_structural_cache
        else checkpoint_dir / "graphormer_structural_cache.h5"
    )
    structural_cache_result = generate_graphormer_structural_cache(
        step6_dir,
        structural_cache_path,
        args.graphormer_maximum_spatial_distance,
    )
    args.graphormer_structural_cache = str(structural_cache_path)

    run_config = {
        "step": "9.3",
        "experiment": "controlled_graphormer_architecture_comparison",
        "data_root": str(root),
        "output_dir": str(output_dir),
        "architecture": "graphormer",
        "structural_encodings": [
            "node_degree_centrality",
            "shortest_path_attention_bias",
            "normalized_xy_coordinate_mlp",
        ],
        "edge_encoding": "not_used_no_categorical_edge_types",
        "attention_heads": args.graphormer_heads,
        "maximum_spatial_distance": args.graphormer_maximum_spatial_distance,
        "structural_cache": structural_cache_result,
        "loss": "weighted_bce",
        "experiments": [
            "graphormer_weighted_bce",
            "graphormer_weighted_bce_mild_augmentation",
        ],
        "training_partition_codes": HOLDOUT_SPLIT["training"],
        "validation_test_partition_code": HOLDOUT_SPLIT["validation"],
        "validation_and_test_are_same_subset": True,
        "independent_test_set_present": False,
        "seed": args.seed,
        "batch_size": args.gnn_batch_size,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "hidden_dimension": args.graphormer_hidden_dimension,
        "graph_layers": args.graph_layers,
        "fusion_dimension": args.fusion_dimension,
        "dropout": args.dropout,
        "device": args.device,
        "threshold_policy": "maximum_f2_on_validation_test_subset",
        "augmentation": {
            "positive_training_pairs_only": True,
            "variants": {
                "train_rot_minus5_zoom097": {"angle": -5.0, "zoom": 0.97},
                "train_rot_plus5_zoom103": {"angle": 5.0, "zoom": 1.03},
            },
        },
    }
    (output_dir / "step9_3_config.json").write_text(
        json.dumps(run_config, indent=2), encoding="utf-8"
    )

    print_step93_stage(3, 6, "train Graphormer weighted-BCE baseline")
    graphormer_results: dict[str, dict] = {}
    baseline_name = "graphormer_weighted_bce"
    graphormer_results[baseline_name] = train_step8_candidate(
        args,
        output_dir,
        baseline_name,
        "weighted_bce",
        model_architecture="graphormer",
        workflow_label="Step 9.3",
        result_step="9.3",
    )

    print_step93_stage(4, 6, "prepare or reuse mild augmentation features")
    pair_manifest = pd.read_csv(step6_dir / "breast_pair_manifest.csv")
    positive_training = pair_manifest[
        pair_manifest["Fold"].isin(HOLDOUT_SPLIT["training"])
        & pair_manifest["Target"].eq(1)
    ]
    positive_image_keys = set(positive_training.CCImageKey.astype(str)) | set(
        positive_training.MLOImageKey.astype(str)
    )
    variants = run_config["augmentation"]["variants"]
    step8_variant_path = (
        step8_reference_dir / "checkpoints" / "variant_features.h5"
    )
    if step91_variant_cache_is_complete(
        step8_variant_path,
        positive_image_keys,
        variants,
    ):
        variant_feature_path = step8_variant_path
        print(
            "[########################] Step 9.3 augmentation features | "
            "reusing the complete Step 8 frozen-ResNet variant cache",
            flush=True,
        )
    else:
        variant_feature_path = checkpoint_dir / "variant_features.h5"
        generate_step8_variant_features(
            positive_image_keys,
            variants,
            variant_feature_path,
            args,
            stage_label="Step 9.3 positive-only augmentation",
        )

    print_step93_stage(5, 6, "train Graphormer with mild positive-only augmentation")
    augmented_name = "graphormer_weighted_bce_mild_augmentation"
    graphormer_results[augmented_name] = train_step8_candidate(
        args,
        output_dir,
        augmented_name,
        "weighted_bce",
        augmented_feature_path=variant_feature_path,
        positive_variants=list(variants),
        model_architecture="graphormer",
        workflow_label="Step 9.3",
        result_step="9.3",
    )

    print_step93_stage(6, 6, "save Graphormer and architecture comparisons")
    save_step93_graphormer_report(
        root,
        output_dir,
        split_checks,
        graphormer_results,
    )
    print(
        f"Step 9.3 complete. Graphormer results saved in: {output_dir}",
        flush=True,
    )


def build_complete_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Self-contained Mammo-TR pipeline: audit, preprocessing, frozen "
            "ResNet-50 features, graphs, paired GraphSAGE/GATv2, and the "
            "Step 8 workflow, Step 9.1-9.3 architecture experiments, "
            "Step 11 five-fold final-ensemble evaluation, Steps 13-13.2 "
            "VinDr external validation, Step 14 Mammo-tr independent "
            "three-way 60/20/20 hold-out evaluation, Step 15 multilevel XAI, "
            "Step 15.1 deterministic GATv2 node attribution, and Step 16 "
            "uncertainty-aware cross-view GATv2 feasibility testing."
        )
    )
    parser.add_argument(
        "--step",
        choices=(
            "1", "2", "3", "4", "5", "6", "7", "8", "9.1", "9.2", "9.3", "11", "12.1", "13", "13.1", "13.2", "14", "15", "15.1", "16",
            "all-through-4", "all",
        ),
        default="8",
        help=(
            "Stage to run. 'all' executes the established Steps 1 through 8; "
            "Steps 9.1, 9.2, 9.3, 11, 12.1, 13, 13.1, 13.2, 14, 15, 15.1, and 16 are run separately."
        ),
    )
    parser.add_argument(
        "--data-root",
        default=os.environ.get("MAMMO_DATA_ROOT", str(SCRIPT_ROOT)),
        help="Directory containing Mammo_tr.csv, Mammo_tr_images, and results.",
    )
    parser.add_argument(
        "--vindr-root",
        default=os.environ.get("VINDR_DATA_ROOT"),
        help=(
            "Directory containing VinDr breast-level_annotations.csv and "
            "images_png; required for Step 13."
        ),
    )
    parser.add_argument(
        "--step13-output",
        help="Optional output directory for the Step 13 VinDr preflight.",
    )
    parser.add_argument(
        "--step131-output",
        help="Optional output directory for Step 13.1 geometry sensitivity analysis.",
    )
    parser.add_argument(
        "--step131-branch",
        choices=("all", "uncorrected_png", "geometry_corrected_png"),
        default="all",
        help="Run both Step 13.1 branches or one resumable branch.",
    )
    parser.add_argument(
        "--step131-max-pairs",
        type=int,
        help="Development smoke-test limit only; omit for the full external cohort.",
    )
    parser.add_argument(
        "--step132-output",
        help="Optional output directory for the Step 13.2 reliability/domain-shift audit.",
    )
    parser.add_argument(
        "--step132-bootstrap-repetitions",
        type=int,
        default=5000,
        help="StudyId-level paired bootstrap repetitions for Step 13.2 (default: 5000).",
    )
    parser.add_argument(
        "--step132-intensity-sample-per-dataset",
        type=int,
        default=400,
        help="Deterministic processed-image intensity sample per dataset (default: 400).",
    )

    # Step 5 options.
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--max-images", type=int)
    parser.add_argument("--batch-size", type=int, default=STEP5_DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--feature-dtype",
        choices=("float16", "float32"),
        default=STEP5_DEFAULT_FEATURE_DTYPE,
    )
    parser.add_argument("--allow-weight-download", action="store_true")
    parser.add_argument("--step5-output")

    # Step 6 options.
    parser.add_argument("--step6-output")
    parser.add_argument("--graph-k", type=int, default=DEFAULT_K)
    parser.add_argument("--max-pairs", type=int)

    # Step 7 options.
    parser.add_argument("--step7-output")

    # Step 8 options.
    parser.add_argument("--step8-output")
    parser.add_argument(
        "--step11-output",
        help="Optional output directory for Step 11 five-fold evaluation.",
    )
    parser.add_argument(
        "--step12-output",
        help="Optional output directory for the Step 12.1 diagnostic.",
    )
    parser.add_argument(
        "--step14-output",
        help=(
            "Optional output directory for the Mammo-tr independent three-way "
            "60/20/20 hold-out experiment."
        ),
    )
    parser.add_argument(
        "--step15-output",
        help="Optional output directory for Step 15 multilevel XAI.",
    )
    parser.add_argument(
        "--step15-tn-cases",
        type=int,
        default=20,
        help="Representative true-negative explanations (default: 20).",
    )
    parser.add_argument(
        "--step15-max-cases",
        type=int,
        help="Development/smoke-test case limit; omit for the thesis cohort.",
    )
    parser.add_argument(
        "--step15-gnnexplainer-epochs",
        type=int,
        default=100,
        help="Optimization epochs for each view-specific GNNExplainer run.",
    )
    parser.add_argument(
        "--step15-gnnexplainer-repeats",
        type=int,
        default=2,
        help="Repeated GNNExplainer runs used to estimate stability (default: 2).",
    )
    parser.add_argument(
        "--step151-output",
        help="Optional output directory for Step 15.1 deterministic GATv2 attribution.",
    )
    parser.add_argument(
        "--step151-max-cases",
        type=int,
        help="Development/smoke-test case limit; omit for the full 41-case cohort.",
    )
    parser.add_argument(
        "--step151-ig-steps",
        type=int,
        default=32,
        help="Midpoint Integrated Gradients integration steps (default: 32).",
    )
    parser.add_argument(
        "--step151-perturbation",
        type=float,
        default=0.01,
        help="Relative visual-feature perturbation used for stability (default: 0.01).",
    )
    parser.add_argument(
        "--step16-output",
        help="Optional output directory for the cross-view GATv2 feasibility experiment.",
    )
    parser.add_argument(
        "--step16-arm",
        choices=("all", "baseline", "basic_cross_view", "uncertainty_gated"),
        default="all",
        help="Run all Step 16 arms or one resumable arm (default: all).",
    )
    parser.add_argument(
        "--step16-top-k",
        type=int,
        default=8,
        help="Possible cross-view matches retained for each patch (default: 8).",
    )
    parser.add_argument(
        "--step16-correspondence-dimension",
        type=int,
        default=64,
        help="Query/key dimension for soft cross-view correspondence (default: 64).",
    )
    parser.add_argument(
        "--step16-temperature",
        type=float,
        default=1.0,
        help="Soft-correspondence temperature fixed before training (default: 1.0).",
    )
    parser.add_argument(
        "--step16-x-penalty",
        type=float,
        default=2.0,
        help="Coarse chest-wall-to-nipple position penalty (default: 2.0).",
    )
    parser.add_argument(
        "--step16-y-penalty",
        type=float,
        default=0.5,
        help="Weak vertical-position penalty because CC/MLO geometry is ambiguous (default: 0.5).",
    )
    parser.add_argument(
        "--step16-confidence-floor",
        type=float,
        default=0.10,
        help="Minimum cross-view gate during uncertainty-aware training (default: 0.10).",
    )
    parser.add_argument(
        "--step11-run",
        choices=("all", "1", "2", "3", "4", "5"),
        default="all",
        help="Run all Step 11 rotations or one resumable rotation.",
    )
    parser.add_argument(
        "--efficientnet-batch-size",
        type=int,
        default=2,
        help="Requested breast-pair batch size for Step 11 EfficientNetV2-S.",
    )
    parser.add_argument(
        "--step9-output",
        help="Optional output directory for the selected Step 9 experiment.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gnn-batch-size", type=int, default=8)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--minimum-delta", type=float, default=1e-4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gradient-clip", type=float, default=5.0)
    parser.add_argument("--hidden-dimension", type=int, default=256)
    parser.add_argument("--graph-layers", type=int, default=3)
    parser.add_argument("--fusion-dimension", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.30)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Do not resume Step 8/9 training from last_checkpoint.pt.",
    )
    parser.add_argument(
        "--graphgps-hidden-dimension",
        type=int,
        default=160,
        help=(
            "GraphGPS hidden dimension. The default 160 keeps its parameter "
            "count near the earlier GNN controls."
        ),
    )
    parser.add_argument(
        "--graphgps-heads",
        type=int,
        default=4,
        help="Number of global multi-head attention heads in GraphGPS.",
    )
    parser.add_argument(
        "--graphormer-hidden-dimension",
        type=int,
        default=144,
        help="Graphormer hidden dimension.",
    )
    parser.add_argument(
        "--graphormer-heads",
        type=int,
        default=4,
        help="Number of Graphormer attention heads.",
    )
    parser.add_argument(
        "--graphormer-maximum-spatial-distance",
        type=int,
        default=16,
        help="Largest separate shortest-path bucket used by Graphormer.",
    )
    parser.add_argument(
        "--graphormer-structural-cache",
        help="Optional path for the resumable Graphormer shortest-path cache.",
    )

    # Step 8 imbalance options.
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--class-balance-beta", type=float, default=0.999)
    return parser


def validate_complete_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    positive_values = {
        "--batch-size": args.batch_size,
        "--gnn-batch-size": args.gnn_batch_size,
        "--efficientnet-batch-size": args.efficientnet_batch_size,
        "--max-epochs": args.max_epochs,
        "--patience": args.patience,
        "--graph-k": args.graph_k,
        "--graph-layers": args.graph_layers,
        "--graphgps-hidden-dimension": args.graphgps_hidden_dimension,
        "--graphgps-heads": args.graphgps_heads,
        "--graphormer-hidden-dimension": args.graphormer_hidden_dimension,
        "--graphormer-heads": args.graphormer_heads,
        "--graphormer-maximum-spatial-distance": (
            args.graphormer_maximum_spatial_distance
        ),
    }
    for name, value in positive_values.items():
        if value <= 0:
            parser.error(f"{name} must be positive")
    if args.max_images is not None and args.max_images <= 0:
        parser.error("--max-images must be positive")
    if args.max_pairs is not None and args.max_pairs <= 0:
        parser.error("--max-pairs must be positive")
    if args.step131_max_pairs is not None and args.step131_max_pairs < 4:
        parser.error("--step131-max-pairs must be at least 4")
    if args.step132_bootstrap_repetitions < 100:
        parser.error("--step132-bootstrap-repetitions must be at least 100")
    if args.step132_intensity_sample_per_dataset < 20:
        parser.error("--step132-intensity-sample-per-dataset must be at least 20")
    if args.step15_tn_cases < 0:
        parser.error("--step15-tn-cases cannot be negative")
    if args.step15_max_cases is not None and args.step15_max_cases < 1:
        parser.error("--step15-max-cases must be positive")
    if args.step15_gnnexplainer_epochs < 1:
        parser.error("--step15-gnnexplainer-epochs must be positive")
    if args.step15_gnnexplainer_repeats < 1:
        parser.error("--step15-gnnexplainer-repeats must be positive")
    if args.step151_max_cases is not None and args.step151_max_cases < 1:
        parser.error("--step151-max-cases must be positive")
    if args.step151_ig_steps < 2:
        parser.error("--step151-ig-steps must be at least 2")
    if not 0.0 < args.step151_perturbation <= 0.20:
        parser.error("--step151-perturbation must be in (0, 0.20]")
    if args.step16_top_k < 2:
        parser.error("--step16-top-k must be at least 2")
    if args.step16_correspondence_dimension < 8:
        parser.error("--step16-correspondence-dimension must be at least 8")
    if args.step16_temperature <= 0:
        parser.error("--step16-temperature must be positive")
    if args.step16_x_penalty < 0 or args.step16_y_penalty < 0:
        parser.error("--step16-x-penalty and --step16-y-penalty cannot be negative")
    if not 0.0 <= args.step16_confidence_floor < 1.0:
        parser.error("--step16-confidence-floor must be in [0, 1)")
    if args.focal_gamma < 0:
        parser.error("--focal-gamma must be non-negative")
    if args.graphgps_hidden_dimension % args.graphgps_heads != 0:
        parser.error(
            "--graphgps-hidden-dimension must be divisible by --graphgps-heads"
        )
    if args.graphormer_hidden_dimension % args.graphormer_heads != 0:
        parser.error(
            "--graphormer-hidden-dimension must be divisible by --graphormer-heads"
        )
    if not 0.0 <= args.class_balance_beta < 1.0:
        parser.error("--class-balance-beta must satisfy 0 <= beta < 1")


def _build_embedded_efficientnet_namespace() -> argparse.Namespace:
    """Return the embedded dual-view EfficientNetV2-S implementation."""
    #!/usr/bin/env python
    """Dual-view EfficientNetV2-S experiments for the Mammo-tr dataset only.
    
    This standalone script intentionally does not import or modify the graph pipeline.
    It trains one breast-level classifier from paired CC and MLO images:
    
        CC  -> shared EfficientNetV2-S -> CC embedding
        MLO -> shared EfficientNetV2-S -> MLO embedding
        [CC, MLO] -> fusion head -> one benign/suspicious probability
    
    Two controlled experiments are supported:
      1. Weighted BCE without augmentation.
      2. Weighted BCE with the previously approved mild positive-only augmentation.
    
    The retained project protocol uses the same 20% subset for validation, threshold
    selection, and internal evaluation. The script labels this limitation explicitly;
    it does not claim that the resulting metrics are from an independent test set.
    """
    
    
    import argparse
    import hashlib
    import json
    import math
    import os
    import random
    import subprocess
    import sys
    import time
    from dataclasses import dataclass
    from pathlib import Path
    from typing import Any, Iterable
    from urllib.parse import urlparse
    
    import cv2
    import matplotlib
    
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from PIL import Image
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        confusion_matrix,
        f1_score,
        matthews_corrcoef,
        precision_recall_curve,
        roc_auc_score,
    )
    from torch.utils.data import DataLoader, Dataset
    from torchvision.models import EfficientNet_V2_S_Weights, efficientnet_v2_s
    from tqdm.auto import tqdm
    
    
    EXPERIMENT_NAME = "efficientnetv2s_mammo_experiments"
    RANDOM_SEED = 42
    CLAHE_TILE_GRID = (8, 16)
    CLAHE_CLIP_LIMIT = 1.0
    IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    EXPECTED_TRAIN_PAIRS = 2983
    EXPECTED_TRAIN_POSITIVES = 76
    EXPECTED_EVALUATION_PAIRS = 745
    EXPECTED_EVALUATION_POSITIVES = 19
    EXPECTED_TOTAL_PAIRS = 3728
    
    POSITIVE_AUGMENTATIONS = {
        "rot_minus5_zoom097": {"angle": -5.0, "zoom": 0.97},
        "rot_plus5_zoom103": {"angle": 5.0, "zoom": 1.03},
    }
    
    
    def set_seed(seed: int) -> None:
        """Set deterministic seeds for reproducible controlled comparisons."""
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    
    def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
        """Write JSON through a temporary file to avoid partial reports."""
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False),
            encoding="utf-8",
        )
        temporary.replace(path)
    
    
    def sha256_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    
    
    def query_gpu_temperature() -> int | None:
        """Read NVIDIA GPU temperature without making it a required dependency."""
        try:
            completed = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            )
            first = completed.stdout.strip().splitlines()[0]
            return int(first)
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            return None
    
    
    def warn_if_gpu_hot(maximum_temperature: int) -> None:
        temperature = query_gpu_temperature()
        if temperature is not None and temperature >= maximum_temperature:
            print(
                f"\nWARNING: GPU temperature is {temperature} C "
                f"(warning threshold {maximum_temperature} C). "
                "Improve cooling or interrupt with Ctrl+C.",
                flush=True,
            )
    
    
    def standardize_orientation(image: np.ndarray, laterality: str) -> np.ndarray:
        """Keep left breasts unchanged and horizontally flip right breasts."""
        laterality = str(laterality).upper()
        if laterality == "L":
            return np.ascontiguousarray(image)
        if laterality == "R":
            return np.ascontiguousarray(np.fliplr(image))
        raise ValueError(f"Unexpected laterality: {laterality!r}")
    
    
    def apply_clahe_preserving_zeros(image: np.ndarray) -> np.ndarray:
        """Apply the approved CLAHE setting without changing zero background pixels."""
        if image.dtype != np.uint8 or image.ndim != 2:
            raise ValueError("CLAHE expects a 2-D uint8 grayscale image.")
        clahe = cv2.createCLAHE(
            clipLimit=CLAHE_CLIP_LIMIT,
            tileGridSize=CLAHE_TILE_GRID,
        )
        enhanced = clahe.apply(image)
        enhanced[image == 0] = 0
        return enhanced
    
    
    def affine_variant(image: np.ndarray, angle: float, zoom: float) -> np.ndarray:
        """Apply the approved mild same-size rotation/zoom with a zero border."""
        height, width = image.shape
        matrix = cv2.getRotationMatrix2D(
            (float(width - 1) / 2.0, float(height - 1) / 2.0),
            float(angle),
            float(zoom),
        )
        transformed = cv2.warpAffine(
            image,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        return np.ascontiguousarray(transformed, dtype=np.uint8)
    
    
    def resize_and_pad(image: np.ndarray, output_size: int) -> np.ndarray:
        """Resize without stretching and pad to a square EfficientNet input."""
        height, width = image.shape
        if height <= 0 or width <= 0:
            raise ValueError(f"Invalid image shape: {image.shape}")
        scale = min(float(output_size) / height, float(output_size) / width)
        resized_height = max(1, min(output_size, int(round(height * scale))))
        resized_width = max(1, min(output_size, int(round(width * scale))))
        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(
            image,
            (resized_width, resized_height),
            interpolation=interpolation,
        )
        canvas = np.zeros((output_size, output_size), dtype=np.uint8)
        # Orientation standardization places the chest wall on the left. Keep the
        # resized image left-aligned and center it vertically.
        y_start = (output_size - resized_height) // 2
        canvas[y_start : y_start + resized_height, :resized_width] = resized
        return canvas
    
    
    def prepare_image_tensor(
        path: Path,
        laterality: str,
        image_size: int,
        variant: str,
    ) -> torch.Tensor:
        """Decode and preprocess one full mammogram without saving pixel copies."""
        with Image.open(path) as pil_image:
            original = np.asarray(pil_image.convert("L"), dtype=np.uint8)
        oriented = standardize_orientation(original, laterality)
        processed = apply_clahe_preserving_zeros(oriented)
        if variant != "original":
            if variant not in POSITIVE_AUGMENTATIONS:
                raise ValueError(f"Unknown augmentation variant: {variant}")
            transform = POSITIVE_AUGMENTATIONS[variant]
            processed = affine_variant(
                processed,
                angle=float(transform["angle"]),
                zoom=float(transform["zoom"]),
            )
        square = resize_and_pad(processed, image_size)
        scaled = square.astype(np.float32) / 255.0
        channels = np.repeat(scaled[None, :, :], repeats=3, axis=0)
        normalized = (channels - IMAGENET_MEAN) / IMAGENET_STD
        if not np.isfinite(normalized).all():
            raise RuntimeError(f"Non-finite normalized values for {path}")
        return torch.from_numpy(np.ascontiguousarray(normalized, dtype=np.float32))
    
    
    def resolve_image_path(root: Path, relative_path: str) -> Path:
        normalized = str(relative_path).replace("\\", os.sep).replace("/", os.sep)
        path = (root / normalized).resolve()
        return path
    
    
    def load_verified_manifest(data_root: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Load the approved breast-pair manifest and verify the 80/20 protocol."""
        holdout_path = data_root / "results" / "step3_holdout_split" / "modeling_holdout.csv"
        split_path = data_root / "results" / "step8_two_way_holdout" / "split_manifest.csv"
        if not holdout_path.is_file():
            raise FileNotFoundError(f"Missing Mammo-tr hold-out manifest: {holdout_path}")
        if not split_path.is_file():
            raise FileNotFoundError(f"Missing two-way split manifest: {split_path}")
    
        pairs = pd.read_csv(holdout_path, dtype={"StudyId": str})
        split = pd.read_csv(split_path, dtype={"StudyId": str})
        required_pairs = {
            "StudyId",
            "Laterality",
            "CC_ImagePath",
            "MLO_ImagePath",
            "Target",
            "Fold",
        }
        required_split = {"PairKey", "StudyId", "Laterality", "Target", "TwoWayRole"}
        missing_pairs = sorted(required_pairs.difference(pairs.columns))
        missing_split = sorted(required_split.difference(split.columns))
        if missing_pairs:
            raise RuntimeError(f"Hold-out manifest missing columns: {missing_pairs}")
        if missing_split:
            raise RuntimeError(f"Split manifest missing columns: {missing_split}")
    
        pairs["Laterality"] = pairs["Laterality"].astype(str).str.upper()
        split["Laterality"] = split["Laterality"].astype(str).str.upper()
        pairs["Target"] = pd.to_numeric(pairs["Target"], errors="raise").astype(int)
        split["Target"] = pd.to_numeric(split["Target"], errors="raise").astype(int)
        pairs["Fold"] = pd.to_numeric(pairs["Fold"], errors="raise").astype(int)
        if pairs.duplicated(["StudyId", "Laterality"]).any():
            raise RuntimeError("Duplicate breast pairs in the Mammo-tr manifest.")
        if split.duplicated(["StudyId", "Laterality"]).any():
            raise RuntimeError("Duplicate breast pairs in the two-way split manifest.")
    
        split_for_merge = split[
            ["PairKey", "StudyId", "Laterality", "Target", "TwoWayRole"]
        ].rename(columns={"Target": "SplitTarget"})
        pairs = pairs.merge(
            split_for_merge,
            on=["StudyId", "Laterality"],
            how="inner",
            validate="one_to_one",
        )
        if len(pairs) != EXPECTED_TOTAL_PAIRS:
            raise RuntimeError(
                f"Expected {EXPECTED_TOTAL_PAIRS:,} merged pairs; found {len(pairs):,}."
            )
        if not np.array_equal(
            pairs["Target"].to_numpy(), pairs["SplitTarget"].to_numpy()
        ):
            raise RuntimeError("Target mismatch between the approved manifests.")
        expected_roles = np.where(
            pairs["Fold"].isin([1, 2]),
            "Training",
            "ValidationTest",
        )
        if not np.array_equal(pairs["TwoWayRole"].to_numpy(), expected_roles):
            raise RuntimeError("Two-way roles do not match the approved fold codes.")
        if not set(pairs["Laterality"]).issubset({"L", "R"}):
            raise RuntimeError("Unexpected laterality in the breast-pair manifest.")
        if not set(pairs["Target"]).issubset({0, 1}):
            raise RuntimeError("Unexpected target in the breast-pair manifest.")
    
        pairs["CCPath"] = pairs["CC_ImagePath"].map(
            lambda value: str(resolve_image_path(data_root, value))
        )
        pairs["MLOPath"] = pairs["MLO_ImagePath"].map(
            lambda value: str(resolve_image_path(data_root, value))
        )
        missing_paths = [
            path
            for path in [*pairs["CCPath"].tolist(), *pairs["MLOPath"].tolist()]
            if not Path(path).is_file()
        ]
        if missing_paths:
            raise RuntimeError(
                f"Missing {len(missing_paths):,} source images; first: {missing_paths[0]}"
            )
    
        training = pairs[pairs["TwoWayRole"].eq("Training")]
        evaluation = pairs[pairs["TwoWayRole"].eq("ValidationTest")]
        overlap = set(training["StudyId"]).intersection(evaluation["StudyId"])
        checks = {
            "manifest_path": str(holdout_path),
            "manifest_sha256": sha256_file(holdout_path),
            "split_manifest_path": str(split_path),
            "split_manifest_sha256": sha256_file(split_path),
            "total_pairs": int(len(pairs)),
            "training_pairs": int(len(training)),
            "training_positives": int(training["Target"].sum()),
            "training_negatives": int(len(training) - training["Target"].sum()),
            "evaluation_pairs": int(len(evaluation)),
            "evaluation_positives": int(evaluation["Target"].sum()),
            "evaluation_negatives": int(len(evaluation) - evaluation["Target"].sum()),
            "training_studies": int(training["StudyId"].nunique()),
            "evaluation_studies": int(evaluation["StudyId"].nunique()),
            "study_overlap": int(len(overlap)),
            "missing_cc_files": 0,
            "missing_mlo_files": 0,
            "validation_and_test_are_same_subset": True,
            "independent_test_set_present": False,
        }
        expected = {
            "training_pairs": EXPECTED_TRAIN_PAIRS,
            "training_positives": EXPECTED_TRAIN_POSITIVES,
            "evaluation_pairs": EXPECTED_EVALUATION_PAIRS,
            "evaluation_positives": EXPECTED_EVALUATION_POSITIVES,
            "study_overlap": 0,
        }
        for key, value in expected.items():
            if checks[key] != value:
                raise RuntimeError(
                    f"Split integrity failure for {key}: "
                    f"expected {value}, found {checks[key]}."
                )
        return pairs, checks
    
    
    def expand_training_pairs(
        original_training: pd.DataFrame,
        use_augmentation: bool,
    ) -> pd.DataFrame:
        """Add two deterministic positive-only variants without changing originals."""
        base = original_training.copy()
        base["Variant"] = "original"
        frames = [base]
        if use_augmentation:
            positives = original_training[original_training["Target"].eq(1)]
            for variant in POSITIVE_AUGMENTATIONS:
                copy = positives.copy()
                copy["Variant"] = variant
                frames.append(copy)
        expanded = pd.concat(frames, ignore_index=True)
        return expanded
    
    
    class DualViewMammographyDataset(Dataset):
        """Lazily preprocess paired CC/MLO full images."""
    
        def __init__(self, pairs: pd.DataFrame, image_size: int) -> None:
            self.pairs = pairs.reset_index(drop=True).copy()
            self.image_size = int(image_size)
    
        def __len__(self) -> int:
            return len(self.pairs)
    
        def __getitem__(self, index: int) -> dict[str, Any]:
            row = self.pairs.iloc[int(index)]
            variant = str(row.get("Variant", "original"))
            cc = prepare_image_tensor(
                Path(str(row.CCPath)),
                str(row.Laterality),
                self.image_size,
                variant,
            )
            mlo = prepare_image_tensor(
                Path(str(row.MLOPath)),
                str(row.Laterality),
                self.image_size,
                variant,
            )
            return {
                "cc": cc,
                "mlo": mlo,
                "target": torch.tensor(float(row.Target), dtype=torch.float32),
                "pair_key": str(row.PairKey),
                "study_id": str(row.StudyId),
                "laterality": str(row.Laterality),
                "variant": variant,
            }
    
    
    def worker_seed(worker_id: int) -> None:
        seed = torch.initial_seed() % (2**32)
        np.random.seed(seed)
        random.seed(seed)
    
    
    def make_loader(
        dataset: Dataset,
        batch_size: int,
        shuffle: bool,
        device: torch.device,
        num_workers: int,
        seed: int,
    ) -> DataLoader:
        generator = torch.Generator()
        generator.manual_seed(seed)
        kwargs: dict[str, Any] = {
            "dataset": dataset,
            "batch_size": batch_size,
            "shuffle": shuffle,
            "num_workers": num_workers,
            "pin_memory": device.type == "cuda",
            "drop_last": False,
            "worker_init_fn": worker_seed if num_workers > 0 else None,
            "generator": generator,
        }
        if num_workers > 0:
            kwargs["persistent_workers"] = True
            kwargs["prefetch_factor"] = 2
        return DataLoader(**kwargs)
    
    
    class DualViewEfficientNetV2S(nn.Module):
        """Shared EfficientNetV2-S plus a compact CC/MLO fusion classifier."""
    
        def __init__(
            self,
            weights: EfficientNet_V2_S_Weights | None,
            fusion_dimension: int,
            dropout: float,
        ) -> None:
            super().__init__()
            self.backbone = efficientnet_v2_s(weights=weights)
            self.feature_dimension = int(self.backbone.classifier[1].in_features)
            self.backbone.classifier = nn.Identity()
            self.fusion_head = nn.Sequential(
                nn.Linear(2 * self.feature_dimension, fusion_dimension),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(fusion_dimension, 1),
            )
            self.set_phase("head")
    
        def set_phase(self, phase: str) -> None:
            if phase not in {"head", "finetune"}:
                raise ValueError(f"Unknown training phase: {phase}")
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False
            if phase == "finetune":
                # The last MBConv stage and final convolution are adapted while the
                # remaining pretrained representation stays frozen.
                for module in self.backbone.features[-2:]:
                    for parameter in module.parameters():
                        parameter.requires_grad = True
            for parameter in self.fusion_head.parameters():
                parameter.requires_grad = True
    
        def train_for_epoch(self) -> None:
            self.train()
            # Small batches should not update pretrained BatchNorm running statistics.
            self.backbone.eval()
            self.fusion_head.train()
    
        def encode(self, images: torch.Tensor) -> torch.Tensor:
            return self.backbone(images)
    
        def forward(self, cc: torch.Tensor, mlo: torch.Tensor) -> torch.Tensor:
            combined = torch.cat([cc, mlo], dim=0)
            encoded = self.encode(combined)
            cc_features, mlo_features = encoded.chunk(2, dim=0)
            fused = torch.cat([cc_features, mlo_features], dim=1)
            return self.fusion_head(fused).squeeze(1)
    
    
    def get_weight_configuration(
        allow_download: bool,
        random_initialization: bool,
    ) -> tuple[EfficientNet_V2_S_Weights | None, Path | None]:
        if random_initialization:
            return None, None
        weights = EfficientNet_V2_S_Weights.IMAGENET1K_V1
        checkpoint_name = Path(urlparse(weights.url).path).name
        checkpoint_path = Path(torch.hub.get_dir()) / "checkpoints" / checkpoint_name
        if not checkpoint_path.exists() and not allow_download:
            raise RuntimeError(
                "EfficientNetV2-S ImageNet weights are not cached. Re-run once with "
                "--allow-weight-download to download the official torchvision file "
                f"(about 83 MB). Expected cache: {checkpoint_path}"
            )
        return weights, checkpoint_path
    
    
    def move_batch(
        batch: dict[str, Any],
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            batch["cc"].to(device, non_blocking=True),
            batch["mlo"].to(device, non_blocking=True),
            batch["target"].to(device, non_blocking=True),
        )
    
    
    def amp_context(device: torch.device, enabled: bool):
        return torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=enabled and device.type == "cuda",
        )
    
    
    def determine_batch_size(
        model: DualViewEfficientNetV2S,
        device: torch.device,
        requested_batch_size: int,
        image_size: int,
        use_amp: bool,
        positive_weight: float,
    ) -> int:
        """Probe the memory-heavy partial-fine-tuning phase before real training."""
        if device.type != "cuda":
            return max(1, requested_batch_size)
        candidate = max(1, requested_batch_size)
        model.set_phase("finetune")
        model.to(device)
        while candidate >= 1:
            try:
                model.train_for_epoch()
                cc = torch.zeros(
                    (candidate, 3, image_size, image_size),
                    dtype=torch.float32,
                    device=device,
                )
                mlo = torch.zeros_like(cc)
                targets = torch.zeros(candidate, dtype=torch.float32, device=device)
                targets[0] = 1.0
                model.zero_grad(set_to_none=True)
                with amp_context(device, use_amp):
                    logits = model(cc, mlo)
                    loss = F.binary_cross_entropy_with_logits(
                        logits,
                        targets,
                        pos_weight=torch.tensor(positive_weight, device=device),
                    )
                loss.backward()
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite loss during batch-size probe.")
                model.zero_grad(set_to_none=True)
                del cc, mlo, targets, logits, loss
                torch.cuda.empty_cache()
                model.set_phase("head")
                print(
                    f"CUDA preflight selected batch size {candidate} breast pairs "
                    f"({2 * candidate} images per forward pass).",
                    flush=True,
                )
                return candidate
            except torch.cuda.OutOfMemoryError:
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                if candidate == 1:
                    raise RuntimeError(
                        "EfficientNetV2-S partial fine-tuning does not fit GPU memory "
                        "even at batch size 1."
                    )
                candidate = max(1, candidate // 2)
                print(
                    f"CUDA preflight reduced batch size to {candidate}.",
                    flush=True,
                )
        raise RuntimeError("Unable to determine a valid batch size.")
    
    
    def classification_metrics(
        targets: np.ndarray,
        probabilities: np.ndarray,
        threshold: float,
    ) -> dict[str, Any]:
        predictions = (probabilities >= threshold).astype(np.int64)
        tn, fp, fn, tp = confusion_matrix(
            targets,
            predictions,
            labels=[0, 1],
        ).ravel()
        precision = tp / (tp + fp) if tp + fp else 0.0
        sensitivity = tp / (tp + fn) if tp + fn else 0.0
        specificity = tn / (tn + fp) if tn + fp else 0.0
        f2 = (
            5.0 * precision * sensitivity / (4.0 * precision + sensitivity)
            if precision + sensitivity
            else 0.0
        )
        return {
            "roc_auc": float(roc_auc_score(targets, probabilities)),
            "pr_auc": float(average_precision_score(targets, probabilities)),
            "threshold": float(threshold),
            "accuracy": float(accuracy_score(targets, predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
            "precision": float(precision),
            "f1": float(f1_score(targets, predictions, zero_division=0)),
            "f2": float(f2),
            "mcc": float(matthews_corrcoef(targets, predictions)),
            "sensitivity": float(sensitivity),
            "specificity": float(specificity),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        }
    
    
    def maximum_f2_threshold(
        targets: np.ndarray,
        probabilities: np.ndarray,
    ) -> float:
        precision, recall, thresholds = precision_recall_curve(targets, probabilities)
        if thresholds.size == 0:
            return 0.5
        f2_values = (
            5.0
            * precision[:-1]
            * recall[:-1]
            / (4.0 * precision[:-1] + recall[:-1] + 1e-12)
        )
        best = int(np.nanargmax(f2_values))
        return float(thresholds[best])
    
    
    @torch.inference_mode()
    def evaluate(
        model: DualViewEfficientNetV2S,
        loader: DataLoader,
        device: torch.device,
        positive_weight: float,
        use_amp: bool,
        description: str,
    ) -> dict[str, Any]:
        model.eval()
        all_targets: list[np.ndarray] = []
        all_probabilities: list[np.ndarray] = []
        pair_keys: list[str] = []
        study_ids: list[str] = []
        lateralities: list[str] = []
        loss_sum = 0.0
        sample_count = 0
        progress = tqdm(loader, desc=description, leave=False, dynamic_ncols=True)
        for batch in progress:
            cc, mlo, targets = move_batch(batch, device)
            with amp_context(device, use_amp):
                logits = model(cc, mlo)
                loss = F.binary_cross_entropy_with_logits(
                    logits,
                    targets,
                    pos_weight=torch.tensor(
                        positive_weight,
                        dtype=torch.float32,
                        device=device,
                    ),
                )
            probabilities = torch.sigmoid(logits)
            count = int(targets.numel())
            loss_sum += float(loss.item()) * count
            sample_count += count
            all_targets.append(targets.cpu().numpy().astype(np.int64))
            all_probabilities.append(probabilities.float().cpu().numpy())
            pair_keys.extend(map(str, batch["pair_key"]))
            study_ids.extend(map(str, batch["study_id"]))
            lateralities.extend(map(str, batch["laterality"]))
            progress.set_postfix(loss=f"{loss.item():.4f}")
    
        targets_array = np.concatenate(all_targets)
        probability_array = np.concatenate(all_probabilities)
        return {
            "loss": loss_sum / max(1, sample_count),
            "roc_auc": float(roc_auc_score(targets_array, probability_array)),
            "pr_auc": float(average_precision_score(targets_array, probability_array)),
            "targets": targets_array,
            "probabilities": probability_array,
            "pair_keys": pair_keys,
            "study_ids": study_ids,
            "lateralities": lateralities,
        }
    
    
    @dataclass(frozen=True)
    class CandidateDefinition:
        name: str
        use_augmentation: bool
    
    
    CANDIDATES = {
        "without_augmentation": CandidateDefinition(
            name="without_augmentation",
            use_augmentation=False,
        ),
        "with_mild_augmentation": CandidateDefinition(
            name="with_mild_augmentation",
            use_augmentation=True,
        ),
    }
    
    
    def configuration_signature(args: argparse.Namespace, candidate: CandidateDefinition) -> str:
        payload = {
            "candidate": candidate.name,
            "image_size": args.image_size,
            "fusion_dimension": args.fusion_dimension,
            "dropout": args.dropout,
            "head_epochs": args.head_epochs,
            "finetune_epochs": args.finetune_epochs,
            "head_learning_rate": args.head_learning_rate,
            "finetune_head_learning_rate": args.finetune_head_learning_rate,
            "backbone_learning_rate": args.backbone_learning_rate,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
            "augmentation": candidate.use_augmentation,
            "random_initialization": args.random_initialization,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()
    
    
    def build_optimizer(
        model: DualViewEfficientNetV2S,
        args: argparse.Namespace,
    ) -> torch.optim.Optimizer:
        backbone_tail = list(model.backbone.features[-2:].parameters())
        head_parameters = list(model.fusion_head.parameters())
        return torch.optim.AdamW(
            [
                {
                    "params": backbone_tail,
                    "lr": args.backbone_learning_rate,
                    "name": "backbone_tail",
                },
                {
                    "params": head_parameters,
                    "lr": args.head_learning_rate,
                    "name": "fusion_head",
                },
            ],
            weight_decay=args.weight_decay,
        )
    
    
    def configure_phase(
        model: DualViewEfficientNetV2S,
        optimizer: torch.optim.Optimizer,
        phase: str,
        args: argparse.Namespace,
        reset_learning_rates: bool = True,
    ) -> None:
        model.set_phase(phase)
        if not reset_learning_rates:
            return
        for group in optimizer.param_groups:
            name = group.get("name")
            if name == "backbone_tail":
                group["lr"] = args.backbone_learning_rate
            elif name == "fusion_head":
                group["lr"] = (
                    args.head_learning_rate
                    if phase == "head"
                    else args.finetune_head_learning_rate
                )
    
    
    def save_checkpoint(
        path: Path,
        *,
        model: DualViewEfficientNetV2S,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
        epoch: int,
        phase: str,
        best_pr_auc: float,
        best_epoch: int,
        epochs_without_improvement: int,
        candidate: CandidateDefinition,
        config_signature: str,
        batch_size: int,
    ) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(
            {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "epoch": epoch,
                "phase": phase,
                "best_pr_auc": best_pr_auc,
                "best_epoch": best_epoch,
                "epochs_without_improvement": epochs_without_improvement,
                "candidate_name": candidate.name,
                "config_signature": config_signature,
                "batch_size": batch_size,
            },
            temporary,
        )
        temporary.replace(path)
    
    
    def train_candidate(
        args: argparse.Namespace,
        pairs: pd.DataFrame,
        split_checks: dict[str, Any],
        output_root: Path,
        candidate: CandidateDefinition,
    ) -> dict[str, Any]:
        """Train, resume, evaluate, and save one EfficientNetV2-S candidate."""
        candidate_dir = output_root / candidate.name
        candidate_dir.mkdir(parents=True, exist_ok=True)
        signature = configuration_signature(args, candidate)
        metrics_path = candidate_dir / "metrics.json"
        if metrics_path.exists():
            completed_result = json.loads(metrics_path.read_text(encoding="utf-8"))
            if completed_result.get("config_signature") != signature:
                raise RuntimeError(
                    f"{candidate.name} already has completed results produced with "
                    "different settings. Use a new --output-dir or deliberately "
                    "remove that candidate's old result folder before retraining."
                )
            print(f"{candidate.name} is already complete; reusing its metrics.", flush=True)
            return completed_result
    
        set_seed(args.seed)
        device = torch.device(
            args.device
            if args.device != "auto"
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
    
        training_original = pairs[pairs["TwoWayRole"].eq("Training")].copy()
        evaluation_pairs = pairs[pairs["TwoWayRole"].eq("ValidationTest")].copy()
        training_pairs = expand_training_pairs(
            training_original,
            candidate.use_augmentation,
        )
        evaluation_pairs["Variant"] = "original"
        effective_positives = int(training_pairs["Target"].sum())
        effective_negatives = int(len(training_pairs) - effective_positives)
        positive_weight = float(effective_negatives / effective_positives)
    
        weights, checkpoint_path = get_weight_configuration(
            allow_download=args.allow_weight_download,
            random_initialization=args.random_initialization,
        )
        model = DualViewEfficientNetV2S(
            weights=weights,
            fusion_dimension=args.fusion_dimension,
            dropout=args.dropout,
        ).to(device)
        model_parameter_count = int(sum(p.numel() for p in model.parameters()))
    
        batch_size = determine_batch_size(
            model,
            device,
            requested_batch_size=args.batch_size,
            image_size=args.image_size,
            use_amp=not args.disable_amp,
            positive_weight=positive_weight,
        )
        train_dataset = DualViewMammographyDataset(training_pairs, args.image_size)
        evaluation_dataset = DualViewMammographyDataset(
            evaluation_pairs,
            args.image_size,
        )
        train_loader = make_loader(
            train_dataset,
            batch_size,
            shuffle=True,
            device=device,
            num_workers=args.num_workers,
            seed=args.seed,
        )
        evaluation_loader = make_loader(
            evaluation_dataset,
            batch_size,
            shuffle=False,
            device=device,
            num_workers=args.num_workers,
            seed=args.seed,
        )
    
        optimizer = build_optimizer(model, args)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=args.scheduler_patience,
            min_lr=1e-7,
        )
        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=(device.type == "cuda" and not args.disable_amp),
        )
        total_epochs = args.head_epochs + args.finetune_epochs
        best_path = candidate_dir / "best_model.pt"
        last_path = candidate_dir / "last_checkpoint.pt"
        history_path = candidate_dir / "training_history.csv"
        predictions_path = candidate_dir / "predictions.csv"
        first_epoch = 1
        best_pr_auc = -math.inf
        best_epoch = 0
        epochs_without_improvement = 0
        history: list[dict[str, Any]] = []
        resumed_checkpoint = False
    
        if not args.no_resume and last_path.exists():
            checkpoint = torch.load(last_path, map_location=device, weights_only=False)
            if checkpoint.get("candidate_name") != candidate.name:
                raise RuntimeError("Checkpoint candidate mismatch.")
            if checkpoint.get("config_signature") != signature:
                raise RuntimeError(
                    f"{candidate.name} checkpoint configuration differs from the "
                    "current command. Use matching settings or --no-resume with a "
                    "new output directory."
                )
            model.load_state_dict(checkpoint["model_state"])
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            scheduler.load_state_dict(checkpoint["scheduler_state"])
            first_epoch = int(checkpoint["epoch"]) + 1
            best_pr_auc = float(checkpoint["best_pr_auc"])
            best_epoch = int(checkpoint["best_epoch"])
            epochs_without_improvement = int(
                checkpoint["epochs_without_improvement"]
            )
            stored_batch_size = int(checkpoint.get("batch_size", batch_size))
            if stored_batch_size != batch_size:
                print(
                    f"Resume note: checkpoint batch size={stored_batch_size}, "
                    f"current safe batch size={batch_size}.",
                    flush=True,
                )
            if history_path.exists():
                history = pd.read_csv(history_path).to_dict("records")
            resumed_checkpoint = True
            print(
                f"Resuming {candidate.name} from epoch {first_epoch}.",
                flush=True,
            )
    
        started = time.perf_counter()
        current_phase: str | None = None
        for epoch in range(first_epoch, total_epochs + 1):
            phase = "head" if epoch <= args.head_epochs else "finetune"
            if phase != current_phase:
                configure_phase(
                    model,
                    optimizer,
                    phase,
                    args,
                    reset_learning_rates=not (
                        resumed_checkpoint and epoch == first_epoch
                    ),
                )
                current_phase = phase
            if epoch == args.head_epochs + 1 and first_epoch <= args.head_epochs + 1:
                epochs_without_improvement = 0
    
            model.train_for_epoch()
            loss_sum = 0.0
            sample_count = 0
            positive_seen = 0
            progress = tqdm(
                train_loader,
                desc=f"{candidate.name} epoch {epoch}/{total_epochs} [{phase}]",
                leave=True,
                dynamic_ncols=True,
            )
            for batch_index, batch in enumerate(progress, start=1):
                cc, mlo, targets = move_batch(batch, device)
                optimizer.zero_grad(set_to_none=True)
                with amp_context(device, not args.disable_amp):
                    logits = model(cc, mlo)
                    loss = F.binary_cross_entropy_with_logits(
                        logits,
                        targets,
                        pos_weight=torch.tensor(
                            positive_weight,
                            dtype=torch.float32,
                            device=device,
                        ),
                    )
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Non-finite training loss in {candidate.name}, epoch {epoch}."
                    )
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [parameter for parameter in model.parameters() if parameter.requires_grad],
                    args.gradient_clip,
                )
                scaler.step(optimizer)
                scaler.update()
                count = int(targets.numel())
                loss_sum += float(loss.item()) * count
                sample_count += count
                positive_seen += int(targets.sum().item())
                progress.set_postfix(
                    loss=f"{loss_sum / sample_count:.4f}",
                    positives=positive_seen,
                )
                if batch_index % args.temperature_check_batches == 0:
                    warn_if_gpu_hot(args.gpu_temperature_warning)
    
            evaluation = evaluate(
                model,
                evaluation_loader,
                device,
                positive_weight,
                use_amp=not args.disable_amp,
                description=f"validation {epoch}/{total_epochs}",
            )
            if phase == "finetune":
                scheduler.step(evaluation["pr_auc"])
            train_loss = loss_sum / max(1, sample_count)
            temperature = query_gpu_temperature()
            history_row = {
                "epoch": epoch,
                "phase": phase,
                "train_loss": train_loss,
                "training_samples_seen": sample_count,
                "training_positive_samples_seen": positive_seen,
                "validation_loss": evaluation["loss"],
                "validation_roc_auc": evaluation["roc_auc"],
                "validation_pr_auc": evaluation["pr_auc"],
                "backbone_learning_rate": optimizer.param_groups[0]["lr"],
                "head_learning_rate": optimizer.param_groups[1]["lr"],
                "gpu_temperature_c": temperature,
                "elapsed_minutes": (time.perf_counter() - started) / 60.0,
            }
            history.append(history_row)
            pd.DataFrame(history).to_csv(history_path, index=False)
    
            improved = evaluation["pr_auc"] > best_pr_auc + args.minimum_delta
            if improved:
                best_pr_auc = float(evaluation["pr_auc"])
                best_epoch = epoch
                epochs_without_improvement = 0
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "epoch": epoch,
                        "phase": phase,
                        "validation_pr_auc": best_pr_auc,
                        "candidate_name": candidate.name,
                        "config_signature": signature,
                        "batch_size": batch_size,
                    },
                    best_path,
                )
            elif phase == "finetune":
                epochs_without_improvement += 1
    
            save_checkpoint(
                last_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                phase=phase,
                best_pr_auc=best_pr_auc,
                best_epoch=best_epoch,
                epochs_without_improvement=epochs_without_improvement,
                candidate=candidate,
                config_signature=signature,
                batch_size=batch_size,
            )
            temperature_text = (
                "unknown" if temperature is None else f"{temperature}C"
            )
            print(
                f"Epoch {epoch:03d}/{total_epochs:03d} | {candidate.name} | "
                f"phase={phase} | train_loss={train_loss:.5f} | "
                f"PR-AUC={evaluation['pr_auc']:.5f} | best={best_pr_auc:.5f} "
                f"(epoch {best_epoch}) | early-stop={epochs_without_improvement}/"
                f"{args.patience} | GPU={temperature_text}",
                flush=True,
            )
            if (
                phase == "finetune"
                and epochs_without_improvement >= args.patience
            ):
                print(
                    f"Early stopping {candidate.name} at epoch {epoch}.",
                    flush=True,
                )
                break
    
        if not best_path.exists():
            raise RuntimeError(f"No best model was saved for {candidate.name}.")
        best_checkpoint = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(best_checkpoint["model_state"])
        final_evaluation = evaluate(
            model,
            evaluation_loader,
            device,
            positive_weight,
            use_amp=not args.disable_amp,
            description=f"final {candidate.name}",
        )
        threshold = maximum_f2_threshold(
            final_evaluation["targets"],
            final_evaluation["probabilities"],
        )
        selected_metrics = classification_metrics(
            final_evaluation["targets"],
            final_evaluation["probabilities"],
            threshold,
        )
        fixed_metrics = classification_metrics(
            final_evaluation["targets"],
            final_evaluation["probabilities"],
            0.5,
        )
        pd.DataFrame(
            {
                "PairKey": final_evaluation["pair_keys"],
                "StudyId": final_evaluation["study_ids"],
                "Laterality": final_evaluation["lateralities"],
                "Target": final_evaluation["targets"],
                "Probability": final_evaluation["probabilities"],
                "OptimizedThreshold": threshold,
                "Prediction": (
                    final_evaluation["probabilities"] >= threshold
                ).astype(np.int64),
            }
        ).to_csv(predictions_path, index=False)
    
        result = {
            "experiment_name": EXPERIMENT_NAME,
            "candidate_name": candidate.name,
            "model_architecture": "dual_view_efficientnet_v2_s",
            "dataset": "Mammo-tr only",
            "vindr_used": False,
            "model_parameter_count": model_parameter_count,
            "feature_dimension_per_view": model.feature_dimension,
            "fusion": "concatenate_CC_and_MLO_embeddings",
            "loss_method": "weighted_bce",
            "positive_weight": positive_weight,
            "augmentation": (
                {
                    "applied_to": "positive training breast pairs only",
                    "variants": POSITIVE_AUGMENTATIONS,
                }
                if candidate.use_augmentation
                else {"applied": False}
            ),
            "training_original_pairs": int(len(training_original)),
            "training_effective_pairs": int(len(training_pairs)),
            "training_effective_positives": effective_positives,
            "evaluation_pairs": int(len(evaluation_pairs)),
            "evaluation_positives": int(evaluation_pairs["Target"].sum()),
            "input_size": [3, args.image_size, args.image_size],
            "resize_policy": "aspect_ratio_preserved_left_aligned_zero_padding",
            "orientation": "L unchanged; R horizontal flip",
            "clahe": {
                "clip_limit": CLAHE_CLIP_LIMIT,
                "tile_grid": list(CLAHE_TILE_GRID),
                "preserve_original_zeros": True,
            },
            "weights": (
                "random_initialization"
                if args.random_initialization
                else "EfficientNet_V2_S_Weights.IMAGENET1K_V1"
            ),
            "weight_cache_path": (
                None if checkpoint_path is None else str(checkpoint_path)
            ),
            "best_epoch": int(best_checkpoint["epoch"]),
            "best_phase": str(best_checkpoint["phase"]),
            "stopping_epoch": int(history[-1]["epoch"]),
            "batch_size": batch_size,
            "selection_metric": "validation_internal_PR_AUC",
            "threshold_policy": "maximum_F2_on_same_validation_internal_subset",
            "evaluation_maximum_f2": selected_metrics,
            "evaluation_fixed_0_5": fixed_metrics,
            "split": split_checks,
            "elapsed_minutes_this_invocation": (
                time.perf_counter() - started
            )
            / 60.0,
            "config_signature": signature,
        }
        atomic_write_json(metrics_path, result)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return result
    
    
    def result_row(result: dict[str, Any]) -> dict[str, Any]:
        metrics = result["evaluation_maximum_f2"]
        return {
            "Method": (
                "EfficientNetV2-S + augmentation"
                if result["candidate_name"] == "with_mild_augmentation"
                else "EfficientNetV2-S"
            ),
            "Architecture": "EfficientNetV2-S",
            "Augmentation": (
                "Mild positive-only"
                if result["candidate_name"] == "with_mild_augmentation"
                else "No"
            ),
            "BestEpoch": result["best_epoch"],
            "StoppingEpoch": result["stopping_epoch"],
            "PRAUC": metrics["pr_auc"],
            "ROCAUC": metrics["roc_auc"],
            "Threshold": metrics["threshold"],
            "Accuracy": metrics["accuracy"],
            "BalancedAccuracy": metrics["balanced_accuracy"],
            "Sensitivity": metrics["sensitivity"],
            "Specificity": metrics["specificity"],
            "Precision": metrics["precision"],
            "F1": metrics["f1"],
            "F2": metrics["f2"],
            "MCC": metrics["mcc"],
            "TN": metrics["tn"],
            "FP": metrics["fp"],
            "FN": metrics["fn"],
            "TP": metrics["tp"],
        }
    
    
    def load_reference_rows(data_root: Path) -> pd.DataFrame:
        path = data_root / "results" / "step9_3_graphormer" / "method_comparison.csv"
        if not path.is_file():
            return pd.DataFrame()
        frame = pd.read_csv(path)
        return frame[
            frame["Architecture"].isin(["GraphSAGE", "GATv2"])
        ].copy()
    
    
    def save_combined_report(
        output_root: Path,
        data_root: Path,
        results: dict[str, dict[str, Any]],
        split_checks: dict[str, Any],
    ) -> None:
        new_rows = pd.DataFrame([result_row(result) for result in results.values()])
        reference = load_reference_rows(data_root)
        if not reference.empty:
            comparison = pd.concat([reference, new_rows], ignore_index=True, sort=False)
        else:
            comparison = new_rows
        comparison.to_csv(output_root / "model_comparison.csv", index=False)
    
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for candidate_name in results:
            history_path = output_root / candidate_name / "training_history.csv"
            history = pd.read_csv(history_path)
            axes[0].plot(
                history["epoch"],
                history["train_loss"],
                label=candidate_name,
            )
            axes[1].plot(
                history["epoch"],
                history["validation_pr_auc"],
                label=candidate_name,
            )
        axes[0].set_title("EfficientNetV2-S training loss")
        axes[1].set_title("EfficientNetV2-S validation/internal PR-AUC")
        for axis in axes:
            axis.set_xlabel("Epoch")
            axis.grid(alpha=0.25)
            axis.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output_root / "training_curves.png", dpi=170)
        plt.close(fig)
    
        best = max(
            results.values(),
            key=lambda result: result["evaluation_maximum_f2"]["pr_auc"],
        )
        best_metrics = best["evaluation_maximum_f2"]
        summary = [
            "MAMMO-TR DUAL-VIEW EFFICIENTNETV2-S EXPERIMENTS",
            "=" * 52,
            "Dataset: Mammo-tr only",
            "VinDr images, labels, predictions, and trained weights used: NO",
            "Prediction unit: one breast represented by paired CC and MLO images",
            "Model: shared ImageNet-pretrained EfficientNetV2-S plus CC/MLO fusion head",
            "Loss: Weighted BCE",
            "Experiments: without augmentation and with mild positive-only augmentation",
            "",
            "INTERNAL HOLD-OUT PROTOCOL",
            f"Training pairs: {split_checks['training_pairs']:,} "
            f"({split_checks['training_positives']} positive)",
            f"Validation/internal-evaluation pairs: {split_checks['evaluation_pairs']:,} "
            f"({split_checks['evaluation_positives']} positive)",
            f"StudyId overlap: {split_checks['study_overlap']}",
            "The same 20% subset was used for validation, threshold selection, and internal evaluation.",
            "Independent test set present: NO",
            "",
            "BEST EFFICIENTNETV2-S CANDIDATE BY PR-AUC",
            f"Candidate: {best['candidate_name']}",
            f"Best epoch: {best['best_epoch']}",
            f"Stopping epoch: {best['stopping_epoch']}",
            f"Optimized threshold: {best_metrics['threshold']:.6f}",
            f"PR-AUC: {best_metrics['pr_auc']:.6f}",
            f"ROC-AUC: {best_metrics['roc_auc']:.6f}",
            f"Sensitivity: {best_metrics['sensitivity']:.6f}",
            f"Specificity: {best_metrics['specificity']:.6f}",
            f"Precision: {best_metrics['precision']:.6f}",
            f"F1: {best_metrics['f1']:.6f}",
            f"F2: {best_metrics['f2']:.6f}",
            f"MCC: {best_metrics['mcc']:.6f}",
            f"Confusion matrix: TN={best_metrics['tn']}, FP={best_metrics['fp']}, "
            f"FN={best_metrics['fn']}, TP={best_metrics['tp']}",
            "",
            "REFERENCE TARGETS",
            "Current best GATv2 augmented F2: 0.8163",
            "Current best GATv2 augmented MCC: 0.7765",
            "Current best GraphSAGE augmented PR-AUC: 0.8098",
            "Current best GraphSAGE augmented sensitivity: 0.8947",
        ]
        (output_root / "experiment_summary.txt").write_text(
            "\n".join(summary) + "\n",
            encoding="utf-8",
        )
    
    
    def build_config(
        args: argparse.Namespace,
        split_checks: dict[str, Any],
        output_root: Path,
    ) -> dict[str, Any]:
        return {
            "experiment_name": EXPERIMENT_NAME,
            "dataset": "Mammo-tr only",
            "data_root": str(Path(args.data_root).resolve()),
            "output_root": str(output_root),
            "seed": args.seed,
            "device": args.device,
            "image_size": args.image_size,
            "requested_batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "head_epochs": args.head_epochs,
            "finetune_epochs": args.finetune_epochs,
            "patience": args.patience,
            "minimum_delta": args.minimum_delta,
            "head_learning_rate": args.head_learning_rate,
            "finetune_head_learning_rate": args.finetune_head_learning_rate,
            "backbone_learning_rate": args.backbone_learning_rate,
            "weight_decay": args.weight_decay,
            "gradient_clip": args.gradient_clip,
            "fusion_dimension": args.fusion_dimension,
            "dropout": args.dropout,
            "mixed_precision": not args.disable_amp,
            "random_initialization": args.random_initialization,
            "split": split_checks,
            "preprocessing": {
                "orientation": "L unchanged; R horizontal flip",
                "clahe_clip_limit": CLAHE_CLIP_LIMIT,
                "clahe_tile_grid": list(CLAHE_TILE_GRID),
                "resize_policy": "aspect ratio preserved; left aligned; zero padded",
                "grayscale_to_rgb": "repeat channel three times",
                "normalization_mean": IMAGENET_MEAN[:, 0, 0].tolist(),
                "normalization_std": IMAGENET_STD[:, 0, 0].tolist(),
                "preprocessed_images_saved": False,
            },
            "augmentation": {
                "positive_training_pairs_only": True,
                "variants": POSITIVE_AUGMENTATIONS,
                "test_time_augmentation": False,
            },
            "selection_metric": "PR-AUC",
            "threshold_policy": "maximum F2",
            "validation_and_test_are_same_subset": True,
            "independent_test_set_present": False,
            "software": {
                "python": sys.version,
                "torch": torch.__version__,
                "torchvision": __import__("torchvision").__version__,
                "opencv": cv2.__version__,
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "platform": sys.platform,
            },
        }
    
    
    def run_smoke_test(
        args: argparse.Namespace,
        pairs: pd.DataFrame,
        output_root: Path,
    ) -> None:
        """Test real Mammo-tr decoding plus CUDA forward/backward without training."""
        set_seed(args.seed)
        device = torch.device(
            args.device
            if args.device != "auto"
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        sample_pairs = pd.concat(
            [
                pairs[pairs["TwoWayRole"].eq("Training") & pairs["Target"].eq(0)].head(1),
                pairs[pairs["TwoWayRole"].eq("Training") & pairs["Target"].eq(1)].head(1),
            ],
            ignore_index=True,
        )
        sample_pairs["Variant"] = "original"
        dataset = DualViewMammographyDataset(sample_pairs, args.image_size)
        model = DualViewEfficientNetV2S(
            weights=None,
            fusion_dimension=args.fusion_dimension,
            dropout=args.dropout,
        ).to(device)
        safe_batch_size = determine_batch_size(
            model,
            device,
            requested_batch_size=min(args.batch_size, len(sample_pairs)),
            image_size=args.image_size,
            use_amp=not args.disable_amp,
            positive_weight=1.0,
        )
        loader = make_loader(
            dataset,
            batch_size=safe_batch_size,
            shuffle=False,
            device=device,
            num_workers=0,
            seed=args.seed,
        )
        # Random initialization is sufficient for a computational smoke test and
        # avoids silently downloading weights during validation.
        model.set_phase("finetune")
        model.train_for_epoch()
        batch = next(iter(loader))
        cc, mlo, targets = move_batch(batch, device)
        model.zero_grad(set_to_none=True)
        with amp_context(device, not args.disable_amp):
            logits = model(cc, mlo)
            loss = F.binary_cross_entropy_with_logits(logits, targets)
        loss.backward()
        gradients = [
            parameter.grad
            for parameter in model.parameters()
            if parameter.requires_grad and parameter.grad is not None
        ]
        if logits.shape != targets.shape:
            raise RuntimeError(f"Unexpected smoke-test logits shape: {tuple(logits.shape)}")
        if not torch.isfinite(loss):
            raise RuntimeError("Smoke-test loss is not finite.")
        if not gradients or not all(torch.isfinite(gradient).all() for gradient in gradients):
            raise RuntimeError("Smoke-test gradients are missing or non-finite.")
        report = {
            "passed": True,
            "device": str(device),
            "gpu_name": (
                torch.cuda.get_device_name(device) if device.type == "cuda" else None
            ),
            "input_shape_per_view": list(cc.shape),
            "logits_shape": list(logits.shape),
            "loss": float(loss.item()),
            "trainable_gradient_tensors": len(gradients),
            "cuda_peak_memory_mb": (
                float(torch.cuda.max_memory_allocated(device) / (1024**2))
                if device.type == "cuda"
                else None
            ),
            "real_mammo_tr_images_decoded": int(2 * targets.numel()),
            "pretrained_weights_loaded": False,
        }
        atomic_write_json(output_root / "smoke_test.json", report)
        print(json.dumps(report, indent=2), flush=True)
    
    
    def parse_args() -> argparse.Namespace:
        parser = argparse.ArgumentParser(
            description="Mammo-tr dual-view EfficientNetV2-S experiments."
        )
        parser.add_argument(
            "--data-root",
            default=str(Path(__file__).resolve().parent),
            help="Directory containing Mammo_tr.csv, Mammo_tr_images, and results.",
        )
        parser.add_argument(
            "--output-dir",
            default=None,
            help=(
                "Default: <data-root>/results/efficientnetv2s_mammo_experiments"
            ),
        )
        parser.add_argument(
            "--experiment",
            choices=[
                "all",
                "without_augmentation",
                "with_mild_augmentation",
                "smoke_test",
            ],
            default="all",
        )
        parser.add_argument("--device", default="auto")
        parser.add_argument("--seed", type=int, default=RANDOM_SEED)
        parser.add_argument("--image-size", type=int, default=384)
        parser.add_argument("--batch-size", type=int, default=2)
        parser.add_argument("--num-workers", type=int, default=0)
        parser.add_argument("--head-epochs", type=int, default=5)
        parser.add_argument("--finetune-epochs", type=int, default=50)
        parser.add_argument("--patience", type=int, default=10)
        parser.add_argument("--minimum-delta", type=float, default=1e-4)
        parser.add_argument("--scheduler-patience", type=int, default=4)
        parser.add_argument("--head-learning-rate", type=float, default=1e-3)
        parser.add_argument("--finetune-head-learning-rate", type=float, default=1e-4)
        parser.add_argument("--backbone-learning-rate", type=float, default=1e-5)
        parser.add_argument("--weight-decay", type=float, default=1e-4)
        parser.add_argument("--gradient-clip", type=float, default=5.0)
        parser.add_argument("--fusion-dimension", type=int, default=512)
        parser.add_argument("--dropout", type=float, default=0.30)
        parser.add_argument("--temperature-check-batches", type=int, default=50)
        parser.add_argument("--gpu-temperature-warning", type=int, default=88)
        parser.add_argument("--disable-amp", action="store_true")
        parser.add_argument("--allow-weight-download", action="store_true")
        parser.add_argument(
            "--random-initialization",
            action="store_true",
            help="Debug only. Do not use for the thesis experiment.",
        )
        parser.add_argument("--no-resume", action="store_true")
        return parser.parse_args()
    
    
    def validate_args(args: argparse.Namespace) -> None:
        if args.image_size < 224:
            raise ValueError("--image-size must be at least 224.")
        if args.batch_size < 1:
            raise ValueError("--batch-size must be at least 1.")
        if args.num_workers < 0:
            raise ValueError("--num-workers cannot be negative.")
        if args.head_epochs < 1 or args.finetune_epochs < 1:
            raise ValueError("Both training stages require at least one epoch.")
        if args.patience < 1:
            raise ValueError("--patience must be positive.")
        if not 0.0 <= args.dropout < 1.0:
            raise ValueError("--dropout must be in [0,1).")
        if args.random_initialization and args.allow_weight_download:
            raise ValueError(
                "--random-initialization and --allow-weight-download conflict."
            )
    
    
    def main() -> None:
        args = parse_args()
        validate_args(args)
        data_root = Path(args.data_root).resolve()
        output_root = (
            Path(args.output_dir).resolve()
            if args.output_dir
            else data_root / "results" / EXPERIMENT_NAME
        )
        output_root.mkdir(parents=True, exist_ok=True)
    
        print("=" * 78, flush=True)
        print("MAMMO-TR DUAL-VIEW EFFICIENTNETV2-S EXPERIMENTS", flush=True)
        print("Dataset: Mammo-tr only | VinDr used: NO", flush=True)
        print("=" * 78, flush=True)
        pairs, split_checks = load_verified_manifest(data_root)
        atomic_write_json(output_root / "split_checks.json", split_checks)
        atomic_write_json(
            output_root / "experiment_config.json",
            build_config(args, split_checks, output_root),
        )
        print(
            f"Verified split: training={split_checks['training_pairs']:,} "
            f"({split_checks['training_positives']} positive), "
            f"validation/internal={split_checks['evaluation_pairs']:,} "
            f"({split_checks['evaluation_positives']} positive), "
            f"StudyId overlap={split_checks['study_overlap']}.",
            flush=True,
        )
    
        if args.experiment == "smoke_test":
            run_smoke_test(args, pairs, output_root)
            print(f"Smoke test saved in: {output_root}", flush=True)
            return
    
        selected: Iterable[CandidateDefinition]
        if args.experiment == "all":
            selected = CANDIDATES.values()
        else:
            selected = [CANDIDATES[args.experiment]]
    
        results: dict[str, dict[str, Any]] = {}
        for position, candidate in enumerate(selected, start=1):
            print(
                f"\nExperiment {position}: {candidate.name}",
                flush=True,
            )
            results[candidate.name] = train_candidate(
                args,
                pairs,
                split_checks,
                output_root,
                candidate,
            )
    
        # Include already completed sibling candidates when one experiment is rerun.
        for name, candidate in CANDIDATES.items():
            metrics_path = output_root / name / "metrics.json"
            if name not in results and metrics_path.exists():
                results[name] = json.loads(metrics_path.read_text(encoding="utf-8"))
        if results:
            save_combined_report(
                output_root,
                data_root,
                results,
                split_checks,
            )
        print(
            f"\n{EXPERIMENT_NAME} complete. Results: {output_root}",
            flush=True,
        )
    embedded_namespace = locals().copy()
    return argparse.Namespace(
        **{
            name: value
            for name, value in embedded_namespace.items()
            if name != "embedded_namespace"
        }
    )


def _run_embedded_step11(embedded_arguments: list[str]) -> None:
    """Execute the embedded Step 11 implementation in an isolated scope."""
    previous_arguments = __import__("sys").argv[:]
    try:
        __import__("sys").argv = ["embedded_step11"] + list(embedded_arguments)
        """Step 11: five-fold internal cross-validation of the final Mammo-tr ensemble.
        
        Each of five runs uses four folds for training and the remaining fold as the
        shared validation/evaluation subset.  The final components are the established
        L2-regularized GATv2 (positive-only mild augmentation) and L2-regularized
        dual-view EfficientNetV2-S (no augmentation).  A fixed 50/50 percentile-rank
        ensemble and maximum-F2 threshold are fitted and reported on that shared fold.
        Consequently, these are internal validation results, not independent test results.
        
        This file is intentionally resumable.  Completed component checkpoints and
        fold results are reused, while terminal progress bars show long-running work.
        """
        
        
        import argparse
        import hashlib
        import json
        import math
        import random
        import sys
        import time
        from dataclasses import dataclass
        from pathlib import Path
        from typing import Any, Iterable
        
        import h5py
        import numpy as np
        import pandas as pd
        import torch
        from sklearn.metrics import (
            accuracy_score,
            average_precision_score,
            balanced_accuracy_score,
            confusion_matrix,
            f1_score,
            matthews_corrcoef,
            precision_recall_curve,
            roc_auc_score,
        )
        from sklearn.model_selection import StratifiedGroupKFold
        from torch.nn import functional as F
        from tqdm.auto import tqdm
        
        
        SEED = 42
        FUSION_ALPHA = 0.50
        FOLD_ROLES = {
            1: {"training": [2, 3, 4, 5], "validation": 1, "test": 1},
            2: {"training": [1, 3, 4, 5], "validation": 2, "test": 2},
            3: {"training": [1, 2, 4, 5], "validation": 3, "test": 3},
            4: {"training": [1, 2, 3, 5], "validation": 4, "test": 4},
            5: {"training": [1, 2, 3, 4], "validation": 5, "test": 5},
        }
        POSITIVE_VARIANTS = {
            "train_rot_minus5_zoom097": {"angle": -5.0, "zoom": 0.97},
            "train_rot_plus5_zoom103": {"angle": 5.0, "zoom": 1.03},
        }
        
        
        def atomic_json(path: Path, payload: dict[str, Any]) -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            temporary.replace(path)
        
        
        def sha256_file(path: Path) -> str:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            return digest.hexdigest()
        
        
        def set_seed(seed: int) -> None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        
        
        def import_pipeline_modules(data_root: Path):
            graph_pipeline = __import__("sys").modules[__name__]
            efficientnet_pipeline = _build_embedded_efficientnet_namespace()
            return graph_pipeline, efficientnet_pipeline
        
        
        def resolve_image_path(data_root: Path, value: str) -> Path:
            candidate = Path(str(value))
            if candidate.is_absolute():
                return candidate.resolve()
            return (data_root / candidate).resolve()
        
        
        def build_fold_manifest(data_root: Path, output_root: Path) -> pd.DataFrame:
            source = data_root / "results" / "step3_holdout_split" / "modeling_holdout.csv"
            graph_source = (
                data_root / "results" / "step6_graph_construction" / "breast_pair_manifest.csv"
            )
            if not source.is_file() or not graph_source.is_file():
                raise FileNotFoundError("Step 11 requires the Step 3 and Step 6 manifests.")
        
            pairs = pd.read_csv(source, dtype={"StudyId": str})
            graph_pairs = pd.read_csv(graph_source, dtype={"StudyId": str})
            pairs["StudyId"] = pairs["StudyId"].astype(str)
            pairs["Laterality"] = pairs["Laterality"].astype(str).str.upper()
            pairs["Target"] = pd.to_numeric(pairs["Target"], errors="raise").astype(int)
            graph_pairs["StudyId"] = graph_pairs["StudyId"].astype(str)
            graph_pairs["Laterality"] = graph_pairs["Laterality"].astype(str).str.upper()
            if pairs.duplicated(["StudyId", "Laterality"]).any():
                raise RuntimeError("Duplicate breast pairs in the Step 3 manifest.")
            if graph_pairs.duplicated(["StudyId", "Laterality"]).any():
                raise RuntimeError("Duplicate breast pairs in the Step 6 manifest.")
        
            graph_columns = [
                "PairKey",
                "StudyId",
                "Laterality",
                "CCImageKey",
                "MLOImageKey",
                "Target",
            ]
            graph_merge = graph_pairs[graph_columns].rename(columns={"Target": "GraphTarget"})
            pairs = pairs.merge(
                graph_merge,
                on=["StudyId", "Laterality"],
                how="inner",
                validate="one_to_one",
            )
            if len(pairs) != 3728:
                raise RuntimeError(f"Expected 3,728 breast pairs; found {len(pairs):,}.")
            if not np.array_equal(pairs["Target"].to_numpy(), pairs["GraphTarget"].to_numpy()):
                raise RuntimeError("Target mismatch between Step 3 and Step 6 manifests.")
        
            splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
            pairs["Fold"] = 0
            for fold, (_, held_indices) in enumerate(
                splitter.split(pairs, pairs["Target"], groups=pairs["StudyId"]), start=1
            ):
                pairs.loc[pairs.index[held_indices], "Fold"] = fold
            if pairs.groupby("StudyId")["Fold"].nunique().max() != 1:
                raise RuntimeError("StudyId leakage was found during fold construction.")
        
            pairs["CCPath"] = pairs["CC_ImagePath"].map(
                lambda value: str(resolve_image_path(data_root, value))
            )
            pairs["MLOPath"] = pairs["MLO_ImagePath"].map(
                lambda value: str(resolve_image_path(data_root, value))
            )
            missing = [
                path
                for path in [*pairs["CCPath"].tolist(), *pairs["MLOPath"].tolist()]
                if not Path(path).is_file()
            ]
            if missing:
                raise RuntimeError(f"Missing {len(missing):,} source images; first: {missing[0]}")
        
            ordered = [
                "PairKey",
                "StudyId",
                "Laterality",
                "Target",
                "Fold",
                "CCImageKey",
                "MLOImageKey",
                "CCPath",
                "MLOPath",
                "BreastBirads",
                "DensityName",
            ]
            manifest = pairs[ordered].sort_values(["Fold", "StudyId", "Laterality"])
            output_root.mkdir(parents=True, exist_ok=True)
            manifest.to_csv(output_root / "fold_assignments.csv", index=False)
            return manifest.reset_index(drop=True)
        
        
        def fold_summary(manifest: pd.DataFrame) -> pd.DataFrame:
            return (
                manifest.groupby("Fold", as_index=False)
                .agg(
                    Studies=("StudyId", "nunique"),
                    BreastPairs=("PairKey", "size"),
                    Positives=("Target", "sum"),
                )
                .assign(Negatives=lambda frame: frame.BreastPairs - frame.Positives)
            )
        
        
        def split_for_run(manifest: pd.DataFrame, run: int) -> tuple[pd.DataFrame, dict[str, Any]]:
            roles = FOLD_ROLES[run]
            if roles["validation"] != roles["test"]:
                raise RuntimeError("This Step 11 design requires validation and test to be the same fold.")
            frame = manifest.copy()
            frame["Role"] = ""
            frame.loc[frame.Fold.isin(roles["training"]), "Role"] = "Training"
            frame.loc[frame.Fold.eq(roles["validation"]), "Role"] = "ValidationTest"
            if (frame.Role == "").any():
                raise RuntimeError(f"Run {run} has unassigned records.")
            training_studies = set(
                frame.loc[frame.Role.eq("Training"), "StudyId"].astype(str)
            )
            evaluation_studies = set(
                frame.loc[frame.Role.eq("ValidationTest"), "StudyId"].astype(str)
            )
            overlaps = {
                "train_validation_test": len(training_studies & evaluation_studies),
                "validation_test_same_subset": True,
            }
            if overlaps["train_validation_test"]:
                raise RuntimeError(f"StudyId leakage in run {run}: {overlaps}")
            checks = {
                "run": run,
                "training_folds": roles["training"],
                "validation_fold": roles["validation"],
                "test_fold": roles["test"],
                "validation_and_test_are_same_subset": True,
                "independent_test_set_present": False,
                "overlaps": overlaps,
                "counts": {
                    role.lower(): {
                        "studies": int(frame.loc[frame.Role.eq(role), "StudyId"].nunique()),
                        "pairs": int(frame.Role.eq(role).sum()),
                        "positives": int(frame.loc[frame.Role.eq(role), "Target"].sum()),
                    }
                    for role in ("Training", "ValidationTest")
                },
            }
            return frame, checks
        
        
        def threshold_maximum_f2(targets: np.ndarray, scores: np.ndarray) -> float:
            precision, recall, thresholds = precision_recall_curve(targets, scores)
            if thresholds.size == 0:
                return 0.5
            values = 5.0 * precision[:-1] * recall[:-1] / (
                4.0 * precision[:-1] + recall[:-1] + 1e-12
            )
            maximum = np.nanmax(values)
            candidates = np.flatnonzero(np.isclose(values, maximum, rtol=0.0, atol=1e-12))
            # Clinical tie-break: prefer the threshold with greater sensitivity.
            best = int(candidates[np.argmax(recall[:-1][candidates])])
            return float(thresholds[best])
        
        
        def metrics(targets: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
            targets = np.asarray(targets, dtype=np.int64)
            scores = np.asarray(scores, dtype=float)
            predictions = (scores >= threshold).astype(np.int64)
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
                "roc_auc": float(roc_auc_score(targets, scores)),
                "pr_auc": float(average_precision_score(targets, scores)),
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
        
        
        @dataclass
        class EmpiricalPercentileReference:
            sorted_scores: np.ndarray
        
            @classmethod
            def fit(cls, scores: Iterable[float]) -> "EmpiricalPercentileReference":
                values = np.sort(np.asarray(list(scores), dtype=np.float64))
                if values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all():
                    raise ValueError("Percentile reference requires finite one-dimensional scores.")
                return cls(values)
        
            def transform(self, scores: Iterable[float]) -> np.ndarray:
                values = np.asarray(list(scores), dtype=np.float64)
                lower = np.searchsorted(self.sorted_scores, values, side="left")
                upper = np.searchsorted(self.sorted_scores, values, side="right")
                # Average tied empirical ranks, matching pandas rank(method='average', pct=True).
                ranks = ((lower + 1.0) + upper) / (2.0 * len(self.sorted_scores))
                return np.clip(ranks, 0.5 / len(self.sorted_scores), 1.0)
        
        
        class FoldGraphDataset:
            """Thin proxy around the established graph dataset, filtered by StudyId."""
        
            def __init__(
                self,
                graph_pipeline,
                step6_dir: Path,
                study_ids: Iterable[str],
                augmented_feature_path: Path | None = None,
                positive_variants: Iterable[str] | None = None,
            ) -> None:
                source = graph_pipeline.VariantMammographyGraphPairDataset(
                    step6_dir,
                    folds=[1, 2, 3, 4, 5],
                    augmented_feature_path=augmented_feature_path,
                    positive_variants=positive_variants,
                )
                allowed = set(map(str, study_ids))
                source.pairs = source.pairs[source.pairs.StudyId.astype(str).isin(allowed)].reset_index(
                    drop=True
                )
                self.source = source
                self.pairs = source.pairs
        
            def __len__(self) -> int:
                return len(self.source)
        
            def __getitem__(self, index: int):
                return self.source[index]
        
            def close(self) -> None:
                self.source.close()
        
        
        @torch.inference_mode()
        def evaluate_graph(model, loader, device: torch.device, positive_weight: float, description: str):
            model.eval()
            targets_all: list[np.ndarray] = []
            scores_all: list[np.ndarray] = []
            pair_keys: list[str] = []
            loss_sum = 0.0
            count_sum = 0
            progress = tqdm(loader, desc=description, leave=False, dynamic_ncols=True)
            for batch in progress:
                cc, mlo, targets = (
                    batch["cc"].to(device, non_blocking=True),
                    batch["mlo"].to(device, non_blocking=True),
                    batch["y"].to(device, non_blocking=True).float(),
                )
                logits = model(cc, mlo)
                loss = F.binary_cross_entropy_with_logits(
                    logits,
                    targets,
                    pos_weight=torch.tensor(positive_weight, device=device),
                )
                probabilities = torch.sigmoid(logits)
                count = int(targets.numel())
                loss_sum += float(loss.item()) * count
                count_sum += count
                targets_all.append(targets.cpu().numpy().astype(np.int64))
                scores_all.append(probabilities.cpu().numpy())
                pair_keys.extend(map(str, batch["pair_key"]))
                progress.set_postfix(loss=f"{loss_sum / count_sum:.4f}")
            targets = np.concatenate(targets_all)
            scores = np.concatenate(scores_all)
            return {
                "loss": loss_sum / count_sum,
                "targets": targets,
                "scores": scores,
                "pair_keys": pair_keys,
                "pr_auc": float(average_precision_score(targets, scores)),
                "roc_auc": float(roc_auc_score(targets, scores)),
            }
        
        
        def graph_args(args: argparse.Namespace) -> argparse.Namespace:
            return argparse.Namespace(
                hidden_dimension=256,
                graph_layers=3,
                fusion_dimension=256,
                dropout=0.30,
                graphgps_hidden_dimension=160,
                graphgps_heads=4,
                graphormer_hidden_dimension=144,
                graphormer_heads=4,
                graphormer_maximum_spatial_distance=16,
                graphormer_structural_cache=None,
            )
        
        
        def train_gatv2(
            args: argparse.Namespace,
            graph_pipeline,
            split: pd.DataFrame,
            run_dir: Path,
        ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
            component_dir = run_dir / "gatv2_augmented_l2"
            component_dir.mkdir(parents=True, exist_ok=True)
            finished_path = component_dir / "complete_metrics.json"
            val_path = component_dir / "validation_predictions.csv"
            test_path = component_dir / "test_predictions.csv"
            if finished_path.exists() and val_path.exists() and test_path.exists():
                print("GATv2 component already complete; reusing it.", flush=True)
                return (
                    pd.read_csv(val_path, dtype={"StudyId": str}),
                    pd.read_csv(test_path, dtype={"StudyId": str}),
                    json.loads(finished_path.read_text(encoding="utf-8")),
                )
        
            set_seed(args.seed)
            device = torch.device(
                args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
            )
            step6_dir = args.data_root / "results" / "step6_graph_construction"
            variant_path = (
                args.data_root
                / "results"
                / "step8_two_way_holdout"
                / "checkpoints"
                / "variant_features.h5"
            )
            train_ids = split.loc[split.Role.eq("Training"), "StudyId"].unique()
            val_ids = split.loc[split.Role.eq("ValidationTest"), "StudyId"].unique()
            test_ids = val_ids
            train_dataset = FoldGraphDataset(
                graph_pipeline,
                step6_dir,
                train_ids,
                augmented_feature_path=variant_path,
                positive_variants=list(POSITIVE_VARIANTS),
            )
            val_dataset = FoldGraphDataset(graph_pipeline, step6_dir, val_ids)
            test_dataset = FoldGraphDataset(graph_pipeline, step6_dir, test_ids)
            train_targets = train_dataset.pairs.Target.to_numpy(dtype=np.int64)
            positive_weight = float((len(train_targets) - train_targets.sum()) / train_targets.sum())
            train_loader = graph_pipeline.make_loader(train_dataset, args.gnn_batch_size, True, device)
            val_loader = graph_pipeline.make_loader(val_dataset, args.gnn_batch_size, False, device)
            test_loader = graph_pipeline.make_loader(test_dataset, args.gnn_batch_size, False, device)
            model = graph_pipeline.build_step8_graph_model(graph_args(args), "gatv2").to(device)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=args.gatv2_learning_rate, weight_decay=args.weight_decay
            )
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", factor=0.5, patience=5, min_lr=1e-6
            )
            best_path = component_dir / "best_model.pt"
            last_path = component_dir / "last_checkpoint.pt"
            history_path = component_dir / "training_history.csv"
            best_pr_auc = -math.inf
            best_epoch = 0
            without_improvement = 0
            first_epoch = 1
            history: list[dict[str, Any]] = []
            signature = {
                "seed": args.seed,
                "architecture": "GATv2",
                "augmentation": list(POSITIVE_VARIANTS),
                "weight_decay": args.weight_decay,
                "learning_rate": args.gatv2_learning_rate,
                "training_studies_sha256": hashlib.sha256(
                    "\n".join(sorted(map(str, train_ids))).encode()
                ).hexdigest(),
            }
            if not args.no_resume and last_path.exists():
                checkpoint = torch.load(last_path, map_location=device, weights_only=False)
                if checkpoint.get("signature") != signature:
                    raise RuntimeError("GATv2 resume checkpoint configuration mismatch.")
                model.load_state_dict(checkpoint["model_state"])
                optimizer.load_state_dict(checkpoint["optimizer_state"])
                scheduler.load_state_dict(checkpoint["scheduler_state"])
                first_epoch = int(checkpoint["epoch"]) + 1
                best_pr_auc = float(checkpoint["best_pr_auc"])
                best_epoch = int(checkpoint["best_epoch"])
                without_improvement = int(checkpoint["without_improvement"])
                if history_path.exists():
                    history = pd.read_csv(history_path).to_dict("records")
                print(f"Resuming GATv2 at epoch {first_epoch}.", flush=True)
        
            started = time.perf_counter()
            for epoch in range(first_epoch, args.gatv2_max_epochs + 1):
                model.train()
                loss_sum = 0.0
                sample_count = 0
                positive_seen = 0
                progress = tqdm(
                    train_loader,
                    desc=f"GATv2 epoch {epoch}/{args.gatv2_max_epochs}",
                    leave=True,
                    dynamic_ncols=True,
                )
                for batch in progress:
                    cc, mlo, targets = (
                        batch["cc"].to(device, non_blocking=True),
                        batch["mlo"].to(device, non_blocking=True),
                        batch["y"].to(device, non_blocking=True).float(),
                    )
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(cc, mlo)
                    loss = F.binary_cross_entropy_with_logits(
                        logits,
                        targets,
                        pos_weight=torch.tensor(positive_weight, device=device),
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    optimizer.step()
                    count = int(targets.numel())
                    loss_sum += float(loss.item()) * count
                    sample_count += count
                    positive_seen += int(targets.sum().item())
                    progress.set_postfix(
                        loss=f"{loss_sum / sample_count:.4f}", positives=positive_seen
                    )
                validation = evaluate_graph(
                    model, val_loader, device, positive_weight, f"GATv2 validation {epoch}"
                )
                scheduler.step(validation["pr_auc"])
                row = {
                    "epoch": epoch,
                    "train_loss": loss_sum / sample_count,
                    "validation_loss": validation["loss"],
                    "validation_roc_auc": validation["roc_auc"],
                    "validation_pr_auc": validation["pr_auc"],
                    "learning_rate": optimizer.param_groups[0]["lr"],
                }
                history.append(row)
                improved = validation["pr_auc"] > best_pr_auc + args.minimum_delta
                if improved:
                    best_pr_auc = validation["pr_auc"]
                    best_epoch = epoch
                    without_improvement = 0
                    torch.save(
                        {"model_state": model.state_dict(), "epoch": epoch, "signature": signature},
                        best_path,
                    )
                else:
                    without_improvement += 1
                pd.DataFrame(history).to_csv(history_path, index=False)
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "scheduler_state": scheduler.state_dict(),
                        "epoch": epoch,
                        "best_pr_auc": best_pr_auc,
                        "best_epoch": best_epoch,
                        "without_improvement": without_improvement,
                        "signature": signature,
                    },
                    last_path,
                )
                print(
                    f"GATv2 epoch {epoch:03d} | val PR-AUC={validation['pr_auc']:.5f} | "
                    f"best={best_pr_auc:.5f} (epoch {best_epoch}) | "
                    f"early-stop={without_improvement}/{args.gatv2_patience}",
                    flush=True,
                )
                if without_improvement >= args.gatv2_patience:
                    print(f"GATv2 early stopping at epoch {epoch}.", flush=True)
                    break
        
            if not best_path.exists():
                raise RuntimeError("No GATv2 best checkpoint was created.")
            best = torch.load(best_path, map_location=device, weights_only=False)
            model.load_state_dict(best["model_state"])
            validation = evaluate_graph(model, val_loader, device, positive_weight, "GATv2 final validation")
            testing = evaluate_graph(model, test_loader, device, positive_weight, "GATv2 test once")
        
            metadata = split[["PairKey", "StudyId", "Laterality", "Target", "Fold", "Role"]]
            val_frame = pd.DataFrame(
                {"PairKey": validation["pair_keys"], "Target": validation["targets"], "GATv2Score": validation["scores"]}
            ).merge(metadata, on=["PairKey", "Target"], how="left", validate="one_to_one")
            test_frame = pd.DataFrame(
                {"PairKey": testing["pair_keys"], "Target": testing["targets"], "GATv2Score": testing["scores"]}
            ).merge(metadata, on=["PairKey", "Target"], how="left", validate="one_to_one")
            val_frame.to_csv(val_path, index=False)
            test_frame.to_csv(test_path, index=False)
            result = {
                "architecture": "paired_dual_view_GATv2",
                "augmentation": "positive-only rotations -5/+5 degrees and zoom 0.97/1.03",
                "loss": "weighted BCE",
                "l1": 0.0,
                "l2_weight_decay": args.weight_decay,
                "positive_weight": positive_weight,
                "best_epoch": int(best["epoch"]),
                "stopping_epoch": int(history[-1]["epoch"]),
                "validation_pr_auc": validation["pr_auc"],
                "validation_roc_auc": validation["roc_auc"],
                "test_pr_auc": testing["pr_auc"],
                "test_roc_auc": testing["roc_auc"],
                "elapsed_minutes_this_invocation": (time.perf_counter() - started) / 60.0,
                "signature": signature,
            }
            atomic_json(finished_path, result)
            train_dataset.close()
            val_dataset.close()
            test_dataset.close()
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            return val_frame, test_frame, result
        
        
        def efficientnet_args(args: argparse.Namespace) -> argparse.Namespace:
            return argparse.Namespace(
                data_root=str(args.data_root),
                output_dir=None,
                experiment="without_augmentation",
                device=args.device,
                seed=args.seed,
                image_size=384,
                batch_size=args.efficientnet_batch_size,
                num_workers=args.num_workers,
                head_epochs=5,
                finetune_epochs=50,
                patience=10,
                minimum_delta=args.minimum_delta,
                scheduler_patience=4,
                head_learning_rate=1e-3,
                finetune_head_learning_rate=1e-4,
                backbone_learning_rate=1e-5,
                weight_decay=args.weight_decay,
                l1_lambda=0.0,
                l1_scope="fusion_head",
                gradient_clip=5.0,
                fusion_dimension=512,
                dropout=0.30,
                temperature_check_batches=50,
                gpu_temperature_warning=88,
                disable_amp=False,
                allow_weight_download=args.allow_weight_download,
                random_initialization=False,
                no_resume=args.no_resume,
            )
        
        
        def efficientnet_split_frame(split: pd.DataFrame) -> pd.DataFrame:
            frame = split.copy()
            frame["TwoWayRole"] = frame.Role.map(
                {"Training": "Training", "ValidationTest": "ValidationTest"}
            )
            return frame
        
        
        def train_efficientnet(
            args: argparse.Namespace,
            efficientnet_pipeline,
            split: pd.DataFrame,
            run_dir: Path,
        ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
            output_root = run_dir / "efficientnetv2s_no_augmentation_l2"
            candidate_dir = output_root / "without_augmentation"
            finished_path = output_root / "step11_complete_metrics.json"
            val_path = output_root / "validation_predictions_step11.csv"
            test_path = output_root / "test_predictions_step11.csv"
            if finished_path.exists() and val_path.exists() and test_path.exists():
                print("EfficientNetV2-S component already complete; reusing it.", flush=True)
                return (
                    pd.read_csv(val_path, dtype={"StudyId": str}),
                    pd.read_csv(test_path, dtype={"StudyId": str}),
                    json.loads(finished_path.read_text(encoding="utf-8")),
                )
        
            local_args = efficientnet_args(args)
            pairs = efficientnet_split_frame(split)
            validation = pairs[pairs.Role.eq("ValidationTest")]
            training = pairs[pairs.Role.eq("Training")]
            checks = {
                "design": "Step 11 run-specific four-train/one-shared-validation-test",
                "training_pairs": int(len(training)),
                "training_positives": int(training.Target.sum()),
                "evaluation_pairs": int(len(validation)),
                "evaluation_positives": int(validation.Target.sum()),
                "study_overlap": 0,
                "validation_and_test_are_same_subset": True,
                "independent_test_set_present": False,
            }
            candidate = efficientnet_pipeline.CANDIDATES["without_augmentation"]
            result = efficientnet_pipeline.train_candidate(
                local_args, pairs, checks, output_root, candidate
            )
            historical_val = pd.read_csv(candidate_dir / "predictions.csv", dtype={"StudyId": str})
            val_frame = historical_val.rename(columns={"Probability": "EfficientNetScore"})[
                ["PairKey", "StudyId", "Laterality", "Target", "EfficientNetScore"]
            ]
            val_frame = val_frame.merge(
                split[["PairKey", "Fold", "Role"]], on="PairKey", how="left", validate="one_to_one"
            )
        
            # The supervisor-approved protocol uses the same held-out fold for
            # validation and evaluation, so reuse the identical predictions.
            test_frame = val_frame.copy()
            val_frame.to_csv(val_path, index=False)
            test_frame.to_csv(test_path, index=False)
            complete = {
                "architecture": "dual_view_EfficientNetV2-S",
                "augmentation": "none",
                "loss": "weighted BCE",
                "l1": 0.0,
                "l2_weight_decay": args.weight_decay,
                "best_epoch": result["best_epoch"],
                "stopping_epoch": result["stopping_epoch"],
                "validation_pr_auc": result["evaluation_maximum_f2"]["pr_auc"],
                "validation_roc_auc": result["evaluation_maximum_f2"]["roc_auc"],
                "test_pr_auc": result["evaluation_maximum_f2"]["pr_auc"],
                "test_roc_auc": result["evaluation_maximum_f2"]["roc_auc"],
                "validation_and_test_are_same_subset": True,
            }
            atomic_json(finished_path, complete)
            return val_frame, test_frame, complete
        
        
        def component_and_fusion_results(
            validation: pd.DataFrame,
            testing: pd.DataFrame,
        ) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
            for frame, name in ((validation, "validation"), (testing, "test")):
                if frame.duplicated("PairKey").any() or frame[["GATv2Score", "EfficientNetScore"]].isna().any().any():
                    raise RuntimeError(f"Invalid aligned {name} predictions.")
            gat_reference = EmpiricalPercentileReference.fit(validation.GATv2Score)
            eff_reference = EmpiricalPercentileReference.fit(validation.EfficientNetScore)
            validation = validation.copy()
            testing = testing.copy()
            validation["GATv2Rank"] = gat_reference.transform(validation.GATv2Score)
            validation["EfficientNetRank"] = eff_reference.transform(validation.EfficientNetScore)
            testing["GATv2Rank"] = gat_reference.transform(testing.GATv2Score)
            testing["EfficientNetRank"] = eff_reference.transform(testing.EfficientNetScore)
            validation["FusionScore"] = (
                FUSION_ALPHA * validation.GATv2Rank
                + (1.0 - FUSION_ALPHA) * validation.EfficientNetRank
            )
            testing["FusionScore"] = (
                FUSION_ALPHA * testing.GATv2Rank
                + (1.0 - FUSION_ALPHA) * testing.EfficientNetRank
            )
        
            report: dict[str, Any] = {
                "fusion": {
                    "alpha_gatv2": FUSION_ALPHA,
                    "alpha_efficientnet": 1.0 - FUSION_ALPHA,
                    "score_normalization": "empirical percentile references fitted on validation only",
                },
                "models": {},
            }
            score_columns = {
                "gatv2": "GATv2Score",
                "efficientnetv2s": "EfficientNetScore",
                "fusion": "FusionScore",
            }
            for name, column in score_columns.items():
                selected_threshold = threshold_maximum_f2(
                    validation.Target.to_numpy(), validation[column].to_numpy()
                )
                report["models"][name] = {
                    "threshold_selected_on_validation": selected_threshold,
                    "validation": metrics(
                        validation.Target.to_numpy(), validation[column].to_numpy(), selected_threshold
                    ),
                    "test": metrics(
                        testing.Target.to_numpy(), testing[column].to_numpy(), selected_threshold
                    ),
                }
                validation[f"{name}_Prediction"] = (validation[column] >= selected_threshold).astype(int)
                testing[f"{name}_Prediction"] = (testing[column] >= selected_threshold).astype(int)
            report["fusion"]["gatv2_validation_reference"] = {
                "n": len(gat_reference.sorted_scores),
                "minimum": float(gat_reference.sorted_scores[0]),
                "maximum": float(gat_reference.sorted_scores[-1]),
            }
            report["fusion"]["efficientnet_validation_reference"] = {
                "n": len(eff_reference.sorted_scores),
                "minimum": float(eff_reference.sorted_scores[0]),
                "maximum": float(eff_reference.sorted_scores[-1]),
            }
            return report, validation, testing
        
        
        def run_one_fold(
            args: argparse.Namespace,
            graph_pipeline,
            efficientnet_pipeline,
            manifest: pd.DataFrame,
            run: int,
            output_root: Path,
        ) -> dict[str, Any]:
            run_dir = output_root / f"run_{run}"
            run_dir.mkdir(parents=True, exist_ok=True)
            final_path = run_dir / "run_metrics.json"
            if final_path.exists():
                print(f"Run {run} already complete; reusing it.", flush=True)
                return json.loads(final_path.read_text(encoding="utf-8"))
            split, checks = split_for_run(manifest, run)
            split.to_csv(run_dir / "split_manifest.csv", index=False)
            atomic_json(run_dir / "split_checks.json", checks)
            print(
                f"Run {run}: train folds {checks['training_folds']} | "
                f"shared validation/test fold {checks['validation_fold']}",
                flush=True,
            )
        
            print(f"\n[Run {run}/5 | component 1/3] GATv2 + positive-only augmentation", flush=True)
            gat_val, gat_test, gat_result = train_gatv2(
                args, graph_pipeline, split, run_dir
            )
            print(f"\n[Run {run}/5 | component 2/3] EfficientNetV2-S without augmentation", flush=True)
            eff_val, eff_test, eff_result = train_efficientnet(
                args, efficientnet_pipeline, split, run_dir
            )
        
            print(f"\n[Run {run}/5 | component 3/3] validation-fitted 50/50 ensemble", flush=True)
            key_columns = ["PairKey", "StudyId", "Laterality", "Target", "Fold", "Role"]
            validation = gat_val[key_columns + ["GATv2Score"]].merge(
                eff_val[["PairKey", "EfficientNetScore"]], on="PairKey", validate="one_to_one"
            )
            testing = gat_test[key_columns + ["GATv2Score"]].merge(
                eff_test[["PairKey", "EfficientNetScore"]], on="PairKey", validate="one_to_one"
            )
            report, validation, testing = component_and_fusion_results(validation, testing)
            validation.to_csv(run_dir / "validation_predictions.csv", index=False)
            testing.to_csv(run_dir / "test_predictions.csv", index=False)
            report.update(
                {
                    "run": run,
                    "split": checks,
                    "gatv2_training": gat_result,
                    "efficientnet_training": eff_result,
                    "validation_and_test_are_same_subset": True,
                    "independent_test_set_present": False,
                }
            )
            atomic_json(final_path, report)
            fusion = report["models"]["fusion"]["test"]
            print(
                f"Run {run} complete | fusion internal PR-AUC={fusion['pr_auc']:.4f} | "
                f"ROC-AUC={fusion['roc_auc']:.4f} | sensitivity={fusion['sensitivity']:.2%} | "
                f"specificity={fusion['specificity']:.2%}",
                flush=True,
            )
            return report
        
        
        def aggregate_completed(output_root: Path) -> None:
            reports: list[dict[str, Any]] = []
            prediction_frames: list[pd.DataFrame] = []
            for run in range(1, 6):
                metrics_path = output_root / f"run_{run}" / "run_metrics.json"
                predictions_path = output_root / f"run_{run}" / "test_predictions.csv"
                if metrics_path.exists() and predictions_path.exists():
                    reports.append(json.loads(metrics_path.read_text(encoding="utf-8")))
                    frame = pd.read_csv(predictions_path, dtype={"StudyId": str})
                    frame["Run"] = run
                    prediction_frames.append(frame)
            if not reports:
                return
            rows: list[dict[str, Any]] = []
            for report in reports:
                for model, values in report["models"].items():
                    row = {"Run": report["run"], "Model": model}
                    row.update(values["test"])
                    rows.append(row)
            per_run = pd.DataFrame(rows)
            per_run.to_csv(output_root / "per_run_test_metrics.csv", index=False)
            numeric = [
                "roc_auc", "pr_auc", "accuracy", "balanced_accuracy", "sensitivity",
                "specificity", "precision", "f1", "f2", "mcc", "tp", "fn", "tn", "fp",
            ]
            mean_std_rows = []
            for model, frame in per_run.groupby("Model"):
                row: dict[str, Any] = {"Model": model, "CompletedRuns": len(frame)}
                for column in numeric:
                    row[f"{column}_mean"] = float(frame[column].mean())
                    row[f"{column}_sd"] = float(frame[column].std(ddof=1)) if len(frame) > 1 else float("nan")
                mean_std_rows.append(row)
            pd.DataFrame(mean_std_rows).to_csv(output_root / "five_run_mean_std.csv", index=False)
            pooled = pd.concat(prediction_frames, ignore_index=True)
            if pooled.duplicated("PairKey").any():
                raise RuntimeError("A breast pair appears in more than one completed test fold.")
            pooled.to_csv(output_root / "pooled_out_of_fold_predictions.csv", index=False)
            atomic_json(
                output_root / "completion_status.json",
                {
                    "completed_runs": sorted(int(report["run"]) for report in reports),
                    "all_five_complete": len(reports) == 5,
                    "pooled_test_pairs": len(pooled),
                    "pooled_unique_studies": int(pooled.StudyId.nunique()),
                    "pooled_positives": int(pooled.Target.sum()),
                },
            )
        
        
        def augmentation_cache_status(data_root: Path, manifest: pd.DataFrame) -> dict[str, Any]:
            path = (
                data_root / "results" / "step8_two_way_holdout" / "checkpoints" / "variant_features.h5"
            )
            positive = manifest[manifest.Target.eq(1)]
            keys = sorted(set(positive.CCImageKey.astype(str)) | set(positive.MLOImageKey.astype(str)))
            missing: list[str] = []
            if not path.is_file():
                missing = [f"{variant}/{key}" for variant in POSITIVE_VARIANTS for key in keys]
            else:
                with h5py.File(path, "r") as h5:
                    for variant in POSITIVE_VARIANTS:
                        for key in keys:
                            if f"variants/{variant}/images/{key}/features" not in h5:
                                missing.append(f"{variant}/{key}")
            return {
                "path": str(path),
                "positive_pairs": int(len(positive)),
                "positive_images": len(keys),
                "expected_variant_image_jobs": len(keys) * len(POSITIVE_VARIANTS),
                "missing_variant_image_jobs": len(missing),
                "first_missing": missing[:5],
            }
        
        
        def ensure_augmentation_cache(args: argparse.Namespace, graph_pipeline, manifest: pd.DataFrame) -> None:
            status = augmentation_cache_status(args.data_root, manifest)
            if status["missing_variant_image_jobs"] == 0:
                print("GATv2 positive-only augmentation cache is complete; reusing it.", flush=True)
                return
            print(
                f"Completing {status['missing_variant_image_jobs']} missing augmented graph-feature jobs...",
                flush=True,
            )
            positive = manifest[manifest.Target.eq(1)]
            keys = set(positive.CCImageKey.astype(str)) | set(positive.MLOImageKey.astype(str))
            feature_args = argparse.Namespace(
                data_root=str(args.data_root),
                step5_output=None,
                device=args.device,
                batch_size=args.patch_batch_size,
            )
            graph_pipeline.generate_step8_variant_features(
                keys,
                POSITIVE_VARIANTS,
                Path(status["path"]),
                feature_args,
                stage_label="Step 11 complete positive augmentation cache",
            )
        
        
        def preflight(args: argparse.Namespace, graph_pipeline, efficientnet_pipeline, manifest: pd.DataFrame, output_root: Path) -> dict[str, Any]:
            required = [
                args.data_root / "Mammo_tr.csv",
                args.data_root / "results" / "step5_feature_extraction" / "features.h5",
                args.data_root / "results" / "step6_graph_construction" / "graph_edges.h5",
            ]
            missing = [str(path) for path in required if not path.is_file()]
            cache = augmentation_cache_status(args.data_root, manifest)
            weight_error = None
            try:
                _, weight_path = efficientnet_pipeline.get_weight_configuration(
                    allow_download=False, random_initialization=False
                )
            except Exception as error:  # reported without changing state
                weight_path = None
                weight_error = str(error)
            summary = fold_summary(manifest)
            checks = {
                "passed": not missing and weight_error is None,
                "data_root": str(args.data_root),
                "cuda_available": bool(torch.cuda.is_available()),
                "requested_device": args.device,
                "required_files_missing": missing,
                "efficientnet_weight_cache": None if weight_path is None else str(weight_path),
                "efficientnet_weight_error": weight_error,
                "folds": summary.to_dict("records"),
                "study_ids_in_multiple_folds": int(
                    (manifest.groupby("StudyId").Fold.nunique() > 1).sum()
                ),
                "duplicate_breast_pairs": int(manifest.duplicated(["StudyId", "Laterality"]).sum()),
                "augmentation_cache": cache,
                "training_started": False,
            }
            atomic_json(output_root / "preflight.json", checks)
            summary.to_csv(output_root / "fold_distribution.csv", index=False)
            lines = [
                "STEP 11 FOUR-TRAIN/ONE-SHARED-FOLD ENSEMBLE PREFLIGHT",
                "=" * 54,
                f"Passed: {'YES' if checks['passed'] else 'NO'}",
                f"Dataset: {args.data_root}",
                f"Pairs: {len(manifest):,}",
                f"Studies: {manifest.StudyId.nunique():,}",
                f"Positives: {manifest.Target.sum():,}",
                f"StudyIds in multiple folds: {checks['study_ids_in_multiple_folds']}",
                f"Missing augmented feature jobs: {cache['missing_variant_image_jobs']}",
                f"CUDA available: {'YES' if torch.cuda.is_available() else 'NO'}",
                "Training performed: NO",
                "",
                summary.to_string(index=False),
            ]
            (output_root / "preflight_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            print("\n".join(lines), flush=True)
            if not checks["passed"]:
                raise RuntimeError("Step 11 preflight failed; inspect preflight.json.")
            return checks
        
        
        def parse_args() -> argparse.Namespace:
            parser = argparse.ArgumentParser(
                description="Five-fold four-train/one-shared-validation-test evaluation of the final Mammo-tr ensemble."
            )
            parser.add_argument("--data-root", default=str(Path(__file__).resolve().parent))
            parser.add_argument("--output-dir", default=None)
            parser.add_argument("--run", choices=("all", "1", "2", "3", "4", "5"), default="all")
            parser.add_argument("--preflight-only", action="store_true")
            parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
            parser.add_argument("--seed", type=int, default=SEED)
            parser.add_argument("--gnn-batch-size", type=int, default=8)
            parser.add_argument("--efficientnet-batch-size", type=int, default=2)
            parser.add_argument("--patch-batch-size", type=int, default=32)
            parser.add_argument("--num-workers", type=int, default=0)
            parser.add_argument("--gatv2-max-epochs", type=int, default=100)
            parser.add_argument("--gatv2-patience", type=int, default=15)
            parser.add_argument("--gatv2-learning-rate", type=float, default=1e-3)
            parser.add_argument("--weight-decay", type=float, default=1e-4)
            parser.add_argument("--minimum-delta", type=float, default=1e-4)
            parser.add_argument("--allow-weight-download", action="store_true")
            parser.add_argument("--no-resume", action="store_true")
            return parser.parse_args()
        
        
        def validate_args(args: argparse.Namespace) -> None:
            if args.seed != SEED:
                raise ValueError("The approved Step 11 fold seed is fixed at 42.")
            for name in ("gnn_batch_size", "efficientnet_batch_size", "patch_batch_size", "gatv2_max_epochs", "gatv2_patience"):
                if getattr(args, name) <= 0:
                    raise ValueError(f"--{name.replace('_', '-')} must be positive.")
            if args.weight_decay < 0 or args.gatv2_learning_rate <= 0:
                raise ValueError("Learning rate must be positive and weight decay non-negative.")
            if args.device == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("CUDA was requested but is not available.")
        
        
        def main() -> None:
            args = parse_args()
            args.data_root = Path(args.data_root).resolve()
            validate_args(args)
            output_root = (
                Path(args.output_dir).resolve()
                if args.output_dir
                else args.data_root / "results" / "step11_four_train_shared_validation_test"
            )
            output_root.mkdir(parents=True, exist_ok=True)
            graph_pipeline, efficientnet_pipeline = import_pipeline_modules(args.data_root)
            manifest = build_fold_manifest(args.data_root, output_root)
            checks = preflight(args, graph_pipeline, efficientnet_pipeline, manifest, output_root)
            config = {
                "step": 11,
                "design": "five runs with 4 training folds and 1 shared validation/test fold",
                "seed": SEED,
                "fold_roles": FOLD_ROLES,
                "gatv2": {
                    "augmentation": POSITIVE_VARIANTS,
                    "loss": "weighted BCE",
                    "l1": 0.0,
                    "l2_weight_decay": args.weight_decay,
                },
                "efficientnetv2s": {
                    "augmentation": False,
                    "loss": "weighted BCE",
                    "l1": 0.0,
                    "l2_weight_decay": args.weight_decay,
                },
                "fusion": {
                    "gatv2_weight": FUSION_ALPHA,
                    "efficientnet_weight": 1.0 - FUSION_ALPHA,
                    "normalization": "shared validation/test-fitted empirical percentile reference",
                    "threshold": "maximum F2 on the shared validation/test subset",
                },
                "validation_and_test_are_same_subset": True,
                "independent_test_set_present": False,
                "interpretation": "internal cross-validation; threshold-selected metrics are not independent test estimates",
                "external_validation_performed": False,
                "preflight": checks,
                "script_sha256": sha256_file(Path(__file__).resolve()),
            }
            atomic_json(output_root / "step11_config.json", config)
            if args.preflight_only:
                print(f"\nPreflight complete. Results: {output_root}", flush=True)
                return
        
            ensure_augmentation_cache(args, graph_pipeline, manifest)
            selected_runs = range(1, 6) if args.run == "all" else [int(args.run)]
            print("\n" + "=" * 78, flush=True)
            print("STEP 11 FIVE-FOLD FOUR-TRAIN/ONE-EVALUATION ENSEMBLE", flush=True)
            print("Progress is resumable; completed runs and epochs are reused.", flush=True)
            print("=" * 78, flush=True)
            for position, run in enumerate(selected_runs, start=1):
                print(
                    f"\n{'#' * 78}\nRUN {run}/5 (selected progress {position}/{len(selected_runs)})\n{'#' * 78}",
                    flush=True,
                )
                run_one_fold(
                    args, graph_pipeline, efficientnet_pipeline, manifest, run, output_root
                )
                aggregate_completed(output_root)
            aggregate_completed(output_root)
            print(f"\nStep 11 invocation complete. Results: {output_root}", flush=True)
        main()
    finally:
        __import__("sys").argv = previous_arguments


def _run_embedded_step121(embedded_arguments: list[str]) -> None:
    """Execute the embedded Step 12.1 implementation in an isolated scope."""
    previous_arguments = __import__("sys").argv[:]
    try:
        __import__("sys").argv = ["embedded_step12_1"] + list(embedded_arguments)
        """Step 12.1: exploratory calibration and fusion-weight diagnostic.
        
        No image is opened and no neural network is trained.  For each completed
        Step 11 run, calibrators, fusion weight, and classification threshold are fit
        using that run's validation fold only.  The frozen configuration is then
        applied once to the corresponding saved test predictions.  Because Step 11
        test results were already inspected before this diagnostic was designed, the
        outputs are exploratory and do not replace the prespecified Step 11 result.
        """
        
        
        import argparse
        import json
        import math
        from dataclasses import dataclass
        from pathlib import Path
        from typing import Any, Iterable
        
        import matplotlib
        
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        from scipy.optimize import minimize_scalar
        from scipy.special import expit, logit
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import (
            accuracy_score,
            average_precision_score,
            balanced_accuracy_score,
            brier_score_loss,
            confusion_matrix,
            f1_score,
            matthews_corrcoef,
            precision_recall_curve,
            roc_auc_score,
        )
        from tqdm.auto import tqdm
        
        
        SEED = 42
        ALPHAS = (0.0, 0.25, 0.50, 0.75, 1.0)
        METHODS = ("rank", "platt", "temperature")
        POLICIES = ("maximum_f1", "maximum_f2")
        EPSILON = 1e-6
        
        
        def atomic_json(path: Path, payload: dict[str, Any]) -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            temporary.replace(path)
        
        
        def metrics(targets: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
            targets = np.asarray(targets, dtype=np.int64)
            scores = np.asarray(scores, dtype=np.float64)
            predictions = (scores >= threshold).astype(np.int64)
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
                "roc_auc": float(roc_auc_score(targets, scores)),
                "pr_auc": float(average_precision_score(targets, scores)),
                "accuracy": float(accuracy_score(targets, predictions)),
                "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
                "sensitivity": float(sensitivity),
                "specificity": float(specificity),
                "precision": float(precision),
                "f1": float(f1_score(targets, predictions, zero_division=0)),
                "f2": float(f2),
                "mcc": float(matthews_corrcoef(targets, predictions)),
                "brier": float(brier_score_loss(targets, np.clip(scores, 0.0, 1.0))),
                "threshold": float(threshold),
                "tp": int(tp),
                "fn": int(fn),
                "tn": int(tn),
                "fp": int(fp),
            }
        
        
        def select_threshold(targets: np.ndarray, scores: np.ndarray, policy: str) -> float:
            precision, recall, thresholds = precision_recall_curve(targets, scores)
            if thresholds.size == 0:
                return 0.5
            if policy == "maximum_f1":
                values = 2.0 * precision[:-1] * recall[:-1] / (
                    precision[:-1] + recall[:-1] + 1e-12
                )
            elif policy == "maximum_f2":
                values = 5.0 * precision[:-1] * recall[:-1] / (
                    4.0 * precision[:-1] + recall[:-1] + 1e-12
                )
            else:
                raise ValueError(f"Unknown threshold policy: {policy}")
            maximum = float(np.nanmax(values))
            candidates = np.flatnonzero(np.isclose(values, maximum, atol=1e-12, rtol=0.0))
            # Stable clinical tie-break: sensitivity, then precision, then higher threshold.
            best = max(
                map(int, candidates),
                key=lambda index: (recall[index], precision[index], thresholds[index]),
            )
            return float(thresholds[best])
        
        
        @dataclass
        class EmpiricalRank:
            sorted_values: np.ndarray
        
            @classmethod
            def fit(cls, values: Iterable[float]) -> "EmpiricalRank":
                array = np.sort(np.asarray(list(values), dtype=np.float64))
                return cls(array)
        
            def transform(self, values: Iterable[float]) -> np.ndarray:
                array = np.asarray(list(values), dtype=np.float64)
                lower = np.searchsorted(self.sorted_values, array, side="left")
                upper = np.searchsorted(self.sorted_values, array, side="right")
                ranks = ((lower + 1.0) + upper) / (2.0 * len(self.sorted_values))
                return np.clip(ranks, 0.5 / len(self.sorted_values), 1.0)
        
        
        @dataclass
        class PlattCalibrator:
            coefficient: float
            intercept: float
        
            @classmethod
            def fit(cls, scores: np.ndarray, targets: np.ndarray) -> "PlattCalibrator":
                logits = logit(np.clip(scores, EPSILON, 1.0 - EPSILON)).reshape(-1, 1)
                model = LogisticRegression(
                    C=1.0,
                    solver="lbfgs",
                    max_iter=2000,
                    random_state=SEED,
                )
                model.fit(logits, targets)
                return cls(float(model.coef_[0, 0]), float(model.intercept_[0]))
        
            def transform(self, scores: np.ndarray) -> np.ndarray:
                logits = logit(np.clip(scores, EPSILON, 1.0 - EPSILON))
                return expit(self.coefficient * logits + self.intercept)
        
        
        @dataclass
        class TemperatureCalibrator:
            temperature: float
        
            @classmethod
            def fit(cls, scores: np.ndarray, targets: np.ndarray) -> "TemperatureCalibrator":
                logits = logit(np.clip(scores, EPSILON, 1.0 - EPSILON))
                targets = np.asarray(targets, dtype=np.float64)
        
                def objective(log_temperature: float) -> float:
                    temperature = math.exp(float(log_temperature))
                    probabilities = np.clip(expit(logits / temperature), EPSILON, 1.0 - EPSILON)
                    return float(
                        -np.mean(
                            targets * np.log(probabilities)
                            + (1.0 - targets) * np.log(1.0 - probabilities)
                        )
                    )
        
                result = minimize_scalar(objective, bounds=(-4.0, 4.0), method="bounded")
                if not result.success:
                    raise RuntimeError("Temperature calibration optimization failed.")
                return cls(float(math.exp(result.x)))
        
            def transform(self, scores: np.ndarray) -> np.ndarray:
                logits = logit(np.clip(scores, EPSILON, 1.0 - EPSILON))
                return expit(logits / self.temperature)
        
        
        def transformed_scores(
            method: str,
            validation: pd.DataFrame,
            testing: pd.DataFrame,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
            gat_validation = validation.GATv2Score.to_numpy(dtype=np.float64)
            eff_validation = validation.EfficientNetScore.to_numpy(dtype=np.float64)
            gat_test = testing.GATv2Score.to_numpy(dtype=np.float64)
            eff_test = testing.EfficientNetScore.to_numpy(dtype=np.float64)
            targets = validation.Target.to_numpy(dtype=np.int64)
            if method == "rank":
                gat = EmpiricalRank.fit(gat_validation)
                eff = EmpiricalRank.fit(eff_validation)
                return (
                    gat.transform(gat_validation),
                    gat.transform(gat_test),
                    eff.transform(eff_validation),
                    eff.transform(eff_test),
                    {"method": method, "fitted_on": "validation_only"},
                )
            if method == "platt":
                gat = PlattCalibrator.fit(gat_validation, targets)
                eff = PlattCalibrator.fit(eff_validation, targets)
                return (
                    gat.transform(gat_validation),
                    gat.transform(gat_test),
                    eff.transform(eff_validation),
                    eff.transform(eff_test),
                    {
                        "method": method,
                        "fitted_on": "validation_only",
                        "gatv2_coefficient": gat.coefficient,
                        "gatv2_intercept": gat.intercept,
                        "efficientnet_coefficient": eff.coefficient,
                        "efficientnet_intercept": eff.intercept,
                    },
                )
            if method == "temperature":
                gat = TemperatureCalibrator.fit(gat_validation, targets)
                eff = TemperatureCalibrator.fit(eff_validation, targets)
                return (
                    gat.transform(gat_validation),
                    gat.transform(gat_test),
                    eff.transform(eff_validation),
                    eff.transform(eff_test),
                    {
                        "method": method,
                        "fitted_on": "validation_only",
                        "gatv2_temperature": gat.temperature,
                        "efficientnet_temperature": eff.temperature,
                    },
                )
            raise ValueError(f"Unknown calibration method: {method}")
        
        
        def candidate_row(
            run: int,
            method: str,
            alpha: float,
            policy: str,
            targets: np.ndarray,
            scores: np.ndarray,
            threshold: float,
            parameters: dict[str, Any],
        ) -> dict[str, Any]:
            row: dict[str, Any] = {
                "Run": run,
                "Calibration": method,
                "GATv2Weight": alpha,
                "EfficientNetWeight": 1.0 - alpha,
                "ThresholdPolicy": policy,
            }
            row.update({f"Validation_{key}": value for key, value in metrics(targets, scores, threshold).items()})
            row["CalibrationParameters"] = json.dumps(parameters, sort_keys=True)
            return row
        
        
        def selection_key(row: dict[str, Any], policy: str) -> tuple[float, ...]:
            policy_metric = "Validation_f1" if policy == "maximum_f1" else "Validation_f2"
            method_preference = {"rank": 2.0, "platt": 1.0, "temperature": 0.0}
            return (
                float(row["Validation_pr_auc"]),
                float(row[policy_metric]),
                float(row["Validation_mcc"]),
                -abs(float(row["GATv2Weight"]) - 0.5),
                method_preference[str(row["Calibration"])],
            )
        
        
        def analyze_run(step11_root: Path, run: int, output_root: Path) -> tuple[list[dict], list[pd.DataFrame]]:
            run_root = step11_root / f"run_{run}"
            validation = pd.read_csv(run_root / "validation_predictions.csv", dtype={"StudyId": str})
            testing = pd.read_csv(run_root / "test_predictions.csv", dtype={"StudyId": str})
            expected = {"GATv2Score", "EfficientNetScore", "FusionScore", "Target", "PairKey"}
            if not expected.issubset(validation.columns) or not expected.issubset(testing.columns):
                raise RuntimeError(f"Run {run} predictions do not contain required columns.")
            if validation.duplicated("PairKey").any() or testing.duplicated("PairKey").any():
                raise RuntimeError(f"Duplicate PairKey in run {run} predictions.")
        
            transformed: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]] = {}
            for method in METHODS:
                transformed[method] = transformed_scores(method, validation, testing)
        
            candidates: list[dict[str, Any]] = []
            score_cache: dict[tuple[str, float], tuple[np.ndarray, np.ndarray]] = {}
            total = len(METHODS) * len(ALPHAS) * len(POLICIES)
            with tqdm(
                total=total,
                desc=f"Run {run}/5 calibration candidates",
                leave=True,
                dynamic_ncols=True,
            ) as progress:
                for method in METHODS:
                    gat_val, gat_test, eff_val, eff_test, parameters = transformed[method]
                    for alpha in ALPHAS:
                        validation_score = alpha * gat_val + (1.0 - alpha) * eff_val
                        test_score = alpha * gat_test + (1.0 - alpha) * eff_test
                        score_cache[(method, alpha)] = (validation_score, test_score)
                        for policy in POLICIES:
                            threshold = select_threshold(
                                validation.Target.to_numpy(dtype=np.int64), validation_score, policy
                            )
                            candidates.append(
                                candidate_row(
                                    run,
                                    method,
                                    alpha,
                                    policy,
                                    validation.Target.to_numpy(dtype=np.int64),
                                    validation_score,
                                    threshold,
                                    parameters,
                                )
                            )
                            progress.update(1)
        
            candidate_frame = pd.DataFrame(candidates)
            candidate_frame.to_csv(output_root / f"run_{run}_validation_candidates.csv", index=False)
            selected_results: list[dict[str, Any]] = []
            prediction_frames: list[pd.DataFrame] = []
            for policy in POLICIES:
                eligible = [row for row in candidates if row["ThresholdPolicy"] == policy]
                selected = max(eligible, key=lambda row: selection_key(row, policy))
                method = str(selected["Calibration"])
                alpha = float(selected["GATv2Weight"])
                _, test_score = score_cache[(method, alpha)]
                threshold = float(selected["Validation_threshold"])
                test_metrics = metrics(testing.Target.to_numpy(dtype=np.int64), test_score, threshold)
                result = dict(selected)
                result.update({f"Test_{key}": value for key, value in test_metrics.items()})
                result["SelectionUsedTestLabels"] = False
                selected_results.append(result)
                predictions = testing[
                    ["PairKey", "StudyId", "Laterality", "Target", "Fold", "Role"]
                ].copy()
                predictions["Run"] = run
                predictions["Policy"] = policy
                predictions["Calibration"] = method
                predictions["GATv2Weight"] = alpha
                predictions["Score"] = test_score
                predictions["Threshold"] = threshold
                predictions["Prediction"] = (test_score >= threshold).astype(int)
                prediction_frames.append(predictions)
            return selected_results, prediction_frames
        
        
        def baseline_rows(step11_root: Path) -> pd.DataFrame:
            rows = []
            for run in range(1, 6):
                payload = json.loads((step11_root / f"run_{run}" / "run_metrics.json").read_text())
                row = {"Run": run, "Method": "Step 11 fixed 50/50 rank fusion"}
                row.update(payload["models"]["fusion"]["test"])
                rows.append(row)
            return pd.DataFrame(rows)
        
        
        def mean_sd(frame: pd.DataFrame, prefix: str) -> dict[str, Any]:
            columns = [
                "roc_auc", "pr_auc", "accuracy", "balanced_accuracy", "sensitivity",
                "specificity", "precision", "f1", "f2", "mcc", "brier", "tp", "fn", "tn", "fp",
            ]
            row: dict[str, Any] = {"Method": prefix, "Runs": len(frame)}
            for column in columns:
                if column not in frame:
                    continue
                row[f"{column}_mean"] = float(frame[column].mean())
                row[f"{column}_sd"] = float(frame[column].std(ddof=1))
            return row
        
        
        def plot_results(
            output_root: Path,
            baseline: pd.DataFrame,
            selected: pd.DataFrame,
            predictions: pd.DataFrame,
        ) -> None:
            f2 = selected[selected.ThresholdPolicy.eq("maximum_f2")].copy()
            figure, axes = plt.subplots(2, 2, figsize=(15, 10))
            x = np.arange(1, 6)
            width = 0.36
            for axis, metric, title in (
                (axes[0, 0], "precision", "Test precision"),
                (axes[0, 1], "sensitivity", "Test sensitivity"),
                (axes[1, 0], "specificity", "Test specificity"),
            ):
                axis.bar(x - width / 2, baseline[metric], width, label="Step 11 fixed 50/50")
                axis.bar(x + width / 2, f2[f"Test_{metric}"], width, label="Diagnostic selected")
                axis.set_title(title)
                axis.set_xlabel("Outer run")
                axis.set_xticks(x)
                axis.set_ylim(max(0, min(baseline[metric].min(), f2[f"Test_{metric}"].min()) - 0.1), 1.02)
                axis.grid(axis="y", alpha=0.25)
        
            axis = axes[1, 1]
            baseline_pr = baseline.pr_auc.to_numpy()
            diagnostic_pr = f2.Test_pr_auc.to_numpy()
            axis.plot(x, baseline_pr, marker="o", label="Step 11 fixed 50/50")
            axis.plot(x, diagnostic_pr, marker="o", label="Diagnostic selected")
            axis.set_title("Test PR-AUC")
            axis.set_xlabel("Outer run")
            axis.set_xticks(x)
            axis.set_ylim(0, 1.02)
            axis.grid(alpha=0.25)
            handles, labels = axes[0, 0].get_legend_handles_labels()
            figure.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
            figure.suptitle(
                "Step 12.1 exploratory validation-only calibration and fusion-weight diagnostic",
                y=0.98,
                fontsize=14,
                fontweight="bold",
            )
            figure.tight_layout(rect=(0, 0, 1, 0.94))
            figure.savefig(output_root / "step12_1_comparison.png", dpi=180, bbox_inches="tight")
            plt.close(figure)
        
        
        def make_summary(
            output_root: Path,
            baseline: pd.DataFrame,
            selected: pd.DataFrame,
            comparison: pd.DataFrame,
        ) -> None:
            f2 = selected[selected.ThresholdPolicy.eq("maximum_f2")].sort_values("Run")
            metrics_to_compare = [
                "roc_auc", "pr_auc", "accuracy", "balanced_accuracy", "sensitivity",
                "specificity", "precision", "f1", "f2", "mcc",
            ]
            strict = all(
                float(f2[f"Test_{metric}"].mean()) > float(baseline[metric].mean())
                for metric in metrics_to_compare
            )
            lines = [
                "# Step 12.1 - Exploratory Calibration Diagnostic",
                "",
                "- Neural-network retraining: **NO**",
                "- Images opened: **NO**",
                "- Calibration fitted on: **validation fold only**",
                "- Test labels used for selection: **NO**",
                "- Status: **exploratory because Step 11 test results were viewed before this was designed**",
                "",
                "## Selected maximum-F2 configuration per run",
                "",
                "| Run | Calibration | GATv2 weight | Threshold | Test PR-AUC | Precision | Sensitivity | Specificity | TP | FN | TN | FP |",
                "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for _, row in f2.iterrows():
                lines.append(
                    f"| {int(row.Run)} | {row.Calibration} | {row.GATv2Weight:.2f} | "
                    f"{row.Test_threshold:.6f} | {row.Test_pr_auc:.4f} | "
                    f"{row.Test_precision:.2%} | {row.Test_sensitivity:.2%} | "
                    f"{row.Test_specificity:.2%} | {int(row.Test_tp)} | {int(row.Test_fn)} | "
                    f"{int(row.Test_tn)} | {int(row.Test_fp)} |"
                )
            lines.extend(
                [
                    "",
                    "## Five-run mean comparison",
                    "",
                    "| Metric | Step 11 fixed 50/50 | Step 12.1 diagnostic | Difference |",
                    "|---|---:|---:|---:|",
                ]
            )
            for _, row in comparison.iterrows():
                lines.append(
                    f"| {row.Metric} | {row.Step11Mean:.4f} | {row.DiagnosticMean:.4f} | {row.Difference:+.4f} |"
                )
            lines.extend(
                [
                    "",
                    f"Strict improvement in all ten reported mean metrics: **{'YES' if strict else 'NO'}**",
                    "",
                    "## Interpretation rule",
                    "",
                    "This diagnostic does not replace Step 11. A full nested experiment is justified only if the validation-only selection produces a clinically useful and reasonably consistent improvement across outer folds. Threshold changes alone cannot normally improve sensitivity and precision simultaneously.",
                ]
            )
            (output_root / "step12_1_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        
        
        def parse_args() -> argparse.Namespace:
            parser = argparse.ArgumentParser(description="Step 12.1 calibration diagnostic")
            parser.add_argument("--data-root", default=str(Path(__file__).resolve().parent))
            parser.add_argument("--output-dir", default=None)
            return parser.parse_args()
        
        
        def main() -> None:
            args = parse_args()
            data_root = Path(args.data_root).resolve()
            step11_root = data_root / "results" / "step11_five_fold_final_ensemble"
            output_root = (
                Path(args.output_dir).resolve()
                if args.output_dir
                else data_root / "results" / "step12_1_calibration_diagnostic"
            )
            output_root.mkdir(parents=True, exist_ok=True)
            status_path = step11_root / "completion_status.json"
            if not status_path.is_file():
                raise FileNotFoundError("Step 11 completion status is missing.")
            status = json.loads(status_path.read_text())
            if not status.get("all_five_complete"):
                raise RuntimeError("All five Step 11 runs must be complete.")
        
            print("=" * 78, flush=True)
            print("STEP 12.1 EXPLORATORY CALIBRATION AND FUSION-WEIGHT DIAGNOSTIC", flush=True)
            print("No model retraining | all fitting uses validation folds only", flush=True)
            print("=" * 78, flush=True)
            selected_rows: list[dict[str, Any]] = []
            prediction_frames: list[pd.DataFrame] = []
            for run in tqdm(range(1, 6), desc="Step 12.1 outer runs", dynamic_ncols=True):
                rows, predictions = analyze_run(step11_root, run, output_root)
                selected_rows.extend(rows)
                prediction_frames.extend(predictions)
                chosen = next(row for row in rows if row["ThresholdPolicy"] == "maximum_f2")
                print(
                    f"Run {run}: selected {chosen['Calibration']} calibration, "
                    f"GATv2 weight={chosen['GATv2Weight']:.2f}, "
                    f"test precision={chosen['Test_precision']:.2%}, "
                    f"sensitivity={chosen['Test_sensitivity']:.2%}, "
                    f"PR-AUC={chosen['Test_pr_auc']:.4f}",
                    flush=True,
                )
        
            selected = pd.DataFrame(selected_rows)
            selected.to_csv(output_root / "selected_configuration_test_results.csv", index=False)
            predictions = pd.concat(prediction_frames, ignore_index=True)
            predictions.to_csv(output_root / "selected_test_predictions.csv", index=False)
            baseline = baseline_rows(step11_root)
            baseline.to_csv(output_root / "step11_baseline.csv", index=False)
        
            f2 = selected[selected.ThresholdPolicy.eq("maximum_f2")].sort_values("Run")
            metric_names = [
                "roc_auc", "pr_auc", "accuracy", "balanced_accuracy", "sensitivity",
                "specificity", "precision", "f1", "f2", "mcc",
            ]
            comparison_rows = []
            for metric_name in metric_names:
                baseline_mean = float(baseline[metric_name].mean())
                diagnostic_mean = float(f2[f"Test_{metric_name}"].mean())
                comparison_rows.append(
                    {
                        "Metric": metric_name,
                        "Step11Mean": baseline_mean,
                        "DiagnosticMean": diagnostic_mean,
                        "Difference": diagnostic_mean - baseline_mean,
                        "FoldsImproved": int(
                            (f2[f"Test_{metric_name}"].to_numpy() > baseline[metric_name].to_numpy()).sum()
                        ),
                        "FoldsTied": int(
                            np.isclose(
                                f2[f"Test_{metric_name}"].to_numpy(),
                                baseline[metric_name].to_numpy(),
                                atol=1e-12,
                            ).sum()
                        ),
                    }
                )
            comparison = pd.DataFrame(comparison_rows)
            comparison.to_csv(output_root / "step11_vs_step12_1_comparison.csv", index=False)
            summary_rows = [
                mean_sd(baseline, "Step 11 fixed 50/50 rank fusion"),
                mean_sd(
                    f2.rename(columns={f"Test_{name}": name for name in metric_names + ["brier", "tp", "fn", "tn", "fp"]}),
                    "Step 12.1 validation-selected diagnostic",
                ),
            ]
            pd.DataFrame(summary_rows).to_csv(output_root / "five_run_mean_std.csv", index=False)
            plot_results(output_root, baseline, selected, predictions)
            make_summary(output_root, baseline, selected, comparison)
            strict = bool((comparison.Difference > 0).all())
            atomic_json(
                output_root / "diagnostic_status.json",
                {
                    "completed": True,
                    "model_retraining": False,
                    "images_opened": False,
                    "validation_only_selection": True,
                    "test_labels_used_for_selection": False,
                    "exploratory_not_replacement_for_step11": True,
                    "strict_all_metric_mean_improvement": strict,
                    "selected_methods_maximum_f2": f2[
                        ["Run", "Calibration", "GATv2Weight", "EfficientNetWeight", "Test_threshold"]
                    ].to_dict("records"),
                },
            )
            print("\nFive-run mean changes versus Step 11:", flush=True)
            for _, row in comparison.iterrows():
                print(
                    f"  {row.Metric:>18}: {row.Difference:+.4f} "
                    f"(improved in {int(row.FoldsImproved)}/5 folds)",
                    flush=True,
                )
            print(
                f"\nStrict improvement in all metrics: {'YES' if strict else 'NO'}",
                flush=True,
            )
            print(f"Results: {output_root}", flush=True)
        main()
    finally:
        __import__("sys").argv = previous_arguments


def run_step11_five_fold_evaluation(args: argparse.Namespace) -> None:
    """Run the embedded, resumable Step 11 implementation."""
    root = Path(args.data_root).resolve()
    embedded_arguments = [
        "--data-root", str(root),
        "--run", str(args.step11_run),
        "--device", str(args.device),
        "--seed", str(args.seed),
        "--gnn-batch-size", str(args.gnn_batch_size),
        "--efficientnet-batch-size", str(args.efficientnet_batch_size),
        "--patch-batch-size", str(args.batch_size),
        "--gatv2-max-epochs", str(args.max_epochs),
        "--gatv2-patience", str(args.patience),
        "--gatv2-learning-rate", str(args.learning_rate),
        "--weight-decay", str(args.weight_decay),
        "--minimum-delta", str(args.minimum_delta),
    ]
    if args.step11_output:
        embedded_arguments.extend(
            ["--output-dir", str(Path(args.step11_output).resolve())]
        )
    if args.preflight_only:
        embedded_arguments.append("--preflight-only")
    if args.allow_weight_download:
        embedded_arguments.append("--allow-weight-download")
    if args.no_resume:
        embedded_arguments.append("--no-resume")
    print("Launching embedded resumable Step 11 runner...", flush=True)
    _run_embedded_step11(embedded_arguments)


def run_step121_calibration_diagnostic(args: argparse.Namespace) -> None:
    """Run the embedded no-training Step 12.1 diagnostic."""
    root = Path(args.data_root).resolve()
    print("Launching embedded Step 12.1 calibration diagnostic...", flush=True)
    embedded_arguments = ["--data-root", str(root)]
    if args.step12_output:
        embedded_arguments.extend(
            ["--output-dir", str(Path(args.step12_output).resolve())]
        )
    _run_embedded_step121(embedded_arguments)


# =============================================================================
# STEP 14 - MAMMO-TR INDEPENDENT THREE-WAY 60/20/20 HOLD-OUT
# =============================================================================

STEP14_GAT_CANDIDATE = "gatv2_augmented_l2_independent_60_20_20"
STEP14_EFFICIENTNET_CANDIDATE = "efficientnetv2s_no_aug_l2_independent_60_20_20"
STEP14_VARIANTS = {
    "train_rot_minus5_zoom097": {"angle": -5.0, "zoom": 0.97},
    "train_rot_plus5_zoom103": {"angle": 5.0, "zoom": 1.03},
}


def _step14_stage(stage: int, total: int, label: str) -> None:
    print(
        f"[{terminal_progress_bar(stage, total, width=24)}] "
        f"Independent 60/20/20 stage {stage}/{total} | {label}",
        flush=True,
    )


def _step14_prepare_split(
    root: Path,
    output_dir: Path,
) -> tuple[pd.DataFrame, dict]:
    """Create a read-only role view of the retained Step 3 split."""
    holdout_path = root / "results" / "step3_holdout_split" / "modeling_holdout.csv"
    graph_path = root / "results" / "step6_graph_construction" / "breast_pair_manifest.csv"
    if not holdout_path.is_file():
        raise FileNotFoundError(holdout_path)
    if not graph_path.is_file():
        raise FileNotFoundError(graph_path)
    holdout = pd.read_csv(holdout_path, dtype={"StudyId": str})
    graph = pd.read_csv(graph_path, dtype={"StudyId": str})
    required_holdout = {
        "StudyId",
        "Laterality",
        "CC_ImagePath",
        "MLO_ImagePath",
        "Target",
        "Fold",
        "BreastBirads",
        "DensityName",
    }
    required_graph = {"PairKey", "StudyId", "Laterality", "Target", "Fold"}
    if required_holdout.difference(holdout.columns):
        raise RuntimeError(
            f"Step 3 manifest is missing: {sorted(required_holdout.difference(holdout.columns))}"
        )
    if required_graph.difference(graph.columns):
        raise RuntimeError(
            f"Step 6 manifest is missing: {sorted(required_graph.difference(graph.columns))}"
        )
    for frame in (holdout, graph):
        frame["Laterality"] = frame["Laterality"].astype(str).str.upper()
        frame["Target"] = pd.to_numeric(frame["Target"], errors="raise").astype(int)
        frame["Fold"] = pd.to_numeric(frame["Fold"], errors="raise").astype(int)
    if holdout.duplicated(["StudyId", "Laterality"]).any():
        raise RuntimeError("Duplicate breast keys in the Step 3 manifest.")
    if graph.duplicated(["StudyId", "Laterality"]).any():
        raise RuntimeError("Duplicate breast keys in the Step 6 manifest.")
    graph_keys = graph[
        ["PairKey", "StudyId", "Laterality", "Target", "Fold"]
    ].rename(columns={"Target": "GraphTarget", "Fold": "GraphFold"})
    pairs = holdout.merge(
        graph_keys,
        on=["StudyId", "Laterality"],
        how="inner",
        validate="one_to_one",
    )
    if len(pairs) != 3728:
        raise RuntimeError(f"Expected 3,728 aligned pairs; found {len(pairs):,}.")
    if not np.array_equal(pairs["Target"], pairs["GraphTarget"]):
        raise RuntimeError("Target mismatch between Step 3 and Step 6 manifests.")
    if not np.array_equal(pairs["Fold"], pairs["GraphFold"]):
        raise RuntimeError("Fold mismatch between Step 3 and Step 6 manifests.")
    role_by_fold = {1: "Training", 2: "Validation", 3: "Test"}
    pairs["IndependentRole"] = pairs["Fold"].map(role_by_fold)
    if pairs["IndependentRole"].isna().any():
        raise RuntimeError("Unexpected fold outside the independent 1/2/3 protocol.")

    def source_path(value: str) -> str:
        normalized = str(value).replace("\\", os.sep).replace("/", os.sep)
        return str((root / normalized).resolve())

    pairs["CCPath"] = pairs["CC_ImagePath"].map(source_path)
    pairs["MLOPath"] = pairs["MLO_ImagePath"].map(source_path)
    missing = [
        path
        for path in [*pairs["CCPath"].tolist(), *pairs["MLOPath"].tolist()]
        if not Path(path).is_file()
    ]
    if missing:
        raise RuntimeError(f"Missing source files; first missing path: {missing[0]}")

    expected = {
        "Training": {"studies": 1485, "pairs": 2238, "positives": 57},
        "Validation": {"studies": 495, "pairs": 745, "positives": 19},
        "Test": {"studies": 495, "pairs": 745, "positives": 19},
    }
    role_rows = []
    study_sets: dict[str, set[str]] = {}
    for role in ("Training", "Validation", "Test"):
        part = pairs[pairs["IndependentRole"].eq(role)]
        actual = {
            "studies": int(part["StudyId"].nunique()),
            "pairs": int(len(part)),
            "positives": int(part["Target"].sum()),
        }
        if actual != expected[role]:
            raise RuntimeError(
                f"Independent split mismatch for {role}: expected={expected[role]}, actual={actual}"
            )
        study_sets[role] = set(part["StudyId"].astype(str))
        role_rows.append(
            {
                "Role": role,
                "Code": {"Training": 1, "Validation": 2, "Test": 3}[role],
                "Studies": actual["studies"],
                "BreastPairs": actual["pairs"],
                "PositivePairs": actual["positives"],
                "BenignPairs": actual["pairs"] - actual["positives"],
                "PositivePercent": 100.0 * actual["positives"] / actual["pairs"],
            }
        )
    overlap_counts = {
        "training_validation": len(study_sets["Training"] & study_sets["Validation"]),
        "training_test": len(study_sets["Training"] & study_sets["Test"]),
        "validation_test": len(study_sets["Validation"] & study_sets["Test"]),
    }
    if any(overlap_counts.values()):
        raise RuntimeError(f"StudyId leakage in independent split: {overlap_counts}")
    output_dir.mkdir(parents=True, exist_ok=True)
    split_columns = [
        "PairKey",
        "StudyId",
        "Laterality",
        "Target",
        "BreastBirads",
        "DensityName",
        "Fold",
        "IndependentRole",
    ]
    pairs[split_columns].to_csv(
        output_dir / "independent_split_manifest.csv",
        index=False,
        encoding="utf-8-sig",
    )
    distribution = pd.DataFrame(role_rows)
    distribution.to_csv(
        output_dir / "independent_split_distribution.csv",
        index=False,
        encoding="utf-8-sig",
    )
    checks = {
        "experiment_name": MAMMO_TR_INDEPENDENT_HOLDOUT_SPLIT["experiment_name"],
        "experiment_code": MAMMO_TR_INDEPENDENT_HOLDOUT_SPLIT["experiment_code"],
        "training_codes": [1],
        "validation_code": 2,
        "test_code": 3,
        "roles": {row["Role"]: row for row in role_rows},
        "study_overlap": overlap_counts,
        "validation_and_test_are_same_subset": False,
        "independent_test_set_present": True,
        "vindr_used": False,
        "source_manifest": str(holdout_path),
        "source_manifest_sha256": sha256_file(holdout_path),
    }
    write_json(output_dir / "split_integrity.json", checks)
    return pairs, checks


def _step14_variant_cache(
    args: argparse.Namespace,
    root: Path,
    output_dir: Path,
    pairs: pd.DataFrame,
    preflight_only: bool,
) -> Path:
    graph_training_positives = pairs[
        pairs["IndependentRole"].eq("Training") & pairs["Target"].eq(1)
    ]
    image_keys = set(graph_training_positives["CCImageKey"].astype(str)) | set(
        graph_training_positives["MLOImageKey"].astype(str)
    ) if {"CCImageKey", "MLOImageKey"}.issubset(pairs.columns) else set()
    if not image_keys:
        graph = pd.read_csv(
            root / "results" / "step6_graph_construction" / "breast_pair_manifest.csv",
            dtype={"StudyId": str},
        )
        positive_keys = graph[graph["Fold"].eq(1) & graph["Target"].eq(1)]
        image_keys = set(positive_keys["CCImageKey"].astype(str)) | set(
            positive_keys["MLOImageKey"].astype(str)
        )
    retained_cache = (
        root / "results" / "step8_two_way_holdout" / "checkpoints" / "variant_features.h5"
    )
    if step91_variant_cache_is_complete(retained_cache, image_keys, STEP14_VARIANTS):
        print(
            "Independent hold-out: reusing frozen-ResNet augmentation features "
            "for Fold-1 positive breasts only.",
            flush=True,
        )
        return retained_cache
    new_cache = output_dir / "components" / "gatv2" / "variant_features.h5"
    if preflight_only:
        print(
            "Preflight note: augmentation cache is incomplete; the full run will create it.",
            flush=True,
        )
        return new_cache
    generate_step8_variant_features(
        image_keys,
        STEP14_VARIANTS,
        new_cache,
        args,
        stage_label="Independent 60/20/20 Fold-1 positive augmentation",
    )
    return new_cache


def _step14_train_gatv2(
    args: argparse.Namespace,
    root: Path,
    output_dir: Path,
    pairs: pd.DataFrame,
    split_checks: dict,
    variant_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    component_root = output_dir / "components" / "gatv2_augmented_l2"
    local_args = argparse.Namespace(**vars(args))
    local_args.weight_decay = 1e-4
    split_definition = {
        "training": [1],
        "validation": 2,
        "test": 3,
    }
    global HOLDOUT_SPLIT
    historical_split = HOLDOUT_SPLIT
    try:
        HOLDOUT_SPLIT = split_definition
        result = train_step8_candidate(
            local_args,
            component_root,
            STEP14_GAT_CANDIDATE,
            "weighted_bce",
            augmented_feature_path=variant_path,
            positive_variants=list(STEP14_VARIANTS),
            model_architecture="gatv2",
            workflow_label="Independent 60/20/20 GATv2",
            result_step="independent_60_20_20",
            l1_lambda=0.0,
        )
    finally:
        HOLDOUT_SPLIT = historical_split
    candidate_dir = component_root / "checkpoints" / STEP14_GAT_CANDIDATE
    validation_raw = pd.read_csv(candidate_dir / "evaluation_predictions.csv")
    graph_keys = pairs[
        ["PairKey", "StudyId", "Laterality", "Target", "Fold", "IndependentRole"]
    ].rename(columns={"Target": "ManifestTarget"})
    validation = validation_raw.rename(columns={"Probability": "GATv2Score"}).merge(
        graph_keys,
        on="PairKey",
        how="left",
        validate="one_to_one",
    )
    if not validation["Fold"].eq(2).all():
        raise RuntimeError("GATv2 validation predictions contain a non-validation fold.")
    if not np.array_equal(
        validation["Target"].to_numpy(dtype=np.int64),
        validation["ManifestTarget"].to_numpy(dtype=np.int64),
    ):
        raise RuntimeError("GATv2 validation target mismatch.")
    validation = validation[
        ["PairKey", "StudyId", "Laterality", "Target", "Fold", "GATv2Score"]
    ]
    validation.to_csv(candidate_dir / "validation_predictions.csv", index=False)

    device = torch.device(
        local_args.device
        if local_args.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    checkpoint = torch.load(
        candidate_dir / "best_model.pt", map_location=device, weights_only=False
    )
    model = build_step8_graph_model(local_args, "gatv2").to(device)
    model.load_state_dict(checkpoint["model_state"])
    test_dataset = VariantMammographyGraphPairDataset(
        root / "results" / "step6_graph_construction", folds=[3]
    )
    test_loader = make_loader(
        test_dataset, local_args.gnn_batch_size, False, device
    )
    evaluated = evaluate_step8_candidate(
        model, test_loader, device, checkpoint["objective"]
    )
    test = pd.DataFrame(
        {
            "PairKey": evaluated["pair_keys"],
            "Target": evaluated["targets"],
            "GATv2Score": evaluated["probabilities"],
        }
    ).merge(graph_keys, on="PairKey", how="left", validate="one_to_one")
    if not test["Fold"].eq(3).all():
        raise RuntimeError("GATv2 test predictions contain a non-test fold.")
    if not np.array_equal(
        test["Target"].to_numpy(dtype=np.int64),
        test["ManifestTarget"].to_numpy(dtype=np.int64),
    ):
        raise RuntimeError("GATv2 test target mismatch.")
    test = test[
        ["PairKey", "StudyId", "Laterality", "Target", "Fold", "GATv2Score"]
    ]
    test.to_csv(candidate_dir / "test_predictions.csv", index=False)
    result.update(
        {
            "experiment_name": MAMMO_TR_INDEPENDENT_HOLDOUT_SPLIT["experiment_name"],
            "split": split_checks,
            "training_original_pairs": 2238,
            "training_original_positives": 57,
            "validation_pairs": 745,
            "validation_positives": 19,
            "test_pairs": 745,
            "test_positives": 19,
            "selection_metric": "Fold-2 validation PR-AUC",
            "test_used_for_training_or_selection": False,
        }
    )
    write_json(candidate_dir / "metrics.json", result)
    test_dataset.close()
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return validation, test, result


def _step14_efficientnet_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        data_root=str(Path(args.data_root).resolve()),
        output_dir=None,
        experiment="without_augmentation",
        device=args.device,
        seed=args.seed,
        image_size=384,
        batch_size=args.efficientnet_batch_size,
        num_workers=0,
        head_epochs=5,
        finetune_epochs=50,
        patience=10,
        minimum_delta=args.minimum_delta,
        scheduler_patience=4,
        head_learning_rate=1e-3,
        finetune_head_learning_rate=1e-4,
        backbone_learning_rate=1e-5,
        weight_decay=1e-4,
        l1_lambda=0.0,
        l1_scope="fusion_head",
        gradient_clip=5.0,
        fusion_dimension=512,
        dropout=0.30,
        temperature_check_batches=50,
        gpu_temperature_warning=88,
        disable_amp=False,
        allow_weight_download=args.allow_weight_download,
        random_initialization=False,
        no_resume=args.no_resume,
        split_signature=MAMMO_TR_INDEPENDENT_HOLDOUT_SPLIT["experiment_code"],
    )


def _step14_train_efficientnet(
    args: argparse.Namespace,
    output_dir: Path,
    pairs: pd.DataFrame,
    split_checks: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    pipeline = _build_embedded_efficientnet_namespace()
    local_args = _step14_efficientnet_args(args)
    component_root = output_dir / "components" / "efficientnetv2s_no_aug_l2"
    training_validation = pairs[pairs["Fold"].isin([1, 2])].copy()
    training_validation["TwoWayRole"] = np.where(
        training_validation["Fold"].eq(1), "Training", "ValidationTest"
    )
    checks = {
        "design": MAMMO_TR_INDEPENDENT_HOLDOUT_SPLIT["experiment_name"],
        "training_pairs": 2238,
        "training_positives": 57,
        "evaluation_pairs": 745,
        "evaluation_positives": 19,
        "study_overlap": 0,
        "validation_and_test_are_same_subset": False,
        "independent_test_set_present": True,
        "evaluation_role": "validation only (Fold 2)",
    }
    candidate = pipeline.CandidateDefinition(
        name=STEP14_EFFICIENTNET_CANDIDATE,
        use_augmentation=False,
    )
    result = pipeline.train_candidate(
        local_args, training_validation, checks, component_root, candidate
    )
    candidate_dir = component_root / candidate.name
    validation = pd.read_csv(
        candidate_dir / "predictions.csv", dtype={"StudyId": str}
    ).rename(columns={"Probability": "EfficientNetScore"})
    validation = validation[
        ["PairKey", "StudyId", "Laterality", "Target", "EfficientNetScore"]
    ].merge(
        pairs[["PairKey", "Fold"]], on="PairKey", how="left", validate="one_to_one"
    )
    if not validation["Fold"].eq(2).all():
        raise RuntimeError("EfficientNet validation predictions contain a non-validation fold.")
    validation.to_csv(candidate_dir / "validation_predictions.csv", index=False)

    device = torch.device(
        local_args.device
        if local_args.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = pipeline.DualViewEfficientNetV2S(
        weights=None,
        fusion_dimension=local_args.fusion_dimension,
        dropout=local_args.dropout,
    ).to(device)
    checkpoint = torch.load(
        candidate_dir / "best_model.pt", map_location=device, weights_only=False
    )
    model.load_state_dict(checkpoint["model_state"])
    test_pairs = pairs[pairs["Fold"].eq(3)].copy()
    test_pairs["Variant"] = "original"
    test_dataset = pipeline.DualViewMammographyDataset(test_pairs, local_args.image_size)
    test_loader = pipeline.make_loader(
        test_dataset,
        int(result["batch_size"]),
        shuffle=False,
        device=device,
        num_workers=local_args.num_workers,
        seed=local_args.seed,
    )
    evaluated = pipeline.evaluate(
        model,
        test_loader,
        device,
        float(result["positive_weight"]),
        use_amp=not local_args.disable_amp,
        description="independent Fold-3 EfficientNet test inference",
    )
    test = pd.DataFrame(
        {
            "PairKey": evaluated["pair_keys"],
            "StudyId": evaluated["study_ids"],
            "Laterality": evaluated["lateralities"],
            "Target": evaluated["targets"],
            "EfficientNetScore": evaluated["probabilities"],
            "Fold": 3,
        }
    )
    test.to_csv(candidate_dir / "test_predictions.csv", index=False)
    result.update(
        {
            "experiment_name": MAMMO_TR_INDEPENDENT_HOLDOUT_SPLIT["experiment_name"],
            "split": split_checks,
            "validation_pairs": 745,
            "validation_positives": 19,
            "test_pairs": 745,
            "test_positives": 19,
            "test_used_for_training_or_selection": False,
        }
    )
    pipeline.atomic_write_json(candidate_dir / "metrics.json", result)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return validation, test, result


def _step14_metric_row(
    role: str,
    method: str,
    targets: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict:
    values = classification_metrics(targets, scores, threshold)
    return {
        "Role": role,
        "Method": method,
        "Threshold": threshold,
        "ROC_AUC": values["roc_auc"],
        "PR_AUC": values["pr_auc"],
        "Accuracy": values["accuracy"],
        "Balanced_Accuracy": values["balanced_accuracy"],
        "Sensitivity": values["sensitivity"],
        "Specificity": values["specificity"],
        "Precision": values["precision"],
        "F1": values["f1"],
        "F2": values["f2"],
        "MCC": values["mcc"],
        "TP": values["tp"],
        "FN": values["fn"],
        "TN": values["tn"],
        "FP": values["fp"],
    }


def _step14_fuse_and_report(
    output_dir: Path,
    split_checks: dict,
    gat_validation: pd.DataFrame,
    gat_test: pd.DataFrame,
    eff_validation: pd.DataFrame,
    eff_test: pd.DataFrame,
    gat_result: dict,
    eff_result: dict,
) -> dict:
    keys = ["PairKey", "StudyId", "Laterality", "Target", "Fold"]
    validation = gat_validation.merge(
        eff_validation,
        on=keys,
        how="inner",
        validate="one_to_one",
    ).sort_values("PairKey").reset_index(drop=True)
    test = gat_test.merge(
        eff_test,
        on=keys,
        how="inner",
        validate="one_to_one",
    ).sort_values("PairKey").reset_index(drop=True)
    if len(validation) != 745 or int(validation["Target"].sum()) != 19:
        raise RuntimeError("Aligned validation predictions are incomplete.")
    if len(test) != 745 or int(test["Target"].sum()) != 19:
        raise RuntimeError("Aligned independent test predictions are incomplete.")

    validation["GATv2ReferenceRank"] = _step131_fixed_reference_rank(
        validation["GATv2Score"].to_numpy(),
        validation["GATv2Score"].to_numpy(),
    )
    validation["EfficientNetReferenceRank"] = _step131_fixed_reference_rank(
        validation["EfficientNetScore"].to_numpy(),
        validation["EfficientNetScore"].to_numpy(),
    )
    validation["FusionScore"] = 0.5 * (
        validation["GATv2ReferenceRank"] + validation["EfficientNetReferenceRank"]
    )
    test["GATv2ReferenceRank"] = _step131_fixed_reference_rank(
        test["GATv2Score"].to_numpy(),
        validation["GATv2Score"].to_numpy(),
    )
    test["EfficientNetReferenceRank"] = _step131_fixed_reference_rank(
        test["EfficientNetScore"].to_numpy(),
        validation["EfficientNetScore"].to_numpy(),
    )
    test["FusionScore"] = 0.5 * (
        test["GATv2ReferenceRank"] + test["EfficientNetReferenceRank"]
    )

    validation_targets = validation["Target"].to_numpy(dtype=np.int64)
    test_targets = test["Target"].to_numpy(dtype=np.int64)
    thresholds = {}
    for name, column in (
        ("GATv2", "GATv2Score"),
        ("EfficientNetV2-S", "EfficientNetScore"),
        ("50/50 rank-normalized fusion", "FusionScore"),
    ):
        policies = choose_validation_threshold_policies(
            validation_targets, validation[column].to_numpy(dtype=np.float64)
        )
        thresholds[name] = float(policies["maximum_f2"]["threshold"])

    validation_rows = []
    test_rows = []
    for name, column in (
        ("GATv2", "GATv2Score"),
        ("EfficientNetV2-S", "EfficientNetScore"),
        ("50/50 rank-normalized fusion", "FusionScore"),
    ):
        threshold = thresholds[name]
        validation_rows.append(
            _step14_metric_row(
                "Validation (Fold 2)",
                name,
                validation_targets,
                validation[column].to_numpy(dtype=np.float64),
                threshold,
            )
        )
        test_rows.append(
            _step14_metric_row(
                "Independent test (Fold 3)",
                name,
                test_targets,
                test[column].to_numpy(dtype=np.float64),
                threshold,
            )
        )
        validation[f"{name}_Prediction"] = (
            validation[column].to_numpy() >= threshold
        ).astype(int)
        test[f"{name}_Prediction"] = (
            test[column].to_numpy() >= threshold
        ).astype(int)
    validation.to_csv(output_dir / "validation_predictions.csv", index=False)
    test.to_csv(output_dir / "independent_test_predictions.csv", index=False)
    validation_metrics = pd.DataFrame(validation_rows)
    test_metrics = pd.DataFrame(test_rows)
    validation_metrics.to_csv(output_dir / "validation_metrics.csv", index=False)
    test_metrics.to_csv(output_dir / "independent_test_metrics.csv", index=False)

    fusion_test = next(
        row for row in test_rows if row["Method"] == "50/50 rank-normalized fusion"
    )
    figure, axes = plt.subplots(2, 2, figsize=(14, 10))
    gat_history = pd.read_csv(
        output_dir
        / "components"
        / "gatv2_augmented_l2"
        / "checkpoints"
        / STEP14_GAT_CANDIDATE
        / "training_history.csv"
    )
    eff_history = pd.read_csv(
        output_dir
        / "components"
        / "efficientnetv2s_no_aug_l2"
        / STEP14_EFFICIENTNET_CANDIDATE
        / "training_history.csv"
    )
    axes[0, 0].plot(gat_history["epoch"], gat_history["train_loss"], label="Training loss")
    axes[0, 0].plot(gat_history["epoch"], gat_history["validation_loss"], label="Validation loss")
    axes[0, 0].set_title("GATv2 loss")
    axes[0, 1].plot(eff_history["epoch"], eff_history["train_loss"], label="Training loss")
    axes[0, 1].plot(eff_history["epoch"], eff_history["validation_loss"], label="Validation loss")
    axes[0, 1].set_title("EfficientNetV2-S loss")
    axes[1, 0].plot(gat_history["epoch"], gat_history["validation_pr_auc"], label="GATv2")
    axes[1, 0].plot(eff_history["epoch"], eff_history["validation_pr_auc"], label="EfficientNetV2-S")
    axes[1, 0].set_title("Fold-2 validation PR-AUC")
    matrix = np.asarray(
        [[fusion_test["TN"], fusion_test["FP"]], [fusion_test["FN"], fusion_test["TP"]]]
    )
    axes[1, 1].imshow(matrix, cmap="Blues")
    for row in range(2):
        for column in range(2):
            axes[1, 1].text(column, row, str(matrix[row, column]), ha="center", va="center", fontsize=14)
    axes[1, 1].set_xticks([0, 1], ["Predicted benign", "Predicted positive"])
    axes[1, 1].set_yticks([0, 1], ["Actual benign", "Actual positive"])
    axes[1, 1].set_title("Independent Fold-3 fusion confusion matrix")
    for axis in axes.flat[:3]:
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.25)
        axis.legend()
    figure.suptitle(
        "Mammo-tr Independent Three-Way 60/20/20 Hold-out",
        fontsize=16,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(output_dir / "independent_holdout_training_and_test.png", dpi=180)
    plt.close(figure)

    complete = {
        "experiment_name": MAMMO_TR_INDEPENDENT_HOLDOUT_SPLIT["experiment_name"],
        "experiment_code": MAMMO_TR_INDEPENDENT_HOLDOUT_SPLIT["experiment_code"],
        "split": split_checks,
        "models": {
            "gatv2": {
                "augmentation": "mild positive-only",
                "l1": 0.0,
                "l2_weight_decay": 1e-4,
                "best_epoch": gat_result.get("best_epoch"),
            },
            "efficientnetv2s": {
                "augmentation": "none",
                "l1": 0.0,
                "l2_weight_decay": 1e-4,
                "best_epoch": eff_result.get("best_epoch"),
            },
        },
        "fusion": {
            "method": "fixed 50/50 validation-reference percentile ranks",
            "gatv2_weight": 0.5,
            "efficientnet_weight": 0.5,
            "threshold_policy": "maximum F2 on Fold-2 validation only",
            "frozen_threshold": thresholds["50/50 rank-normalized fusion"],
        },
        "probability_calibration": False,
        "tta": False,
        "vindr_used": False,
        "test_labels_used_for_training_selection_or_threshold": False,
        "validation_metrics": validation_rows,
        "independent_test_metrics": test_rows,
    }
    write_json(output_dir / "step14_complete_results.json", complete)
    lines = [
        "MAMMO-TR INDEPENDENT THREE-WAY 60/20/20 HOLD-OUT",
        "=" * 62,
        "Training: Fold 1 (2,238 pairs; 57 positive)",
        "Validation: Fold 2 (745 pairs; 19 positive)",
        "Independent test: Fold 3 (745 pairs; 19 positive)",
        "StudyId overlap: 0",
        "VinDr used: NO",
        "Probability calibration: NO",
        "TTA: NO",
        "Test used for training, early stopping, ranking, fusion, or threshold: NO",
        "",
        "INDEPENDENT FOLD-3 TEST RESULTS",
    ]
    for row in test_rows:
        lines.append(
            f"{row['Method']}: ROC-AUC={row['ROC_AUC']:.4f}, "
            f"PR-AUC={row['PR_AUC']:.4f}, accuracy={row['Accuracy']:.4f}, "
            f"balanced_accuracy={row['Balanced_Accuracy']:.4f}, "
            f"sensitivity={row['Sensitivity']:.4f}, specificity={row['Specificity']:.4f}, "
            f"precision={row['Precision']:.4f}, F1={row['F1']:.4f}, "
            f"F2={row['F2']:.4f}, MCC={row['MCC']:.4f}, "
            f"TP={row['TP']}, FN={row['FN']}, TN={row['TN']}, FP={row['FP']}"
        )
    (output_dir / "step14_summary.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\n".join(lines), flush=True)
    return complete


def run_step14_independent_holdout(args: argparse.Namespace) -> None:
    """Run the selected Mammo-tr-only independent 60/20/20 experiment."""
    root = Path(args.data_root).resolve()
    output_dir = Path(
        args.step14_output
        if args.step14_output
        else root / "results" / "step14_mammo_tr_independent_60_20_20_holdout"
    ).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 78, flush=True)
    print("MAMMO-TR INDEPENDENT THREE-WAY 60/20/20 HOLD-OUT", flush=True)
    print("Training=[1] | Validation=2 | Test=3 | VinDr used: NO", flush=True)
    print("Previous Step 8 results are preserved in their original folder.", flush=True)
    print("=" * 78, flush=True)
    _step14_stage(1, 7, "verify Fold-1/Fold-2/Fold-3 StudyId separation")
    pairs, split_checks = _step14_prepare_split(root, output_dir)
    _step14_stage(2, 7, "verify reusable positive-only augmentation features")
    variant_path = _step14_variant_cache(
        args, root, output_dir, pairs, bool(args.preflight_only)
    )
    preflight = {
        "passed": True,
        "experiment_name": MAMMO_TR_INDEPENDENT_HOLDOUT_SPLIT["experiment_name"],
        "split": split_checks,
        "augmentation_cache": str(variant_path),
        "augmentation_cache_complete": bool(
            variant_path.is_file()
            and step91_variant_cache_is_complete(
                variant_path,
                set(
                    pd.read_csv(
                        root / "results" / "step6_graph_construction" / "breast_pair_manifest.csv"
                    ).query("Fold == 1 and Target == 1")[["CCImageKey", "MLOImageKey"]]
                    .astype(str)
                    .to_numpy()
                    .ravel()
                ),
                STEP14_VARIANTS,
            )
        ),
        "model_training_started": False,
        "vindr_used": False,
    }
    write_json(output_dir / "preflight.json", preflight)
    if args.preflight_only:
        print("Independent 60/20/20 preflight passed. No model was trained.", flush=True)
        print(f"Preflight results: {output_dir}", flush=True)
        return
    _step14_stage(3, 7, "train/resume Fold-1 GATv2 with mild augmentation")
    gat_validation, gat_test, gat_result = _step14_train_gatv2(
        args, root, output_dir, pairs, split_checks, variant_path
    )
    _step14_stage(4, 7, "train/resume Fold-1 EfficientNetV2-S without augmentation")
    eff_validation, eff_test, eff_result = _step14_train_efficientnet(
        args, output_dir, pairs, split_checks
    )
    _step14_stage(5, 7, "fit fixed rank references and threshold on Fold 2 only")
    _step14_stage(6, 7, "evaluate frozen models and fusion on Fold 3 once")
    _step14_fuse_and_report(
        output_dir,
        split_checks,
        gat_validation,
        gat_test,
        eff_validation,
        eff_test,
        gat_result,
        eff_result,
    )
    _step14_stage(7, 7, "save complete independent-test report")
    print(f"Step 14 complete: {output_dir}", flush=True)


# =============================================================================
# STEP 15 - MULTILEVEL XAI FOR THE INDEPENDENT GATV2/EFFICIENTNET FUSION
# =============================================================================
STEP15_NAME = (
    "Multilevel Explainability Analysis of the "
    "GATv2-EfficientNetV2-S Fusion Model"
)
STEP15_SOURCE_DIR = "step14_mammo_tr_independent_60_20_20_holdout"
STEP15_GAT_CHECKPOINT = (
    "components/gatv2_augmented_l2/checkpoints/"
    "gatv2_augmented_l2_independent_60_20_20/best_model.pt"
)
STEP15_EFFICIENTNET_CHECKPOINT = (
    "components/efficientnetv2s_no_aug_l2/"
    "efficientnetv2s_no_aug_l2_independent_60_20_20/best_model.pt"
)


def _step15_stage(stage: int, total: int, label: str) -> None:
    print(
        f"[{terminal_progress_bar(stage, total, width=24)}] "
        f"Step 15 stage {stage}/{total} | {label}",
        flush=True,
    )


def _step15_paths(root: Path, output_dir: Path) -> dict[str, Path]:
    source = root / "results" / STEP15_SOURCE_DIR
    return {
        "source": source,
        "test_predictions": source / "independent_test_predictions.csv",
        "validation_predictions": source / "validation_predictions.csv",
        "complete_results": source / "step14_complete_results.json",
        "split_integrity": source / "split_integrity.json",
        "gat_checkpoint": source / STEP15_GAT_CHECKPOINT,
        "efficientnet_checkpoint": source / STEP15_EFFICIENTNET_CHECKPOINT,
        "graph_manifest": root / "results" / "step6_graph_construction" / "breast_pair_manifest.csv",
        "graph_config": root / "results" / "step6_graph_construction" / "graph_config.json",
        "graph_edges": root / "results" / "step6_graph_construction" / "graph_edges.h5",
        "pair_manifest": root / "results" / "step3_holdout_split" / "modeling_holdout.csv",
        "output": output_dir,
    }


def _step15_preflight(
    root: Path,
    output_dir: Path,
    args: argparse.Namespace,
) -> tuple[dict[str, Path], pd.DataFrame, dict]:
    paths = _step15_paths(root, output_dir)
    missing = [str(path) for key, path in paths.items() if key != "output" and not path.is_file() and key != "source"]
    if not paths["source"].is_dir():
        missing.append(str(paths["source"]))
    if missing:
        raise FileNotFoundError("Step 15 required files are missing: " + "; ".join(missing))

    predictions = pd.read_csv(paths["test_predictions"], dtype={"StudyId": str})
    required_predictions = {
        "PairKey", "StudyId", "Laterality", "Target", "Fold",
        "GATv2Score", "EfficientNetScore", "GATv2ReferenceRank",
        "EfficientNetReferenceRank", "FusionScore",
        "50/50 rank-normalized fusion_Prediction",
    }
    missing_columns = sorted(required_predictions.difference(predictions.columns))
    if missing_columns:
        raise RuntimeError(f"Step 14 test predictions are missing: {missing_columns}")
    predictions["Target"] = pd.to_numeric(predictions["Target"], errors="raise").astype(int)
    predictions["Fold"] = pd.to_numeric(predictions["Fold"], errors="raise").astype(int)
    if len(predictions) != 745 or int(predictions["Target"].sum()) != 19:
        raise RuntimeError("Step 15 requires the complete 745-pair Fold-3 prediction table.")
    if not predictions["Fold"].eq(3).all() or predictions["PairKey"].duplicated().any():
        raise RuntimeError("Step 15 prediction identity/fold integrity failed.")

    pairs = pd.read_csv(paths["pair_manifest"], dtype={"StudyId": str})
    graphs = pd.read_csv(paths["graph_manifest"], dtype={"StudyId": str})
    for frame in (pairs, graphs):
        frame["Laterality"] = frame["Laterality"].astype(str).str.upper()
        frame["Fold"] = pd.to_numeric(frame["Fold"], errors="raise").astype(int)
        frame["Target"] = pd.to_numeric(frame["Target"], errors="raise").astype(int)
    graph_columns = [
        "PairKey", "StudyId", "Laterality", "CCImageKey", "MLOImageKey", "Fold", "Target"
    ]
    graph_view = graphs[graph_columns].rename(
        columns={"Fold": "GraphFold", "Target": "GraphTarget"}
    )
    pair_columns = [
        "StudyId", "Laterality", "CC_ImagePath", "MLO_ImagePath", "Fold", "Target",
        "BreastBirads", "DensityName",
    ]
    manifest = predictions.merge(
        graph_view,
        on=["PairKey", "StudyId", "Laterality"],
        how="left",
        validate="one_to_one",
    ).merge(
        pairs[pair_columns].rename(columns={"Fold": "PairFold", "Target": "PairTarget"}),
        on=["StudyId", "Laterality"],
        how="left",
        validate="one_to_one",
    )
    if manifest[["CCImageKey", "MLOImageKey", "CC_ImagePath", "MLO_ImagePath"]].isna().any().any():
        raise RuntimeError("Step 15 could not align predictions with images and graphs.")
    for column in ("GraphFold", "PairFold"):
        if not manifest[column].eq(3).all():
            raise RuntimeError(f"Step 15 found non-test data in {column}.")
    for column in ("GraphTarget", "PairTarget"):
        if not np.array_equal(manifest["Target"], manifest[column]):
            raise RuntimeError(f"Step 15 target mismatch in {column}.")

    def resolve(value: str) -> str:
        normalized = str(value).replace("\\", os.sep).replace("/", os.sep)
        return str((root / normalized).resolve())

    manifest["CCPath"] = manifest["CC_ImagePath"].map(resolve)
    manifest["MLOPath"] = manifest["MLO_ImagePath"].map(resolve)
    missing_images = [
        value for value in [*manifest["CCPath"], *manifest["MLOPath"]]
        if not Path(value).is_file()
    ]
    if missing_images:
        raise FileNotFoundError(f"Step 15 source image is missing: {missing_images[0]}")

    try:
        from torch_geometric.explain import Explainer, GNNExplainer  # noqa: F401
    except Exception as error:
        raise RuntimeError("Step 15 requires the installed torch_geometric.explain API.") from error
    complete = json.loads(paths["complete_results"].read_text(encoding="utf-8"))
    if bool(complete.get("test_labels_used_for_training_selection_or_threshold")):
        raise RuntimeError("Step 15 refuses a checkpoint selected with Fold-3 test labels.")
    split = complete.get("split", {})
    if not bool(split.get("independent_test_set_present")):
        raise RuntimeError("Step 15 requires the independent Step 14 test protocol.")

    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "passed": True,
        "step": 15,
        "name": STEP15_NAME,
        "source_experiment": str(paths["source"]),
        "fold": 3,
        "test_pairs": int(len(manifest)),
        "test_positives": int(manifest["Target"].sum()),
        "test_negatives": int(len(manifest) - manifest["Target"].sum()),
        "gat_checkpoint": str(paths["gat_checkpoint"]),
        "gat_checkpoint_sha256": sha256_file(paths["gat_checkpoint"]),
        "efficientnet_checkpoint": str(paths["efficientnet_checkpoint"]),
        "efficientnet_checkpoint_sha256": sha256_file(paths["efficientnet_checkpoint"]),
        "gnnexplainer_epochs": int(args.step15_gnnexplainer_epochs),
        "gnnexplainer_repeats": int(args.step15_gnnexplainer_repeats),
        "representative_true_negatives": int(args.step15_tn_cases),
        "model_retraining": False,
        "predictions_changed": False,
        "vindr_used": False,
    }
    write_json(output_dir / "preflight.json", report)
    return paths, manifest, report


def _step15_select_cohort(
    manifest: pd.DataFrame,
    true_negative_count: int,
    maximum_cases: int | None,
) -> pd.DataFrame:
    frame = manifest.copy()
    prediction_column = "50/50 rank-normalized fusion_Prediction"
    frame["FusionPrediction"] = pd.to_numeric(
        frame[prediction_column], errors="raise"
    ).astype(int)
    frame["Outcome"] = np.select(
        [
            frame["Target"].eq(1) & frame["FusionPrediction"].eq(1),
            frame["Target"].eq(1) & frame["FusionPrediction"].eq(0),
            frame["Target"].eq(0) & frame["FusionPrediction"].eq(1),
        ],
        ["TP", "FN", "FP"],
        default="TN",
    )
    mandatory = frame[frame["Outcome"].isin(["TP", "FN", "FP"])].copy()
    true_negatives = frame[frame["Outcome"].eq("TN")].sort_values(
        ["FusionScore", "PairKey"]
    )
    count = min(int(true_negative_count), len(true_negatives))
    if count:
        positions = np.linspace(0, len(true_negatives) - 1, count).round().astype(int)
        selected_tn = true_negatives.iloc[np.unique(positions)].copy()
    else:
        selected_tn = true_negatives.iloc[0:0].copy()
    cohort = pd.concat([mandatory, selected_tn], ignore_index=True)
    outcome_order = pd.CategoricalDtype(["TP", "FN", "FP", "TN"], ordered=True)
    cohort["Outcome"] = cohort["Outcome"].astype(outcome_order)
    cohort = cohort.sort_values(["Outcome", "PairKey"]).reset_index(drop=True)
    if maximum_cases is not None:
        cohort = cohort.iloc[: int(maximum_cases)].copy()
    cohort["ExplanationIndex"] = np.arange(1, len(cohort) + 1)
    return cohort


def _step15_load_models(
    args: argparse.Namespace,
    paths: dict[str, Path],
) -> tuple[torch.device, PairedGATv2, Any, argparse.Namespace]:
    device = torch.device(
        args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    gat_checkpoint = torch.load(paths["gat_checkpoint"], map_location=device, weights_only=False)
    gat_model = PairedGATv2(
        input_dimension=2050,
        hidden_dimension=int(gat_checkpoint.get("hidden_dimension", args.hidden_dimension)),
        graph_layers=int(gat_checkpoint.get("graph_layers", args.graph_layers)),
        fusion_dimension=int(gat_checkpoint.get("fusion_dimension", args.fusion_dimension)),
        heads=4,
        dropout=float(gat_checkpoint.get("dropout", args.dropout)),
    ).to(device)
    gat_model.load_state_dict(gat_checkpoint["model_state"])
    gat_model.eval()

    efficientnet_pipeline = _build_embedded_efficientnet_namespace()
    efficientnet_checkpoint = torch.load(
        paths["efficientnet_checkpoint"], map_location=device, weights_only=False
    )
    efficientnet_model = efficientnet_pipeline.DualViewEfficientNetV2S(
        weights=None,
        fusion_dimension=512,
        dropout=0.30,
    ).to(device)
    efficientnet_model.load_state_dict(efficientnet_checkpoint["model_state"])
    # Checkpoint tensors do not store requires_grad flags.  Enable the same final
    # feature stage used during fine-tuning so Grad-CAM++ can differentiate the
    # malignant logit; optimizer steps are never created or applied in Step 15.
    efficientnet_model.set_phase("finetune")
    efficientnet_model.eval()
    return device, gat_model, efficientnet_model, efficientnet_pipeline


def _step15_single_graph_batch(graph: Any, device: torch.device) -> Any:
    from torch_geometric.data import Batch

    return Batch.from_data_list([graph]).to(device)


def _step15_load_pair_graphs(
    dataset: MammographyGraphPairDataset,
    pair_key: str,
    device: torch.device,
) -> tuple[Any, Any]:
    matches = dataset.pairs.index[dataset.pairs["PairKey"].astype(str).eq(str(pair_key))]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one graph pair for {pair_key}; found {len(matches)}.")
    item = dataset[int(matches[0])]
    return (
        _step15_single_graph_batch(item["cc"], device),
        _step15_single_graph_batch(item["mlo"], device),
    )


def _step15_prepare_image(
    pipeline: argparse.Namespace,
    path: Path,
    laterality: str,
    image_size: int = 384,
) -> tuple[np.ndarray, torch.Tensor, dict]:
    with Image.open(path) as image:
        raw = np.asarray(image.convert("L"), dtype=np.uint8)
    oriented = pipeline.standardize_orientation(raw, laterality)
    processed = pipeline.apply_clahe_preserving_zeros(oriented)
    tensor = pipeline.prepare_image_tensor(path, laterality, image_size, "original")
    height, width = processed.shape
    scale = min(float(image_size) / height, float(image_size) / width)
    resized_height = max(1, min(image_size, int(round(height * scale))))
    resized_width = max(1, min(image_size, int(round(width * scale))))
    geometry = {
        "height": height,
        "width": width,
        "resized_height": resized_height,
        "resized_width": resized_width,
        "y_start": (image_size - resized_height) // 2,
        "image_size": image_size,
    }
    return processed, tensor, geometry


def _step15_gradcam_plus_plus(
    model: Any,
    cc: torch.Tensor,
    mlo: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return malignant-logit Grad-CAM++ maps for both views of one breast."""
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def forward_hook(_module, _inputs, output):
        activations.append(output)
        output.register_hook(lambda gradient: gradients.append(gradient))

    handle = model.backbone.features[-1].register_forward_hook(forward_hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(cc, mlo)
        logits.reshape(-1)[0].backward()
        if not activations or not gradients:
            raise RuntimeError("Grad-CAM++ hooks did not capture activations/gradients.")
        activation = activations[-1].detach()
        gradient = gradients[-1].detach()
        gradient2 = gradient.pow(2)
        gradient3 = gradient2 * gradient
        denominator = 2.0 * gradient2 + (
            activation * gradient3
        ).sum(dim=(2, 3), keepdim=True)
        alpha = gradient2 / (denominator + 1e-8)
        weights = (alpha * torch.relu(gradient)).sum(dim=(2, 3), keepdim=True)
        maps = torch.relu((weights * activation).sum(dim=1, keepdim=True))
        maps = F.interpolate(
            maps,
            size=(cc.shape[-2], cc.shape[-1]),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)
        normalized = []
        for heatmap in maps:
            heatmap = heatmap - heatmap.min()
            maximum = heatmap.max()
            if float(maximum) > 0:
                heatmap = heatmap / maximum
            normalized.append(heatmap.detach().cpu().numpy().astype(np.float32))
        if len(normalized) != 2:
            raise RuntimeError(f"Expected two Grad-CAM++ maps; found {len(normalized)}.")
        return normalized[0], normalized[1], float(torch.sigmoid(logits[0]).item())
    finally:
        handle.remove()


def _step15_unpad_cam(
    square_cam: np.ndarray,
    geometry: dict,
) -> np.ndarray:
    y_start = int(geometry["y_start"])
    resized_height = int(geometry["resized_height"])
    resized_width = int(geometry["resized_width"])
    cropped = square_cam[y_start : y_start + resized_height, :resized_width]
    return cv2.resize(
        cropped,
        (int(geometry["width"]), int(geometry["height"])),
        interpolation=cv2.INTER_LINEAR,
    ).astype(np.float32)


def _step15_cam_overlay(image: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
    base = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB).astype(np.float32) / 255.0
    colored = plt.get_cmap("jet")(np.clip(heatmap, 0.0, 1.0))[..., :3]
    alpha = (0.15 + 0.45 * np.clip(heatmap, 0.0, 1.0))[..., None]
    return np.clip((1.0 - alpha) * base + alpha * colored, 0.0, 1.0)


def _step15_efficientnet_probability(
    model: Any,
    cc: torch.Tensor,
    mlo: torch.Tensor,
) -> float:
    with torch.no_grad():
        return float(torch.sigmoid(model(cc, mlo)[0]).item())


def _step15_cam_fidelity(
    model: Any,
    cc: torch.Tensor,
    mlo: torch.Tensor,
    cc_cam: np.ndarray,
    mlo_cam: np.ndarray,
    fraction: float = 0.10,
) -> dict:
    original = _step15_efficientnet_probability(model, cc, mlo)
    black = torch.tensor(
        [
            (0.0 - 0.485) / 0.229,
            (0.0 - 0.456) / 0.224,
            (0.0 - 0.406) / 0.225,
        ],
        device=cc.device,
        dtype=cc.dtype,
    ).view(1, 3, 1, 1)

    def occlude(tensor: torch.Tensor, cam: np.ndarray) -> torch.Tensor:
        threshold = float(np.quantile(cam, 1.0 - fraction))
        mask = torch.from_numpy(cam >= threshold).to(tensor.device).view(1, 1, *cam.shape)
        return torch.where(mask, black, tensor)

    cc_occluded = occlude(cc, cc_cam)
    mlo_occluded = occlude(mlo, mlo_cam)
    cc_probability = _step15_efficientnet_probability(model, cc_occluded, mlo)
    mlo_probability = _step15_efficientnet_probability(model, cc, mlo_occluded)
    both_probability = _step15_efficientnet_probability(model, cc_occluded, mlo_occluded)
    return {
        "EfficientNetOriginalProbability": original,
        "EfficientNetCCOccludedProbability": cc_probability,
        "EfficientNetMLOOccludedProbability": mlo_probability,
        "EfficientNetBothOccludedProbability": both_probability,
        "EfficientNetCCFidelityDrop": original - cc_probability,
        "EfficientNetMLOFidelityDrop": original - mlo_probability,
        "EfficientNetBothFidelityDrop": original - both_probability,
    }


class _Step15SingleViewGATWrapper(nn.Module):
    """Explain one view while holding the other view embedding fixed."""

    def __init__(self, model: PairedGATv2, fixed_embedding: torch.Tensor, view: str):
        super().__init__()
        self.model = model
        self.register_buffer("fixed_embedding", fixed_embedding.detach())
        self.view = str(view).upper()

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if batch is None:
            batch = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        graph = argparse.Namespace(x=x, edge_index=edge_index, batch=batch)
        target_embedding, _ = self.model.encoder(graph)
        if self.view == "CC":
            cc_embedding, mlo_embedding = target_embedding, self.fixed_embedding
        elif self.view == "MLO":
            cc_embedding, mlo_embedding = self.fixed_embedding, target_embedding
        else:
            raise ValueError(self.view)
        fused = torch.cat(
            [
                cc_embedding,
                mlo_embedding,
                torch.abs(cc_embedding - mlo_embedding),
                cc_embedding * mlo_embedding,
            ],
            dim=1,
        )
        return self.model.fusion(fused).squeeze(-1)


def _step15_gnn_explanation_once(
    model: PairedGATv2,
    target_graph: Any,
    other_graph: Any,
    view: str,
    epochs: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    from torch_geometric.explain import Explainer, GNNExplainer

    set_seed(seed)
    with torch.no_grad():
        fixed_embedding, _ = model.encoder(other_graph)
    wrapper = _Step15SingleViewGATWrapper(model, fixed_embedding, view).to(target_graph.x.device)
    wrapper.eval()
    explainer = Explainer(
        model=wrapper,
        algorithm=GNNExplainer(epochs=int(epochs), lr=0.01),
        explanation_type="model",
        node_mask_type="object",
        edge_mask_type="object",
        model_config={
            "mode": "binary_classification",
            "task_level": "graph",
            "return_type": "raw",
        },
    )
    explanation = explainer(
        target_graph.x,
        target_graph.edge_index,
        batch=target_graph.batch,
    )
    if explanation.node_mask is None or explanation.edge_mask is None:
        raise RuntimeError("GNNExplainer did not return both node and edge masks.")
    node_mask = explanation.node_mask.detach().cpu().numpy().reshape(target_graph.x.shape[0], -1).mean(axis=1)
    edge_mask = explanation.edge_mask.detach().cpu().numpy().astype(np.float32)
    node_mask = np.maximum(node_mask, 0.0)
    if float(node_mask.max()) > 0:
        node_mask = node_mask / float(node_mask.max())
    edge_mask = np.maximum(edge_mask, 0.0)
    if float(edge_mask.max()) > 0:
        edge_mask = edge_mask / float(edge_mask.max())
    return node_mask.astype(np.float32), edge_mask.astype(np.float32)


def _step15_gat_attention(
    model: PairedGATv2,
    graph: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract final-layer GATv2 edge attention and learned pool attention."""
    with torch.no_grad():
        node_features = F.gelu(model.encoder.input_projection(graph.x))
        final_edges = graph.edge_index
        final_alpha = None
        for convolution, normalization in zip(
            model.encoder.convolutions, model.encoder.normalizations
        ):
            residual = node_features
            update, attention = convolution(
                node_features,
                graph.edge_index,
                return_attention_weights=True,
            )
            final_edges, final_alpha = attention
            node_features = normalization(residual + F.gelu(update))
        _, pool_attention = model.encoder.pool(node_features, graph.batch)
    if final_alpha is None:
        raise RuntimeError("GATv2 did not return attention weights.")
    return (
        pool_attention.detach().cpu().numpy().astype(np.float32),
        final_edges.detach().cpu().numpy().astype(np.int64),
        final_alpha.mean(dim=1).detach().cpu().numpy().astype(np.float32),
        node_features.detach().cpu().numpy().astype(np.float32),
    )


def _step15_gnn_fidelity(
    model: PairedGATv2,
    cc_graph: Any,
    mlo_graph: Any,
    cc_importance: np.ndarray,
    mlo_importance: np.ndarray,
    fraction: float = 0.10,
) -> dict:
    with torch.no_grad():
        original = float(torch.sigmoid(model(cc_graph, mlo_graph)[0]).item())

    def masked(graph: Any, importance: np.ndarray) -> Any:
        copied = graph.clone()
        count = max(1, int(math.ceil(len(importance) * fraction)))
        indices = np.argsort(importance)[-count:]
        copied.x[torch.as_tensor(indices, device=copied.x.device)] = 0.0
        return copied

    cc_masked = masked(cc_graph, cc_importance)
    mlo_masked = masked(mlo_graph, mlo_importance)
    with torch.no_grad():
        cc_probability = float(torch.sigmoid(model(cc_masked, mlo_graph)[0]).item())
        mlo_probability = float(torch.sigmoid(model(cc_graph, mlo_masked)[0]).item())
        both_probability = float(torch.sigmoid(model(cc_masked, mlo_masked)[0]).item())
    return {
        "GATv2OriginalProbability": original,
        "GATv2CCOccludedProbability": cc_probability,
        "GATv2MLOOccludedProbability": mlo_probability,
        "GATv2BothOccludedProbability": both_probability,
        "GATv2CCFidelityDrop": original - cc_probability,
        "GATv2MLOFidelityDrop": original - mlo_probability,
        "GATv2BothFidelityDrop": original - both_probability,
    }


def _step15_rank_correlation(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first, dtype=np.float64).reshape(-1)
    second = np.asarray(second, dtype=np.float64).reshape(-1)
    if first.size != second.size or first.size < 2:
        return float("nan")
    first_rank = pd.Series(first).rank(method="average").to_numpy(dtype=np.float64)
    second_rank = pd.Series(second).rank(method="average").to_numpy(dtype=np.float64)
    if float(np.std(first_rank)) == 0.0 or float(np.std(second_rank)) == 0.0:
        return 1.0 if np.allclose(first, second) else 0.0
    return float(np.corrcoef(first_rank, second_rank)[0, 1])


def _step15_explain_graph_view(
    model: PairedGATv2,
    target_graph: Any,
    other_graph: Any,
    view: str,
    epochs: int,
    repeats: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    node_masks = []
    edge_masks = []
    for repeat in range(int(repeats)):
        node_mask, edge_mask = _step15_gnn_explanation_once(
            model,
            target_graph,
            other_graph,
            view,
            epochs,
            seed + repeat,
        )
        node_masks.append(node_mask)
        edge_masks.append(edge_mask)
    node_stability = (
        _step15_rank_correlation(node_masks[0], node_masks[1])
        if len(node_masks) > 1 else float("nan")
    )
    edge_stability = (
        _step15_rank_correlation(edge_masks[0], edge_masks[1])
        if len(edge_masks) > 1 else float("nan")
    )
    return (
        np.mean(np.stack(node_masks), axis=0).astype(np.float32),
        np.mean(np.stack(edge_masks), axis=0).astype(np.float32),
        node_stability,
        edge_stability,
    )


def _step15_display_scale(image: np.ndarray, maximum: int = 1200) -> tuple[np.ndarray, float]:
    height, width = image.shape[:2]
    scale = min(1.0, float(maximum) / max(height, width))
    if scale == 1.0:
        return image, 1.0
    resized = cv2.resize(
        image,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def _step15_cam_overlay_display(image: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
    display_image, scale = _step15_display_scale(image)
    if scale != 1.0:
        heatmap = cv2.resize(
            heatmap,
            (display_image.shape[1], display_image.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )
    return _step15_cam_overlay(display_image, heatmap)


def _step15_graph_panel(
    axis: Any,
    image: np.ndarray,
    xy: np.ndarray,
    node_importance: np.ndarray,
    edge_index: np.ndarray,
    edge_importance: np.ndarray,
    title: str,
) -> None:
    displayed, scale = _step15_display_scale(image)
    axis.imshow(displayed, cmap="gray", vmin=0, vmax=255)
    centers = (np.asarray(xy, dtype=np.float32) + PATCH_SIZE / 2.0) * scale
    node_importance = np.asarray(node_importance, dtype=np.float32).reshape(-1)
    if node_importance.size != centers.shape[0]:
        raise RuntimeError("Node-importance size does not match patch coordinates.")
    if edge_index.shape[1] == len(edge_importance) and len(edge_importance):
        edge_count = min(30, len(edge_importance))
        important_edges = np.argsort(edge_importance)[-edge_count:]
        for edge_id in important_edges:
            source = int(edge_index[0, edge_id])
            target = int(edge_index[1, edge_id])
            if source >= len(centers) or target >= len(centers):
                continue
            strength = float(edge_importance[edge_id])
            axis.plot(
                [centers[source, 0], centers[target, 0]],
                [centers[source, 1], centers[target, 1]],
                color="#00E5FF",
                linewidth=0.4 + 2.0 * strength,
                alpha=0.15 + 0.65 * strength,
            )
    sizes = 12.0 + 85.0 * np.clip(node_importance, 0.0, 1.0)
    axis.scatter(
        centers[:, 0],
        centers[:, 1],
        c=node_importance,
        s=sizes,
        cmap="autumn",
        vmin=0.0,
        vmax=1.0,
        edgecolors="white",
        linewidths=0.25,
        alpha=0.80,
    )
    axis.set_title(title, fontsize=10, fontweight="bold")
    axis.axis("off")


def _step15_load_xy(feature_file: h5py.File, image_key: str) -> np.ndarray:
    return feature_file[f"images/{image_key}/xy"][:].astype(np.float32)


def _step15_original_edge_subset(
    returned_edges: np.ndarray,
    returned_attention: np.ndarray,
    original_edges: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove GAT self-loops and retain attention aligned to original directed edges."""
    lookup: dict[tuple[int, int], list[float]] = {}
    for index in range(returned_edges.shape[1]):
        key = (int(returned_edges[0, index]), int(returned_edges[1, index]))
        lookup.setdefault(key, []).append(float(returned_attention[index]))
    aligned = np.asarray(
        [
            float(np.mean(lookup.get((int(source), int(target)), [0.0])))
            for source, target in original_edges.T
        ],
        dtype=np.float32,
    )
    if float(aligned.max(initial=0.0)) > 0:
        aligned = aligned / float(aligned.max())
    return original_edges, aligned


def _step15_save_case_figure(
    output_path: Path,
    row: pd.Series,
    cc_image: np.ndarray,
    mlo_image: np.ndarray,
    cc_cam: np.ndarray,
    mlo_cam: np.ndarray,
    cc_xy: np.ndarray,
    mlo_xy: np.ndarray,
    cc_node: np.ndarray,
    mlo_node: np.ndarray,
    cc_edges: np.ndarray,
    mlo_edges: np.ndarray,
    cc_edge: np.ndarray,
    mlo_edge: np.ndarray,
    cc_pool: np.ndarray,
    mlo_pool: np.ndarray,
    cc_gat_edges: np.ndarray,
    mlo_gat_edges: np.ndarray,
    cc_gat_edge: np.ndarray,
    mlo_gat_edge: np.ndarray,
    metrics: dict,
) -> None:
    figure, axes = plt.subplots(3, 2, figsize=(12, 17))
    axes[0, 0].imshow(_step15_cam_overlay_display(cc_image, cc_cam))
    axes[0, 0].set_title("CC — EfficientNetV2-S Grad-CAM++", fontweight="bold")
    axes[0, 1].imshow(_step15_cam_overlay_display(mlo_image, mlo_cam))
    axes[0, 1].set_title("MLO — EfficientNetV2-S Grad-CAM++", fontweight="bold")
    for axis in axes[0]:
        axis.axis("off")
    _step15_graph_panel(
        axes[1, 0], cc_image, cc_xy, cc_node, cc_edges, cc_edge,
        "CC — GNNExplainer nodes and edges",
    )
    _step15_graph_panel(
        axes[1, 1], mlo_image, mlo_xy, mlo_node, mlo_edges, mlo_edge,
        "MLO — GNNExplainer nodes and edges",
    )
    _step15_graph_panel(
        axes[2, 0], cc_image, cc_xy, cc_pool, cc_gat_edges, cc_gat_edge,
        "CC — GATv2 learned attention",
    )
    _step15_graph_panel(
        axes[2, 1], mlo_image, mlo_xy, mlo_pool, mlo_gat_edges, mlo_gat_edge,
        "MLO — GATv2 learned attention",
    )
    gat_contribution = 0.5 * float(row["GATv2ReferenceRank"])
    efficientnet_contribution = 0.5 * float(row["EfficientNetReferenceRank"])
    figure.suptitle(
        f"{row['Outcome']} | Target={int(row['Target'])} | "
        f"Fusion prediction={int(row['FusionPrediction'])}\n"
        f"StudyId={row['StudyId']} | Breast={row['Laterality']} | Pair={row['PairKey']}",
        fontsize=13,
        fontweight="bold",
    )
    figure.text(
        0.5,
        0.012,
        "Fusion explanation: "
        f"0.5×GAT rank ({float(row['GATv2ReferenceRank']):.4f})={gat_contribution:.4f} + "
        f"0.5×EfficientNet rank ({float(row['EfficientNetReferenceRank']):.4f})="
        f"{efficientnet_contribution:.4f} → score={float(row['FusionScore']):.4f}; "
        f"threshold={float(metrics['FusionThreshold']):.4f}",
        ha="center",
        fontsize=10,
    )
    figure.tight_layout(rect=(0, 0.035, 1, 0.955))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _step15_save_fusion_plot(cohort: pd.DataFrame, threshold: float, output_path: Path) -> None:
    ordered = cohort.sort_values(["Outcome", "FusionScore", "PairKey"]).reset_index(drop=True)
    first = 0.5 * ordered["GATv2ReferenceRank"].to_numpy(dtype=np.float64)
    second = 0.5 * ordered["EfficientNetReferenceRank"].to_numpy(dtype=np.float64)
    positions = np.arange(len(ordered))
    figure_height = max(6.0, 0.24 * len(ordered) + 2.5)
    figure, axis = plt.subplots(figsize=(11, figure_height))
    axis.barh(positions, first, color="#0B3C6F", label="0.5 × GATv2 reference rank")
    axis.barh(
        positions,
        second,
        left=first,
        color="#18A0AE",
        label="0.5 × EfficientNetV2-S reference rank",
    )
    axis.axvline(threshold, color="#D94B2B", linestyle="--", linewidth=2, label="Frozen threshold")
    axis.set_yticks(
        positions,
        [f"{value.Outcome} | {value.PairKey}" for value in ordered.itertuples()],
        fontsize=7,
    )
    axis.set_xlim(0, 1.02)
    axis.invert_yaxis()
    axis.set_xlabel("Fusion score contribution")
    axis.set_title("Step 15 — Transparent 50/50 Fusion Contributions", fontweight="bold")
    axis.grid(axis="x", alpha=0.25)
    axis.legend(loc="lower right")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _step15_recover_rows(
    group: h5py.Group,
    row: pd.Series,
    node_rows: list[dict],
    edge_rows: list[dict],
) -> None:
    for view in ("CC", "MLO"):
        view_group = group[view]
        xy = view_group["xy"][:]
        node = view_group["gnnexplainer_node"][:]
        pool = view_group["gat_pool_attention"][:]
        for index in range(len(node)):
            node_rows.append(
                {
                    "PairKey": row["PairKey"],
                    "StudyId": row["StudyId"],
                    "Laterality": row["Laterality"],
                    "Outcome": str(row["Outcome"]),
                    "View": view,
                    "NodeIndex": index,
                    "PatchX": int(xy[index, 0]),
                    "PatchY": int(xy[index, 1]),
                    "GNNExplainerImportance": float(node[index]),
                    "GATPoolAttention": float(pool[index]),
                }
            )
        edges = view_group["edge_index"][:]
        edge_mask = view_group["gnnexplainer_edge"][:]
        gat_edge = view_group["gat_edge_attention"][:]
        top = np.argsort(np.maximum(edge_mask, gat_edge))[-min(20, len(edge_mask)) :]
        for edge_id in top:
            edge_rows.append(
                {
                    "PairKey": row["PairKey"],
                    "StudyId": row["StudyId"],
                    "Laterality": row["Laterality"],
                    "Outcome": str(row["Outcome"]),
                    "View": view,
                    "SourceNode": int(edges[0, edge_id]),
                    "TargetNode": int(edges[1, edge_id]),
                    "GNNExplainerImportance": float(edge_mask[edge_id]),
                    "GATv2Attention": float(gat_edge[edge_id]),
                }
            )


def _step15_summary_report(
    output_dir: Path,
    cohort: pd.DataFrame,
    metrics: pd.DataFrame,
    preflight: dict,
    fusion_threshold: float,
) -> None:
    numeric_columns = [
        "EfficientNetBothFidelityDrop",
        "GATv2BothFidelityDrop",
        "GradCAM_CC_Stability",
        "GradCAM_MLO_Stability",
        "GNNExplainer_CC_NodeStability",
        "GNNExplainer_MLO_NodeStability",
        "GNNExplainer_CC_EdgeStability",
        "GNNExplainer_MLO_EdgeStability",
    ]
    summary_rows = []
    for outcome, group in metrics.groupby("Outcome", observed=True):
        result = {"Outcome": str(outcome), "Cases": int(len(group))}
        for column in numeric_columns:
            values = pd.to_numeric(group[column], errors="coerce")
            result[f"{column}_Mean"] = float(values.mean()) if values.notna().any() else float("nan")
            result[f"{column}_SD"] = float(values.std(ddof=1)) if values.notna().sum() > 1 else float("nan")
        summary_rows.append(result)
    quantitative = pd.DataFrame(summary_rows)
    quantitative.to_csv(output_dir / "explanation_quality_by_outcome.csv", index=False)
    outcome_counts = cohort["Outcome"].astype(str).value_counts().to_dict()
    overall = {
        column: float(pd.to_numeric(metrics[column], errors="coerce").mean())
        for column in numeric_columns
    }
    payload = {
        "step": 15,
        "name": STEP15_NAME,
        "source": preflight,
        "cohort_cases": int(len(cohort)),
        "outcome_counts": {key: int(value) for key, value in outcome_counts.items()},
        "fusion_threshold": float(fusion_threshold),
        "overall_explanation_quality_means": overall,
        "model_retraining": False,
        "final_predictions_changed": False,
        "interpretation": {
            "positive_fidelity_drop": (
                "Removing the most important regions reduced the malignant score; "
                "larger positive values support faithfulness."
            ),
            "stability": (
                "Spearman rank correlation; values closer to 1 indicate more stable explanations."
            ),
            "attention_warning": (
                "GATv2 attention is a supporting visualization and is not treated as "
                "a sufficient causal explanation."
            ),
            "localization_limitation": (
                "No lesion bounding-box localization metric is claimed because the retained "
                "Mammo-tr classification manifest does not provide verified lesion boxes."
            ),
        },
    }
    write_json(output_dir / "step15_complete_results.json", payload)
    lines = [
        "STEP 15 - MULTILEVEL EXPLAINABILITY ANALYSIS",
        "=" * 58,
        "Frozen source: Step 14 independent Fold-3 experiment",
        "Model retraining: NO",
        "Predictions or threshold modified: NO",
        f"Explained cases: {len(cohort)}",
        f"Outcome counts: {json.dumps(payload['outcome_counts'], sort_keys=True)}",
        f"Frozen fusion threshold: {fusion_threshold:.6f}",
        "",
        "METHODS",
        "EfficientNetV2-S: malignant-logit Grad-CAM++ for CC and MLO",
        "GATv2: view-specific GNNExplainer node and edge masks",
        "GATv2 supporting visualization: final-layer edge and pooling attention",
        "Fusion: explicit 0.5 x GATv2 rank + 0.5 x EfficientNet rank",
        "Fidelity: score change after removing top 10% important pixels/nodes",
        "Stability: explanation rank correlation across perturbation/repeated runs",
        "",
        "OVERALL MEAN EXPLANATION CHECKS",
    ]
    for key, value in overall.items():
        lines.append(f"{key}: {value:.4f}" if np.isfinite(value) else f"{key}: not estimated")
    lines.extend(
        [
            "",
            "IMPORTANT LIMITATIONS",
            "Attention weights are supporting visualizations, not causal proof.",
            "Heatmaps are post-hoc model explanations, not lesion segmentations.",
            "No localization accuracy is claimed without verified lesion bounding boxes.",
        ]
    )
    (output_dir / "step15_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def run_step15_multilevel_xai(args: argparse.Namespace) -> None:
    from tqdm.auto import tqdm

    root = Path(args.data_root).resolve()
    output_dir = Path(
        args.step15_output
        if args.step15_output
        else root / "results" / "step15_multilevel_xai"
    ).resolve()
    print("=" * 78, flush=True)
    print("STEP 15 - MULTILEVEL XAI: GATv2 + EfficientNetV2-S + Fusion", flush=True)
    print("Frozen source: Step 14 independent Fold-3 models | Retraining: NO", flush=True)
    print("=" * 78, flush=True)
    _step15_stage(1, 7, "verify frozen Step 14 checkpoints and Fold-3 identities")
    paths, manifest, preflight = _step15_preflight(root, output_dir, args)
    if args.preflight_only:
        print("Step 15 preflight passed. No explanation or model training was run.", flush=True)
        print(f"Preflight: {output_dir / 'preflight.json'}", flush=True)
        return

    _step15_stage(2, 7, "select all malignant/errors plus representative true negatives")
    cohort = _step15_select_cohort(
        manifest,
        args.step15_tn_cases,
        args.step15_max_cases,
    )
    cohort.to_csv(output_dir / "explanation_cohort.csv", index=False, encoding="utf-8-sig")
    _step15_stage(3, 7, "load frozen GATv2 and EfficientNetV2-S checkpoints")
    device, gat_model, efficientnet_model, efficientnet_pipeline = _step15_load_models(
        args, paths
    )
    complete = json.loads(paths["complete_results"].read_text(encoding="utf-8"))
    fusion_threshold = float(complete["fusion"]["frozen_threshold"])
    graph_dataset = MammographyGraphPairDataset(
        root / "results" / "step6_graph_construction", folds=[3]
    )
    graph_config = json.loads(paths["graph_config"].read_text(encoding="utf-8"))
    feature_path = Path(graph_config["step5_feature_file"])
    case_dir = output_dir / "case_figures"
    case_dir.mkdir(parents=True, exist_ok=True)
    h5_path = output_dir / "explanations.h5"
    metrics_rows: list[dict] = []
    node_rows: list[dict] = []
    edge_rows: list[dict] = []

    _step15_stage(4, 7, "generate Grad-CAM++, GNNExplainer, and GATv2 attention")
    try:
        with h5py.File(feature_path, "r") as features, h5py.File(h5_path, "a") as explanations:
            explanations.attrs["step"] = 15
            explanations.attrs["source_experiment"] = STEP15_SOURCE_DIR
            explanations.attrs["gnnexplainer_epochs"] = int(args.step15_gnnexplainer_epochs)
            explanations.attrs["gnnexplainer_repeats"] = int(args.step15_gnnexplainer_repeats)
            for _, row in tqdm(
                cohort.iterrows(),
                total=len(cohort),
                desc="Step 15 explanation cases",
                unit="case",
                dynamic_ncols=True,
            ):
                pair_key = str(row["PairKey"])
                safe_name = f"{int(row['ExplanationIndex']):03d}_{row['Outcome']}_{pair_key}.png"
                figure_path = case_dir / safe_name
                if (
                    pair_key in explanations
                    and bool(explanations[pair_key].attrs.get("complete", False))
                    and figure_path.is_file()
                ):
                    group = explanations[pair_key]
                    metrics_rows.append(json.loads(str(group.attrs["metrics_json"])))
                    _step15_recover_rows(group, row, node_rows, edge_rows)
                    continue

                cc_image, cc_tensor, cc_geometry = _step15_prepare_image(
                    efficientnet_pipeline, Path(str(row["CCPath"])), str(row["Laterality"])
                )
                mlo_image, mlo_tensor, mlo_geometry = _step15_prepare_image(
                    efficientnet_pipeline, Path(str(row["MLOPath"])), str(row["Laterality"])
                )
                cc_tensor = cc_tensor.unsqueeze(0).to(device)
                mlo_tensor = mlo_tensor.unsqueeze(0).to(device)
                cc_cam_square, mlo_cam_square, efficientnet_probability = _step15_gradcam_plus_plus(
                    efficientnet_model, cc_tensor, mlo_tensor
                )
                perturbation = 0.01
                cc_cam_repeat, mlo_cam_repeat, _ = _step15_gradcam_plus_plus(
                    efficientnet_model,
                    cc_tensor + perturbation,
                    mlo_tensor + perturbation,
                )
                cc_cam = _step15_unpad_cam(cc_cam_square, cc_geometry)
                mlo_cam = _step15_unpad_cam(mlo_cam_square, mlo_geometry)
                cam_fidelity = _step15_cam_fidelity(
                    efficientnet_model,
                    cc_tensor,
                    mlo_tensor,
                    cc_cam_square,
                    mlo_cam_square,
                )

                cc_graph, mlo_graph = _step15_load_pair_graphs(graph_dataset, pair_key, device)
                cc_node, cc_edge, cc_node_stability, cc_edge_stability = _step15_explain_graph_view(
                    gat_model,
                    cc_graph,
                    mlo_graph,
                    "CC",
                    args.step15_gnnexplainer_epochs,
                    args.step15_gnnexplainer_repeats,
                    args.seed + int(row["ExplanationIndex"]) * 10,
                )
                mlo_node, mlo_edge, mlo_node_stability, mlo_edge_stability = _step15_explain_graph_view(
                    gat_model,
                    mlo_graph,
                    cc_graph,
                    "MLO",
                    args.step15_gnnexplainer_epochs,
                    args.step15_gnnexplainer_repeats,
                    args.seed + int(row["ExplanationIndex"]) * 10 + 2,
                )
                cc_pool, cc_gat_returned_edges, cc_gat_returned_attention, _ = _step15_gat_attention(
                    gat_model, cc_graph
                )
                mlo_pool, mlo_gat_returned_edges, mlo_gat_returned_attention, _ = _step15_gat_attention(
                    gat_model, mlo_graph
                )
                cc_pool_normalized = cc_pool / max(float(cc_pool.max()), 1e-12)
                mlo_pool_normalized = mlo_pool / max(float(mlo_pool.max()), 1e-12)
                cc_original_edges = cc_graph.edge_index.detach().cpu().numpy().astype(np.int64)
                mlo_original_edges = mlo_graph.edge_index.detach().cpu().numpy().astype(np.int64)
                cc_gat_edges, cc_gat_edge = _step15_original_edge_subset(
                    cc_gat_returned_edges,
                    cc_gat_returned_attention,
                    cc_original_edges,
                )
                mlo_gat_edges, mlo_gat_edge = _step15_original_edge_subset(
                    mlo_gat_returned_edges,
                    mlo_gat_returned_attention,
                    mlo_original_edges,
                )
                graph_fidelity = _step15_gnn_fidelity(
                    gat_model, cc_graph, mlo_graph, cc_node, mlo_node
                )
                cc_xy = _step15_load_xy(features, str(row["CCImageKey"]))
                mlo_xy = _step15_load_xy(features, str(row["MLOImageKey"]))
                metrics = {
                    "PairKey": pair_key,
                    "StudyId": str(row["StudyId"]),
                    "Laterality": str(row["Laterality"]),
                    "Target": int(row["Target"]),
                    "Outcome": str(row["Outcome"]),
                    "FusionPrediction": int(row["FusionPrediction"]),
                    "GATv2Score": float(row["GATv2Score"]),
                    "EfficientNetScore": float(row["EfficientNetScore"]),
                    "EfficientNetRecomputedProbability": efficientnet_probability,
                    "FusionScore": float(row["FusionScore"]),
                    "FusionThreshold": fusion_threshold,
                    "GATv2Contribution": 0.5 * float(row["GATv2ReferenceRank"]),
                    "EfficientNetContribution": 0.5 * float(row["EfficientNetReferenceRank"]),
                    "GradCAM_CC_Stability": _step15_rank_correlation(cc_cam_square, cc_cam_repeat),
                    "GradCAM_MLO_Stability": _step15_rank_correlation(mlo_cam_square, mlo_cam_repeat),
                    "GNNExplainer_CC_NodeStability": cc_node_stability,
                    "GNNExplainer_MLO_NodeStability": mlo_node_stability,
                    "GNNExplainer_CC_EdgeStability": cc_edge_stability,
                    "GNNExplainer_MLO_EdgeStability": mlo_edge_stability,
                    **cam_fidelity,
                    **graph_fidelity,
                    "Figure": str(figure_path),
                }
                _step15_save_case_figure(
                    figure_path,
                    row,
                    cc_image,
                    mlo_image,
                    cc_cam,
                    mlo_cam,
                    cc_xy,
                    mlo_xy,
                    cc_node,
                    mlo_node,
                    cc_original_edges,
                    mlo_original_edges,
                    cc_edge,
                    mlo_edge,
                    cc_pool_normalized,
                    mlo_pool_normalized,
                    cc_gat_edges,
                    mlo_gat_edges,
                    cc_gat_edge,
                    mlo_gat_edge,
                    metrics,
                )
                if pair_key in explanations:
                    del explanations[pair_key]
                group = explanations.create_group(pair_key)
                group.attrs["metrics_json"] = json.dumps(metrics)
                for view, values in {
                    "CC": {
                        "xy": cc_xy,
                        "gradcam_plus_plus": cc_cam,
                        "edge_index": cc_original_edges,
                        "gnnexplainer_node": cc_node,
                        "gnnexplainer_edge": cc_edge,
                        "gat_pool_attention": cc_pool_normalized,
                        "gat_edge_attention": cc_gat_edge,
                    },
                    "MLO": {
                        "xy": mlo_xy,
                        "gradcam_plus_plus": mlo_cam,
                        "edge_index": mlo_original_edges,
                        "gnnexplainer_node": mlo_node,
                        "gnnexplainer_edge": mlo_edge,
                        "gat_pool_attention": mlo_pool_normalized,
                        "gat_edge_attention": mlo_gat_edge,
                    },
                }.items():
                    view_group = group.create_group(view)
                    for name, value in values.items():
                        view_group.create_dataset(name, data=value, compression="lzf")
                group.attrs["complete"] = True
                explanations.flush()
                metrics_rows.append(metrics)
                _step15_recover_rows(group, row, node_rows, edge_rows)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    finally:
        graph_dataset.close()

    _step15_stage(5, 7, "save fidelity, stability, node, and edge tables")
    metrics_frame = pd.DataFrame(metrics_rows).sort_values(["Outcome", "PairKey"])
    metrics_frame.to_csv(output_dir / "explanation_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(node_rows).to_csv(output_dir / "node_importance.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(edge_rows).to_csv(output_dir / "top_edge_importance.csv", index=False, encoding="utf-8-sig")
    fusion_columns = [
        "PairKey", "StudyId", "Laterality", "Target", "Outcome", "FusionPrediction",
        "GATv2Score", "EfficientNetScore", "GATv2ReferenceRank",
        "EfficientNetReferenceRank", "FusionScore",
    ]
    cohort[fusion_columns].assign(
        GATv2Contribution=0.5 * cohort["GATv2ReferenceRank"],
        EfficientNetContribution=0.5 * cohort["EfficientNetReferenceRank"],
        FrozenFusionThreshold=fusion_threshold,
    ).to_csv(output_dir / "fusion_contributions.csv", index=False, encoding="utf-8-sig")
    _step15_stage(6, 7, "save aggregate fusion and explanation-quality figures")
    _step15_save_fusion_plot(cohort, fusion_threshold, output_dir / "fusion_contributions.png")
    _step15_stage(7, 7, "save compact Step 15 report")
    _step15_summary_report(output_dir, cohort, metrics_frame, preflight, fusion_threshold)
    print(f"Step 15 complete: {output_dir}", flush=True)


# =============================================================================
# STEP 15.1 - DETERMINISTIC GATV2 NODE ATTRIBUTION
# =============================================================================
STEP151_NAME = "Deterministic GATv2 Node Attribution"


def _step151_stage(stage: int, total: int, label: str) -> None:
    print(
        f"[{terminal_progress_bar(stage, total, width=24)}] "
        f"Step 15.1 stage {stage}/{total} | {label}",
        flush=True,
    )


def _step151_load_gatv2(
    args: argparse.Namespace,
    checkpoint_path: Path,
) -> tuple[torch.device, PairedGATv2]:
    device = torch.device(
        args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = PairedGATv2(
        input_dimension=2050,
        hidden_dimension=int(checkpoint.get("hidden_dimension", args.hidden_dimension)),
        graph_layers=int(checkpoint.get("graph_layers", args.graph_layers)),
        fusion_dimension=int(checkpoint.get("fusion_dimension", args.fusion_dimension)),
        heads=4,
        dropout=float(checkpoint.get("dropout", args.dropout)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return device, model


def _step151_integrated_gradients(
    model: PairedGATv2,
    target_graph: Any,
    other_graph: Any,
    view: str,
    steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate visual-feature gradients while preserving anatomical coordinates."""
    actual = target_graph.x.detach()
    baseline = actual.clone()
    baseline[:, :2048] = 0.0
    delta = actual - baseline
    total_gradient = torch.zeros_like(actual)
    # Midpoint integration avoids endpoints and is deterministic.
    for index in range(int(steps)):
        alpha = (float(index) + 0.5) / float(steps)
        interpolated = (baseline + alpha * delta).detach().requires_grad_(True)
        graph = target_graph.clone()
        graph.x = interpolated
        if str(view).upper() == "CC":
            logit = model(graph, other_graph).reshape(-1)[0]
        elif str(view).upper() == "MLO":
            logit = model(other_graph, graph).reshape(-1)[0]
        else:
            raise ValueError(view)
        gradient = torch.autograd.grad(logit, interpolated, retain_graph=False)[0]
        total_gradient += gradient.detach()
    attribution = delta * (total_gradient / float(steps))
    visual_attribution = attribution[:, :2048]
    signed = visual_attribution.sum(dim=1)
    importance = visual_attribution.abs().sum(dim=1)
    importance = importance / torch.clamp(importance.max(), min=1e-12)
    return (
        importance.detach().cpu().numpy().astype(np.float32),
        signed.detach().cpu().numpy().astype(np.float32),
    )


def _step151_perturb_graph(
    graph: Any,
    perturbation: float,
    seed: int,
) -> Any:
    perturbed = graph.clone()
    generator = torch.Generator(device=graph.x.device)
    generator.manual_seed(int(seed))
    noise = torch.randn(
        graph.x[:, :2048].shape,
        generator=generator,
        device=graph.x.device,
        dtype=graph.x.dtype,
    )
    visual = graph.x[:, :2048]
    scale = torch.clamp(visual.abs(), min=1e-3)
    perturbed.x[:, :2048] = visual + float(perturbation) * scale * noise
    # The final two coordinate columns are deliberately unchanged.
    return perturbed


def _step151_visual_only_fidelity(
    model: PairedGATv2,
    cc_graph: Any,
    mlo_graph: Any,
    cc_importance: np.ndarray,
    mlo_importance: np.ndarray,
    fraction: float = 0.10,
) -> dict:
    """Ablate visual features of top nodes without moving their graph coordinates."""
    with torch.no_grad():
        original = float(torch.sigmoid(model(cc_graph, mlo_graph)[0]).item())

    def ablate(graph: Any, importance: np.ndarray) -> Any:
        copied = graph.clone()
        count = max(1, int(math.ceil(len(importance) * fraction)))
        indices = np.argsort(np.asarray(importance))[-count:]
        tensor_indices = torch.as_tensor(indices, device=copied.x.device)
        copied.x[tensor_indices, :2048] = 0.0
        return copied

    cc_ablated = ablate(cc_graph, cc_importance)
    mlo_ablated = ablate(mlo_graph, mlo_importance)
    with torch.no_grad():
        cc_probability = float(torch.sigmoid(model(cc_ablated, mlo_graph)[0]).item())
        mlo_probability = float(torch.sigmoid(model(cc_graph, mlo_ablated)[0]).item())
        both_probability = float(torch.sigmoid(model(cc_ablated, mlo_ablated)[0]).item())
    return {
        "OriginalProbability": original,
        "CC_AblatedProbability": cc_probability,
        "MLO_AblatedProbability": mlo_probability,
        "Both_AblatedProbability": both_probability,
        "CC_FidelityDrop": original - cc_probability,
        "MLO_FidelityDrop": original - mlo_probability,
        "Both_FidelityDrop": original - both_probability,
    }


def _step151_save_case_figure(
    output_path: Path,
    row: pd.Series,
    cc_image: np.ndarray,
    mlo_image: np.ndarray,
    cc_xy: np.ndarray,
    mlo_xy: np.ndarray,
    cc_ig: np.ndarray,
    mlo_ig: np.ndarray,
    cc_gnn: np.ndarray,
    mlo_gnn: np.ndarray,
    cc_edges: np.ndarray,
    mlo_edges: np.ndarray,
    cc_gnn_edges: np.ndarray,
    mlo_gnn_edges: np.ndarray,
    metrics: dict,
) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(12, 12))
    no_edges = np.empty((2, 0), dtype=np.int64)
    no_edge_importance = np.empty(0, dtype=np.float32)
    _step15_graph_panel(
        axes[0, 0], cc_image, cc_xy, cc_ig, no_edges, no_edge_importance,
        "CC — deterministic Integrated Gradients",
    )
    _step15_graph_panel(
        axes[0, 1], mlo_image, mlo_xy, mlo_ig, no_edges, no_edge_importance,
        "MLO — deterministic Integrated Gradients",
    )
    _step15_graph_panel(
        axes[1, 0], cc_image, cc_xy, cc_gnn, cc_edges, cc_gnn_edges,
        "CC — previous GNNExplainer comparator",
    )
    _step15_graph_panel(
        axes[1, 1], mlo_image, mlo_xy, mlo_gnn, mlo_edges, mlo_gnn_edges,
        "MLO — previous GNNExplainer comparator",
    )
    figure.suptitle(
        f"Step 15.1 | {row['Outcome']} | Target={int(row['Target'])} | "
        f"Pair={row['PairKey']}\n"
        f"IG visual-only fidelity drop={metrics['IG_Both_FidelityDrop']:.4f}; "
        f"GNNExplainer visual-only drop={metrics['GNN_Both_FidelityDrop']:.4f}",
        fontsize=13,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _step151_save_comparison_figure(
    metrics: pd.DataFrame,
    output_path: Path,
) -> None:
    outcome_order = [value for value in ("TP", "FN", "FP", "TN") if value in set(metrics["Outcome"])]
    ig_fidelity = [
        float(metrics.loc[metrics["Outcome"].eq(outcome), "IG_Both_FidelityDrop"].mean())
        for outcome in outcome_order
    ]
    gnn_fidelity = [
        float(metrics.loc[metrics["Outcome"].eq(outcome), "GNN_Both_FidelityDrop"].mean())
        for outcome in outcome_order
    ]
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    positions = np.arange(len(outcome_order))
    width = 0.36
    axes[0].bar(positions - width / 2, ig_fidelity, width, label="Integrated Gradients", color="#0B6E75")
    axes[0].bar(positions + width / 2, gnn_fidelity, width, label="GNNExplainer", color="#E07A3F")
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_xticks(positions, outcome_order)
    axes[0].set_ylabel("Mean malignant-score drop")
    axes[0].set_title("Visual-only top-10% node ablation fidelity", fontweight="bold")
    axes[0].legend()
    stability_labels = ["IG CC", "IG MLO", "GNN CC", "GNN MLO"]
    stability = [
        float(metrics["IG_CC_PerturbationStability"].mean()),
        float(metrics["IG_MLO_PerturbationStability"].mean()),
        float(metrics["GNN_CC_NodeStability"].mean()),
        float(metrics["GNN_MLO_NodeStability"].mean()),
    ]
    axes[1].bar(stability_labels, stability, color=["#0B6E75", "#0B6E75", "#E07A3F", "#E07A3F"])
    axes[1].axhline(0.8, color="#B22222", linestyle="--", label="Preferred stability ≥ 0.80")
    axes[1].set_ylim(-0.1, 1.05)
    axes[1].set_ylabel("Mean Spearman rank correlation")
    axes[1].set_title("Node-attribution stability", fontweight="bold")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].legend()
    for axis in axes:
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("Step 15.1 — GATv2 Graph-XAI Method Comparison", fontsize=15, fontweight="bold")
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def run_step151_deterministic_gatv2_attribution(args: argparse.Namespace) -> None:
    from tqdm.auto import tqdm

    root = Path(args.data_root).resolve()
    output_dir = Path(
        args.step151_output
        if args.step151_output
        else root / "results" / "step15_1_deterministic_gatv2_node_attribution"
    ).resolve()
    step15_dir = root / "results" / "step15_multilevel_xai"
    print("=" * 78, flush=True)
    print("STEP 15.1 - DETERMINISTIC GATV2 NODE ATTRIBUTION", flush=True)
    print("Integrated Gradients vs saved GNNExplainer | Retraining: NO", flush=True)
    print("Coordinates fixed; only 2,048 visual node features are attributed/ablated.", flush=True)
    print("=" * 78, flush=True)
    _step151_stage(1, 6, "verify Step 14 checkpoint and completed Step 15 comparison data")
    paths, manifest, source_preflight = _step15_preflight(root, output_dir, args)
    required_step15 = {
        "cohort": step15_dir / "explanation_cohort.csv",
        "metrics": step15_dir / "explanation_metrics.csv",
        "explanations": step15_dir / "explanations.h5",
    }
    missing = [str(path) for path in required_step15.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Step 15.1 requires the completed Step 15 files: " + "; ".join(missing))
    cohort_keys = pd.read_csv(required_step15["cohort"], dtype={"StudyId": str})["PairKey"].astype(str)
    cohort = manifest[manifest["PairKey"].astype(str).isin(set(cohort_keys))].copy()
    order = {key: index for index, key in enumerate(cohort_keys.tolist())}
    cohort["_order"] = cohort["PairKey"].astype(str).map(order)
    cohort = cohort.sort_values("_order").drop(columns="_order").reset_index(drop=True)
    source_metrics = pd.read_csv(required_step15["metrics"], dtype={"StudyId": str})
    cohort = cohort.merge(
        source_metrics[
            [
                "PairKey", "Outcome", "FusionPrediction",
                "GNNExplainer_CC_NodeStability", "GNNExplainer_MLO_NodeStability",
            ]
        ],
        on="PairKey",
        how="left",
        validate="one_to_one",
    )
    if len(cohort) != 41 or cohort["Outcome"].isna().any():
        raise RuntimeError(f"Expected the completed 41-case Step 15 cohort; found {len(cohort)}.")
    if args.step151_max_cases is not None:
        cohort = cohort.iloc[: int(args.step151_max_cases)].copy()
    preflight = {
        **source_preflight,
        "step": "15.1",
        "name": STEP151_NAME,
        "cases": int(len(cohort)),
        "integrated_gradients_steps": int(args.step151_ig_steps),
        "visual_feature_dimensions": 2048,
        "coordinate_dimensions_held_fixed": 2,
        "perturbation_fraction": float(args.step151_perturbation),
        "step15_comparator": str(step15_dir),
        "model_retraining": False,
    }
    write_json(output_dir / "preflight.json", preflight)
    if args.preflight_only:
        print("Step 15.1 preflight passed. No attribution was calculated.", flush=True)
        print(f"Preflight: {output_dir / 'preflight.json'}", flush=True)
        return

    _step151_stage(2, 6, "load frozen GATv2 and the identical 41-case Fold-3 cohort")
    device, model = _step151_load_gatv2(args, paths["gat_checkpoint"])
    graph_dataset = MammographyGraphPairDataset(
        root / "results" / "step6_graph_construction", folds=[3]
    )
    graph_config = json.loads(paths["graph_config"].read_text(encoding="utf-8"))
    feature_path = Path(graph_config["step5_feature_file"])
    results_h5_path = output_dir / "integrated_gradients.h5"
    case_dir = output_dir / "case_figures"
    case_dir.mkdir(parents=True, exist_ok=True)
    metrics_rows: list[dict] = []
    node_rows: list[dict] = []

    _step151_stage(3, 6, "calculate deterministic and perturbed Integrated Gradients")
    try:
        with (
            h5py.File(feature_path, "r") as features,
            h5py.File(required_step15["explanations"], "r") as prior,
            h5py.File(results_h5_path, "a") as output,
        ):
            output.attrs["step"] = "15.1"
            output.attrs["integrated_gradients_steps"] = int(args.step151_ig_steps)
            output.attrs["visual_dimensions"] = 2048
            output.attrs["coordinates_held_fixed"] = True
            for index, row in tqdm(
                cohort.iterrows(),
                total=len(cohort),
                desc="Step 15.1 attribution cases",
                unit="case",
                dynamic_ncols=True,
            ):
                pair_key = str(row["PairKey"])
                figure_path = case_dir / f"{index + 1:03d}_{row['Outcome']}_{pair_key}.png"
                if (
                    pair_key in output
                    and bool(output[pair_key].attrs.get("complete", False))
                    and figure_path.is_file()
                ):
                    group = output[pair_key]
                    metrics = json.loads(str(group.attrs["metrics_json"]))
                    metrics_rows.append(metrics)
                    for view in ("CC", "MLO"):
                        xy = group[view]["xy"][:]
                        importance = group[view]["integrated_gradients_importance"][:]
                        signed = group[view]["integrated_gradients_signed"][:]
                        for node_index in range(len(importance)):
                            node_rows.append(
                                {
                                    "PairKey": pair_key,
                                    "StudyId": row["StudyId"],
                                    "Laterality": row["Laterality"],
                                    "Outcome": row["Outcome"],
                                    "View": view,
                                    "NodeIndex": node_index,
                                    "PatchX": int(xy[node_index, 0]),
                                    "PatchY": int(xy[node_index, 1]),
                                    "IntegratedGradientsImportance": float(importance[node_index]),
                                    "IntegratedGradientsSigned": float(signed[node_index]),
                                }
                            )
                    continue

                cc_graph, mlo_graph = _step15_load_pair_graphs(graph_dataset, pair_key, device)
                cc_ig, cc_signed = _step151_integrated_gradients(
                    model, cc_graph, mlo_graph, "CC", args.step151_ig_steps
                )
                mlo_ig, mlo_signed = _step151_integrated_gradients(
                    model, mlo_graph, cc_graph, "MLO", args.step151_ig_steps
                )
                cc_perturbed = _step151_perturb_graph(
                    cc_graph, args.step151_perturbation, args.seed + (index + 1) * 10
                )
                mlo_perturbed = _step151_perturb_graph(
                    mlo_graph, args.step151_perturbation, args.seed + (index + 1) * 10 + 1
                )
                cc_ig_perturbed, _ = _step151_integrated_gradients(
                    model, cc_perturbed, mlo_graph, "CC", args.step151_ig_steps
                )
                mlo_ig_perturbed, _ = _step151_integrated_gradients(
                    model, mlo_perturbed, cc_graph, "MLO", args.step151_ig_steps
                )
                if pair_key not in prior:
                    raise RuntimeError(f"Missing Step 15 GNNExplainer masks for {pair_key}.")
                prior_group = prior[pair_key]
                cc_gnn = prior_group["CC/gnnexplainer_node"][:].astype(np.float32)
                mlo_gnn = prior_group["MLO/gnnexplainer_node"][:].astype(np.float32)
                cc_gnn_edge = prior_group["CC/gnnexplainer_edge"][:].astype(np.float32)
                mlo_gnn_edge = prior_group["MLO/gnnexplainer_edge"][:].astype(np.float32)
                ig_fidelity = _step151_visual_only_fidelity(
                    model, cc_graph, mlo_graph, cc_ig, mlo_ig
                )
                gnn_fidelity = _step151_visual_only_fidelity(
                    model, cc_graph, mlo_graph, cc_gnn, mlo_gnn
                )
                metrics = {
                    "PairKey": pair_key,
                    "StudyId": str(row["StudyId"]),
                    "Laterality": str(row["Laterality"]),
                    "Target": int(row["Target"]),
                    "Outcome": str(row["Outcome"]),
                    "IG_ExactRepeatStability": 1.0,
                    "IG_CC_PerturbationStability": _step15_rank_correlation(cc_ig, cc_ig_perturbed),
                    "IG_MLO_PerturbationStability": _step15_rank_correlation(mlo_ig, mlo_ig_perturbed),
                    "GNN_CC_NodeStability": float(row["GNNExplainer_CC_NodeStability"]),
                    "GNN_MLO_NodeStability": float(row["GNNExplainer_MLO_NodeStability"]),
                    **{f"IG_{key}": value for key, value in ig_fidelity.items()},
                    **{f"GNN_{key}": value for key, value in gnn_fidelity.items()},
                    "Figure": str(figure_path),
                }
                with Image.open(Path(str(row["CCPath"]))) as image:
                    cc_raw = np.asarray(image.convert("L"), dtype=np.uint8)
                with Image.open(Path(str(row["MLOPath"]))) as image:
                    mlo_raw = np.asarray(image.convert("L"), dtype=np.uint8)
                cc_oriented, _ = standardize_orientation(cc_raw, str(row["Laterality"]))
                mlo_oriented, _ = standardize_orientation(mlo_raw, str(row["Laterality"]))
                cc_image = apply_clahe_preserving_original_zeros(cc_oriented, APPROVED_CLAHE_CLIP_LIMIT)
                mlo_image = apply_clahe_preserving_original_zeros(mlo_oriented, APPROVED_CLAHE_CLIP_LIMIT)
                cc_xy = _step15_load_xy(features, str(row["CCImageKey"]))
                mlo_xy = _step15_load_xy(features, str(row["MLOImageKey"]))
                cc_edges = cc_graph.edge_index.detach().cpu().numpy().astype(np.int64)
                mlo_edges = mlo_graph.edge_index.detach().cpu().numpy().astype(np.int64)
                _step151_save_case_figure(
                    figure_path,
                    row,
                    cc_image,
                    mlo_image,
                    cc_xy,
                    mlo_xy,
                    cc_ig,
                    mlo_ig,
                    cc_gnn,
                    mlo_gnn,
                    cc_edges,
                    mlo_edges,
                    cc_gnn_edge,
                    mlo_gnn_edge,
                    metrics,
                )
                if pair_key in output:
                    del output[pair_key]
                group = output.create_group(pair_key)
                group.attrs["metrics_json"] = json.dumps(metrics)
                for view, xy, importance, signed in (
                    ("CC", cc_xy, cc_ig, cc_signed),
                    ("MLO", mlo_xy, mlo_ig, mlo_signed),
                ):
                    view_group = group.create_group(view)
                    view_group.create_dataset("xy", data=xy, compression="lzf")
                    view_group.create_dataset("integrated_gradients_importance", data=importance, compression="lzf")
                    view_group.create_dataset("integrated_gradients_signed", data=signed, compression="lzf")
                    for node_index in range(len(importance)):
                        node_rows.append(
                            {
                                "PairKey": pair_key,
                                "StudyId": row["StudyId"],
                                "Laterality": row["Laterality"],
                                "Outcome": row["Outcome"],
                                "View": view,
                                "NodeIndex": node_index,
                                "PatchX": int(xy[node_index, 0]),
                                "PatchY": int(xy[node_index, 1]),
                                "IntegratedGradientsImportance": float(importance[node_index]),
                                "IntegratedGradientsSigned": float(signed[node_index]),
                            }
                        )
                group.attrs["complete"] = True
                output.flush()
                metrics_rows.append(metrics)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    finally:
        graph_dataset.close()

    _step151_stage(4, 6, "compare visual-only fidelity and attribution stability")
    metrics_frame = pd.DataFrame(metrics_rows).sort_values(["Outcome", "PairKey"])
    metrics_frame.to_csv(output_dir / "case_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(node_rows).to_csv(output_dir / "node_importance.csv", index=False, encoding="utf-8-sig")
    ig_stability = float(
        metrics_frame[["IG_CC_PerturbationStability", "IG_MLO_PerturbationStability"]]
        .to_numpy(dtype=np.float64)
        .mean()
    )
    gnn_stability = float(
        metrics_frame[["GNN_CC_NodeStability", "GNN_MLO_NodeStability"]]
        .to_numpy(dtype=np.float64)
        .mean()
    )
    ig_fidelity = float(metrics_frame["IG_Both_FidelityDrop"].mean())
    gnn_fidelity = float(metrics_frame["GNN_Both_FidelityDrop"].mean())
    ig_tp_fidelity = float(
        metrics_frame.loc[metrics_frame["Outcome"].eq("TP"), "IG_Both_FidelityDrop"].mean()
    )
    gnn_tp_fidelity = float(
        metrics_frame.loc[metrics_frame["Outcome"].eq("TP"), "GNN_Both_FidelityDrop"].mean()
    )
    selected = bool(
        ig_stability >= gnn_stability + 0.10
        and ig_tp_fidelity >= gnn_tp_fidelity - 0.02
    )
    comparison = pd.DataFrame(
        [
            {
                "Method": "Deterministic Integrated Gradients",
                "MeanNodeStability": ig_stability,
                "MeanVisualOnlyFidelityDrop": ig_fidelity,
                "TP_MeanVisualOnlyFidelityDrop": ig_tp_fidelity,
                "DeterministicExactRepeat": True,
                "SelectedUnderPredefinedRule": selected,
            },
            {
                "Method": "GNNExplainer comparator",
                "MeanNodeStability": gnn_stability,
                "MeanVisualOnlyFidelityDrop": gnn_fidelity,
                "TP_MeanVisualOnlyFidelityDrop": gnn_tp_fidelity,
                "DeterministicExactRepeat": False,
                "SelectedUnderPredefinedRule": False,
            },
        ]
    )
    comparison.to_csv(output_dir / "method_comparison.csv", index=False, encoding="utf-8-sig")
    _step151_stage(5, 6, "save comparison figure and thesis-ready method decision")
    _step151_save_comparison_figure(metrics_frame, output_dir / "method_comparison.png")
    decision = (
        "SELECT deterministic Integrated Gradients as the primary GATv2 node attribution."
        if selected
        else "DO NOT replace GNNExplainer automatically; investigate another graph-XAI method."
    )
    report = {
        "step": "15.1",
        "name": STEP151_NAME,
        "cases": int(len(metrics_frame)),
        "integrated_gradients_steps": int(args.step151_ig_steps),
        "coordinates_held_fixed": True,
        "ig_mean_node_stability": ig_stability,
        "gnnexplainer_mean_node_stability": gnn_stability,
        "ig_mean_visual_only_fidelity_drop": ig_fidelity,
        "gnnexplainer_mean_visual_only_fidelity_drop": gnn_fidelity,
        "ig_tp_mean_visual_only_fidelity_drop": ig_tp_fidelity,
        "gnnexplainer_tp_mean_visual_only_fidelity_drop": gnn_tp_fidelity,
        "predefined_selection_rule": (
            "IG stability >= GNN stability + 0.10 and IG TP visual-only fidelity "
            ">= GNN TP fidelity - 0.02"
        ),
        "integrated_gradients_selected": selected,
        "decision": decision,
        "model_retraining": False,
        "previous_step15_removed": False,
    }
    write_json(output_dir / "step15_1_complete_results.json", report)
    lines = [
        "STEP 15.1 - DETERMINISTIC GATV2 NODE ATTRIBUTION",
        "=" * 64,
        f"Cases: {len(metrics_frame)}",
        f"Integrated Gradients steps: {args.step151_ig_steps}",
        "Visual feature dimensions attributed: 2,048",
        "Anatomical coordinate dimensions held fixed: 2",
        "Model retraining: NO",
        "Previous Step 15 removed: NO",
        "",
        "CONTROLLED COMPARISON",
        f"IG mean node stability: {ig_stability:.4f}",
        f"GNNExplainer mean node stability: {gnn_stability:.4f}",
        f"IG mean visual-only fidelity drop: {ig_fidelity:.4f}",
        f"GNNExplainer mean visual-only fidelity drop: {gnn_fidelity:.4f}",
        f"IG TP fidelity drop: {ig_tp_fidelity:.4f}",
        f"GNNExplainer TP fidelity drop: {gnn_tp_fidelity:.4f}",
        "",
        f"DECISION: {decision}",
    ]
    (output_dir / "step15_1_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _step151_stage(6, 6, "complete")
    print("\n".join(lines), flush=True)
    print(f"Step 15.1 complete: {output_dir}", flush=True)


# =============================================================================
# STEP 16 - UNCERTAINTY-AWARE CROSS-VIEW GATV2 FEASIBILITY EXPERIMENT
# =============================================================================

STEP16_NAME = "Uncertainty-Aware Cross-View GATv2 Feasibility Experiment"
STEP16_CODE = "uncertainty_aware_cross_view_gatv2_feasibility"
STEP16_POSITIVE_VARIANTS = (
    "train_rot_minus5_zoom097",
    "train_rot_plus5_zoom103",
)


class Step16CrossViewEncoder(nn.Module):
    """Shared within-view GATv2 encoder that exposes patch embeddings."""

    def __init__(
        self,
        input_dimension: int,
        hidden_dimension: int,
        graph_layers: int,
        heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if hidden_dimension % heads:
            raise ValueError("Step 16 hidden dimension must be divisible by GATv2 heads.")
        self.input_projection = nn.Linear(input_dimension, hidden_dimension)
        head_dimension = hidden_dimension // heads
        self.convolutions = nn.ModuleList(
            [
                GATv2Conv(
                    hidden_dimension,
                    head_dimension,
                    heads=heads,
                    concat=True,
                    dropout=dropout,
                    add_self_loops=True,
                )
                for _ in range(graph_layers)
            ]
        )
        self.normalizations = nn.ModuleList(
            [nn.LayerNorm(hidden_dimension) for _ in range(graph_layers)]
        )
        self.dropout = float(dropout)
        self.pool = AttentionPool(hidden_dimension)

    def encode_nodes(self, graph) -> torch.Tensor:
        node_features = F.gelu(self.input_projection(graph.x))
        for convolution, normalization in zip(
            self.convolutions, self.normalizations
        ):
            residual = node_features
            update = convolution(node_features, graph.edge_index)
            node_features = normalization(residual + F.gelu(update))
            node_features = F.dropout(
                node_features, p=self.dropout, training=self.training
            )
        return node_features

    def pool_nodes(
        self, node_features: torch.Tensor, batch: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.pool(node_features, batch)


class SoftCrossViewCorrespondence(nn.Module):
    """Bidirectional soft CC-MLO correspondence with optional entropy gating.

    This module deliberately does not claim that CC and MLO coordinates are an
    exact anatomical registration. Appearance supplies the learnable evidence,
    normalized x supplies a coarse chest-wall-to-nipple prior, and normalized y
    is only a weak prior. Multiple candidates remain available for every node.
    """

    def __init__(
        self,
        hidden_dimension: int,
        correspondence_dimension: int = 64,
        top_k: int = 8,
        temperature: float = 1.0,
        x_penalty: float = 2.0,
        y_penalty: float = 0.5,
        uncertainty_gated: bool = True,
        confidence_floor: float = 0.10,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.query = nn.Linear(hidden_dimension, correspondence_dimension, bias=False)
        self.key = nn.Linear(hidden_dimension, correspondence_dimension, bias=False)
        self.value = nn.Linear(hidden_dimension, hidden_dimension, bias=False)
        self.message_projection = nn.Linear(hidden_dimension, hidden_dimension)
        self.cc_normalization = nn.LayerNorm(hidden_dimension)
        self.mlo_normalization = nn.LayerNorm(hidden_dimension)
        self.top_k = int(top_k)
        self.temperature = float(temperature)
        self.x_penalty = float(x_penalty)
        self.y_penalty = float(y_penalty)
        self.uncertainty_gated = bool(uncertainty_gated)
        self.confidence_floor = float(confidence_floor)
        self.dropout = float(dropout)
        self.scale = float(correspondence_dimension) ** -0.5

    def _one_direction(
        self,
        source_features: torch.Tensor,
        target_features: torch.Tensor,
        source_position: torch.Tensor,
        target_position: torch.Tensor,
        normalization: nn.LayerNorm,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        query = self.query(source_features)
        key = self.key(target_features)
        appearance = torch.matmul(query, key.transpose(0, 1)) * self.scale
        delta = torch.abs(source_position[:, None, :] - target_position[None, :, :])
        compatibility = (
            appearance
            - self.x_penalty * delta[..., 0]
            - self.y_penalty * delta[..., 1]
        )
        retained = min(self.top_k, int(target_features.shape[0]))
        top_scores, top_indices = torch.topk(
            compatibility, k=retained, dim=1, largest=True, sorted=True
        )
        weights = torch.softmax(top_scores / self.temperature, dim=1)
        target_values = self.value(target_features)[top_indices]
        context = torch.sum(weights.unsqueeze(-1) * target_values, dim=1)
        if retained > 1:
            entropy = -torch.sum(
                weights * torch.log(weights.clamp_min(1e-8)), dim=1
            ) / math.log(retained)
        else:
            entropy = torch.zeros(
                source_features.shape[0],
                dtype=source_features.dtype,
                device=source_features.device,
            )
        raw_confidence = (1.0 - entropy).clamp(0.0, 1.0)
        if self.uncertainty_gated:
            applied_gate = self.confidence_floor + (
                1.0 - self.confidence_floor
            ) * raw_confidence
        else:
            applied_gate = torch.ones_like(raw_confidence)
        message = F.gelu(self.message_projection(context))
        message = F.dropout(message, p=self.dropout, training=self.training)
        updated = normalization(source_features + applied_gate.unsqueeze(-1) * message)
        return updated, {
            "entropy": entropy,
            "raw_confidence": raw_confidence,
            "applied_gate": applied_gate,
            "maximum_weight": weights[:, 0],
        }

    def forward(
        self,
        cc_features: torch.Tensor,
        mlo_features: torch.Tensor,
        cc_position: torch.Tensor,
        mlo_position: torch.Tensor,
        cc_batch: torch.Tensor,
        mlo_batch: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        cc_output = cc_features.clone()
        mlo_output = mlo_features.clone()
        diagnostic_lists: dict[str, list[torch.Tensor]] = {
            "entropy": [],
            "raw_confidence": [],
            "applied_gate": [],
            "maximum_weight": [],
        }
        graph_count = int(max(cc_batch.max().item(), mlo_batch.max().item())) + 1
        for graph_index in range(graph_count):
            cc_indices = torch.nonzero(cc_batch == graph_index, as_tuple=False).flatten()
            mlo_indices = torch.nonzero(mlo_batch == graph_index, as_tuple=False).flatten()
            if not len(cc_indices) or not len(mlo_indices):
                raise RuntimeError("Step 16 encountered an empty CC or MLO graph.")
            cc_updated, cc_diagnostics = self._one_direction(
                cc_features[cc_indices],
                mlo_features[mlo_indices],
                cc_position[cc_indices],
                mlo_position[mlo_indices],
                self.cc_normalization,
            )
            mlo_updated, mlo_diagnostics = self._one_direction(
                mlo_features[mlo_indices],
                cc_features[cc_indices],
                mlo_position[mlo_indices],
                cc_position[cc_indices],
                self.mlo_normalization,
            )
            cc_output[cc_indices] = cc_updated
            mlo_output[mlo_indices] = mlo_updated
            for name in diagnostic_lists:
                diagnostic_lists[name].extend(
                    [cc_diagnostics[name], mlo_diagnostics[name]]
                )
        diagnostics = {
            f"mean_{name}": torch.cat(values).mean()
            for name, values in diagnostic_lists.items()
        }
        return cc_output, mlo_output, diagnostics


class Step16CrossViewGATv2(nn.Module):
    """Paired GATv2 with soft cross-view messages and optional uncertainty gate."""

    def __init__(
        self,
        input_dimension: int = 2050,
        hidden_dimension: int = 256,
        graph_layers: int = 3,
        fusion_dimension: int = 256,
        heads: int = 4,
        dropout: float = 0.30,
        correspondence_dimension: int = 64,
        top_k: int = 8,
        temperature: float = 1.0,
        x_penalty: float = 2.0,
        y_penalty: float = 0.5,
        uncertainty_gated: bool = True,
        confidence_floor: float = 0.10,
    ) -> None:
        super().__init__()
        self.encoder = Step16CrossViewEncoder(
            input_dimension,
            hidden_dimension,
            graph_layers,
            heads,
            dropout,
        )
        self.cross_view = SoftCrossViewCorrespondence(
            hidden_dimension=hidden_dimension,
            correspondence_dimension=correspondence_dimension,
            top_k=top_k,
            temperature=temperature,
            x_penalty=x_penalty,
            y_penalty=y_penalty,
            uncertainty_gated=uncertainty_gated,
            confidence_floor=confidence_floor,
            dropout=dropout,
        )
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dimension * 4, fusion_dimension),
            nn.LayerNorm(fusion_dimension),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dimension, fusion_dimension // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dimension // 2, 1),
        )

    def forward(
        self, cc_graph, mlo_graph, return_details: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        cc_nodes = self.encoder.encode_nodes(cc_graph)
        mlo_nodes = self.encoder.encode_nodes(mlo_graph)
        cc_nodes, mlo_nodes, correspondence = self.cross_view(
            cc_nodes,
            mlo_nodes,
            cc_graph.pos,
            mlo_graph.pos,
            cc_graph.batch,
            mlo_graph.batch,
        )
        cc_embedding, cc_attention = self.encoder.pool_nodes(cc_nodes, cc_graph.batch)
        mlo_embedding, mlo_attention = self.encoder.pool_nodes(
            mlo_nodes, mlo_graph.batch
        )
        fused = torch.cat(
            [
                cc_embedding,
                mlo_embedding,
                torch.abs(cc_embedding - mlo_embedding),
                cc_embedding * mlo_embedding,
            ],
            dim=1,
        )
        logits = self.fusion(fused).squeeze(-1)
        if return_details:
            return {
                "logits": logits,
                "cc_embedding": cc_embedding,
                "mlo_embedding": mlo_embedding,
                "cc_attention": cc_attention,
                "mlo_attention": mlo_attention,
                **correspondence,
            }
        return logits


def _step16_stage(stage: int, total: int, label: str) -> None:
    print(
        f"[{terminal_progress_bar(stage, total, width=24)}] "
        f"Step 16 stage {stage}/{total} | {label}",
        flush=True,
    )


def _step16_model(args: argparse.Namespace, arm: str) -> nn.Module:
    if arm not in {"basic_cross_view", "uncertainty_gated"}:
        raise ValueError(f"Unsupported trainable Step 16 arm: {arm}")
    return Step16CrossViewGATv2(
        input_dimension=2050,
        hidden_dimension=args.hidden_dimension,
        graph_layers=args.graph_layers,
        fusion_dimension=args.fusion_dimension,
        heads=4,
        dropout=args.dropout,
        correspondence_dimension=args.step16_correspondence_dimension,
        top_k=args.step16_top_k,
        temperature=args.step16_temperature,
        x_penalty=args.step16_x_penalty,
        y_penalty=args.step16_y_penalty,
        uncertainty_gated=arm == "uncertainty_gated",
        confidence_floor=args.step16_confidence_floor,
    )


def _step16_atomic_torch_save(payload: dict, path: Path) -> None:
    """Write only Step 16 checkpoints and avoid partially written resume files."""
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    torch.save(payload, temporary)
    for attempt in range(5):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.5 * (attempt + 1))


@torch.no_grad()
def _step16_evaluate(
    model: nn.Module,
    loader,
    device: torch.device,
    positive_weight: float,
    description: str,
) -> dict:
    from tqdm.auto import tqdm

    model.eval()
    losses: list[float] = []
    targets_all: list[np.ndarray] = []
    scores_all: list[np.ndarray] = []
    pair_keys: list[str] = []
    diagnostics: dict[str, list[float]] = {
        "mean_entropy": [],
        "mean_raw_confidence": [],
        "mean_applied_gate": [],
        "mean_maximum_weight": [],
    }
    pos_weight = torch.tensor(positive_weight, dtype=torch.float32, device=device)
    for batch in tqdm(loader, desc=description, unit="batch", dynamic_ncols=True):
        cc_graph, mlo_graph, targets = move_batch(batch, device)
        details = model(cc_graph, mlo_graph, return_details=True)
        logits = details["logits"]
        loss = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=pos_weight
        )
        losses.append(float(loss.item()) * int(targets.numel()))
        targets_all.append(targets.detach().cpu().numpy().astype(np.int64))
        scores_all.append(torch.sigmoid(logits).detach().cpu().numpy())
        keys = batch["pair_key"]
        pair_keys.extend([str(keys)] if isinstance(keys, str) else map(str, keys))
        for name in diagnostics:
            diagnostics[name].append(float(details[name].detach().cpu().item()))
    targets = np.concatenate(targets_all)
    scores = np.concatenate(scores_all)
    return {
        "loss": float(sum(losses) / len(targets)),
        "targets": targets,
        "scores": scores,
        "pair_keys": pair_keys,
        "roc_auc": float(roc_auc_score(targets, scores)),
        "pr_auc": float(average_precision_score(targets, scores)),
        "diagnostics": {
            name: float(np.mean(values)) for name, values in diagnostics.items()
        },
    }


def _step16_prediction_frame(
    evaluation: dict,
    manifest: pd.DataFrame,
    threshold: float,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "PairKey": evaluation["pair_keys"],
            "Target": evaluation["targets"],
            "Score": evaluation["scores"],
        }
    )
    frame["Threshold"] = float(threshold)
    frame["Prediction"] = (frame["Score"] >= threshold).astype(int)
    return frame.merge(
        manifest[["PairKey", "StudyId", "Laterality", "Fold"]],
        on="PairKey",
        how="left",
        validate="one_to_one",
    )[
        [
            "PairKey",
            "StudyId",
            "Laterality",
            "Fold",
            "Target",
            "Score",
            "Threshold",
            "Prediction",
        ]
    ]


def _step16_train_arm(
    args: argparse.Namespace,
    root: Path,
    output_dir: Path,
    arm: str,
    manifest: pd.DataFrame,
    variant_path: Path,
) -> dict:
    from tqdm.auto import tqdm

    arm_dir = output_dir / "arms" / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = arm_dir / "metrics.json"
    if metrics_path.is_file():
        result = json.loads(metrics_path.read_text(encoding="utf-8"))
        print(f"Step 16 {arm} is complete; reusing saved results.", flush=True)
        return result

    set_seed(args.seed)
    step6_dir = root / "results" / "step6_graph_construction"
    train_dataset = VariantMammographyGraphPairDataset(
        step6_dir,
        folds=[1],
        augmented_feature_path=variant_path,
        positive_variants=STEP16_POSITIVE_VARIANTS,
    )
    validation_dataset = VariantMammographyGraphPairDataset(step6_dir, folds=[2])
    test_dataset = VariantMammographyGraphPairDataset(step6_dir, folds=[3])
    device = torch.device(
        args.device
        if args.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Step 16 requested CUDA, but CUDA is unavailable.")
    train_loader = make_loader(train_dataset, args.gnn_batch_size, True, device)
    validation_loader = make_loader(
        validation_dataset, args.gnn_batch_size, False, device
    )
    test_loader = make_loader(test_dataset, args.gnn_batch_size, False, device)
    train_targets = train_dataset.pairs["Target"].to_numpy(dtype=np.int64)
    positives = int(train_targets.sum())
    negatives = int(len(train_targets) - positives)
    positive_weight = float(negatives / positives)
    model = _step16_model(args, arm).to(device)
    parameter_count = int(sum(parameter.numel() for parameter in model.parameters()))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5, min_lr=1e-6
    )
    best_path = arm_dir / "best_model.pt"
    last_path = arm_dir / "last_checkpoint.pt"
    history_path = arm_dir / "training_history.csv"
    configuration = {
        "arm": arm,
        "seed": int(args.seed),
        "hidden_dimension": int(args.hidden_dimension),
        "graph_layers": int(args.graph_layers),
        "fusion_dimension": int(args.fusion_dimension),
        "dropout": float(args.dropout),
        "top_k": int(args.step16_top_k),
        "correspondence_dimension": int(args.step16_correspondence_dimension),
        "temperature": float(args.step16_temperature),
        "x_penalty": float(args.step16_x_penalty),
        "y_penalty": float(args.step16_y_penalty),
        "uncertainty_gated": arm == "uncertainty_gated",
        "confidence_floor": float(args.step16_confidence_floor),
        "learning_rate": float(args.learning_rate),
        "l2_weight_decay": 1e-4,
        "augmentation": "positive-only rotations/zoom; identical to Step 14 GATv2",
        "positive_weight": positive_weight,
    }
    signature = hashlib.sha256(
        json.dumps(configuration, sort_keys=True).encode("utf-8")
    ).hexdigest()
    write_json(arm_dir / "configuration.json", {**configuration, "signature": signature})

    best_pr_auc = -math.inf
    epochs_without_improvement = 0
    first_epoch = 1
    history: list[dict] = []
    started = time.perf_counter()
    if not args.no_resume and last_path.is_file():
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        if checkpoint.get("configuration_signature") != signature:
            raise RuntimeError(
                f"Step 16 {arm} resume configuration differs from the saved run."
            )
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        best_pr_auc = float(checkpoint["best_pr_auc"])
        epochs_without_improvement = int(checkpoint["epochs_without_improvement"])
        first_epoch = int(checkpoint["epoch"]) + 1
        if history_path.is_file():
            history = pd.read_csv(history_path).to_dict("records")
        print(f"Resuming Step 16 {arm} from epoch {first_epoch}.", flush=True)

    pos_weight_tensor = torch.tensor(
        positive_weight, dtype=torch.float32, device=device
    )
    for epoch in range(first_epoch, args.max_epochs + 1):
        model.train()
        loss_sum = 0.0
        sample_count = 0
        positive_seen = 0
        for batch in tqdm(
            train_loader,
            desc=f"Step 16 {arm} epoch {epoch}/{args.max_epochs}",
            unit="batch",
            dynamic_ncols=True,
        ):
            cc_graph, mlo_graph, targets = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(cc_graph, mlo_graph)
            loss = F.binary_cross_entropy_with_logits(
                logits, targets, pos_weight=pos_weight_tensor
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
            optimizer.step()
            count = int(targets.numel())
            loss_sum += float(loss.item()) * count
            sample_count += count
            positive_seen += int(targets.sum().item())
        validation = _step16_evaluate(
            model,
            validation_loader,
            device,
            positive_weight,
            f"Step 16 {arm} validation epoch {epoch}",
        )
        scheduler.step(validation["pr_auc"])
        improved = validation["pr_auc"] > best_pr_auc + args.minimum_delta
        if improved:
            best_pr_auc = float(validation["pr_auc"])
            epochs_without_improvement = 0
            _step16_atomic_torch_save(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "validation_pr_auc": best_pr_auc,
                    "configuration": configuration,
                    "configuration_signature": signature,
                },
                best_path,
            )
        else:
            epochs_without_improvement += 1
        row = {
            "Epoch": epoch,
            "TrainingLoss": loss_sum / sample_count,
            "TrainingSamplesSeen": sample_count,
            "TrainingPositivesSeen": positive_seen,
            "ValidationLoss": validation["loss"],
            "ValidationROC_AUC": validation["roc_auc"],
            "ValidationPR_AUC": validation["pr_auc"],
            "MeanCorrespondenceEntropy": validation["diagnostics"]["mean_entropy"],
            "MeanRawCorrespondenceConfidence": validation["diagnostics"]["mean_raw_confidence"],
            "MeanAppliedGate": validation["diagnostics"]["mean_applied_gate"],
            "LearningRate": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        pd.DataFrame(history).to_csv(history_path, index=False, encoding="utf-8-sig")
        _step16_atomic_torch_save(
            {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "epoch": epoch,
                "best_pr_auc": best_pr_auc,
                "epochs_without_improvement": epochs_without_improvement,
                "configuration_signature": signature,
            },
            last_path,
        )
        print(
            f"[{terminal_progress_bar(epoch, args.max_epochs)}] "
            f"{epoch:03d}/{args.max_epochs:03d} | Step 16 {arm} | "
            f"train_loss={row['TrainingLoss']:.5f} | "
            f"val_PR_AUC={row['ValidationPR_AUC']:.5f} | "
            f"confidence={row['MeanRawCorrespondenceConfidence']:.4f} | "
            f"best={best_pr_auc:.5f} | "
            f"early-stop={epochs_without_improvement}/{args.patience}",
            flush=True,
        )
        if epochs_without_improvement >= args.patience:
            print(f"Step 16 {arm}: early stopping at epoch {epoch}.", flush=True)
            break

    if not best_path.is_file():
        raise RuntimeError(f"Step 16 did not create a best checkpoint for {arm}.")
    best_checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best_checkpoint["model_state"])
    validation = _step16_evaluate(
        model,
        validation_loader,
        device,
        positive_weight,
        f"Step 16 {arm} final validation",
    )
    threshold = float(
        choose_validation_threshold_policies(
            validation["targets"], validation["scores"]
        )["maximum_f2"]["threshold"]
    )
    validation_metrics = classification_metrics(
        validation["targets"], validation["scores"], threshold
    )
    _step16_prediction_frame(validation, manifest, threshold).to_csv(
        arm_dir / "validation_predictions.csv", index=False, encoding="utf-8-sig"
    )
    print(
        f"Step 16 {arm}: validation selection complete; threshold frozen at "
        f"{threshold:.6f}. Evaluating Fold 3 once.",
        flush=True,
    )
    testing = _step16_evaluate(
        model,
        test_loader,
        device,
        positive_weight,
        f"Step 16 {arm} independent Fold-3 test",
    )
    test_metrics = classification_metrics(
        testing["targets"], testing["scores"], threshold
    )
    _step16_prediction_frame(testing, manifest, threshold).to_csv(
        arm_dir / "test_predictions.csv", index=False, encoding="utf-8-sig"
    )
    result = {
        "step": 16,
        "experiment": STEP16_NAME,
        "arm": arm,
        "configuration": configuration,
        "model_parameter_count": parameter_count,
        "split": {
            "training_fold": 1,
            "validation_fold": 2,
            "test_fold": 3,
            "validation_and_test_are_independent": True,
            "test_used_for_checkpoint_or_threshold_selection": False,
        },
        "training": {
            "original_pairs": 2238,
            "original_positives": 57,
            "pairs_including_augmented_positive_copies": int(len(train_dataset)),
            "positives_including_augmented_copies": positives,
            "best_epoch": int(best_checkpoint["epoch"]),
            "elapsed_minutes": (time.perf_counter() - started) / 60.0,
        },
        "selection_metric": "Fold-2 validation PR-AUC",
        "threshold_policy": "maximum F2 on Fold-2 validation only",
        "frozen_threshold": threshold,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "validation_correspondence_diagnostics": validation["diagnostics"],
        "test_correspondence_diagnostics": testing["diagnostics"],
    }
    write_json(metrics_path, result)
    train_dataset.close()
    validation_dataset.close()
    test_dataset.close()
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def _step16_baseline_reference(
    root: Path,
    output_dir: Path,
    manifest: pd.DataFrame,
) -> dict:
    source = (
        root
        / "results"
        / "step14_mammo_tr_independent_60_20_20_holdout"
        / "components"
        / "gatv2_augmented_l2"
        / "checkpoints"
        / "gatv2_augmented_l2_independent_60_20_20"
    )
    validation_path = source / "validation_predictions.csv"
    test_path = source / "test_predictions.csv"
    checkpoint_path = source / "best_model.pt"
    for path in (validation_path, test_path, checkpoint_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Step 16 requires the completed Step 14 baseline file: {path}"
            )
    validation = pd.read_csv(validation_path)
    testing = pd.read_csv(test_path)
    for frame in (validation, testing):
        if "GATv2Score" not in frame.columns:
            raise RuntimeError("Unexpected Step 14 GATv2 prediction schema.")
    threshold = float(
        choose_validation_threshold_policies(
            validation["Target"].to_numpy(dtype=np.int64),
            validation["GATv2Score"].to_numpy(dtype=np.float64),
        )["maximum_f2"]["threshold"]
    )
    validation_metrics = classification_metrics(
        validation["Target"].to_numpy(dtype=np.int64),
        validation["GATv2Score"].to_numpy(dtype=np.float64),
        threshold,
    )
    test_metrics = classification_metrics(
        testing["Target"].to_numpy(dtype=np.int64),
        testing["GATv2Score"].to_numpy(dtype=np.float64),
        threshold,
    )
    arm_dir = output_dir / "arms" / "baseline"
    arm_dir.mkdir(parents=True, exist_ok=True)
    for frame, name in (
        (validation, "validation_predictions.csv"),
        (testing, "test_predictions.csv"),
    ):
        compact = frame.rename(columns={"GATv2Score": "Score"}).copy()
        compact["Threshold"] = threshold
        compact["Prediction"] = (compact["Score"] >= threshold).astype(int)
        if "StudyId" not in compact.columns:
            compact = compact.merge(
                manifest[["PairKey", "StudyId", "Laterality", "Fold"]],
                on="PairKey",
                how="left",
                validate="one_to_one",
            )
        compact.to_csv(arm_dir / name, index=False, encoding="utf-8-sig")
    result = {
        "step": 16,
        "experiment": STEP16_NAME,
        "arm": "baseline",
        "description": "Existing independent-view Step 14 GATv2; no retraining",
        "source_directory": str(source),
        "source_checkpoint_sha256": sha256_file(checkpoint_path),
        "configuration": {
            "cross_view_message_passing": False,
            "augmentation": "positive-only rotations/zoom",
            "loss": "weighted BCE",
            "l2_weight_decay": 1e-4,
            "seed": 42,
        },
        "frozen_threshold": threshold,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "test_used_for_checkpoint_or_threshold_selection": False,
    }
    write_json(arm_dir / "metrics.json", result)
    return result


def _step16_comparison_row(result: dict) -> dict:
    metrics = result["test_metrics"]
    validation = result["validation_metrics"]
    return {
        "Arm": result["arm"],
        "UncertaintyGate": result["arm"] == "uncertainty_gated",
        "Validation_PR_AUC": validation["pr_auc"],
        "Test_ROC_AUC": metrics["roc_auc"],
        "Test_PR_AUC": metrics["pr_auc"],
        "Threshold": metrics["threshold"],
        "Accuracy": metrics["accuracy"],
        "BalancedAccuracy": metrics["balanced_accuracy"],
        "Sensitivity": metrics["sensitivity"],
        "Specificity": metrics["specificity"],
        "Precision": metrics["precision"],
        "F1": metrics["f1"],
        "F2": metrics["f2"],
        "MCC": metrics["mcc"],
        "TP": metrics["tp"],
        "FN": metrics["fn"],
        "TN": metrics["tn"],
        "FP": metrics["fp"],
    }


def _step16_finalize(output_dir: Path) -> None:
    results: list[dict] = []
    for arm in ("baseline", "basic_cross_view", "uncertainty_gated"):
        path = output_dir / "arms" / arm / "metrics.json"
        if path.is_file():
            results.append(json.loads(path.read_text(encoding="utf-8")))
    if not results:
        return
    comparison = pd.DataFrame([_step16_comparison_row(result) for result in results])
    comparison.to_csv(
        output_dir / "method_comparison.csv", index=False, encoding="utf-8-sig"
    )
    result_by_arm = {result["arm"]: result for result in results}
    complete = len(result_by_arm) == 3
    decision = "INCOMPLETE: run all three controlled arms."
    validation_improvement = None
    if complete:
        baseline_pr = result_by_arm["baseline"]["validation_metrics"]["pr_auc"]
        basic_pr = result_by_arm["basic_cross_view"]["validation_metrics"]["pr_auc"]
        uncertainty_pr = result_by_arm["uncertainty_gated"]["validation_metrics"]["pr_auc"]
        validation_improvement = float(uncertainty_pr - baseline_pr)
        proceed = uncertainty_pr >= baseline_pr + 0.01 and uncertainty_pr >= basic_pr
        decision = (
            "PROCEED to five-fold confirmation: the uncertainty-gated arm met the "
            "predefined validation rule."
            if proceed
            else "STOP after feasibility: the uncertainty-gated arm did not meet "
            "the predefined validation rule; preserve the existing ensemble."
        )
    summary_lines = [
        "STEP 16 - UNCERTAINTY-AWARE CROSS-VIEW GATV2 FEASIBILITY",
        "=" * 72,
        "Existing results modified: NO",
        "VinDr used: NO",
        "Split: Fold 1 training, Fold 2 validation, Fold 3 independent test",
        "Checkpoint selection: validation PR-AUC",
        "Threshold selection: maximum F2 on validation only",
        "Test used for selection: NO",
        "All trainable arms: weighted BCE + L2=0.0001 + positive-only mild augmentation",
        "",
    ]
    for row in comparison.itertuples(index=False):
        summary_lines.extend(
            [
                f"{row.Arm}:",
                f"  Validation PR-AUC: {row.Validation_PR_AUC:.4f}",
                f"  Test PR-AUC / ROC-AUC: {row.Test_PR_AUC:.4f} / {row.Test_ROC_AUC:.4f}",
                f"  Sensitivity / Specificity: {100*row.Sensitivity:.2f}% / {100*row.Specificity:.2f}%",
                f"  Precision / F2 / MCC: {100*row.Precision:.2f}% / {row.F2:.4f} / {row.MCC:.4f}",
                f"  TP={row.TP}, FN={row.FN}, TN={row.TN}, FP={row.FP}",
                "",
            ]
        )
    summary_lines.extend(
        [
            "PREDEFINED FEASIBILITY RULE",
            "Uncertainty-gated validation PR-AUC must exceed baseline by at least "
            "0.01 and must be no lower than basic cross-view GATv2.",
            f"DECISION: {decision}",
        ]
    )
    (output_dir / "step16_summary.txt").write_text(
        "\n".join(summary_lines) + "\n", encoding="utf-8"
    )
    write_json(
        output_dir / "step16_complete_results.json",
        {
            "step": 16,
            "name": STEP16_NAME,
            "arms_complete": sorted(result_by_arm),
            "all_three_arms_complete": complete,
            "predefined_validation_pr_auc_improvement_required": 0.01,
            "uncertainty_minus_baseline_validation_pr_auc": validation_improvement,
            "decision": decision,
            "previous_results_modified": False,
        },
    )
    print("\n".join(summary_lines), flush=True)


def run_step16_cross_view_gatv2_feasibility(args: argparse.Namespace) -> None:
    root = Path(args.data_root).resolve()
    output_dir = Path(
        args.step16_output
        if args.step16_output
        else root / "results" / STEP16_CODE
    ).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 78, flush=True)
    print("STEP 16 - UNCERTAINTY-AWARE CROSS-VIEW GATV2 FEASIBILITY", flush=True)
    print("Previous experiments preserved | VinDr: NO | split: independent 60/20/20", flush=True)
    print("Only cross-view correspondence/gating differs between controlled arms.", flush=True)
    print("=" * 78, flush=True)

    _step16_stage(1, 5, "verify split, graph features, augmentation cache, and baseline")
    manifest_path = root / "results" / "step6_graph_construction" / "breast_pair_manifest.csv"
    variant_path = root / "results" / "step8_two_way_holdout" / "checkpoints" / "variant_features.h5"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    if not variant_path.is_file():
        raise FileNotFoundError(variant_path)
    manifest = pd.read_csv(manifest_path, dtype={"StudyId": str})
    required = {"PairKey", "StudyId", "Laterality", "Target", "Fold"}
    if required.difference(manifest.columns):
        raise RuntimeError(
            f"Step 16 graph manifest is missing {sorted(required.difference(manifest.columns))}."
        )
    expected = {
        1: (2238, 57, 1485),
        2: (745, 19, 495),
        3: (745, 19, 495),
    }
    split_rows = []
    study_sets = {}
    for fold, (pairs, positives, studies) in expected.items():
        frame = manifest[manifest["Fold"].eq(fold)]
        actual = (len(frame), int(frame["Target"].sum()), frame["StudyId"].nunique())
        if actual != (pairs, positives, studies):
            raise RuntimeError(
                f"Step 16 Fold {fold} mismatch: expected {(pairs, positives, studies)}, got {actual}."
            )
        study_sets[fold] = set(frame["StudyId"].astype(str))
        split_rows.append(
            {
                "Fold": fold,
                "Role": {1: "Training", 2: "Validation", 3: "Test"}[fold],
                "Studies": studies,
                "BreastPairs": pairs,
                "PositivePairs": positives,
                "BenignPairs": pairs - positives,
            }
        )
    overlap = {
        "training_validation": len(study_sets[1] & study_sets[2]),
        "training_test": len(study_sets[1] & study_sets[3]),
        "validation_test": len(study_sets[2] & study_sets[3]),
    }
    if any(overlap.values()):
        raise RuntimeError(f"Step 16 StudyId leakage: {overlap}")
    pd.DataFrame(split_rows).to_csv(
        output_dir / "split_distribution.csv", index=False, encoding="utf-8-sig"
    )
    specification = {
        "step": 16,
        "name": STEP16_NAME,
        "purpose": "controlled feasibility test; not a confirmed novelty claim",
        "split": {"training": 1, "validation": 2, "test": 3},
        "study_overlap": overlap,
        "baseline_retrained": False,
        "trainable_arms": ["basic_cross_view", "uncertainty_gated"],
        "top_k": int(args.step16_top_k),
        "correspondence_dimension": int(args.step16_correspondence_dimension),
        "temperature": float(args.step16_temperature),
        "geometry_penalties": {
            "normalized_chest_wall_to_nipple_x": float(args.step16_x_penalty),
            "weak_vertical_y": float(args.step16_y_penalty),
        },
        "confidence_floor": float(args.step16_confidence_floor),
        "loss": "weighted BCE",
        "regularization": {"l1": 0.0, "l2_weight_decay": 1e-4},
        "augmentation": "positive-only mild rotation/zoom; same cached features as Step 14",
        "selection_metric": "Fold-2 validation PR-AUC",
        "threshold_policy": "maximum F2 on Fold-2 validation only",
        "test_used_for_selection": False,
        "previous_results_modified": False,
    }
    write_json(output_dir / "experiment_specification.json", specification)
    specification_lines = [
        "# Step 16: Uncertainty-Aware Cross-View GATv2 Feasibility Experiment",
        "",
        "This is a controlled feasibility test, not a confirmed novelty claim.",
        "All previous experiments and results are preserved.",
        "",
        "## Controlled arms",
        "",
        "| Arm | Cross-view messages | Entropy uncertainty gate |",
        "|---|---|---|",
        "| Existing Step 14 GATv2 baseline | No | No |",
        "| Basic cross-view GATv2 | Yes | No |",
        "| Uncertainty-gated cross-view GATv2 | Yes | Yes |",
        "",
        "## Fixed protocol",
        "",
        "- Fold 1: training (2,238 breast pairs; 57 positive).",
        "- Fold 2: validation/checkpoint and maximum-F2 threshold selection (745; 19 positive).",
        "- Fold 3: independent test evaluated after the threshold is frozen (745; 19 positive).",
        "- Same seed, weighted BCE, L2=0.0001 and positive-only mild augmentation.",
        f"- Each patch retains {args.step16_top_k} possible cross-view matches.",
        "- Appearance is learnable; normalized x is a coarse chest-wall-to-nipple prior.",
        "- Normalized y is deliberately weak because CC/MLO projection geometry is ambiguous.",
        "",
        "## Predefined feasibility rule",
        "",
        "Proceed to five-fold confirmation only if the uncertainty-gated validation PR-AUC "
        "exceeds the baseline by at least 0.01 and is not lower than basic cross-view GATv2.",
    ]
    (output_dir / "experiment_specification.md").write_text(
        "\n".join(specification_lines) + "\n", encoding="utf-8"
    )
    preflight = {
        **specification,
        "passed": True,
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "variant_cache": str(variant_path),
    }
    write_json(output_dir / "preflight.json", preflight)

    _step16_stage(2, 5, "architecture forward-pass smoke check")
    smoke_dataset = VariantMammographyGraphPairDataset(
        root / "results" / "step6_graph_construction", folds=[1]
    )
    smoke_device = torch.device(
        args.device
        if args.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    smoke_loader = make_loader(smoke_dataset, min(2, args.gnn_batch_size), False, smoke_device)
    smoke_batch = next(iter(smoke_loader))
    cc_graph, mlo_graph, smoke_targets = move_batch(smoke_batch, smoke_device)
    for arm in ("basic_cross_view", "uncertainty_gated"):
        model = _step16_model(args, arm).to(smoke_device).eval()
        with torch.inference_mode():
            details = model(cc_graph, mlo_graph, return_details=True)
        if details["logits"].shape != smoke_targets.shape:
            raise RuntimeError(f"Step 16 {arm} smoke-test output shape mismatch.")
        if not torch.isfinite(details["logits"]).all():
            raise RuntimeError(f"Step 16 {arm} smoke-test produced non-finite logits.")
        model.train()
        smoke_logits = model(cc_graph, mlo_graph)
        smoke_loss = F.binary_cross_entropy_with_logits(
            smoke_logits, smoke_targets
        )
        smoke_loss.backward()
        finite_gradients = [
            torch.isfinite(parameter.grad).all().item()
            for parameter in model.parameters()
            if parameter.grad is not None
        ]
        if not finite_gradients or not all(finite_gradients):
            raise RuntimeError(f"Step 16 {arm} backward smoke test failed.")
        print(
            f"{arm}: parameters={sum(p.numel() for p in model.parameters()):,}, "
            f"raw correspondence confidence={details['mean_raw_confidence'].item():.4f}, "
            f"forward/backward=PASS",
            flush=True,
        )
        del model
    smoke_dataset.close()
    if smoke_device.type == "cuda":
        torch.cuda.empty_cache()
    if args.preflight_only:
        print("Step 16 preflight passed. No model training was performed.", flush=True)
        print(f"Preflight saved: {output_dir / 'preflight.json'}", flush=True)
        return

    selected_arms = (
        ("baseline", "basic_cross_view", "uncertainty_gated")
        if args.step16_arm == "all"
        else (args.step16_arm,)
    )
    _step16_stage(3, 5, "reuse the exact independent-view Step 14 baseline")
    if "baseline" in selected_arms or args.step16_arm == "all":
        _step16_baseline_reference(root, output_dir, manifest)

    _step16_stage(4, 5, "train requested cross-view arms with resumable progress")
    for arm in ("basic_cross_view", "uncertainty_gated"):
        if arm in selected_arms:
            print(f"\nStarting controlled arm: {arm}", flush=True)
            _step16_train_arm(
                args, root, output_dir, arm, manifest, variant_path
            )

    _step16_stage(5, 5, "save compact comparison and predefined decision")
    _step16_finalize(output_dir)
    print(f"Step 16 results: {output_dir}", flush=True)


def complete_main() -> None:
    parser = build_complete_argument_parser()
    args = parser.parse_args()
    validate_complete_args(parser, args)
    configure_data_root(args.data_root)

    if args.step == "1":
        run_step1_dataset_audit()
    elif args.step == "2":
        run_step2_clahe_evaluation()
    elif args.step == "3":
        run_step3_holdout_split()
    elif args.step == "4":
        run_step4_combined_preprocessing()
    elif args.step == "5":
        run_step5_feature_extraction(args)
    elif args.step == "6":
        run_step6_graph_construction(make_step6_args(args))
    elif args.step == "7":
        run_step7_model_design(make_step7_args(args))
    elif args.step == "8":
        run_step8_all(args)
    elif args.step == "9.1":
        run_step91_gin(args)
    elif args.step == "9.2":
        run_step92_graphgps(args)
    elif args.step == "9.3":
        run_step93_graphormer(args)
    elif args.step == "11":
        run_step11_five_fold_evaluation(args)
    elif args.step == "12.1":
        run_step121_calibration_diagnostic(args)
    elif args.step == "13":
        run_step13_vindr_external_preflight(args)
    elif args.step == "13.1":
        run_step131_vindr_geometry_sensitivity(args)
    elif args.step == "13.2":
        run_step132_vindr_reliability_domain_shift(args)
    elif args.step == "14":
        run_step14_independent_holdout(args)
    elif args.step == "15":
        run_step15_multilevel_xai(args)
    elif args.step == "15.1":
        run_step151_deterministic_gatv2_attribution(args)
    elif args.step == "16":
        run_step16_cross_view_gatv2_feasibility(args)
    elif args.step == "all-through-4":
        run_step1_dataset_audit()
        run_step2_clahe_evaluation()
        run_step3_holdout_split()
        run_step4_combined_preprocessing()
    else:
        run_step1_dataset_audit()
        run_step2_clahe_evaluation()
        run_step3_holdout_split()
        run_step4_combined_preprocessing()
        run_step5_feature_extraction(args)
        run_step6_graph_construction(make_step6_args(args))
        run_step7_model_design(make_step7_args(args))
        run_step8_all(args)


if __name__ == "__main__":
    complete_main()
