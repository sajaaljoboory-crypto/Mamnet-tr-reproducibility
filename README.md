# MAMNET-TR reproducibility code

This release contains the analysis and modelling entry points for the MAMNET-TR
study. It is intended to support reproducibility without distributing the
private MAMNET-TR examinations, VinDr-Mammo images, or
generated result files.

## Included code

- `src/mammo_tr_complete_research_pipeline.py` — cohort audit, preprocessing,
  frozen ResNet-50 patch features, spatial graphs, paired GATv2 training,
  internal evaluation, cross-validation, explainability, and report outputs.
- `src/vindr_transfer_learning.py` — leakage-controlled VinDr-Mammo split,
  preprocessing, source-initialized/ImageNet-only adaptation, calibration, and
  locked-test evaluation.

The scripts preserve the study's StudyId-level partitioning and do not include
patient data. The trained checkpoints are available in the v1.0.0 GitHub Release asset.

## Data and checkpoints

Place data outside this release and provide paths explicitly. The scripts never
overwrite the original image files. For the VinDr workflow, the data root must
contain `breast-level_annotations.csv` and `images_png/`.

For source-initialized VinDr adaptation, provide the MAMNET-TR checkpoints with
`--source-efficientnet-checkpoint` and `--source-gatv2-checkpoint`, or set
`MAMNET_CHECKPOINT_ROOT`. No local drive letters are required.

## Example commands

```bash
python src/mammo_tr_complete_research_pipeline.py --help
python src/mammo_tr_complete_research_pipeline.py --step 1 --data-root /path/to/mamnet_tr

python src/vindr_transfer_learning.py --help
python src/vindr_transfer_learning.py --stage split --vindr-root /path/to/vindr
```

Run a smoke stage before a full GPU experiment. Full training and external
evaluation require the dataset, compatible PyTorch/PyTorch-Geometric builds,
and the appropriate pretrained weights.

## Reproducibility notes

- Target labels are radiologist-assigned BI-RADS categories, not pathology-
  confirmed malignancy.
- BI-RADS 0 is excluded from the binary modelling cohort.
- Study-level grouping is retained for partitioning and paired bootstrap
  analyses.
- Results are written to an output directory and are not committed to this
  repository.

## License and data access

This code is released for research use subject to the authors' chosen license.
The datasets remain subject to their original access and usage agreements.
