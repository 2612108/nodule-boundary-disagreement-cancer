# Interreader nodule boundary disagreement and perinodular image features for lung cancer discrimination at screening CT

Code, time-stamped protocols and aggregate results for a manuscript under review.

**Question.** Does disagreement between readers about the nodule boundary, or simple attenuation features of the lung around the nodule, add to a size-based model for discriminating cancer at low-dose screening CT?

**Short answer.** Disagreement was moderately repeatable, but no improvement in discrimination over the size-based model was detected. The perinodular result was inconclusive.

## Contents

- `protocol/`: the gate protocol and the protocols of Parts B to H, each written before the corresponding analysis was run (dates are in the headers).
- `src/`: analysis code. `get_seg.py` and `extract.py` download and read the reader segmentations; `gate.py` and `partB.py` to `partH.py` run the analyses; `table1.py`, `demog.py`, `make_figs.py`, `fig6.py` and `graphical_abstract.py` build the tables and figures.
- `results/`: aggregate results (`*.json`) and run logs. No patient-level rows are stored here.

## Data

No images or patient-level data are stored in this repository. All data are public:

- LIDC-annot-NLST501 per-reader segmentations, The Cancer Imaging Archive, https://doi.org/10.7937/y2dx-e334
- National Lung Screening Trial CT images and clinical tables (Imaging Data Commons / Cancer Data Access System).

Paths in the code are placeholders: replace `/path/to/project` (working folder with `raw/` and `results/`), `/path/to/nlst` (CT volumes and clinical tables) and `/path/to/nlst501_refs.csv` (nodule-level reference labels of the data set) with your own locations.

## Requirements

Python 3 with numpy, pandas, scipy, scikit-learn, SimpleITK, pydicom and matplotlib.

## Contact

Corresponding author: Thanh-Nghia Nguyen, Ho Chi Minh City University of Technology and Engineering (HCM-UTE), Vietnam.
