# Fraud Adaptive Framework

This repository contains the source code, scripts, configurations, and supporting files for the thesis project focused on adaptive fraud detection and anomaly detection experimentation.

---

# Dataset Download

The large processed datasets used in this project are hosted externally due to GitHub file size and Git LFS limitations.

## Google Drive Link

https://drive.google.com/drive/folders/1x8hCBq2_0Rl49qzCIiDykEIXzid-zaqm?usp=drive_link

---

# Important Setup Instructions

After downloading the datasets, place the files inside the following directory structure:

```text
fraud-adaptive-framework/
│
├── data/
│   ├── raw/
│   └── processed/
```

Make sure the folder hierarchy remains unchanged to avoid path and loading errors during preprocessing, training, evaluation, and simulation.

---

# Recommended Dataset Structure

```text
data/
├── raw/
│   ├── ieee/
│   ├── paysim/
│   └── Synthetic Financial Fraud Simulation/
│
├── processed/
│   ├── ieee/
│   ├── paysim/
│   └── Synthetic Financial Fraud Simulation/
```

---

# Repository Contents

This repository includes:

- Source code
- Preprocessing scripts
- Model training scripts
- Evaluation scripts
- GUI simulation components
- Configuration files
- Documentation

Large dataset files such as `.npy` and other high-volume processed data are intentionally excluded from the repository.

---

# Notes

- Ensure sufficient storage space before downloading the datasets.
- Some processed dataset files are several gigabytes in size.
- The project may require Python dependencies listed in `requirements.txt` if provided.

---

# Disclaimer

This repository is intended solely for academic and research purposes in partial fulfillment of thesis requirements.
