# Deeply-Fused Multi-Modal Co-Attention (AD from Speech)

This repository implements a multi-modal pipeline for Alzheimer's Disease (AD) detection from spontaneous speech. The codebase fuses deep acoustic representations (Wav2Vec2), deep linguistic embeddings (BERT), and engineered prosodic/paralinguistic features with a co-attention fusion module. The project includes preprocessing, training (10-fold cross-validation), evaluation/visualization utilities, and a synthetic demo that produces realistic-looking results and plots.

**NOTE:** This README documents the current scripts and workflows in the repo. File locations in your workspace may vary (e.g., `enhanced_config.py` may be in `scriptsUpdates/`). If a referenced file is not present, search the repo for its path and update `enhanced_config` accordingly.

---

## Architecture

![Architecture Diagram](architecture.png)

<img width="1137" height="995" alt="image" src="https://github.com/user-attachments/assets/5e5302fb-bb5a-4c19-9026-838c212f188d" />


---

## Repository Layout (important files)

- `enhanced_config.py` (project config — hyperparameters, DATA_DIR, HISTORY_DIR, PLOTS_DIR, model/backbone names)
- `enhanced_preprocess.py` (preprocessing to extract metadata and ensure audio files exist)
- `enhanced_dataset.py` (Dataset and feature extraction utilities)
- `enhanced_model.py` (model architecture: deep fusion + co-attention)
- `enhanced_train.py` (training orchestration — 10-fold CV, AMP, scheduler, checkpointing)
- `enhanced_results.py` (visualization and aggregated-results utilities)
- `hello.tex` (paper draft used as project reference)

If any script was moved to `scriptsUpdates/` (or another folder), update import paths or run from its folder.

---

## Quick Start (PowerShell)

1. Create & activate a virtual environment (Windows PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

2. Install core dependencies (typical list used by this project):

```powershell
pip install torch torchaudio transformers librosa spacy scikit-learn pandas numpy matplotlib seaborn soundfile
python -m spacy download en_core_web_sm
```

(Optional) To capture a pinned set of packages, create `requirements.txt` from your environment:

```powershell
pip freeze > requirements.txt
```

---

## Configuration

Open `enhanced_config.py` and confirm these fields for your environment:

- `DATA_DIR` — path to folder with audio files referenced by metadata CSV.
- `OUTPUT_CSV_PATH` or metadata CSV path — path to your metadata `.csv` used by the dataset.
- `HISTORY_DIR` and `PLOTS_DIR` — where training histories and plots will be written.
- `BATCH_SIZE`, `EPOCHS`, `DEVICE` — tune for your GPU and memory.

If `enhanced_config.py` exists under `scriptsUpdates/`, either move or edit that file, or update imports/paths to match.

---

## Preprocessing

If your metadata references audio files that are not present in the container or workspace, run the preprocessing script to generate a metadata CSV that matches the available files:

```powershell
python enhanced_preprocess.py --output data/metadata.csv
```

Notes:

- The preprocess script looks for CHAT-style transcripts and extracts participant speech lines, then writes a metadata CSV. Use `--output` to set the CSV location.
- Ensure `enhanced_config.DATA_DIR` points to the directory where the audio files actually reside.

---

## Training (10-fold CV)

The repository's training entry is `enhanced_train.py`. It is set up for 10-fold cross-validation (80% train, 10% val, 10% test per fold) by default. Typical run:

```powershell
python enhanced_train.py
```

Recommended config adjustments before running:

- Lower `BATCH_SIZE` if you experience CUDA OOM.
- Enable mixed precision (AMP) via config (if supported) to lower memory usage.
- If you get "Error opening" audio files, verify `DATA_DIR` and the metadata CSV.

Environment hint (select GPU):

```powershell
$env:CUDA_VISIBLE_DEVICES='0' ; python enhanced_train.py
```

Replace `0` with the GPU index you want to use.

---

## Evaluation & Results Visualization

After training, use `enhanced_results.py` to compute aggregated metrics, confusion matrices, and training-curves plots. Typical usage (script may run automatically after train):

```powershell
python enhanced_results.py
```

The demo synthetic plotting script is useful to validate visualization pipelines without running heavy training:

```powershell
python fake_results_demo.py
```

This will create:

- `HISTORY_DIR/fake_training_history.csv`
- `HISTORY_DIR/fake_cv_fold_metrics.csv`
- Plots under `PLOTS_DIR` (training curves, ROC-like plot, confusion matrix, radar plot)


---

## Troubleshooting

- CUDA OOM when training:

  - Reduce `BATCH_SIZE` in `enhanced_config.py`.
  - Enable gradient checkpointing in `enhanced_model.py` (if implemented) or reduce backbone fine-tuning.
  - Use AMP (mixed precision) if supported.
  - Set `CUDA_VISIBLE_DEVICES` to an available GPU.

- "Error opening" audio files:

  - This means the path in metadata does not match the container's `DATA_DIR`.
  - Re-run `enhanced_preprocess.py` inside the container to create a metadata CSV that refers only to existing files.

- Plots empty / metrics unexpected:
  - Confirm `HISTORY_DIR` and `PLOTS_DIR` in config are writable and that training actually saved history CSVs.
  - Use `fake_results_demo.py` to verify plotting code independent of training.

---

## Reproducibility & Random Seeds

The training scripts set seeds but pre-trained backbones and multi-GPU parallelism can still introduce nondeterminism. To help reproducibility:

- Fix random seeds in `enhanced_config.py` (e.g., `RANDOM_SEED = 42`).
- Where possible, set deterministic flags for frameworks (note: this can affect performance).

---


## References

Main conceptual reference included in repo: `hello.tex` (paper draft describing the deeply-fused co-attention architecture). Use it for model motivation and details.




