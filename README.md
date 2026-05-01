# OncoAgent

A production-style AI decision system combining PyTorch-based Glioblastoma subtype classification using bulk RNA sequencing data from TCGA, MLflow-driven experiment tracking, RAG pipelines for evidence retrieval, and agentic workflows, deployed via FastAPI and Docker.

---

## Architecture

```
Data Ingestion → Preprocessing → PyTorch Classifier → MLflow Tracking
     ↓                                                       ↓
UCSC Xena (GDC)                                    Experiment comparison
TCGA-GBM RNA-seq                                   Model + scaler artifacts

[Planned] RAG Pipeline → Agent Orchestration → FastAPI → Docker
```

---

## Implemented

### 1. Data Ingestion (`src/data_loader.py`)

- Downloads log2(TPM+1) bulk RNA-seq expression data from UCSC Xena (GDC Hub)
- Downloads matched clinical metadata (tissue type, age, gender)
- Loads GBM subtype annotations from local phenotype TSV (`data/TCGA-GBM.pheno.tsv`)
- Merges expression, clinical, and phenotype data on sample ID
- Normalises TCGA sample IDs (strips vial suffix), deduplicates, and drops samples with missing values

### 2. Preprocessing & Feature Engineering (`src/utils.py`)

- **Low-count gene filter** — removes genes expressed below 1 TPM in more than 90% of samples
- **Variance threshold filter** — removes low-variance genes using `sklearn.VarianceThreshold`; filtered gene lists saved to `data/`
- **Outlier detection** — flags sample outliers via `IsolationForest` (default 5% contamination); outlier sample lists saved per threshold to `data/`
- **PCA visualisation** — plots first two PCs coloured by subtype, with outliers marked, before and after removal
- **Metrics comparison plots** — grouped bar charts of per-subtype precision, recall, and F1 across runs
- **Threshold sweep plot** — macro F1, precision, and recall vs variance threshold for each condition

### 3. PyTorch Classification Model (`src/model.py`)

- **`GBMDataset`** — `torch.utils.data.Dataset` wrapping expression features and integer-encoded subtype labels
- **`GBMClassifier`** — 3-layer MLP:
  - `Linear(input_dim → 256) → ReLU → Dropout(0.3)`
  - `Linear(256 → 128) → ReLU → Dropout(0.3)`
  - `Linear(128 → num_classes)`

### 4. Training & Evaluation (`src/train.py`)

- Reproducible seeding across Python, NumPy, and PyTorch (`set_seed`)
- Stratified 80/20 train/val split with `StandardScaler` normalisation
- Training loop: Adam optimiser, `CrossEntropyLoss`, per-epoch MLflow metric logging (`train_loss`, `val_loss`, `val_acc`)
- Evaluation: `sklearn.classification_report` per subtype; final accuracy, macro precision/recall/F1 logged to MLflow

### 5. Experiment Orchestration & MLflow Tracking (`src/main.py`)

- MLflow experiment: `GBM-Subtype-Classification`
- Sweeps over variance thresholds `[0.05, 0.1, 0.2]`
- For each threshold: runs two experiments — **before** and **after** outlier removal
- Logs all hyperparameters, preprocessing stats, per-epoch metrics, final metrics, trained model (PyTorch), and fitted scaler (joblib) as MLflow artifacts
- Saves all plots to `plots/`

---

## Planned

| Layer | Status |
|---|---|
| RAG pipeline — biomedical literature retrieval | Planned |
| Agent orchestration — OpenAI SDK agentic loop | Planned |
| FastAPI serving layer | Dependency added |
| Docker deployment | Planned |

---

## Setup

```bash
# Install dependencies
poetry install

# Run the full experiment sweep
poetry run python src/main.py

# Launch MLflow UI to inspect runs
mlflow ui

# Launch Jupyter for exploration
poetry run jupyter notebook
```

---

## Project Structure

```
OncoAgent/
├── src/
│   ├── data_loader.py     # TCGA-GBM data ingestion and merging
│   ├── model.py           # GBMDataset and GBMClassifier (PyTorch)
│   ├── train.py           # Training loop, evaluation, MLflow logging
│   ├── utils.py           # Preprocessing, outlier detection, plotting
│   └── main.py            # Experiment orchestration entry point
├── data/
│   ├── TCGA-GBM.pheno.tsv          # GBM subtype annotations
│   ├── low_count_genes.tsv          # Genes removed by count filter
│   ├── low_variance_genes.tsv       # Genes removed by variance filter
│   └── outlier_samples_vt*.tsv      # Outlier samples per threshold
├── plots/                            # Generated PCA, metrics, and sweep plots
├── notebook/
│   └── explore.ipynb                # Exploratory analysis
└── pyproject.toml
```

---

## Data Source

Expression and clinical data are downloaded at runtime from [UCSC Xena / GDC Hub](https://gdc-hub.s3.us-east-1.amazonaws.com/). Subtype annotations (`TCGA-GBM.pheno.tsv`) are sourced from the TCGA PanCanAtlas phenotype files.
