# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

OncoAgent is a production-style AI decision system for Glioblastoma subtype classification. The planned architecture combines:
- PyTorch-based classification on bulk RNA sequencing data from TCGA
- MLflow experiment tracking
- RAG pipelines for biomedical evidence retrieval
- Agentic workflows orchestrated via the OpenAI SDK
- FastAPI serving layer with Docker deployment

## Toolchain

- **Python**: 3.12 (pinned via `.python-version`)
- **Package manager**: Poetry (`pyproject.toml` uses `poetry-core` build backend)
- **Notebook environment**: Jupyter / ipykernel

## Common Commands

```bash
# Install dependencies
poetry install

# Run the entry point
poetry run python main.py

# Launch Jupyter
poetry run jupyter notebook

# Add a dependency
poetry add <package>
```

## Key Dependencies

| Purpose | Libraries |
|---|---|
| Data | pandas, polars, numpy, scipy |
| ML / DL | torch, scikit-learn |
| Dimensionality reduction | umap-learn, pynndescent |
| Gene set analysis | gseapy |
| Visualization | matplotlib, seaborn |
| AI / Agents | openai |
| Utilities | tqdm, joblib |

## Architecture Notes

The project is in early scaffolding. When building out, the expected layers are:
1. **Data ingestion** — TCGA bulk RNA-seq loading and preprocessing (pandas/polars)
2. **Classification model** — PyTorch neural network for GBM subtype prediction
3. **Experiment tracking** — MLflow (not yet in dependencies; add when needed)
4. **RAG pipeline** — biomedical literature retrieval feeding into agent context
5. **Agent orchestration** — OpenAI SDK-based agentic loop driving clinical decision logic
6. **API layer** — FastAPI (not yet in dependencies; add when needed)
