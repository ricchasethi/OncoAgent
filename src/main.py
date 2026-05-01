import joblib
import mlflow
import mlflow.pytorch
import os
import sys
import tempfile

import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import read_data
from src.utils import remove_low_count_and_variance_genes, detect_outliers, pca_plot, plot_metrics_comparison, plot_threshold_sweep
from src.model import GBMDataset, GBMClassifier
from src.train import train_test_split_and_scale, train_model, evaluate_model, set_seed


def run_experiment(
    label: str,
    df: pd.DataFrame,
    meta_cols: list[str],
    device: torch.device,
    num_epochs: int = 50,
    lr: float = 1e-3,
    batch_size: int = 32,
    variance_threshold: float = 0.1,
    min_expression: float = 1.0,
    contamination: float = 0.05,
    pipeline_stats: dict | None = None,
    seed: int = 42,
) -> dict:
    print(f"\n{'='*60}")
    print(f"  Experiment: {label}  (n={len(df)})")
    print(f"{'='*60}")

    set_seed(seed)

    X_train, X_val, y_train, y_val, label_map, scaler = train_test_split_and_scale(
        df, meta_cols, target_col='subtype'
    )
    print(f"Classes: {label_map}")
    print(f"Train samples: {len(y_train)}, Val samples: {len(y_val)}\n")

    train_loader = DataLoader(GBMDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(GBMDataset(X_val, y_val), batch_size=batch_size, shuffle=False)

    gene_cols = [c for c in df.columns if c not in meta_cols]
    class_dist = {f"n_samples_{k}": int(v) for k, v in df['subtype'].value_counts().items()}

    with mlflow.start_run(run_name=label):
        mlflow.log_params({
            # model hyperparameters
            "cancer_type": "TCGA-GBM",
            "num_epochs": num_epochs,
            "lr": lr,
            "batch_size": batch_size,
            "input_dim": X_train.shape[1],
            "num_classes": len(label_map),
            "hidden_dim": 256,
            # preprocessing parameters
            "variance_threshold": variance_threshold,
            "min_expression": min_expression,
            "contamination": contamination,
            # dataset statistics
            "n_genes": len(gene_cols),
            "n_samples": len(df),
            "n_train": len(y_train),
            "n_val": len(y_val),
            "outliers_removed": "after" in label.lower(),
            "seed": seed,
            **class_dist,
            **(pipeline_stats or {}),
        })

        model = GBMClassifier(input_dim=X_train.shape[1], num_classes=len(label_map))
        model = train_model(model, train_loader, val_loader, num_epochs=num_epochs, lr=lr, device=device)

        print(f"\nClassification report — {label}:")
        report = evaluate_model(model, val_loader, label_map, device)

        mlflow.pytorch.log_model(model, artifact_path="model")

        with tempfile.TemporaryDirectory() as tmpdir:
            scaler_path = os.path.join(tmpdir, "scaler.joblib")
            joblib.dump(scaler, scaler_path)
            mlflow.log_artifact(scaler_path, artifact_path="scaler")

    return report


def main():
    mlflow.set_experiment("GBM-Subtype-Classification")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    variance_thresholds = [0.05, 0.1, 0.2]
    min_expression = 1.0
    contamination = 0.05

    df = read_data("TCGA-GBM")
    meta_cols = ['tissue_type', 'age', 'gender', 'subtype']
    n_genes_raw = len([c for c in df.columns if c not in meta_cols])
    n_samples_raw = len(df)

    plots_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plots")
    os.makedirs(plots_dir, exist_ok=True)

    all_reports = []

    for vt in variance_thresholds:
        print(f"\n{'#'*60}")
        print(f"  Variance threshold: {vt}")
        print(f"{'#'*60}")

        df_filtered = remove_low_count_and_variance_genes(
            df, meta_cols, variance_threshold=vt, min_expression=min_expression
        )
        print("Filtered DataFrame shape:", df_filtered.shape)
        n_genes_filtered = len([c for c in df_filtered.columns if c not in meta_cols])

        df_outliers = detect_outliers(df_filtered, meta_cols, contamination=contamination)
        print("Outlier counts:", df_outliers['outlier'].value_counts())

        df_outliers[df_outliers['outlier'] == -1][['subtype']]\
            .reset_index()\
            .to_csv(f"../data/outlier_samples_vt{vt}.tsv", sep="\t", index=False)

        df_clean = df_outliers[df_outliers['outlier'] == 1].drop(columns=['outlier'])

        pca_plot(num_components=2, df=df_outliers, meta_cols=meta_cols, hue_col='subtype',
                 title=f'PCA before outlier removal (vt={vt})', outlier_col='outlier',
                 save_path=os.path.join(plots_dir, f"pca_before_vt{vt}.png"))
        pca_plot(num_components=2, df=df_clean, meta_cols=meta_cols, hue_col='subtype',
                 title=f'PCA after outlier removal (vt={vt})',
                 save_path=os.path.join(plots_dir, f"pca_after_vt{vt}.png"))

        pipeline_stats = {
            "n_genes_raw": n_genes_raw,
            "n_genes_after_filter": n_genes_filtered,
            "n_samples_raw": n_samples_raw,
            "n_samples_after_gene_filter": len(df_filtered),
            "n_samples_after_outlier_removal": len(df_clean),
        }
        shared = dict(
            meta_cols=meta_cols,
            device=device,
            variance_threshold=vt,
            min_expression=min_expression,
            contamination=contamination,
            pipeline_stats=pipeline_stats,
            seed=42,
        )

        report_before = run_experiment(f"vt={vt} | Before outlier removal", df_filtered, **shared)
        report_after = run_experiment(f"vt={vt} | After outlier removal", df_clean, **shared)

        plot_metrics_comparison(
            {f"Before (vt={vt})": report_before, f"After (vt={vt})": report_after},
            save_path=os.path.join(plots_dir, f"metrics_comparison_vt{vt}.png"),
        )

        all_reports.append({"threshold": vt, "label": "Before outlier removal", "report": report_before})
        all_reports.append({"threshold": vt, "label": "After outlier removal", "report": report_after})

    plot_threshold_sweep(
        all_reports,
        save_path=os.path.join(plots_dir, "threshold_sweep.png"),
    )
    print(f"\nPlots saved to {plots_dir}")
    print("Runs logged to MLflow. Launch UI with: mlflow ui")


if __name__ == "__main__":
    main()
