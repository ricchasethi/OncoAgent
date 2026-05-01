import pandas as pd

def remove_vial_number(sample_id:str) -> str:
    """
    Remove vial number from TCGA sample ID if present.
    
    Args:
        sample_id (str): The TCGA sample ID (e.g., "TCGA-06-0139-01A")
    Returns:
        str: The sample ID with vial number removed (e.g., "TCGA-06-0139-01")
    """
    return sample_id[:-1] if len(sample_id) == 16 else sample_id

def remove_low_count_and_variance_genes(df:pd.DataFrame,
                              meta_cols:list[str],
                              variance_threshold:float=0.1,
                              min_expression:float=1.0) -> pd.DataFrame:
    """
    Remove genes with low counts in atleast 10% of samples
    and low variance across samples from the expression DataFrame.

    Args:
        df (pd.DataFrame): The expression DataFrame with samples as rows and genes as columns
        meta_cols (list[str]): List of metadata column names
        variance_threshold (float): The variance threshold below which genes will be removed (default=0.1)
        min_expression (float): Minimum expression level for a gene to be considered expressed (default=1.0)
    Returns:
        pd.DataFrame: The expression DataFrame with low count and variance genes removed
    """
    from sklearn.feature_selection import VarianceThreshold

    # Step 1: Low-count filter
    min_samples = int(0.1 * len(df))

    gene_cols = [c for c in df.columns if c not in meta_cols]
    mask = (df[gene_cols] > min_expression).sum(axis=0) >= min_samples
    filtered_genes = mask[mask].index

    X = df[filtered_genes]
    
    # save genes that do not pass low-count filter to a file
    low_count_genes = mask[~mask].index
    low_count_genes.to_series().to_csv("../data/low_count_genes.tsv", sep="\t", index=False, header=False)

    # Step 2: Variance filter
    selector = VarianceThreshold(threshold=variance_threshold)
    X_var = selector.fit_transform(X)

    selected_genes = X.columns[selector.get_support()]

    df_filtered = df[meta_cols + list(selected_genes)]

    # save genes that do not pass low count and variance filter to a file
    low_variance_genes = X.columns[~selector.get_support()]
    low_variance_genes.to_series().to_csv("../data/low_variance_genes.tsv", sep="\t", index=False, header=False)

    print(f"Final gene count: {len(selected_genes)}")
    return df_filtered

def detect_outliers(df:pd.DataFrame, meta_cols:list[str], contamination:float=0.05) -> pd.DataFrame:
    """
    Detect outliers in the expression DataFrame using Isolation Forest.

    Args:
        df (pd.DataFrame): The expression DataFrame with samples as rows and genes as columns
        meta_cols (list[str]): List of metadata column names
        contamination (float): Expected proportion of outliers in the dataset (default=0.05)
    Returns:
        pd.DataFrame: The expression DataFrame with an additional column 'outlier' indicating outliers
    """
    from sklearn.ensemble import IsolationForest

    gene_cols = [c for c in df.columns if c not in meta_cols]
    X = df[gene_cols]

    iso_forest = IsolationForest(contamination=contamination, random_state=42)
    df['outlier'] = iso_forest.fit_predict(X)

    return df

def pca_plot(num_components:int, df:pd.DataFrame, meta_cols:list[str], hue_col:str, title:str, outlier_col:str|None=None, save_path:str|None=None) -> None:
    """
    Perform PCA on the expression data and create a scatter plot of the first two principal components.

    Args:
        num_components (int): The number of principal components to compute
        df (pd.DataFrame): The expression DataFrame with samples as rows and genes as columns
        meta_cols (list[str]): List of metadata column names
        hue_col (str): The metadata column name to use for coloring the points in the plot
        title (str): The title for the plot
        outlier_col (str | None): Column name containing outlier labels (1=inlier, -1=outlier); when provided, outliers are marked with 'X' markers
        save_path (str | None): If provided, save the figure to this path instead of displaying it
    """
    from sklearn.decomposition import PCA
    import matplotlib.pyplot as plt
    import seaborn as sns

    exclude = set(meta_cols) | ({outlier_col} if outlier_col else set())
    gene_cols = [c for c in df.columns if c not in exclude]
    X = df[gene_cols]

    pca = PCA(n_components=num_components, random_state=42)
    X_pca = pca.fit_transform(X)

    pca_df = pd.DataFrame(data=X_pca, columns=[f'PC{i+1}' for i in range(num_components)])
    pca_df[hue_col] = df[hue_col].values

    plt.figure(figsize=(10, 8))
    if outlier_col is not None:
        pca_df['sample_type'] = df[outlier_col].map({1: 'Inlier', -1: 'Outlier'}).values
        sns.scatterplot(
            data=pca_df, x='PC1', y='PC2', hue=hue_col, style='sample_type',
            markers={'Inlier': 'o', 'Outlier': 'X'}, palette='Set2', s=60,
        )
    else:
        sns.scatterplot(data=pca_df, x='PC1', y='PC2', hue=hue_col, palette='Set2')
    plt.title(title)
    plt.xlabel(f'Principal Component 1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
    plt.ylabel(f'Principal Component 2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
    plt.legend(title=hue_col)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_metrics_comparison(reports: dict[str, dict], save_path: str | None = None) -> None:
    """
    Plot per-subtype precision, recall, and F1 as grouped bar charts across experiments.

    Args:
        reports (dict[str, dict]): Mapping of run label → sklearn classification_report(output_dict=True)
    """
    import matplotlib.pyplot as plt
    import numpy as np

    aggregate_keys = {"accuracy", "macro avg", "weighted avg"}
    subtypes = [k for k in next(iter(reports.values())) if k not in aggregate_keys]
    metrics = ["precision", "recall", "f1-score"]
    labels = list(reports.keys())

    x = np.arange(len(subtypes))
    width = 0.8 / len(labels)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for ax, metric in zip(axes, metrics):
        for i, (label, report) in enumerate(reports.items()):
            values = [report[subtype][metric] for subtype in subtypes]
            offset = (i - len(labels) / 2 + 0.5) * width
            ax.bar(x + offset, values, width, label=label, color=colours[i], alpha=0.85)
        ax.set_title(metric.replace("-", " ").title(), fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(subtypes, rotation=30, ha="right")
        ax.set_ylim(0, 1.1)
        ax.set_ylabel(metric.replace("-", " ").title())
        ax.axhline(1.0, color="grey", linewidth=0.5, linestyle="--")
        ax.legend()

    plt.suptitle("Per-subtype performance: before vs after outlier removal", fontsize=13)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_threshold_sweep(results: list[dict], save_path: str | None = None) -> None:
    """
    Plot macro F1, precision, and recall vs variance threshold for each condition.

    Args:
        results: list of dicts with keys 'threshold' (float), 'label' (str), 'report' (dict)
    """
    import matplotlib.pyplot as plt

    conditions = list(dict.fromkeys(r["label"] for r in results))
    thresholds = sorted(set(r["threshold"] for r in results))
    metric_keys = ["f1-score", "precision", "recall"]
    metric_labels = ["Macro F1", "Macro Precision", "Macro Recall"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=False)

    for ax, key, label in zip(axes, metric_keys, metric_labels):
        for condition in conditions:
            values = [
                r["report"]["macro avg"][key]
                for r in sorted(results, key=lambda x: x["threshold"])
                if r["label"] == condition
            ]
            ax.plot(thresholds, values, marker="o", label=condition)
        ax.set_xlabel("Variance threshold")
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.set_ylim(0, 1.05)
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.suptitle("Performance vs variance threshold", fontsize=13)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()