import random

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from .model import GBMClassifier


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_test_split_and_scale(df: pd.DataFrame, meta_cols: list[str], target_col: str, test_size: float = 0.2, random_state: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, dict, StandardScaler]:
    """
    Split the DataFrame into training and testing sets and scale the features.

    Args:
        df (pd.DataFrame): The expression DataFrame with samples as rows and genes as columns
        meta_cols (list[str]): List of metadata column names
        target_col (str): The name of the target column for prediction
        test_size (float): The proportion of the dataset to include in the test split (default=0.2)
        random_state (int): The seed used by the random number generator

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, dict, StandardScaler]: Scaled train/val features, encoded targets, label mapping, and fitted scaler
    """
    X = df.drop(columns=meta_cols)
    y = df[target_col]

    label_map = {k: i for i, k in enumerate(y.unique())}
    y_encoded = y.map(label_map)

    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=test_size, stratify=y_encoded, random_state=random_state)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return pd.DataFrame(X_train_scaled, columns=X.columns), pd.DataFrame(X_test_scaled, columns=X.columns), y_train, y_test, label_map, scaler


def train_model(
    model: GBMClassifier,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_epochs: int = 50,
    lr: float = 1e-3,
    device: torch.device = torch.device("cpu"),
) -> GBMClassifier:
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, num_epochs + 1):
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(y_batch)

        model.eval()
        val_loss, correct = 0.0, 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                logits = model(X_batch)
                val_loss += criterion(logits, y_batch).item() * len(y_batch)
                correct += (logits.argmax(dim=1) == y_batch).sum().item()

        n_train = len(train_loader.dataset)
        n_val = len(val_loader.dataset)
        epoch_metrics = {
            "train_loss": train_loss / n_train,
            "val_loss": val_loss / n_val,
            "val_acc": correct / n_val,
        }
        mlflow.log_metrics(epoch_metrics, step=epoch)
        print(
            f"Epoch {epoch:3d}/{num_epochs} | "
            f"train_loss={epoch_metrics['train_loss']:.4f} | "
            f"val_loss={epoch_metrics['val_loss']:.4f} | "
            f"val_acc={epoch_metrics['val_acc']:.4f}"
        )

    return model


def evaluate_model(
    model: GBMClassifier,
    val_loader: DataLoader,
    label_map: dict,
    device: torch.device,
) -> dict:
    label_names = [k for k, _ in sorted(label_map.items(), key=lambda x: x[1])]
    all_preds, all_targets = [], []
    model.eval()
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device)
            all_preds.extend(model(X_batch).argmax(dim=1).cpu().tolist())
            all_targets.extend(y_batch.tolist())
    report = classification_report(all_targets, all_preds, target_names=label_names, output_dict=True)
    print(classification_report(all_targets, all_preds, target_names=label_names))

    summary_metrics = {
        "final_accuracy": report["accuracy"],
        "final_macro_precision": report["macro avg"]["precision"],
        "final_macro_recall": report["macro avg"]["recall"],
        "final_macro_f1": report["macro avg"]["f1-score"],
    }
    per_class_metrics = {
        f"{cls}_{metric}": report[cls][metric]
        for cls in label_names
        for metric in ("precision", "recall", "f1-score")
    }
    mlflow.log_metrics({**summary_metrics, **per_class_metrics})
    return report
