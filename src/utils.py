# Copyright (c) 2025 Nikkei Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import random

import numpy as np
import pandas as pd
from sklearn.metrics import auc, roc_curve
from transformers import set_seed

from .accelerator import seed_accelerator

METRIC_COLUMNS = ("auroc", "fpr95", "tpr05", "tpr01")
AUDIT_SCORE_COLUMNS = (
    "mean_score",
    "std_score",
    "min_score",
    "median_score",
    "max_score",
)


def format_results_df(results_df: pd.DataFrame) -> pd.DataFrame:
    """Format raw metric and timing values for human-readable display

    Args:
        results_df: DataFrame with raw metric values

    Returns:
        Copy of the DataFrame with metric columns formatted as percentages
    """
    formatted_df = results_df.copy()
    for column in METRIC_COLUMNS:
        if column in formatted_df.columns:
            formatted_df[column] = formatted_df[column].map(
                lambda value: f"{value:.1%}"
            )
    if "elapsed_seconds" in formatted_df.columns:
        formatted_df["elapsed_seconds"] = formatted_df["elapsed_seconds"].map(
            lambda value: f"{value:.2f}s"
        )
    for column in AUDIT_SCORE_COLUMNS:
        if column in formatted_df.columns:
            formatted_df[column] = formatted_df[column].map(
                lambda value: f"{value:.4f}"
            )
    return formatted_df


def fix_seed(seed: int = 0) -> None:
    """Fix random seed across Python, NumPy, Transformers, and active accelerator

    Args:
        seed: Seed value to fix
    """
    seed_accelerator(seed)
    np.random.seed(seed)
    random.seed(seed)
    set_seed(seed)


def get_metrics(
    scores: list[float], labels: list[int]
) -> tuple[float, float, float, float]:
    """Calculate evaluation metrics

    Args:
        scores: List of scores
        labels: List of labels (1: membership, 0: non-membership)

    Returns:
        auroc: AUROC
        fpr95: FPR when TPR is 95%
        tpr05: TPR when FPR is 5%
        tpr01: TPR when FPR is 1%
    """
    # If only one class is present in labels, metrics are undefined
    if len(set(labels)) < 2:
        return float("nan"), float("nan"), float("nan"), float("nan")
    fpr_list, tpr_list, _ = roc_curve(labels, scores)
    auroc = float(auc(fpr_list, tpr_list))
    try:
        fpr95 = float(fpr_list[np.where(tpr_list >= 0.95)[0][0]])
    except IndexError:
        fpr95 = float("nan")
    try:
        tpr05 = float(tpr_list[np.where(fpr_list <= 0.05)[0][-1]])
    except IndexError:
        tpr05 = float("nan")
    try:
        tpr01 = float(tpr_list[np.where(fpr_list <= 0.01)[0][-1]])
    except IndexError:
        tpr01 = float("nan")
    return auroc, fpr95, tpr05, tpr01
