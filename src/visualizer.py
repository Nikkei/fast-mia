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

import logging
import os
from pathlib import Path
from typing import Any

# Fix matplotlib backend before import (for Kaggle/Jupyter environments)
os.environ.pop("MPLBACKEND", None)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve


class Visualizer:
    """Visualizer for MIA evaluation results"""

    def __init__(self, output_dir: Path) -> None:
        """Initialize visualizer

        Args:
            output_dir: Directory to save plots
        """
        self.output_dir = output_dir
        self.figures_dir = output_dir / "figures"
        self.figures_dir.mkdir(parents=True, exist_ok=True)

    def plot_roc_curves(
        self,
        results: list[dict[str, Any]],
        labels: list[int],
    ) -> Path:
        """Plot ROC curves for all methods

        Args:
            results: List of method results containing scores
            labels: Ground truth labels

        Returns:
            Path to saved figure
        """
        fig, ax = plt.subplots(figsize=(10, 8))

        colors = plt.cm.tab10(np.linspace(0, 1, len(results)))

        for i, result in enumerate(results):
            method_name = result["method_name"]
            scores = result["scores"]

            if len(set(labels)) < 2:
                continue

            fpr, tpr, _ = roc_curve(labels, scores)
            auroc = result["auroc"]

            ax.plot(
                fpr,
                tpr,
                color=colors[i],
                lw=2,
                label=f"{method_name} (AUC={auroc:.3f})",
            )

        ax.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--", label="Random")
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel("False Positive Rate", fontsize=12)
        ax.set_ylabel("True Positive Rate", fontsize=12)
        ax.set_title("ROC Curves for MIA Methods", fontsize=14)
        ax.legend(loc="lower right", fontsize=9)
        ax.grid(True, alpha=0.3)

        output_path = self.figures_dir / "roc_curves.png"
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        logging.info(f"ROC curves saved to {output_path}")
        return output_path

    def plot_roc_curves_log(
        self,
        results: list[dict[str, Any]],
        labels: list[int],
    ) -> Path:
        """Plot log-scale ROC curves emphasizing low-FPR behavior

        Args:
            results: List of method results containing scores
            labels: Ground truth labels

        Returns:
            Path to saved figure
        """
        fig, ax = plt.subplots(figsize=(10, 8))

        colors = plt.cm.tab10(np.linspace(0, 1, max(len(results), 1)))
        num_negatives = sum(1 for label in labels if label == 0)
        low_bound = min(1e-2, max(1e-4, 0.5 / max(num_negatives, 1)))

        for i, result in enumerate(results):
            method_name = result["method_name"]
            scores = result["scores"]

            if len(set(labels)) < 2:
                continue

            fpr, tpr, _ = roc_curve(labels, scores)
            auroc = result["auroc"]
            tpr01 = result.get("tpr01")
            tpr01_str = (
                f", TPR@1%={tpr01:.3f}"
                if tpr01 is not None and not np.isnan(tpr01)
                else ""
            )

            fpr_clipped = np.maximum(fpr, low_bound)
            tpr_clipped = np.maximum(tpr, low_bound)
            ax.plot(
                fpr_clipped,
                tpr_clipped,
                color=colors[i],
                lw=2,
                label=f"{method_name} (AUC={auroc:.3f}{tpr01_str})",
            )

        diag = np.logspace(np.log10(low_bound), 0.0, 200)
        ax.plot(diag, diag, color="gray", lw=1, linestyle="--", label="Random")
        if low_bound <= 0.01:
            ax.axvline(0.01, color="dimgray", lw=1, linestyle=":", label="1% FPR")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim([low_bound, 1.0])
        ax.set_ylim([low_bound, 1.05])
        ax.set_xlabel("False Positive Rate (log scale)", fontsize=12)
        ax.set_ylabel("True Positive Rate (log scale)", fontsize=12)
        ax.set_title("Log-Scale ROC Curves for MIA Methods", fontsize=14)
        ax.legend(loc="lower right", fontsize=9)
        ax.grid(True, which="both", alpha=0.3)

        output_path = self.figures_dir / "roc_curves_log.png"
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        logging.info(f"Log-scale ROC curves saved to {output_path}")
        return output_path

    def plot_score_distributions(
        self,
        results: list[dict[str, Any]],
        labels: list[int] | None = None,
    ) -> Path:
        """Plot score distributions for each method

        Args:
            results: List of method results containing scores
            labels: Ground truth labels, or None in unlabeled audit mode

        Returns:
            Path to saved figure
        """
        n_methods = len(results)
        n_cols = min(3, max(n_methods, 1))
        n_rows = max(1, (n_methods + n_cols - 1) // n_cols)

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
        if n_methods <= 1:
            axes = np.array([axes])
        axes = axes.flatten()

        labels_arr = np.array(labels) if labels is not None else None

        i = -1
        for i, result in enumerate(results):
            ax = axes[i]
            method_name = result["method_name"]
            scores = np.array(result["scores"], dtype=float)

            if labels_arr is None:
                ax.hist(
                    scores[~np.isnan(scores)],
                    bins=30,
                    alpha=0.7,
                    label="Audit samples",
                    color="steelblue",
                    density=True,
                )
                mean_val = (
                    float(np.nanmean(scores)) if scores.size > 0 else float("nan")
                )
                if not np.isnan(mean_val):
                    ax.axvline(
                        mean_val,
                        color="crimson",
                        linestyle="--",
                        lw=1.5,
                        label=f"Mean={mean_val:.3f}",
                    )
                ax.set_title(f"{method_name}\nMean={mean_val:.3f}", fontsize=11)
            else:
                member_scores = scores[labels_arr == 1]
                nonmember_scores = scores[labels_arr == 0]

                ax.hist(
                    member_scores,
                    bins=30,
                    alpha=0.6,
                    label="Member",
                    color="steelblue",
                    density=True,
                )
                ax.hist(
                    nonmember_scores,
                    bins=30,
                    alpha=0.6,
                    label="Non-member",
                    color="coral",
                    density=True,
                )
                ax.set_title(f"{method_name}\nAUROC={result['auroc']:.3f}", fontsize=11)

            ax.set_xlabel("Score", fontsize=10)
            ax.set_ylabel("Density", fontsize=10)
            ax.legend(loc="upper right", fontsize=8)
            ax.grid(True, alpha=0.3)

        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)

        fig.tight_layout()

        output_path = self.figures_dir / "score_distributions.png"
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        logging.info(f"Score distributions saved to {output_path}")
        return output_path

    def plot_metrics_comparison(
        self,
        results: list[dict[str, Any]],
    ) -> Path:
        """Plot bar chart comparing metrics across methods

        Args:
            results: List of method results containing metrics

        Returns:
            Path to saved figure
        """
        methods = [r["method_name"] for r in results]
        aurocs = [r["auroc"] for r in results]
        fpr95s = [r["fpr95"] for r in results]
        tpr05s = [r["tpr05"] for r in results]
        has_tpr01 = bool(results) and all("tpr01" in r for r in results)

        x = np.arange(len(methods))
        fig, ax = plt.subplots(figsize=(max(12, len(methods) * 1.3), 6))

        bar_groups: list[matplotlib.container.BarContainer] = []
        if has_tpr01:
            tpr01s = [r["tpr01"] for r in results]
            width = 0.2
            bar_groups.append(
                ax.bar(x - 1.5 * width, aurocs, width, label="AUROC", color="steelblue")
            )
            bar_groups.append(
                ax.bar(
                    x - 0.5 * width, fpr95s, width, label="FPR@95%TPR", color="coral"
                )
            )
            bar_groups.append(
                ax.bar(
                    x + 0.5 * width,
                    tpr05s,
                    width,
                    label="TPR@5%FPR",
                    color="seagreen",
                )
            )
            bar_groups.append(
                ax.bar(
                    x + 1.5 * width,
                    tpr01s,
                    width,
                    label="TPR@1%FPR",
                    color="mediumpurple",
                )
            )
        else:
            width = 0.25
            bar_groups.append(
                ax.bar(x - width, aurocs, width, label="AUROC", color="steelblue")
            )
            bar_groups.append(
                ax.bar(x, fpr95s, width, label="FPR@95%TPR", color="coral")
            )
            bar_groups.append(
                ax.bar(x + width, tpr05s, width, label="TPR@5%FPR", color="seagreen")
            )

        ax.set_xlabel("Method", fontsize=12)
        ax.set_ylabel("Score", fontsize=12)
        ax.set_title("Metrics Comparison Across MIA Methods", fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=45, ha="right", fontsize=9)
        ax.legend(loc="upper right", fontsize=10)
        ax.set_ylim(0, 1.1)
        ax.grid(True, alpha=0.3, axis="y")

        def add_labels(bars: matplotlib.container.BarContainer) -> None:
            for bar in bars:
                height = bar.get_height()
                if not np.isnan(height):
                    ax.annotate(
                        f"{height:.2f}",
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                    )

        for bars in bar_groups:
            add_labels(bars)

        fig.tight_layout()

        output_path = self.figures_dir / "metrics_comparison.png"
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        logging.info(f"Metrics comparison saved to {output_path}")
        return output_path

    def plot_chunk_scaling(
        self,
        chunk_scaling_df: pd.DataFrame,
        alpha: float = 0.05,
    ) -> Path:
        """Plot statistical significance and detection power vs number of chunks.

        Args:
            chunk_scaling_df: DataFrame returned by ``compute_chunk_scaling``
            alpha: Significance level for threshold reference line

        Returns:
            Path to saved figure
        """
        fig, (ax_sig, ax_pow) = plt.subplots(1, 2, figsize=(13, 5.5))

        methods = list(dict.fromkeys(chunk_scaling_df["method"].tolist()))
        colors = plt.cm.tab10(np.linspace(0, 1, max(len(methods), 1)))

        for idx, method_name in enumerate(methods):
            sub = chunk_scaling_df[
                chunk_scaling_df["method"] == method_name
            ].sort_values("chunk_size")
            x_vals = sub["chunk_size"].to_numpy(dtype=float)
            mean_logp = sub["mean_neg_log10_p"].to_numpy(dtype=float)
            q25_logp = sub["q25_neg_log10_p"].to_numpy(dtype=float)
            q75_logp = sub["q75_neg_log10_p"].to_numpy(dtype=float)
            power = sub["power_at_alpha"].to_numpy(dtype=float)

            ax_sig.plot(
                x_vals,
                mean_logp,
                marker="o",
                lw=2,
                color=colors[idx],
                label=method_name,
            )
            ax_sig.fill_between(
                x_vals, q25_logp, q75_logp, color=colors[idx], alpha=0.18
            )

            ax_pow.plot(
                x_vals,
                power,
                marker="s",
                lw=2,
                color=colors[idx],
                label=method_name,
            )

        sig_line = -np.log10(max(alpha, 1e-12))
        ax_sig.axhline(
            sig_line,
            color="crimson",
            linestyle="--",
            lw=1.2,
            label=f"p = {alpha:g}",
        )
        ax_sig.set_xscale("log")
        ax_sig.set_xlabel("Number of Chunks (m)", fontsize=11)
        ax_sig.set_ylabel("-log10(p-value)", fontsize=11)
        ax_sig.set_title("Significance Scaling vs Chunk Count", fontsize=12)
        ax_sig.legend(loc="upper left", fontsize=8)
        ax_sig.grid(True, which="both", alpha=0.3)

        ax_pow.axhline(
            0.80,
            color="dimgray",
            linestyle=":",
            lw=1.2,
            label="80% Power",
        )
        ax_pow.set_xscale("log")
        ax_pow.set_ylim([0.0, 1.05])
        ax_pow.set_xlabel("Number of Chunks (m)", fontsize=11)
        ax_pow.set_ylabel(f"Detection Power (p < {alpha:g})", fontsize=11)
        ax_pow.set_title("Empirical Power vs Chunk Count", fontsize=12)
        ax_pow.legend(loc="lower right", fontsize=8)
        ax_pow.grid(True, which="both", alpha=0.3)

        fig.tight_layout()

        output_path = self.figures_dir / "chunk_scaling.png"
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        logging.info(f"Chunk scaling plot saved to {output_path}")
        return output_path

    def generate_all_plots(
        self,
        results: list[dict[str, Any]],
        labels: list[int] | None = None,
        chunk_scaling_df: pd.DataFrame | None = None,
        alpha: float = 0.05,
    ) -> dict[str, Path]:
        """Generate all visualization plots

        Args:
            results: List of method results
            labels: Ground truth labels, or None in unlabeled audit mode
            chunk_scaling_df: Optional chunk scaling DataFrame
            alpha: Significance threshold for chunk scaling plot

        Returns:
            Dictionary mapping plot names to file paths
        """
        paths: dict[str, Path] = {}

        if labels is not None:
            paths["roc_curves"] = self.plot_roc_curves(results, labels)
            paths["roc_curves_log"] = self.plot_roc_curves_log(results, labels)
        paths["score_distributions"] = self.plot_score_distributions(results, labels)
        if labels is not None:
            paths["metrics_comparison"] = self.plot_metrics_comparison(results)
        if chunk_scaling_df is not None and not chunk_scaling_df.empty:
            paths["chunk_scaling"] = self.plot_chunk_scaling(
                chunk_scaling_df, alpha=alpha
            )

        return paths
