"""Model-card figures — legacy §27. Headless (Agg); returns the names actually written."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                    # noqa: E402
import numpy as np                                 # noqa: E402
import pandas as pd                                # noqa: E402

from ..metrics import TOK_ORDER, pts_order


def training_curves(hist: pd.DataFrame, train_summary: dict, fig_dir: Path) -> bool:
    if hist is None or not len(hist):
        return False
    x = hist["epoch"] + 1
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for col, lab, style in (("train_loss", "train (dropout on, epoch mean)", "o-"),
                            ("train_sub_loss", "train subset (eval mode)", "s--"),
                            ("valid_loss", "valid subset", "^-")):
        if col in hist and hist[col].notna().any():
            ax[0].plot(x, hist[col], style, label=lab)
    ax[0].set(title="CTC loss per epoch (per-token normalised)", xlabel="epoch")
    ax[0].legend(); ax[0].grid(alpha=.4)
    if "train_sub_cer" in hist and hist["train_sub_cer"].notna().any():
        ax[1].plot(x, hist["train_sub_cer"] * 100, "s--", label="train subset CER")
        ax[1].plot(x, hist["valid_cer"] * 100, "^-", color="tab:red", label="valid subset CER")
        if train_summary.get("best_epoch"):
            ax[1].axvline(train_summary["best_epoch"], color="k", ls=":", lw=1,
                          label=f"best epoch ({train_summary['best_epoch']})")
    ax[1].set(title="Token CER % per epoch", xlabel="epoch")
    ax[1].legend(); ax[1].grid(alpha=.4)
    fig.tight_layout()
    fig.savefig(fig_dir / "training_curves.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return True


def cer_by_length(eval_doc: dict, max_points: int, fig_dir: Path) -> bool:
    def by_cat(split):
        return {g["category"]: g for g in eval_doc[split]["groups"]}

    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    for a, order, title in ((ax[0], TOK_ORDER, "by number of LaTeX tokens"),
                            (ax[1], pts_order(max_points), "by number of ink points")):
        cats = [c for c in order if c in by_cat("test") or c in by_cat("valid")]
        xs = np.arange(len(cats)); w = 0.4
        for off, split, colr in ((-w / 2, "valid", "tab:blue"), (w / 2, "test", "tab:orange")):
            g = by_cat(split)
            a.bar(xs + off, [g[c]["cer"] * 100 if c in g else np.nan for c in cats],
                  w, label=split, color=colr)
        gt = by_cat("test")
        a.set_xticks(xs)
        a.set_xticklabels([f"{c.split(' ', 1)[1]}\n(n={gt[c]['samples']:,})" if c in gt
                           else c.split(" ", 1)[1] for c in cats], fontsize=8)
        a.set(title=f"Token CER % {title}", ylabel="CER %")
        a.legend(); a.grid(axis="y", alpha=.4)
    fig.tight_layout()
    fig.savefig(fig_dir / "cer_by_length.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return True


def error_analysis_figure(eval_doc: dict, fig_dir: Path) -> bool:
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    labels = ["0", "1", "2", "3", "4", "5+"]
    xs = np.arange(len(labels)); w = 0.4
    for off, split, colr in ((-w / 2, "valid", "tab:blue"), (w / 2, "test", "tab:orange")):
        h = np.array(eval_doc[split]["ed_hist"])
        ax[0].bar(xs + off, h / h.sum() * 100, w, label=split, color=colr)
    ax[0].set_xticks(xs); ax[0].set_xticklabels(labels)
    ax[0].set(title="Edit distance per expression (% of samples)",
              xlabel="token edit distance", ylabel="% of samples")
    ax[0].legend(); ax[0].grid(axis="y", alpha=.4)
    bottom = np.zeros(2)
    for key, lab, colr in (("sub_rate", "substitutions (symbol confusions)", "tab:red"),
                           ("del_rate", "deletions", "tab:purple"),
                           ("ins_rate", "insertions", "tab:green")):
        vals = np.array([eval_doc[s][key] * 100 for s in ("valid", "test")])
        ax[1].bar(["valid", "test"], vals, bottom=bottom, label=lab, color=colr)
        bottom += vals
    ax[1].set(title="CER composition (% of reference tokens)", ylabel="CER %")
    ax[1].legend(fontsize=8); ax[1].grid(axis="y", alpha=.4)
    fig.tight_layout()
    fig.savefig(fig_dir / "error_analysis.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return True


def make_figures(log_dir: Path, eval_doc: dict, train_summary: dict,
                 max_points: int, fig_dir: Path) -> list[str]:
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    hist = None
    p = Path(log_dir) / "training_history.csv"
    if p.exists():
        hist = pd.read_csv(p).drop_duplicates("epoch", keep="last").sort_values("epoch")
    out = []
    if training_curves(hist, train_summary, fig_dir):
        out.append("training_curves.png")
    if cer_by_length(eval_doc, max_points, fig_dir):
        out.append("cer_by_length.png")
    if error_analysis_figure(eval_doc, fig_dir):
        out.append("error_analysis.png")
    return out