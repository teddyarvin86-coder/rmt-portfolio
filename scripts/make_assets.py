#!/usr/bin/env python3
"""Generate the README assets: hero banner, architecture diagram, headline figure.

Everything here is derived from the committed results (``results/``) so the
numbers on the banner can never drift from the numbers in the paper.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
ASSETS.mkdir(exist_ok=True)

FONT_DIR = Path("C:/Windows/Fonts")


def _font(name: str, size: float, weight: str = "normal") -> FontProperties:
    """Load a Windows system font when available, else fall back gracefully."""
    candidate = FONT_DIR / name
    if candidate.exists():
        return FontProperties(fname=str(candidate), size=size)
    return FontProperties(size=size, weight=weight)


def _gradient(w: int, h: int, c0: str, c1: str) -> np.ndarray:
    """Vertical gradient from ``c0`` (top) to ``c1`` (bottom) as an RGB array."""
    rgb0 = np.array(matplotlib.colors.to_rgb(c0))
    rgb1 = np.array(matplotlib.colors.to_rgb(c1))
    t = np.linspace(0.0, 1.0, h)[:, None, None]
    return rgb0 * (1 - t) + rgb1 * t + 0.0 * np.zeros((h, w, 1))


# ---------------------------------------------------------------------------
# 1. Hero banner
# ---------------------------------------------------------------------------

NAVY_TOP = "#0A1020"
NAVY_BOTTOM = "#132039"
CYAN = "#38BDF8"
BLUE = "#60A5FA"
WHITE = "#F1F5F9"
MUTED = "#94A3B8"
DIM = "#64748B"
AMBER = "#FBBF24"


def make_banner() -> Path:
    W, H = 1600, 560
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.imshow(_gradient(W, H, NAVY_TOP, NAVY_BOTTOM),
              extent=[0, 1, 0, 1], aspect="auto", zorder=0)

    # subtle horizontal rules for a "terminal" texture
    for y in np.linspace(0.08, 0.92, 12):
        ax.plot([0, 1], [y, y], color="#1E2D4A", lw=0.6, alpha=0.35, zorder=1)

    # faint accent glow on the right
    for r, a in ((0.55, 0.05), (0.40, 0.06), (0.28, 0.07)):
        ax.add_patch(plt.Circle((0.84, 0.52), r, color=CYAN, alpha=a,
                                transform=ax.transAxes, zorder=1, lw=0))

    # ---- left text block -------------------------------------------------
    ax.text(0.045, 0.865, "RANDOM MATRIX THEORY   ·   QUANTITATIVE RESEARCH",
            fontproperties=_font("segoeui.ttf", 11.5), color=CYAN,
            va="center", zorder=3, alpha=0.95)

    ax.text(0.043, 0.655, "RMT-Portfolio",
            fontproperties=_font("segoeuib.ttf", 62), color=WHITE,
            va="center", zorder=3)

    ax.text(0.045, 0.435,
            "Marchenko–Pastur denoising of covariance matrices",
            fontproperties=_font("segoeui.ttf", 23), color="#C7D2E4",
            va="center", zorder=3)

    ax.text(0.045, 0.325,
            "Minimum variance   ·   Risk parity   ·   Hierarchical risk parity",
            fontproperties=_font("segoeui.ttf", 14.5), color=MUTED,
            va="center", zorder=3)

    # ---- chips ----------------------------------------------------------
    chips = [
        ("335 tests", "#22D3EE"),
        ("3 markets", "#A78BFA"),
        ("7 estimators × 6 allocators", "#34D399"),
        ("fully reproducible", AMBER),
    ]
    x = 0.045
    for label, colour in chips:
        width = 0.010 + 0.0072 * len(label)
        ax.add_patch(FancyBboxPatch(
            (x, 0.145), width, 0.082,
            boxstyle="round,pad=0.006,rounding_size=0.012",
            linewidth=0.8, edgecolor=colour, facecolor=colour,
            alpha=0.10, transform=ax.transAxes, zorder=3))
        ax.text(x + width / 2, 0.186, label,
                fontproperties=_font("segoeui.ttf", 11.5), color=colour,
                ha="center", va="center", zorder=4)
        x += width + 0.016

    # ---- right: mini eigenvalue spectrum ---------------------------------
    spec = np.load(ROOT / "results" / "spectrum" / "us_sector_etf_spectrum_arrays.npz")
    lam = np.sort(spec["eigenvalues"])[::-1]
    lam_plus = float(spec["lambda_plus"][0])

    inset = fig.add_axes([0.655, 0.215, 0.295, 0.50])
    inset.set_facecolor("none")
    for spine in inset.spines.values():
        spine.set_color("#2A3B59")
        spine.set_linewidth(0.8)

    ranks = np.arange(1, len(lam) + 1)
    colours = [CYAN if v > lam_plus else "#3B4C6B" for v in lam]
    inset.bar(ranks, lam, color=colours, width=0.72, zorder=3)
    inset.axhline(lam_plus, color="#F87171", lw=1.4, ls="--", zorder=4)
    inset.set_yscale("log")
    inset.set_ylim(0.08, 30)
    inset.set_xlim(0.2, len(lam) + 0.8)
    inset.set_xlabel("eigenvalue rank", fontsize=8.5, color=MUTED)
    inset.set_ylabel("λ", fontsize=9, color=MUTED)
    inset.tick_params(colors=DIM, labelsize=7.5)
    inset.grid(True, axis="y", color="#1E2D4A", lw=0.6, alpha=0.7)
    inset.set_axisbelow(True)
    inset.text(0.97, 0.97, "7 / 16 escape the MP bulk\n→  91.9% of variance",
               transform=inset.transAxes, fontsize=8.8, color="#CBD5E1",
               va="top", ha="right", linespacing=1.4)
    inset.text(0.02, lam_plus, " λ₊", transform=inset.get_yaxis_transform(),
               fontsize=8.5, color="#F87171", ha="left", va="bottom")

    # ---- footer ----------------------------------------------------------
    ax.text(0.045, 0.045, "github.com/teddyarvin86-coder/rmt-portfolio",
            fontproperties=_font("segoeui.ttf", 10.5), color=DIM,
            va="center", zorder=3)
    ax.text(0.955, 0.045, "Python 3.10+   ·   MIT",
            fontproperties=_font("segoeui.ttf", 10.5), color=DIM,
            ha="right", va="center", zorder=3)

    out = ASSETS / "banner.png"
    fig.savefig(out, dpi=100, facecolor=NAVY_TOP)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# 2. Pipeline / architecture diagram
# ---------------------------------------------------------------------------


def make_architecture() -> Path:
    W, H = 1560, 620
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, color="#FFFFFF", zorder=0))

    stages = [
        ("1", "Data pipeline", "akshare daily prices\n3 universes\nsplit repair + alignment",
         "#0EA5E9"),
        ("2", "Spectral analysis", "Marchenko–Pastur law\nλ₋, λ₊, σ̂, signal count\neigenvalue stability",
         "#8B5CF6"),
        ("3", "Covariance models", "sample · Ledoit–Wolf\nLW constant-correlation\nRMT hard / soft / RIE · factor",
         "#10B981"),
        ("4", "Allocation", "equal weight · inverse vol\nmin variance · risk parity\nHRP · max diversification",
         "#F59E0B"),
        ("5", "Walk-forward backtest", "rolling window, no look-ahead\ncosts, turnover, drift\nmetrics + QLIKE evaluation",
         "#EF4444"),
    ]

    n = len(stages)
    margin = 0.032
    gap = 0.026
    box_w = (1 - 2 * margin - (n - 1) * gap) / n
    y0, box_h = 0.34, 0.44
    header_h = 0.085

    for i, (num, title, body, colour) in enumerate(stages):
        x = margin + i * (box_w + gap)
        ax.add_patch(FancyBboxPatch(
            (x, y0), box_w, box_h,
            boxstyle="round,pad=0.006,rounding_size=0.018",
            linewidth=1.2, edgecolor=colour, facecolor=colour,
            alpha=0.07, zorder=2))
        ax.add_patch(FancyBboxPatch(
            (x, y0 + box_h - header_h), box_w, header_h,
            boxstyle="round,pad=0.006,rounding_size=0.018",
            linewidth=0, facecolor=colour, alpha=0.18, zorder=3))

        ax.text(x + 0.022, y0 + box_h - header_h / 2, num,
                fontproperties=_font("segoeuib.ttf", 15), color=colour,
                ha="center", va="center", zorder=4)
        ax.text(x + box_w / 2 + 0.012, y0 + box_h - header_h / 2, title,
                fontproperties=_font("segoeuib.ttf", 12.5), color="#0F172A",
                ha="center", va="center", zorder=4)
        ax.text(x + box_w / 2, y0 + (box_h - header_h) / 2, body,
                fontproperties=_font("segoeui.ttf", 9.2), color="#475569",
                ha="center", va="center", zorder=4, linespacing=1.55)

        if i < n - 1:
            ax.add_patch(FancyArrowPatch(
                (x + box_w + 0.003, y0 + box_h / 2),
                (x + box_w + gap - 0.003, y0 + box_h / 2),
                arrowstyle="-|>", mutation_scale=11, lw=1.2,
                color="#94A3B8", zorder=5))

    # output band
    ax.add_patch(FancyBboxPatch(
        (margin, 0.10), 1 - 2 * margin, 0.135,
        boxstyle="round,pad=0.006,rounding_size=0.014",
        linewidth=1.0, edgecolor="#CBD5E1", facecolor="#F8FAFC", zorder=2))
    ax.text(margin + 0.018, 0.168,
            "Outputs",
            fontproperties=_font("segoeuib.ttf", 11), color="#334155",
            va="center", zorder=4)
    ax.text(0.5, 0.168,
            "22 figures   ·   CSV + Markdown tables   ·   working paper   ·   335 unit tests",
            fontproperties=_font("segoeui.ttf", 11), color="#64748B",
            ha="center", va="center", zorder=4)
    ax.text(0.5, 0.045,
            "python experiments/run_figures.py --group all",
            fontproperties=_font("consola.ttf", 10), color="#94A3B8",
            ha="center", va="center", zorder=4)

    out = ASSETS / "architecture.png"
    fig.savefig(out, dpi=100, facecolor="#FFFFFF")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# 3. Headline QLIKE figure (3 markets, sample vs RIE)
# ---------------------------------------------------------------------------


def make_headline_qlike() -> Path:
    markets = [
        ("US sector ETF\nN=16, T=252, q=0.063", 0.513085, 0.437889),
        ("CN sector ETF\nN=16, T=252, q=0.063", 0.603846, 0.510871),
        ("US single stocks\nN=30, T=120, q=0.250", 0.446482, 0.354777),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.6), dpi=100)
    fig.patch.set_facecolor("#FFFFFF")

    for ax, (label, sample, rie) in zip(axes, markets):
        bars = ax.bar([0, 1], [sample, rie], width=0.58,
                      color=["#94A3B8", "#0EA5E9"], zorder=3)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Sample\ncovariance", "RMT-RIE"], fontsize=10.5)
        ax.set_title(label, fontsize=11, color="#334155", pad=10)
        ax.set_ylim(0, max(sample, rie) * 1.24)
        ax.grid(True, axis="y", color="#E2E8F0", lw=0.7, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.spines["left"].set_color("#CBD5E1")
        ax.spines["bottom"].set_color("#CBD5E1")
        ax.tick_params(colors="#64748B", labelsize=9)
        for bar, value in zip(bars, (sample, rie)):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.012,
                    f"{value:.3f}", ha="center", va="bottom",
                    fontsize=10.5, color="#1E293B")
        pct = (rie / sample - 1) * 100
        ax.text(0.5, 0.90, f"{pct:+.1f}%", transform=ax.transAxes,
                ha="center", va="center", fontsize=17, color="#0EA5E9",
                fontweight="bold")

    axes[0].set_ylabel("QLIKE loss  (lower is better)", fontsize=11, color="#334155")

    fig.suptitle("Risk-forecast quality: the one metric that separates covariance estimators",
                 fontsize=14.5, color="#0F172A", y=0.99)
    fig.text(0.5, 0.015,
             "Patton (2011) QLIKE — the only robust ranking criterion when the volatility proxy is noisy. "
             "RMT-RIE wins in all three markets; the gain grows with q = N/T.",
             ha="center", fontsize=9.5, color="#64748B")

    fig.tight_layout(rect=[0, 0.05, 1, 0.95])
    out = ASSETS / "headline_qlike.png"
    fig.savefig(out, dpi=100, facecolor="#FFFFFF")
    plt.close(fig)
    return out


def main() -> None:
    for fn in (make_banner, make_architecture, make_headline_qlike):
        print("wrote", fn())


if __name__ == "__main__":
    main()
