from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Tuple

import matplotlib.pyplot as plt
import pandas as pd


DEFAULT_CURVES_CSV = Path("results/ripley_demo/ripley_curves.csv")
DEFAULT_OUT_DIR = Path("results/ripley_demo/plots")


def load_ripley_curves(csv_path: str | Path) -> pd.DataFrame:
    """
    Load Ripley curve results from CSV.

    Expected columns:
    - protein_i
    - protein_j
    - r
    - K
    - L
    - L_minus_r
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Could not find Ripley curves file: {csv_path}")

    df = pd.read_csv(csv_path)

    required_cols = {"protein_i", "protein_j", "r", "K", "L", "L_minus_r"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in curves CSV: {sorted(missing)}")

    return df


def available_pairs(curves_df: pd.DataFrame) -> List[Tuple[str, str]]:
    """
    Return sorted list of available (protein_i, protein_j) pairs.
    """
    pairs = (
        curves_df[["protein_i", "protein_j"]]
        .drop_duplicates()
        .sort_values(["protein_i", "protein_j"])
    )
    return [tuple(row) for row in pairs.to_numpy()]


def filter_pair(curves_df: pd.DataFrame, protein_i: str, protein_j: str) -> pd.DataFrame:
    """
    Extract one pair's curve.
    """
    sub = curves_df[
        (curves_df["protein_i"] == protein_i) &
        (curves_df["protein_j"] == protein_j)
    ].copy()

    if sub.empty:
        raise ValueError(f"No curve found for pair ({protein_i}, {protein_j})")

    return sub.sort_values("r")


def plot_single_pair(
    curves_df: pd.DataFrame,
    protein_i: str,
    protein_j: str,
    out_dir: str | Path,
) -> Path:
    """
    Plot one L(r)-r curve and save it.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sub = filter_pair(curves_df, protein_i, protein_j)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(sub["r"], sub["L_minus_r"], linewidth=2, label=f"{protein_i}-{protein_j}")
    ax.axhline(0.0, linestyle="--", linewidth=1)

    ax.set_title(f"Ripley L(r) - r: {protein_i} vs {protein_j}")
    ax.set_xlabel("Radius r")
    ax.set_ylabel("L(r) - r")
    ax.legend()
    ax.grid(True, alpha=0.3)

    out_path = out_dir / f"ripley_{protein_i}_{protein_j}.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

    return out_path


def plot_selected_pairs(
    curves_df: pd.DataFrame,
    pairs: Iterable[Tuple[str, str]],
    out_dir: str | Path,
    filename: str = "ripley_selected_pairs.png",
) -> Path:
    """
    Plot multiple selected pairs on one figure.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6))

    plotted_any = False
    for protein_i, protein_j in pairs:
        sub = filter_pair(curves_df, protein_i, protein_j)
        ax.plot(sub["r"], sub["L_minus_r"], linewidth=2, label=f"{protein_i}-{protein_j}")
        plotted_any = True

    if not plotted_any:
        raise ValueError("No pairs were plotted.")

    ax.axhline(0.0, linestyle="--", linewidth=1)
    ax.set_title("Selected Ripley L(r) - r Curves")
    ax.set_xlabel("Radius r")
    ax.set_ylabel("L(r) - r")
    ax.legend()
    ax.grid(True, alpha=0.3)

    out_path = out_dir / filename
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

    return out_path


def plot_all_pairs(curves_df: pd.DataFrame, out_dir: str | Path) -> list[Path]:
    """
    Save one plot per available pair.
    """
    out_paths: list[Path] = []
    for protein_i, protein_j in available_pairs(curves_df):
        out_path = plot_single_pair(curves_df, protein_i, protein_j, out_dir)
        out_paths.append(out_path)
    return out_paths


def main() -> None:
    curves_df = load_ripley_curves(DEFAULT_CURVES_CSV)

    print("Available pairs:")
    for pair in available_pairs(curves_df):
        print(f"  {pair[0]}-{pair[1]}")

    # Save one file per pair
    out_paths = plot_all_pairs(curves_df, DEFAULT_OUT_DIR)

    # Save one combined figure for the most interesting pairs
    selected_pairs = [
        ("A", "A"),
        ("A", "B"),
        ("A", "D"),
        ("C", "D"),
    ]
    combined_path = plot_selected_pairs(
        curves_df,
        pairs=selected_pairs,
        out_dir=DEFAULT_OUT_DIR,
        filename="ripley_key_pairs.png",
    )

    print("\nSaved individual plots:")
    for path in out_paths:
        print(f"  {path}")

    print(f"\nSaved combined plot:\n  {combined_path}")


if __name__ == "__main__":
    main()