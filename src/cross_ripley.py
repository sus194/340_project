from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from io_utils import Window, load_and_prepare


def get_default_radii(window: Window, n_r: int = 64, frac_max: float = 0.25) -> np.ndarray:
    """
    Create a default radius grid from a small positive value up to
    frac_max * min(window width, window height).
    """
    r_max = frac_max * min(window.width, window.height)
    return np.linspace(1e-6, r_max, n_r)


def ripley_k_cross(
    points_i: np.ndarray,
    points_j: np.ndarray,
    radii: np.ndarray,
    window: Window,
    same_type: bool = False,
) -> np.ndarray:
    """
    Estimate cross-type Ripley K_{ij}(r) using a simple homogeneous estimator.

    For i != j:
        K_ij(r) = area / (n_i * n_j) * #{(a,b): ||a-b|| <= r}

    For i == j:
        K_ii(r) = area / (n_i * (n_i - 1)) * #{(a,b): a!=b, ||a-b|| <= r}

    Notes:
    - This is a simple estimator without edge correction.
    - Good for getting your project pipeline working first.
    """
    area = window.width * window.height
    n_i = len(points_i)
    n_j = len(points_j)

    if n_i == 0 or n_j == 0:
        return np.full_like(radii, np.nan, dtype=float)

    tree_i = cKDTree(points_i)
    tree_j = cKDTree(points_j)

    k_vals = []

    if same_type:
        if n_i < 2:
            return np.full_like(radii, np.nan, dtype=float)

        for r in radii:
            neighbors = tree_i.query_ball_tree(tree_i, r)
            total = sum(len(lst) for lst in neighbors)

            # subtract self-hits
            total -= n_i

            # each unordered pair is counted twice in same-type case
            k_r = area * total / (n_i * (n_i - 1))
            k_vals.append(k_r)
    else:
        for r in radii:
            neighbors = tree_i.query_ball_tree(tree_j, r)
            total = sum(len(lst) for lst in neighbors)
            k_r = area * total / (n_i * n_j)
            k_vals.append(k_r)

    return np.asarray(k_vals, dtype=float)


def ripley_l_from_k(k_vals: np.ndarray) -> np.ndarray:
    """
    Ripley L transform:
        L(r) = sqrt(K(r) / pi)
    """
    return np.sqrt(np.maximum(k_vals, 0.0) / np.pi)


def compute_pair_curve(
    points_i: np.ndarray,
    points_j: np.ndarray,
    radii: np.ndarray,
    window: Window,
    same_type: bool,
) -> pd.DataFrame:
    """
    Compute K(r), L(r), and centered L(r)-r for one protein pair.
    """
    k_vals = ripley_k_cross(
        points_i=points_i,
        points_j=points_j,
        radii=radii,
        window=window,
        same_type=same_type,
    )
    l_vals = ripley_l_from_k(k_vals)
    centered = l_vals - radii

    return pd.DataFrame(
        {
            "r": radii,
            "K": k_vals,
            "L": l_vals,
            "L_minus_r": centered,
        }
    )


def summarize_curve(curve_df: pd.DataFrame, r_min: float | None = None, r_max: float | None = None) -> dict:
    """
    Turn a full L(r)-r curve into one summary score for the matrix/graph.

    Default summary:
    - mean_centered: average of L(r)-r over the chosen radius window
    - max_abs_centered: strongest deviation from randomness
    """
    sub = curve_df.copy()

    if r_min is not None:
        sub = sub[sub["r"] >= r_min]
    if r_max is not None:
        sub = sub[sub["r"] <= r_max]

    if sub.empty:
        return {
            "mean_centered": np.nan,
            "max_abs_centered": np.nan,
            "min_centered": np.nan,
            "max_centered": np.nan,
        }

    vals = sub["L_minus_r"].to_numpy(dtype=float)

    return {
        "mean_centered": float(np.mean(vals)),
        "max_abs_centered": float(vals[np.argmax(np.abs(vals))]),
        "min_centered": float(np.min(vals)),
        "max_centered": float(np.max(vals)),
    }


def compute_cross_ripley_from_dict(
    points_by_protein: Dict[str, np.ndarray],
    window: Window,
    radii: np.ndarray | None = None,
    summary_r_min: float | None = None,
    summary_r_max: float | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute all pairwise within-type and cross-type Ripley curves.

    Returns
    -------
    curves_df:
        Long table with one row per (protein_i, protein_j, r)
    matrix_long_df:
        Long table with one row per (protein_i, protein_j) summary
    """
    if radii is None:
        radii = get_default_radii(window)

    proteins = sorted(points_by_protein.keys())

    curve_rows = []
    matrix_rows = []

    for protein_i in proteins:
        for protein_j in proteins:
            pts_i = points_by_protein[protein_i]
            pts_j = points_by_protein[protein_j]
            same_type = protein_i == protein_j

            curve_df = compute_pair_curve(
                points_i=pts_i,
                points_j=pts_j,
                radii=radii,
                window=window,
                same_type=same_type,
            )
            curve_df["protein_i"] = protein_i
            curve_df["protein_j"] = protein_j

            summary = summarize_curve(
                curve_df,
                r_min=summary_r_min,
                r_max=summary_r_max,
            )

            matrix_rows.append(
                {
                    "protein_i": protein_i,
                    "protein_j": protein_j,
                    **summary,
                }
            )
            curve_rows.append(curve_df)

    curves_df = pd.concat(curve_rows, ignore_index=True)
    curves_df = curves_df[
        ["protein_i", "protein_j", "r", "K", "L", "L_minus_r"]
    ]

    matrix_long_df = pd.DataFrame(matrix_rows)

    return curves_df, matrix_long_df


def build_interaction_matrix(
    matrix_long_df: pd.DataFrame,
    value_col: str = "mean_centered",
) -> pd.DataFrame:
    """
    Convert long-format summaries into an n x n matrix.
    """
    if value_col not in matrix_long_df.columns:
        raise ValueError(f"Column {value_col!r} not found.")

    mat = matrix_long_df.pivot(
        index="protein_i",
        columns="protein_j",
        values=value_col,
    )

    proteins = sorted(set(mat.index) | set(mat.columns))
    mat = mat.reindex(index=proteins, columns=proteins)
    return mat


def save_outputs(
    curves_df: pd.DataFrame,
    matrix_long_df: pd.DataFrame,
    matrix_df: pd.DataFrame,
    out_dir: str | Path,
) -> None:
    """
    Save outputs to CSV.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    curves_df.to_csv(out_dir / "ripley_curves.csv", index=False)
    matrix_long_df.to_csv(out_dir / "ripley_matrix_long.csv", index=False)
    matrix_df.to_csv(out_dir / "ripley_matrix.csv")


def main() -> None:
    window = Window(0.0, 100.0, 0.0, 100.0)

    points_by_protein = load_and_prepare(
        "data/synthetic/protein_point_cloud.csv",
        window=window,
        allowed_proteins=["A", "B", "C", "D"],
    )

    radii = get_default_radii(window, n_r=80, frac_max=0.25)

    curves_df, matrix_long_df = compute_cross_ripley_from_dict(
        points_by_protein=points_by_protein,
        window=window,
        radii=radii,
        summary_r_min=2.0,
        summary_r_max=20.0,
    )

    matrix_df = build_interaction_matrix(
        matrix_long_df,
        value_col="mean_centered",
    )

    save_outputs(
        curves_df=curves_df,
        matrix_long_df=matrix_long_df,
        matrix_df=matrix_df,
        out_dir="results/ripley_demo",
    )

    print("\nSaved outputs to results/ripley_demo/")
    print("\nInteraction matrix (mean L(r)-r):")
    print(matrix_df.round(4))

    print("\nInterpretation:")
    print("  positive  -> clustering / attraction")
    print("  near zero -> random / weak interaction")
    print("  negative  -> repulsion")


if __name__ == "__main__":
    main()