from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Window:
    xmin: float
    xmax: float
    ymin: float
    ymax: float

    @property
    def width(self) -> float:
        return self.xmax - self.xmin

    @property
    def height(self) -> float:
        return self.ymax - self.ymin

    def contains(self, points: np.ndarray) -> np.ndarray:
        x_ok = (points[:, 0] >= self.xmin) & (points[:, 0] <= self.xmax)
        y_ok = (points[:, 1] >= self.ymin) & (points[:, 1] <= self.ymax)
        return x_ok & y_ok


REQUIRED_COLUMNS = {"x", "y", "protein"}


def load_point_cloud_csv(csv_path: str | Path) -> pd.DataFrame:
    """Load a point cloud CSV and verify required columns exist."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"CSV is missing required columns: {sorted(missing)}. "
            f"Expected columns include: {sorted(REQUIRED_COLUMNS)}"
        )

    return df[["x", "y", "protein"]].copy()


def validate_dataframe(
    df: pd.DataFrame,
    window: Window,
    allowed_proteins: Iterable[str] | None = None,
) -> None:
    """
    Validate the DataFrame:
      - required columns exist
      - x and y are numeric
      - protein labels are non-null
      - all points lie inside the window
      - optional allowed protein set check
    """
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if df.empty:
        raise ValueError("DataFrame is empty.")

    # Numeric checks
    if not pd.api.types.is_numeric_dtype(df["x"]):
        raise TypeError("Column 'x' must be numeric.")
    if not pd.api.types.is_numeric_dtype(df["y"]):
        raise TypeError("Column 'y' must be numeric.")

    # Null checks
    if df["x"].isna().any() or df["y"].isna().any():
        raise ValueError("Columns 'x' and 'y' must not contain NaN values.")
    if df["protein"].isna().any():
        raise ValueError("Column 'protein' must not contain NaN values.")

    # Protein label checks
    if allowed_proteins is not None:
        allowed = set(allowed_proteins)
        observed = set(df["protein"].unique())
        bad = observed - allowed
        if bad:
            raise ValueError(
                f"Found unexpected protein labels: {sorted(bad)}. "
                f"Allowed labels are: {sorted(allowed)}"
            )

    points = df[["x", "y"]].to_numpy(dtype=float)
    inside = window.contains(points)
    if not np.all(inside):
        bad_rows = np.where(~inside)[0]
        preview = bad_rows[:10].tolist()
        raise ValueError(
            f"{len(bad_rows)} point(s) lie outside the window {window}. "
            f"Example bad row indices: {preview}"
        )


def split_by_protein(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """
    Split the DataFrame into a dict:
      protein -> Nx2 numpy array of coordinates
    """
    out: Dict[str, np.ndarray] = {}

    for protein, group in df.groupby("protein", sort=True):
        coords = group[["x", "y"]].to_numpy(dtype=float)
        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError(f"Invalid coordinate shape for protein {protein!r}")
        out[str(protein)] = coords

    return out


def load_and_prepare(
    csv_path: str | Path,
    window: Window,
    allowed_proteins: Iterable[str] | None = None,
) -> Dict[str, np.ndarray]:
    """
    End-to-end helper:
      - load CSV
      - validate it
      - split into {protein: Nx2 array}
    """
    df = load_point_cloud_csv(csv_path)
    validate_dataframe(df, window=window, allowed_proteins=allowed_proteins)
    return split_by_protein(df)


if __name__ == "__main__":
    window = Window(0.0, 100.0, 0.0, 100.0)
    data = load_and_prepare(
        "data/synthetic/protein_point_cloud.csv",
        window=window,
        allowed_proteins=["A", "B", "C", "D"],
    )

    print("Loaded proteins:")
    for protein, coords in data.items():
        print(f"  {protein}: shape={coords.shape}")