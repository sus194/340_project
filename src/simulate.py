from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Window3D:
    xmin: float
    xmax: float
    ymin: float
    ymax: float
    zmin: float
    zmax: float

    @property
    def width(self) -> float:
        return self.xmax - self.xmin

    @property
    def height(self) -> float:
        return self.ymax - self.ymin

    @property
    def depth(self) -> float:
        return self.zmax - self.zmin

    @property
    def volume(self) -> float:
        return self.width * self.height * self.depth

    def contains(self, points: np.ndarray) -> np.ndarray:
        """Return a boolean mask for points inside the 3D window."""
        x_ok = (points[:, 0] >= self.xmin) & (points[:, 0] <= self.xmax)
        y_ok = (points[:, 1] >= self.ymin) & (points[:, 1] <= self.ymax)
        z_ok = (points[:, 2] >= self.zmin) & (points[:, 2] <= self.zmax)
        return x_ok & y_ok & z_ok


def sample_uniform_points(
    n: int,
    window: Window3D,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample n points uniformly in the 3D rectangular box."""
    x = rng.uniform(window.xmin, window.xmax, size=n)
    y = rng.uniform(window.ymin, window.ymax, size=n)
    z = rng.uniform(window.zmin, window.zmax, size=n)
    return np.column_stack([x, y, z])


def sample_clustered_points(
    n: int,
    centers: np.ndarray,
    sigma: float,
    window: Window3D,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Sample clustered points around provided 3D centers using Gaussian noise.
    Re-samples out-of-bounds points until all are inside the window.
    """
    if centers.ndim != 2 or centers.shape[1] != 3:
        raise ValueError("centers must have shape (k, 3)")

    k = len(centers)
    assignments = rng.integers(0, k, size=n)
    points = centers[assignments] + rng.normal(loc=0.0, scale=sigma, size=(n, 3))

    inside = window.contains(points)
    while not np.all(inside):
        bad_idx = np.where(~inside)[0]
        reassigned = rng.integers(0, k, size=len(bad_idx))
        points[bad_idx] = (
            centers[reassigned]
            + rng.normal(loc=0.0, scale=sigma, size=(len(bad_idx), 3))
        )
        inside = window.contains(points)

    return points


def sample_repelled_from_reference(
    n: int,
    reference_points: np.ndarray,
    min_distance: float,
    window: Window3D,
    rng: np.random.Generator,
    max_tries: int = 300000,
) -> np.ndarray:
    """
    Sample n points uniformly in the 3D box, but reject candidates that are
    too close to any reference point.
    """
    accepted: list[np.ndarray] = []
    tries = 0

    while len(accepted) < n and tries < max_tries:
        tries += 1
        candidate = sample_uniform_points(1, window, rng)[0]
        distances = np.linalg.norm(reference_points - candidate, axis=1)
        if np.all(distances >= min_distance):
            accepted.append(candidate)

    if len(accepted) < n:
        raise RuntimeError(
            f"Could not place {n} repelled points after {max_tries} tries. "
            "Try lowering min_distance or reducing the number of points."
        )

    return np.vstack(accepted)


def to_dataframe(points_by_label: Dict[str, np.ndarray]) -> pd.DataFrame:
    """Convert a dict of label -> Nx3 array into a single DataFrame."""
    rows = []
    for label, pts in points_by_label.items():
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"Points for label {label!r} must have shape (n, 3)")
        df_part = pd.DataFrame(pts, columns=["x", "y", "z"])
        df_part["protein"] = label
        rows.append(df_part)

    out = pd.concat(rows, ignore_index=True)
    return out[["x", "y", "z", "protein"]]


def generate_synthetic_dataset(
    seed: int = 42,
    n_a: int = 80,
    n_b: int = 80,
    n_c: int = 80,
    n_d: int = 80,
    sigma_ab: float = 4.0,
    d_away_from_a: float = 10.0,
    window: Window3D = Window3D(0.0, 100.0, 0.0, 100.0, 0.0, 100.0),
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray], np.ndarray]:
    """
    Create synthetic 3D data with:
      - A and B attracted: both sampled around the same cluster centers
      - C random: uniform in box
      - D mildly repelled from A: uniform but kept away from A points

    Returns:
      df: full DataFrame with columns x, y, z, protein
      points_by_label: dict[label] -> Nx3 array
      centers: cluster centers used for A and B
    """
    rng = np.random.default_rng(seed)

    # Shared centers for A and B -> attraction / co-clustering
    centers = np.array(
        [
            [25.0, 25.0, 25.0],
            [70.0, 30.0, 40.0],
            [45.0, 75.0, 70.0],
        ]
    )

    points_a = sample_clustered_points(
        n=n_a,
        centers=centers,
        sigma=sigma_ab,
        window=window,
        rng=rng,
    )

    points_b = sample_clustered_points(
        n=n_b,
        centers=centers,
        sigma=sigma_ab,
        window=window,
        rng=rng,
    )

    points_c = sample_uniform_points(
        n=n_c,
        window=window,
        rng=rng,
    )

    points_d = sample_repelled_from_reference(
        n=n_d,
        reference_points=points_a,
        min_distance=d_away_from_a,
        window=window,
        rng=rng,
    )

    points_by_label = {
        "A": points_a,
        "B": points_b,
        "C": points_c,
        "D": points_d,
    }

    df = to_dataframe(points_by_label)
    return df, points_by_label, centers


def save_dataset_csv(df: pd.DataFrame, output_csv: str | Path) -> None:
    """Save the dataset to CSV."""
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


if __name__ == "__main__":
    df, points_by_label, centers = generate_synthetic_dataset()
    save_path = Path("data/synthetic/protein_point_cloud_3d.csv")
    save_dataset_csv(df, save_path)

    print(f"Saved synthetic 3D dataset to: {save_path}")
    print(df.head())
    print("\nCounts by protein:")
    print(df["protein"].value_counts().sort_index())
    print("\nCluster centers used for A/B:")
    print(centers)