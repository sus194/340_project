from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


def main() -> None:
    csv_path = Path("data/synthetic/protein_point_cloud_3d.csv")
    df = pd.read_csv(csv_path)

    required_cols = {"x", "y", "z", "protein"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection="3d")

    for protein in sorted(df["protein"].unique()):
        group = df[df["protein"] == protein]
        ax.scatter(
            group["x"],
            group["y"],
            group["z"],
            label=protein,
            s=20,
            alpha=0.8,
        )

    ax.set_title("Synthetic 3D Multichannel Protein Point Cloud")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_zlim(0, 100)

    ax.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()