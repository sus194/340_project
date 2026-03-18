from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    csv_path = Path("data/synthetic/protein_point_cloud.csv")
    df = pd.read_csv(csv_path)

    fig, ax = plt.subplots(figsize=(8, 8))

    for protein in sorted(df["protein"].unique()):
        group = df[df["protein"] == protein]
        ax.scatter(group["x"], group["y"], label=protein, s=20)

    ax.set_title("Synthetic Multichannel Protein Point Cloud")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_aspect("equal")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()