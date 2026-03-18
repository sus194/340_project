from pathlib import Path

from simulate import Window as SimWindow
from simulate import generate_synthetic_dataset, save_dataset_csv
from io_utils import Window as IOWindow
from io_utils import load_and_prepare


def main() -> None:
    output_csv = Path("data/synthetic/protein_point_cloud.csv")

    # Step 1: make synthetic data
    sim_window = SimWindow(0.0, 100.0, 0.0, 100.0)
    df, _, _ = generate_synthetic_dataset(
        seed=42,
        n_a=80,
        n_b=80,
        n_c=80,
        n_d=80,
        sigma_ab=4.0,
        d_away_from_a=10.0,
        window=sim_window,
    )
    save_dataset_csv(df, output_csv)

    # Step 2: load + validate + split
    io_window = IOWindow(0.0, 100.0, 0.0, 100.0)
    data = load_and_prepare(
        output_csv,
        window=io_window,
        allowed_proteins=["A", "B", "C", "D"],
    )

    print(f"Saved and reloaded: {output_csv}")
    for label, coords in data.items():
        print(f"{label}: {coords.shape}")


if __name__ == "__main__":
    main()