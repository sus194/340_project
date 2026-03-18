from __future__ import annotations

from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd


DEFAULT_MATRIX_CSV = Path("results/ripley_demo/ripley_matrix.csv")
DEFAULT_OUT_DIR = Path("results/ripley_demo/graph")


def load_interaction_matrix(csv_path: str | Path) -> pd.DataFrame:
    """
    Load an n x n interaction matrix saved by cross_ripley.py.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Could not find interaction matrix file: {csv_path}")

    df = pd.read_csv(csv_path, index_col=0)
    return df


def matrix_to_edge_list(
    matrix_df: pd.DataFrame,
    threshold: float = 0.5,
    include_self_edges: bool = False,
) -> pd.DataFrame:
    """
    Convert a symmetric interaction matrix into an undirected edge list.

    Parameters
    ----------
    matrix_df : pd.DataFrame
        Square interaction matrix where rows/cols are protein names.
    threshold : float
        Minimum absolute weight required to keep an edge.
    include_self_edges : bool
        Whether to include diagonal entries like A-A.

    Returns
    -------
    edge_df : pd.DataFrame
        Columns:
        - source
        - target
        - weight
        - interaction ('attract' or 'repel')
        - abs_weight
    """
    proteins = list(matrix_df.index)

    rows = []
    for i, source in enumerate(proteins):
        for j, target in enumerate(proteins):
            if not include_self_edges and source == target:
                continue

            # keep only upper triangle for undirected graph
            if j <= i:
                continue

            weight = float(matrix_df.loc[source, target])

            if abs(weight) < threshold:
                continue

            interaction = "attract" if weight > 0 else "repel"

            rows.append(
                {
                    "source": source,
                    "target": target,
                    "weight": weight,
                    "interaction": interaction,
                    "abs_weight": abs(weight),
                }
            )

    return pd.DataFrame(rows)


def build_graph(edge_df: pd.DataFrame) -> nx.Graph:
    """
    Build a NetworkX graph from an edge list dataframe.
    """
    G = nx.Graph()

    # add nodes from all proteins mentioned
    proteins = sorted(set(edge_df["source"]).union(set(edge_df["target"])))
    G.add_nodes_from(proteins)

    for _, row in edge_df.iterrows():
        G.add_edge(
            row["source"],
            row["target"],
            weight=float(row["weight"]),
            interaction=row["interaction"],
            abs_weight=float(row["abs_weight"]),
        )

    return G


def draw_graph(
    G: nx.Graph,
    out_path: str | Path,
    title: str = "Protein Interaction Graph",
) -> Path:
    """
    Draw the graph and save it as an image.

    Solid edges   = attraction
    Dashed edges  = repulsion
    Edge labels   = weights
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 6))

    if len(G.nodes) == 0:
        raise ValueError("Graph is empty. No edges passed the threshold.")

    pos = nx.spring_layout(G, seed=42)

    # draw nodes
    nx.draw_networkx_nodes(
        G,
        pos,
        node_size=1800,
    )

    nx.draw_networkx_labels(
        G,
        pos,
        font_size=12,
        font_weight="bold",
    )

    # split edges by interaction type
    attract_edges = [
        (u, v) for u, v, d in G.edges(data=True)
        if d.get("interaction") == "attract"
    ]
    repel_edges = [
        (u, v) for u, v, d in G.edges(data=True)
        if d.get("interaction") == "repel"
    ]

    attract_widths = [1.5 + G[u][v]["abs_weight"] * 0.25 for u, v in attract_edges]
    repel_widths = [1.5 + G[u][v]["abs_weight"] * 0.25 for u, v in repel_edges]

    # attraction = solid
    nx.draw_networkx_edges(
        G,
        pos,
        edgelist=attract_edges,
        width=attract_widths,
        style="solid",
    )

    # repulsion = dashed
    nx.draw_networkx_edges(
        G,
        pos,
        edgelist=repel_edges,
        width=repel_widths,
        style="dashed",
    )

    edge_labels = {
        (u, v): f"{d['weight']:.2f}"
        for u, v, d in G.edges(data=True)
    }
    nx.draw_networkx_edge_labels(
        G,
        pos,
        edge_labels=edge_labels,
        font_size=9,
    )

    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()

    return out_path


def save_edge_list(edge_df: pd.DataFrame, out_path: str | Path) -> Path:
    """
    Save the edge list to CSV.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    edge_df.to_csv(out_path, index=False)
    return out_path


def main() -> None:
    matrix_df = load_interaction_matrix(DEFAULT_MATRIX_CSV)

    print("Loaded interaction matrix:")
    print(matrix_df.round(4))

    # You can tune this threshold later
    edge_df = matrix_to_edge_list(
        matrix_df,
        threshold=1.0,
        include_self_edges=False,
    )

    if edge_df.empty:
        print("\nNo edges passed the threshold. Try lowering the threshold.")
        return

    print("\nEdge list:")
    print(edge_df)

    G = build_graph(edge_df)

    DEFAULT_OUT_DIR.mkdir(parents=True, exist_ok=True)

    edge_csv_path = save_edge_list(edge_df, DEFAULT_OUT_DIR / "interaction_edges.csv")
    graph_img_path = draw_graph(
        G,
        DEFAULT_OUT_DIR / "interaction_graph.png",
        title="Protein Interaction Graph from Ripley L",
    )

    print(f"\nSaved edge list to:\n  {edge_csv_path}")
    print(f"Saved graph image to:\n  {graph_img_path}")


if __name__ == "__main__":
    main()