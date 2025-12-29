import argparse
import os
import sys
import numpy as np
import torch
from tqdm import tqdm

try:
    from torch_geometric.nn import GATConv
except ImportError as exc:
    raise ImportError(
        "torch-geometric is required for this script. "
        "Please install torch-geometric and its dependencies."
    ) from exc


def load_edges(triples_path_1, triples_path_2, node_size, add_self_loop=False):
    edges = set()

    def add_edge(h, t):
        if h == t:
            return
        edges.add((h, t))
        edges.add((t, h))

    def read_triples(path):
        with open(path, "r", encoding="utf-8") as fr:
            for line in fr:
                if not line:
                    continue
                parts = line.strip().split("\t")
                if len(parts) < 3:
                    continue
                h, _, t = parts[:3]
                add_edge(int(h), int(t))

    read_triples(triples_path_1)
    read_triples(triples_path_2)

    if add_self_loop:
        for i in range(node_size):
            edges.add((i, i))

    if not edges:
        raise ValueError("No edges found from triples files.")

    edge_index = torch.tensor(list(edges), dtype=torch.long).t().contiguous()
    return edge_index


class GATEncoder(torch.nn.Module):
    def __init__(self, in_dim, out_dim=64, hidden_dim=64, heads=2, dropout=0.1, residual=True):
        super().__init__()
        self.gat = GATConv(
            in_channels=in_dim,
            out_channels=hidden_dim,
            heads=heads,
            concat=False,
            dropout=dropout
        )
        self.out_proj = torch.nn.Linear(hidden_dim, out_dim)
        self.residual = residual and in_dim == out_dim
        self.dropout = torch.nn.Dropout(dropout)
        self.act = torch.nn.ELU()

    def forward(self, x, edge_index):
        h = self.gat(x, edge_index)
        h = self.act(h)
        h = self.dropout(h)
        h = self.out_proj(h)
        if self.residual:
            h = h + x
        return h


def main():
    parser = argparse.ArgumentParser(description="Generate semantic structure embeddings using GAT over neighbor name embeddings (PyG).")
    parser.add_argument("--data", type=str, required=True, help="Dataset name under data/ directory, e.g., icews_wiki")
    parser.add_argument("--heads", type=int, default=2, help="Number of attention heads (default: 2)")
    parser.add_argument("--hidden_dim", type=int, default=64, help="Hidden dimension per head output (default: 64)")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout rate (default: 0.1). Set 0 to disable.")
    parser.add_argument("--self_loop", action="store_true", help="Add self-loops to the graph (default: off)")
    parser.add_argument("--no_residual", action="store_true", help="Disable residual connection")
    args = parser.parse_args()

    data_dir = os.path.join("data", args.data)
    triples_1 = os.path.join(data_dir, "triples_1")
    triples_2 = os.path.join(data_dir, "triples_2")
    name_1 = os.path.join(data_dir, "ent_1_emb_64.txt")
    name_2 = os.path.join(data_dir, "ent_2_emb_64.txt")
    out_path = os.path.join(data_dir, "semantic_struct_emb.txt")

    required = [triples_1, triples_2, name_1, name_2]
    for p in required:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Required file not found: {p}")

    kg1_name = np.loadtxt(name_1)
    kg2_name = np.loadtxt(name_2)
    name_emb = np.array(kg1_name.tolist() + kg2_name.tolist(), dtype=np.float32)
    node_size, in_dim = name_emb.shape
    print(f"Loaded name embeddings: shape={name_emb.shape}")

    edge_index = load_edges(triples_1, triples_2, node_size, add_self_loop=args.self_loop)
    print(f"Edge index built: {edge_index.shape[1]} edges")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.tensor(name_emb, dtype=torch.float32, device=device)
    edge_index = edge_index.to(device)

    model = GATEncoder(
        in_dim=in_dim,
        out_dim=64,
        hidden_dim=args.hidden_dim,
        heads=args.heads,
        dropout=args.dropout,
        residual=not args.no_residual
    ).to(device)

    model.eval()
    with torch.no_grad():
        out = model(x, edge_index).cpu().numpy()

    np.savetxt(out_path, out, fmt="%.6f")
    print(f"Saved semantic structure embedding to {out_path}, shape={out.shape}")
    print(f"heads={args.heads}, hidden_dim={args.hidden_dim}, dropout={args.dropout}, residual={not args.no_residual}, self_loop={args.self_loop}")


if __name__ == "__main__":
    main()
