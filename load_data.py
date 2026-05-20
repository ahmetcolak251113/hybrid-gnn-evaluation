import torch
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh
from torch_geometric.datasets import Planetoid, WebKB, ZINC
from torch_geometric.data import Data
from ogb.graphproppred import PygGraphPropPredDataset


class AddAlgebraicFeatures(object):
    def __init__(self, k_eigs: int = 8):
        self.k_eigs = k_eigs

    def __call__(self, data: Data) -> Data:
        n = data.num_nodes
        if n < 3:
            data.x_alg = torch.zeros((1, self.k_eigs), dtype=torch.float)
            if data.y is not None and data.y.dtype in (
                torch.float16, torch.float32, torch.float64
            ):
                data.y = (data.y > 0).long()
            return data

        edge = data.edge_index.cpu().numpy()
        row, col = edge[0], edge[1]
        values = np.ones(row.shape[0], dtype=float)
        adj = sparse.coo_matrix((values, (row, col)), shape=(n, n)).tocsr()
        adj = adj.maximum(adj.T)
        adj.setdiag(0)
        adj.eliminate_zeros()
        deg = np.asarray(adj.sum(axis=1)).flatten()
        inv_sqrt_deg = np.zeros_like(deg, dtype=float)
        mask = deg > 0
        inv_sqrt_deg[mask] = 1.0 / np.sqrt(deg[mask])
        d_inv = sparse.diags(inv_sqrt_deg)
        lap = sparse.eye(n, dtype=float) - d_inv @ adj @ d_inv

        if n <= self.k_eigs:
            try:
                eigvals_full = np.linalg.eigh(lap.toarray())[0]
                eigvals_full = np.real(eigvals_full)
                eigvals = np.sort(eigvals_full)
            except Exception:
                eigvals = np.zeros(n)
        else:
            k_eff = max(2, min(self.k_eigs, n - 1))
            try:
                eigvals = eigsh(lap, k=k_eff, which="SM", return_eigenvectors=False)
                eigvals = np.sort(np.real(eigvals))
            except Exception:
                eigvals = np.zeros(k_eff)

        padded_eigs = np.zeros(self.k_eigs, dtype=float)
        upto = min(self.k_eigs, eigvals.size)
        padded_eigs[:upto] = eigvals[:upto]
        global_vec = padded_eigs
        data.x_alg = torch.tensor(global_vec, dtype=torch.float).unsqueeze(0)
        if data.y is not None and data.y.dtype in (
            torch.float16, torch.float32, torch.float64
        ):
            data.y = (data.y > 0).long()

        return data


def load_data(name: str, root: str = "./data", k_eigs: int = 8):
    name_lower = name.lower()
    transform  = AddAlgebraicFeatures(k_eigs=k_eigs)
    if name_lower == "ogbg-molhiv":
        dataset = PygGraphPropPredDataset(
            name='ogbg-molhiv',
            root=f"{root}/ogbg",
            pre_transform=transform
        )
        return dataset, "graph"
        
    elif name_lower in ("zinc", "zinc12k"):
        dataset = ZINC(
            root=f"{root}/ZINC",
            subset=True,
            split="train",
            pre_transform=transform,
        )
        return dataset, "graph"

    elif name_lower in ("cora", "citeseer", "pubmed"):
        canonical = {"cora": "Cora", "citeseer": "CiteSeer", "pubmed": "PubMed"}[name_lower]
        dataset = Planetoid(root=f"{root}/{canonical}", name=canonical)
        return dataset, "node"
    elif name_lower in ("texas", "cornell", "wisconsin"):
        canonical = name_lower.capitalize()         
        dataset = WebKB(root=f"{root}/{canonical}", name=canonical)
        return dataset, "node"

    else:
        raise ValueError(
            f"Unknown dataset: '{name}'. "
            "Choose from: ogbg-molhiv, zinc/zinc12k, cora, citeseer, pubmed, texas, cornell, wisconsin."
        )