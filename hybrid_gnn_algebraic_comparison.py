from __future__ import annotations
import argparse
import json
import random
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, GINConv, global_mean_pool
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from load_data import load_data, AddAlgebraicFeatures

def get_device(force_cpu: bool = False) -> torch.device:
    if force_cpu:
        return torch.device("cpu")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def empty_cache(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class GCNEncoder(torch.nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden: int,
        out_channels: int,
        n_classes: int,
        task_type: str,
    ) -> None:
        super().__init__()
        self.conv1     = GCNConv(in_channels, hidden)
        self.conv2     = GCNConv(hidden, out_channels)
        self.head      = torch.nn.Linear(out_channels, n_classes)
        self.task_type = task_type

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = x.float()
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.5, training=self.training)
        z = self.conv2(x, edge_index)
        if self.task_type == "graph":
            z_pool = global_mean_pool(z, batch)
            return z_pool, self.head(z_pool)
        return z, self.head(z)


class GINEncoder(torch.nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden: int,
        out_channels: int,
        n_classes: int,
        task_type: str,
    ) -> None:
        super().__init__()
        mlp1 = torch.nn.Sequential(
            torch.nn.Linear(in_channels, hidden),
            torch.nn.BatchNorm1d(hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, hidden),
        )
        mlp2 = torch.nn.Sequential(
            torch.nn.Linear(hidden, out_channels),
            torch.nn.BatchNorm1d(out_channels),
            torch.nn.ReLU(),
            torch.nn.Linear(out_channels, out_channels),
        )
        self.conv1     = GINConv(mlp1)
        self.conv2     = GINConv(mlp2)
        self.head      = torch.nn.Linear(out_channels, n_classes)
        self.task_type = task_type

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = x.float()
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.5, training=self.training)
        z = self.conv2(x, edge_index)
        if self.task_type == "graph":
            z_pool = global_mean_pool(z, batch)
            return z_pool, self.head(z_pool)
        return z, self.head(z)


ENCODERS = {"GCN": GCNEncoder, "GIN": GINEncoder}

def _safe_x(data, device: torch.device) -> torch.Tensor:
    if data.x is not None:
        return data.x.float().to(device)
    return torch.ones((data.num_nodes, 1), dtype=torch.float, device=device)


def _flat_mask(mask: torch.Tensor, split_idx: int) -> torch.Tensor:
    """WebKB masks are [N, 10]; Planetoid masks are [N]. Normalise to [N]."""
    if mask.dim() == 2:
        return mask[:, split_idx].bool()
    return mask.bool()

def train_and_extract(
    dataset,
    task_type: str,
    encoder_name: str,
    hidden_dim: int,
    embed_dim: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    batch_size: int,
    device: torch.device,
    split_idx: int = 0,
) -> tuple:
    EncoderCls = ENCODERS[encoder_name]

    if task_type == "graph":
        if dataset[0].y.dim() > 1:
            n_classes = int(max(d.y.squeeze().max().item() for d in dataset) + 1)
        else:
            n_classes = int(max(d.y.max().item() for d in dataset) + 1)
            
        in_channels = dataset[0].x.size(1) if dataset[0].x is not None else 1

        model     = EncoderCls(in_channels, hidden_dim, embed_dim, n_classes, task_type).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        loader    = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        model.train()
        for epoch in range(1, epochs + 1):
            total_loss = 0.0
            for data in loader:
                data = data.to(device)
                optimizer.zero_grad()
                _, logits = model(_safe_x(data, device), data.edge_index, data.batch)
          
                target = data.y.view(-1)
                if target.dtype == torch.float:
                    target = target.long()
                    
                loss = F.cross_entropy(logits, target)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            empty_cache(device)

            if epoch % max(1, epochs // 5) == 0:
                print(f"  [{encoder_name}] Epoch {epoch:>4}/{epochs}  "
                      f"loss={total_loss / len(loader):.4f}")

        model.eval()
        z_list, x_alg_list, y_list = [], [], []
        eval_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        with torch.no_grad():
            for data in eval_loader:
                data = data.to(device)
                z, _ = model(_safe_x(data, device), data.edge_index, data.batch)
                z_list.append(z.cpu().numpy())
                x_alg_list.append(data.x_alg.cpu().numpy())
                y_list.append(data.y.view(-1).cpu().numpy())

        del model, optimizer
        empty_cache(device)

        return (
            np.concatenate(z_list,     axis=0),
            np.concatenate(x_alg_list, axis=0),
            np.concatenate(y_list,     axis=0),
        )

    else:
        transform  = AddAlgebraicFeatures(k_eigs=8)
        data       = transform(dataset[0]).to(device)

        train_mask = _flat_mask(data.train_mask, split_idx)
        test_mask  = _flat_mask(data.test_mask,  split_idx)

        n_classes   = int(data.y.max().item() + 1)
        in_channels = data.x.size(1) if data.x is not None else 1

        model     = EncoderCls(in_channels, hidden_dim, embed_dim, n_classes, task_type).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

        model.train()
        for epoch in range(1, epochs + 1):
            optimizer.zero_grad()
            _, logits = model(_safe_x(data, device), data.edge_index)
            loss = F.cross_entropy(logits[train_mask], data.y[train_mask])
            loss.backward()
            optimizer.step()
            if epoch % max(1, epochs // 5) == 0:
                print(f"  [{encoder_name}] Epoch {epoch:>4}/{epochs}  loss={loss.item():.4f}")

        model.eval()
        with torch.no_grad():
            z, _ = model(_safe_x(data, device), data.edge_index)

        x_alg_expanded = data.x_alg.expand(data.num_nodes, -1)

        del model, optimizer
        empty_cache(device)

        return (
            z.cpu().numpy(),
            x_alg_expanded.cpu().numpy(),
            data.y.cpu().numpy(),
            train_mask.cpu().numpy().astype(bool),
            test_mask.cpu().numpy().astype(bool),
        )


def evaluate_feature_sets(
    x_gnn: np.ndarray,
    x_alg: np.ndarray,
    y: np.ndarray,
    encoder_name: str,
    logreg_max_iter: int,
    gda_reg_param: float,
    train_mask: Optional[np.ndarray] = None,
    test_mask:  Optional[np.ndarray] = None,
) -> List[Dict[str, Union[str, float]]]:
    feature_sets = {
        "GNN":       x_gnn,
        "Algebraic": x_alg,
        "Hybrid":    np.concatenate([x_gnn, x_alg], axis=1),
    }

    if train_mask is None or test_mask is None:
        from sklearn.model_selection import train_test_split
        idx = np.arange(len(y))
        tr, te = train_test_split(idx, test_size=0.2, random_state=42, stratify=y)
        train_mask = np.zeros(len(y), dtype=bool); train_mask[tr] = True
        test_mask  = np.zeros(len(y), dtype=bool); test_mask[te]  = True

    y_train, y_test = y[train_mask], y[test_mask]
    rows: List[Dict[str, Union[str, float]]] = []

    for feat_name, x in feature_sets.items():
        x_train, x_test = x[train_mask], x[test_mask]
        for clf_name, clf in [
            ("LogReg",  Pipeline([("scaler", StandardScaler()),
                                  ("model",  LogisticRegression(max_iter=logreg_max_iter, random_state=42))])),
            ("SVM-RBF", Pipeline([("scaler", StandardScaler()),
                                  ("model",  SVC(kernel="rbf", gamma="scale", C=1.0))])),
        ]:
            clf.fit(x_train, y_train)
            pred = clf.predict(x_test)
            rows.append({
                "encoder":     encoder_name,
                "feature_set": feat_name,
                "classifier":  clf_name,
                "accuracy":    float(accuracy_score(y_test, pred)),
                "f1_macro":    float(f1_score(y_test, pred, average="macro")),
            })

        gda_reg, gda_pred = gda_reg_param, None
        for _ in range(7):                         
            try:
                gda_clf = Pipeline([
                    ("scaler", StandardScaler()),
                    ("model",  QuadraticDiscriminantAnalysis(reg_param=min(gda_reg, 1.0))),
                ])
                gda_clf.fit(x_train, y_train)
                gda_pred = gda_clf.predict(x_test)
                break
            except Exception:
                gda_reg *= 10

        if gda_pred is not None:
            rows.append({
                "encoder":     encoder_name,
                "feature_set": feat_name,
                "classifier":  "GDA",
                "accuracy":    float(accuracy_score(y_test, gda_pred)),
                "f1_macro":    float(f1_score(y_test, gda_pred, average="macro")),
            })
        else:
            warnings.warn(f"GDA failed for [{encoder_name}] '{feat_name}' — reporting NaN.",
                          RuntimeWarning)
            rows.append({"encoder": encoder_name, "feature_set": feat_name,
                         "classifier": "GDA", "accuracy": float("nan"), "f1_macro": float("nan")})

    return rows

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Hybrid GNN + Algebraic Invariant Comparison",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--dataset",         type=str,   default="Texas")
    p.add_argument("--root",            type=str,   default="./data")
    p.add_argument("--epochs",          type=int,   default=200)
    p.add_argument("--hidden-dim",      type=int,   default=64)
    p.add_argument("--embed-dim",       type=int,   default=32)
    p.add_argument("--k-eigs",          type=int,   default=8)
    p.add_argument("--batch-size",      type=int,   default=32)
    p.add_argument("--seed",            type=int,   default=42)
    p.add_argument("--split-idx",       type=int,   default=0)
    p.add_argument("--output-dir",      type=str,   default="outputs")
    p.add_argument("--logreg-max-iter", type=int,   default=4000)
    p.add_argument("--gda-reg-param",   type=float, default=1e-2)
    p.add_argument("--lr",              type=float, default=0.01)
    p.add_argument("--weight-decay",    type=float, default=5e-4)

    p.add_argument("--encoders",        type=str,   default="GCN",
                   help="Comma-separated: GCN")
    p.add_argument("--quick",           action="store_true",
                   help="Fast M2 preset: epochs=50, hidden=16, embed=8, batch=32")
    p.add_argument("--force-cpu",       action="store_true",
                   help="Run everything on CPU — slowest but zero OOM risk")
    p.add_argument("--gin-on-cpu",      action="store_true",
                   help="Run GIN on CPU, GCN on MPS — best M2 safety/speed tradeoff")
    return p.parse_args()

def main() -> None:
    args = parse_args()

    if args.quick:
        args.epochs     = 50
        args.hidden_dim = 16
        args.embed_dim  = 8
        args.batch_size = 32
        print("[INFO] --quick mode: epochs=50, hidden=16, embed=8, batch=32")

    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    default_device = get_device(force_cpu=args.force_cpu)
    print(f"[INFO] Default device : {default_device}")
    print(f"[INFO] Dataset        : {args.dataset}")

    dataset, task_type = load_data(args.dataset, args.root, args.k_eigs)
    print(f"[INFO] Task           : {task_type}  |  Size: {len(dataset)}")

    encoder_names = [e.strip().upper() for e in args.encoders.split(",")]
    for enc in encoder_names:
        if enc not in ENCODERS:
            raise ValueError(f"Unknown encoder '{enc}'. Choose from: {list(ENCODERS)}")

    train_kwargs = dict(
        hidden_dim   = args.hidden_dim,
        embed_dim    = args.embed_dim,
        epochs       = args.epochs,
        lr           = args.lr,
        weight_decay = args.weight_decay,
        batch_size   = args.batch_size,
        split_idx    = args.split_idx,
    )

    all_rows: List[Dict] = []

    for enc_name in encoder_names:
        if enc_name == "GIN" and args.gin_on_cpu and not args.force_cpu:
            enc_device = torch.device("cpu")
            print(f"\n[INFO] GIN → CPU (--gin-on-cpu active)")
        else:
            enc_device = default_device

        print(f"\n{'='*55}\n Encoder: {enc_name}  |  Device: {enc_device}\n{'='*55}")

        if task_type == "graph":
            x_gnn, x_alg, y = train_and_extract(
                dataset, task_type, enc_name, device=enc_device, **train_kwargs
            )
            rows = evaluate_feature_sets(
                x_gnn, x_alg, y, enc_name,
                args.logreg_max_iter, args.gda_reg_param,
            )
        else:
            x_gnn, x_alg, y, train_mask, test_mask = train_and_extract(
                dataset, task_type, enc_name, device=enc_device, **train_kwargs
            )
            rows = evaluate_feature_sets(
                x_gnn, x_alg, y, enc_name,
                args.logreg_max_iter, args.gda_reg_param,
                train_mask, test_mask,
            )

        all_rows.extend(rows)

    print(f"\n{'='*65}")
    print(f" Results — {args.dataset}")
    print(f"{'='*65}")
    print(f"{'Encoder':<6} {'Feature Set':<12} {'Classifier':<10} {'Accuracy':>10} {'F1-macro':>10}")
    print("-" * 52)
    for r in all_rows:
        acc = f"{r['accuracy']:.4f}" if not np.isnan(r['accuracy']) else "   n/a  "
        f1  = f"{r['f1_macro']:.4f}" if not np.isnan(r['f1_macro'])  else "   n/a  "
        print(f"{r['encoder']:<6} {r['feature_set']:<12} {r['classifier']:<10} {acc:>10} {f1:>10}")

    json_path = out_dir / f"comparison_{args.dataset.lower()}.json"
    json_path.write_text(json.dumps(all_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[INFO] Results saved to {json_path}")


if __name__ == "__main__":
    main()