"""Build Citeseer and ogbn-arxiv in the repo's node-classification .pt format (x = 384-d MiniLM embeddings).

Text is encoded exactly as prep_wikics.encode does (all-MiniLM-L6-v2, masked mean pooling, L2 norm, 256 tokens),
with the repo's OFA arxiv prompt: "feature node. paper title and abstract: <title>. <abstract>".

Citeseer (Citeseer-TAG, 3186 nodes, 6 classes): graph, labels, texts and the public split from
  Graph-COM/Text-Attributed-Graphs, citeseer/{processed_data,raw_texts}.pt, at a pinned revision. The pickles are
  read with torch.load(weights_only=True) and an explicit allowlist of PyG/NumPy types (no arbitrary code).
  Splits: 0 = the public split (120/500/2566); 1-9 = class-balanced random splits like Cora's
  (20 train per class, 500 val, rest test), from a fixed generator.
Arxiv (ogbn-arxiv, 169343 nodes, 40 classes): graph, labels and the official time split from OGB's arxiv.zip;
  text from OGB's titleabs.tsv joined through mapping/nodeidx2paperid.csv.gz. One split (the official one).

Usage (from repo root, on a node with internet):
  python STEM-GNN/scripts/vgae_weighting/prep_tags.py --dataset citeseer
  python STEM-GNN/scripts/vgae_weighting/prep_tags.py --dataset arxiv
"""
import argparse
import codecs
import collections
import gzip
import hashlib
import importlib.util
import io
import json
import os
import urllib.request
import zipfile

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.utils import coalesce, to_undirected

HERE = os.path.dirname(os.path.abspath(__file__))
SINGLE = os.path.join(HERE, "..", "..", "dataset", "data", "single_graph")
CACHE = os.path.join(HERE, "..", "..", "..", "cache_data")
_spec = importlib.util.spec_from_file_location("prep_wikics", os.path.join(HERE, "prep_wikics.py"))
pw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pw)

CITESEER_REPO = "Graph-COM/Text-Attributed-Graphs"
CITESEER_REV = "c9fc08d286d11f164ea8cb61ded3179d23037f05"
ARXIV_ZIP = "http://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip"
ARXIV_TEXT = "https://snap.stanford.edu/ogb/data/misc/ogbn_arxiv/titleabs.tsv"
PROMPT = "feature node. paper title and abstract: "
SPLITS, PER_CLASS, VAL = 10, 20, 500


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url, path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)
    return path


def clean_graph(ei, n):
    ei = coalesce(to_undirected(ei, num_nodes=n), None, n, n)[0]
    return ei[:, ei[0] != ei[1]]


def masks_from(idx_list, n):
    out = []
    for idx in idx_list:
        m = torch.zeros(n, dtype=torch.bool)
        m[torch.as_tensor(idx, dtype=torch.long)] = True
        out.append(m)
    return out


def random_splits(y, count, seed):
    """Cora-style: PER_CLASS train nodes per class, VAL validation nodes, the rest test."""
    gen = torch.Generator().manual_seed(seed)
    n, out = y.numel(), []
    for _ in range(count):
        tr = torch.cat([c[torch.randperm(c.numel(), generator=gen)[:PER_CLASS]]
                        for c in (torch.nonzero(y == k).view(-1) for k in range(int(y.max()) + 1))])
        rest = torch.ones(n, dtype=torch.bool)
        rest[tr] = False
        rest_idx = rest.nonzero().view(-1)
        va = rest_idx[torch.randperm(rest_idx.numel(), generator=gen)[:VAL]]
        te_mask = rest.clone()
        te_mask[va] = False
        out.append((tr, va, te_mask.nonzero().view(-1)))
    return out


def restricted_load(path):
    import torch_geometric.data.data as pdd
    import torch_geometric.data.storage as pds
    safe = [pdd.Data, pdd.DataEdgeAttr, pdd.DataTensorAttr, pds.GlobalStorage, codecs.encode,
            collections.OrderedDict, np.dtype, np.ndarray,
            (np._core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct")]
    safe += [type(np.dtype(t)) for t in ("float32", "float64", "int64", "bool", "U1", "O")]
    with torch.serialization.safe_globals(safe):
        return torch.load(path, weights_only=True)


def build_citeseer():
    from huggingface_hub import hf_hub_download
    dst = os.path.join(CACHE, "citeseer_tag")
    paths = {f: hf_hub_download(CITESEER_REPO, f"citeseer/{f}", repo_type="dataset", revision=CITESEER_REV,
                                local_dir=dst) for f in ("processed_data.pt", "raw_texts.pt")}
    d = restricted_load(paths["processed_data.pt"])
    texts = restricted_load(paths["raw_texts.pt"])
    n = int(d.num_nodes)
    if len(texts) != n or d.y.numel() != n:
        raise SystemExit(f"citeseer: {len(texts)} texts, {d.y.numel()} labels, {n} nodes")
    y = d.y.view(-1).long()
    public = (d.train_mask.nonzero().view(-1), d.val_mask.nonzero().view(-1), d.test_mask.nonzero().view(-1))
    splits = [public] + random_splits(y, SPLITS - 1, 20261204)
    x = pw.encode([(PROMPT + t).lower().strip() for t in texts])
    meta = {"source": f"{CITESEER_REPO}@{CITESEER_REV}", "sha256": {k: sha256(p) for k, p in paths.items()},
            "splits": "0 = public; 1-9 = 20 per class / 500 val / rest test, generator seed 20261204"}
    return Data(x=x, edge_index=clean_graph(d.edge_index, n), y=y, train_masks=masks_from([s[0] for s in splits], n),
                val_masks=masks_from([s[1] for s in splits], n), test_masks=masks_from([s[2] for s in splits], n),
                label_names=list(d.label_names), raw_texts=list(texts), meta=json.dumps(meta))


def read_csv_gz(z, name, **kw):
    with z.open(name) as f:
        return pd.read_csv(io.BytesIO(gzip.decompress(f.read())), header=None, **kw)


def build_arxiv():
    dst = os.path.join(CACHE, "arxiv_ogb")
    zpath, tpath = fetch(ARXIV_ZIP, os.path.join(dst, "arxiv.zip")), fetch(ARXIV_TEXT, os.path.join(dst, "titleabs.tsv"))
    with zipfile.ZipFile(zpath) as z:
        edges = read_csv_gz(z, "arxiv/raw/edge.csv.gz").values.T
        y = torch.as_tensor(read_csv_gz(z, "arxiv/raw/node-label.csv.gz").values.ravel(), dtype=torch.long)
        split = {k: read_csv_gz(z, f"arxiv/split/time/{k}.csv.gz").values.ravel() for k in ("train", "valid", "test")}
        with z.open("arxiv/mapping/nodeidx2paperid.csv.gz") as f:
            ids = pd.read_csv(io.BytesIO(gzip.decompress(f.read())), index_col="node idx")
    n = y.numel()
    text = pd.read_csv(tpath, sep="\t", names=["paper id", "title", "abstract"], dtype=str, quoting=3,
                       keep_default_na=False)
    numeric = text["paper id"].str.fullmatch(r"\d+")
    skipped = text.loc[~numeric, "paper id"].head(3).tolist()  # header or malformed rows
    text = text[numeric].astype({"paper id": np.int64})
    if text["paper id"].duplicated().any():
        raise SystemExit("arxiv: duplicate paper ids in titleabs.tsv")
    joined = ids.join(text.set_index("paper id"), on="paper id")
    if (len(joined) != n or not (joined.index.values == np.arange(n)).all()
            or joined["title"].isna().any() or joined["abstract"].isna().any()):
        raise SystemExit("arxiv: text join incomplete or out of node order")
    print(json.dumps({"titleabs_rows_skipped": int((~numeric).sum()), "examples": skipped}))
    texts = (PROMPT + joined["title"] + ". " + joined["abstract"]).tolist()
    x = pw.encode([t.lower().strip() for t in texts])
    meta = {"source": [ARXIV_ZIP, ARXIV_TEXT], "sha256": {"arxiv.zip": sha256(zpath), "titleabs.tsv": sha256(tpath)},
            "splits": "official time split"}
    return Data(x=x, edge_index=clean_graph(torch.as_tensor(edges, dtype=torch.long), n), y=y,
                train_masks=masks_from([split["train"]], n), val_masks=masks_from([split["valid"]], n),
                test_masks=masks_from([split["test"]], n), meta=json.dumps(meta))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("citeseer", "arxiv"), required=True)
    args = ap.parse_args()
    torch.set_num_threads(8)
    data = build_citeseer() if args.dataset == "citeseer" else build_arxiv()
    for tr, va, te in zip(data.train_masks, data.val_masks, data.test_masks):
        if bool((tr & va).any() or (tr & te).any() or (va & te).any()):
            raise SystemExit("overlapping split masks")
    out_dir = os.path.join(SINGLE, args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{args.dataset}.pt")
    torch.save(data, out + ".tmp")
    os.replace(out + ".tmp", out)
    ei = data.edge_index
    print(json.dumps({**json.loads(data.meta), "dataset": args.dataset, "nodes": data.x.size(0), "x": list(data.x.shape),
                      "undirected_edges": ei.size(1) // 2, "classes": int(data.y.max()) + 1,
                      "splits": [[int(m.sum()) for m in (a, b, c)] for a, b, c in
                                 zip(data.train_masks, data.val_masks, data.test_masks)][:3],
                      "output_sha256": sha256(out)}))


if __name__ == "__main__":
    main()
