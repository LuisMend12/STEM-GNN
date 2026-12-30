"""Node features for Cora or Citeseer from a Qwen model too large for one GPU (e.g. Qwen2.5-32B in bfloat16).

Makes exactly the features qwen_features.py (Cora) and qwen_features_cs.py (Citeseer) make, with the same texts,
truncation, empty-text handling, mean pooling and output file names. The only change is that the model is split
over all visible GPUs with device_map="auto" instead of being moved to one device. Both originals stay unchanged.
Only node features change: the graph structure is never derived from these vectors.

Usage (from this folder):
  python qwen_features_big.py --dataset cora --model Qwen/Qwen2.5-32B-Instruct --dtype bfloat16
"""
import argparse
import hashlib
import json
import os
import time

import torch

from qwen_features import mean_pool
from qwen_features_cs import CITESEER, N_CITESEER
from qwen_prior import CORA, MAX_CHARS, OUT


def load_inputs(dataset: str) -> tuple[list[str], list[str]]:
    """Raw texts and model inputs, built exactly as the per-dataset originals build them."""
    if dataset == "cora":
        texts = list(torch.load(CORA, weights_only=False).raw_texts)
        return texts, [t[:MAX_CHARS].strip() for t in texts]
    texts = list(torch.load(CITESEER, weights_only=False).raw_texts)
    if len(texts) != N_CITESEER:
        raise RuntimeError(f"expected {N_CITESEER} Citeseer texts, got {len(texts)}")
    return texts, [t[:MAX_CHARS].strip() or " " for t in texts]


def out_path(dataset: str, model: str) -> str:
    name = model.split("/")[-1]
    return os.path.join(OUT, f"qwen_features_{name}.pt" if dataset == "cora" else f"qwen_features_citeseer_{name}.pt")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["cora", "citeseer"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16"])
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("no GPU visible")
    from transformers import AutoModel, AutoTokenizer

    texts, inputs = load_inputs(args.dataset)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model, dtype=getattr(torch, args.dtype), device_map="auto").eval()
    first = next(model.parameters()).device  # the embedding layer sits on the first device
    print(json.dumps({"gpus": torch.cuda.device_count(), "first_device": str(first),
                      "device_map": sorted({str(v) for v in getattr(model, "hf_device_map", {}).values()})}), flush=True)
    order = sorted(range(len(inputs)), key=lambda i: -len(inputs[i]))
    feats = None
    t0 = time.time()
    for b in range(0, len(order), args.batch):
        idx = order[b:b + args.batch]
        batch = tok([inputs[i] for i in idx], return_tensors="pt", padding=True).to(first)
        with torch.no_grad():
            hidden = model(**batch).last_hidden_state
            pooled = mean_pool(hidden, batch["attention_mask"].to(hidden.device)).float().cpu()
        if feats is None:
            feats = torch.full((len(texts), pooled.shape[-1]), float("nan"))
        feats[idx] = pooled
        if b % (args.batch * 20) == 0:
            print(json.dumps({"done": b + len(idx), "of": len(order), "s": round(time.time() - t0, 1)}), flush=True)
    if not torch.isfinite(feats).all():
        raise RuntimeError("some node features are missing or non-finite")
    meta = {"model": args.model, "dtype": args.dtype, "max_chars": MAX_CHARS, "pool": "mean_last_hidden",
            "n_nodes": len(texts), "dim": feats.shape[-1], "device_map": "auto",
            "text_hash": hashlib.sha256("\x00".join(texts).encode()).hexdigest()}
    if args.dataset == "citeseer":
        meta.update(dataset="citeseer", empty_texts=sum(not t[:MAX_CHARS].strip() for t in texts))
    path = out_path(args.dataset, args.model)
    torch.save({"meta": meta, "features": feats}, path)
    print(json.dumps({"saved": path, "dim": feats.shape[-1], "seconds": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
