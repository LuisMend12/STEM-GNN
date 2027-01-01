"""Qwen node features for Cora or Citeseer from a model split over several GPUs: a fixed version of qwen_features_big.py.

Why: the Qwen2.5-32B bfloat16 run (job 36420544) finished all Cora nodes and then stopped with "some node features are
missing or non-finite". qwen_features.mean_pool multiplies hidden states by the mask, so a NaN at a PADDING position
(possible when a padded query row is fully masked) turns the whole text's feature into NaN (NaN * 0 = NaN).

Changes (qwen_features_big.py stays unchanged; same texts, truncation, empty-text handling, output file names):
  1. Masked mean pooling with torch.where, so padding positions never enter the sum. For finite inputs this gives the
     identical value to mean_pool (same dtype and operations).
  2. Any row that is still non-finite is recomputed alone (batch of one, no padding).
  3. Diagnostics are printed and stored in meta: rows non-finite in batch mode, rows with non-finite padding positions,
     rows still non-finite after the single-row retry (row ids). The script still stops if any feature stays non-finite.
Only node features change: the graph structure is never derived from these vectors.

Usage (from this folder):
  python qwen_features_big_v2.py --dataset cora --model Qwen/Qwen2.5-32B-Instruct --dtype bfloat16
"""
import argparse
import hashlib
import json
import time

import torch

from qwen_features_big import load_inputs, out_path
from qwen_prior import MAX_CHARS


def masked_mean(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """mean_pool with padding positions excluded by torch.where instead of multiplied by zero. Same dtype and the same
    operations as mean_pool, so for finite hidden states the result is identical; a NaN at a padding position no longer
    reaches the sum."""
    weights = mask.unsqueeze(-1).to(hidden.dtype)
    kept = torch.where(weights.bool(), hidden, torch.zeros((), dtype=hidden.dtype, device=hidden.device))
    return ((kept * weights).sum(1) / weights.sum(1)).float()


def embed(model, tok, texts: list[str], device) -> tuple[torch.Tensor, torch.Tensor]:
    """Pooled features (float32, CPU) and, per row, whether any padding position was non-finite."""
    batch = tok(texts, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        hidden = model(**batch).last_hidden_state
    mask = batch["attention_mask"].to(hidden.device)
    bad_pad = (~torch.isfinite(hidden.float()).all(-1) & ~mask.bool()).any(1)
    return masked_mean(hidden, mask).cpu(), bad_pad.cpu()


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
    if any(not s for s in inputs):
        raise RuntimeError(f"{sum(not s for s in inputs)} empty model inputs")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model, dtype=getattr(torch, args.dtype), device_map="auto").eval()
    first = next(model.parameters()).device
    print(json.dumps({"gpus": torch.cuda.device_count(), "first_device": str(first), "padding_side": tok.padding_side,
                      "device_map": sorted({str(v) for v in getattr(model, "hf_device_map", {}).values()})}), flush=True)
    order = sorted(range(len(inputs)), key=lambda i: -len(inputs[i]))
    feats, bad_pad_rows = None, []
    t0 = time.time()
    for b in range(0, len(order), args.batch):
        idx = order[b:b + args.batch]
        pooled, bad_pad = embed(model, tok, [inputs[i] for i in idx], first)
        if feats is None:
            feats = torch.full((len(texts), pooled.shape[-1]), float("nan"))
        feats[idx] = pooled
        bad_pad_rows += [i for i, f in zip(idx, bad_pad.tolist()) if f]
        if b % (args.batch * 20) == 0:
            print(json.dumps({"done": b + len(idx), "of": len(order), "s": round(time.time() - t0, 1)}), flush=True)
    batch_bad = torch.nonzero(~torch.isfinite(feats).all(1)).view(-1).tolist()
    print(json.dumps({"nonfinite_after_batch": len(batch_bad), "rows_with_nonfinite_padding": len(bad_pad_rows)}),
          flush=True)
    for i in batch_bad:
        feats[i] = embed(model, tok, [inputs[i]], first)[0][0]
    still_bad = torch.nonzero(~torch.isfinite(feats).all(1)).view(-1).tolist()
    print(json.dumps({"fixed_by_single_row_retry": len(batch_bad) - len(still_bad), "still_nonfinite": still_bad[:20]}),
          flush=True)
    if still_bad:
        raise RuntimeError(f"{len(still_bad)} node features stay non-finite after the single-row retry")
    meta = {"model": args.model, "dtype": args.dtype, "max_chars": MAX_CHARS, "pool": "mean_last_hidden_masked",
            "n_nodes": len(texts), "dim": feats.shape[-1], "device_map": "auto", "script": "qwen_features_big_v2",
            "nonfinite_after_batch": batch_bad, "rows_with_nonfinite_padding": sorted(bad_pad_rows),
            "still_nonfinite_after_retry": still_bad, "text_hash": hashlib.sha256("\x00".join(texts).encode()).hexdigest()}
    if args.dataset == "citeseer":
        meta.update(dataset="citeseer", empty_texts=sum(not t[:MAX_CHARS].strip() for t in texts))
    path = out_path(args.dataset, args.model)
    torch.save({"meta": meta, "features": feats}, path)
    print(json.dumps({"saved": path, "dim": feats.shape[-1], "seconds": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
