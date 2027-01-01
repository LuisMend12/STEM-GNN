"""Zero-shot class scores for Cora or Citeseer nodes from a local Qwen instruct model.

Same method as qwen_prior.py (v2): the model reads the node's text plus the category names and we keep the
next-token logits of the space-prefixed option letters after "... The answer is". One forward pass per node,
no generation, no labels. This wrapper only adds Citeseer (its own field wording and class count) and multi-GPU
loading; qwen_prior.py is unchanged and its Cora output files are not touched (the tag here differs).

The scores are a text-only model input. The graph structure is never built or weighted from them.

Usage (from repo root):
  python STEM-GNN/scripts/llm_robustness/qwen_prior_any.py --dataset cora --model Qwen/Qwen2.5-7B-Instruct
  python STEM-GNN/scripts/llm_robustness/qwen_prior_any.py --dataset citeseer --model Qwen/Qwen2.5-7B-Instruct
"""
import argparse
import hashlib
import json
import os
import time

import torch

from qwen_prior import CORA, LETTERS, MAX_CHARS, OUT, letter_ids, order
from qwen_features_cs import CITESEER, N_CITESEER

VERSION = "any_v1"
FIELD = {"cora": "machine-learning", "citeseer": "computer-science"}
DATA = {"cora": CORA, "citeseer": CITESEER}


def build_prompt(tok, text, label_names, field, perm=0):
    shown = order(len(label_names), perm)
    options = "\n".join(f"{LETTERS[j]}. {label_names[c].replace('_', ' ')}" for j, c in enumerate(shown))
    msg = (f"Classify this {field} paper into exactly one category.\n\n"
           f"Paper: {text[:MAX_CHARS].strip()}\n\nCategories:\n{options}\n\n"
           "Answer with the single letter of the best category.")
    chat = [{"role": "user", "content": msg}]
    return tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True) + "The answer is"


def load_texts(dataset):
    data = torch.load(DATA[dataset], weights_only=False)
    texts, labels, names = list(data.raw_texts), data.y, list(data.label_names)
    if dataset == "citeseer" and len(texts) != N_CITESEER:
        raise RuntimeError(f"expected {N_CITESEER} Citeseer texts, got {len(texts)}")
    if len(names) > len(LETTERS):
        raise RuntimeError(f"{len(names)} classes but only {len(LETTERS)} option letters")
    return texts, labels.view(-1), names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(FIELD))
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16"])
    ap.add_argument("--perm", type=int, default=0)
    args = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    texts, labels, names = load_texts(args.dataset)
    tag = f"{args.dataset}_{args.model.split('/')[-1]}_{VERSION}_perm{args.perm}"
    final = os.path.join(OUT, f"qwen_prior_{tag}.pt")
    os.makedirs(OUT, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype),
                                                 device_map="auto").eval()
    dev = next(model.parameters()).device
    field = FIELD[args.dataset]
    ids = letter_ids_n(tok, build_prompt(tok, texts[0], names, field, args.perm), len(names))
    shown = order(len(names), args.perm)
    template = build_prompt(tok, "", names, field, args.perm)
    meta = {"version": VERSION, "dataset": args.dataset, "model": args.model, "dtype": args.dtype,
            "max_chars": MAX_CHARS, "label_order": names, "perm": args.perm, "n_nodes": len(texts),
            "text_hash": hashlib.sha256("\x00".join(texts).encode()).hexdigest(),
            "prompt_hash": hashlib.sha256(template.encode()).hexdigest()}
    logits = torch.full((len(texts), len(names)), float("nan"))
    mass = torch.full((len(texts),), float("nan"))
    todo = sorted(range(len(texts)), key=lambda i: -len(texts[i][:MAX_CHARS]))
    t0 = time.time()
    for b in range(0, len(todo), args.batch):
        idx = todo[b:b + args.batch]
        batch = tok([build_prompt(tok, texts[i], names, field, args.perm) for i in idx],
                    return_tensors="pt", padding=True).to(dev)
        with torch.no_grad():
            full = model(**batch).logits[:, -1, :].float().cpu()
        back = torch.empty(len(idx), len(names))
        back[:, shown] = full[:, ids]  # displayed-letter order -> original class order
        logits[idx] = back
        mass[idx] = torch.softmax(full, -1)[:, ids].sum(-1)
        if (b // args.batch) % 50 == 0:
            print(json.dumps({"done": b + len(idx), "of": len(todo), "s": round(time.time() - t0, 1)}), flush=True)
    if not torch.isfinite(logits).all():
        raise RuntimeError("some nodes were not scored")
    acc = (logits.argmax(-1) == labels).float().mean().item()
    meta.update({"zero_shot_acc_all_nodes": round(acc, 4), "mean_letter_mass": round(mass.mean().item(), 4)})
    torch.save({"meta": meta, "logits": logits, "letter_mass": mass}, final)
    print(json.dumps({"saved": final, **{k: meta[k] for k in ("zero_shot_acc_all_nodes", "mean_letter_mass")},
                      "seconds": round(time.time() - t0, 1)}), flush=True)


def letter_ids_n(tok, sample_prompt, n):
    """letter_ids from qwen_prior, limited to the first n letters (Citeseer has 6 classes)."""
    return letter_ids(tok, sample_prompt)[:n]


if __name__ == "__main__":
    main()
