"""Train an HSTU or Softmax-GR backbone on Synthetic Multi-Interest GR or Amazon Reviews 2023.

Works smoothly on both a single 8GB laptop GPU (local smoke/dev) and A800 80GB (1B/7B + 10K seq).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Ensure repo root is importable
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kvrec.data import (
    Amazon2023Config,
    KuaiRandConfig,
    MovieLens20MConfig,
    SyntheticGRConfig,
    build_synthetic_gr_splits,
    load_amazon2023_splits,
    load_kuairand_splits,
    load_movielens20m_splits,
)
from kvrec.eval import compute_ranking_metrics
from kvrec.models import HSTUConfig, HSTURecModel, SoftmaxGRConfig, SoftmaxGRModel


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Generative Recommendation backbone (HSTU / Softmax-GR)")
    p.add_argument("--backbone", type=str, default="hstu", choices=["hstu", "softmax_gr"])
    p.add_argument("--dataset", type=str, default="synthetic", choices=["synthetic", "amazon2023", "movielens20m", "kuairand"])
    p.add_argument("--data_path", type=str, default=None, help="Local Amazon 2023 JSONL or MovieLens-20M dir")
    p.add_argument("--categories", type=str, nargs="+", default=["raw_review_All_Beauty"])
    p.add_argument("--min_user_len", type=int, default=15)
    p.add_argument("--min_item_freq", type=int, default=5)
    p.add_argument("--max_users", type=int, default=None)
    # Model dimensions (scale up on A800!)
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--num_layers", type=int, default=4)
    p.add_argument("--num_heads", type=int, default=8)
    p.add_argument("--num_kv_heads", type=int, default=4)
    p.add_argument("--head_dim", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--cosine_head", action="store_true", help="Use L2-normalized cosine scoring head (Meta HSTU)")
    p.add_argument("--logit_scale", type=float, default=20.0)
    p.add_argument("--fast_rab", action="store_true", help="Use zero-atomicAdd fast log-time basis RAB (~10x faster)")
    # Data scale
    p.add_argument("--num_items", type=int, default=4096)
    p.add_argument("--num_interests", type=int, default=48)
    p.add_argument("--seq_len", type=int, default=256)
    p.add_argument("--num_train_users", type=int, default=3200)
    p.add_argument("--num_eval_users", type=int, default=320)
    p.add_argument("--eval_future_steps", type=int, default=4)
    # Training
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--eval_every", type=int, default=0, help="Evaluate every N epochs (0 = 4 checks)")
    p.add_argument("--max_eval_batches", type=int, default=64, help="Max batches per periodic eval")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save_path", type=str, default="checkpoints/hstu_synth.pt")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def build_data(args: argparse.Namespace):
    if args.dataset == "synthetic":
        dcfg = SyntheticGRConfig(
            num_items=args.num_items,
            num_interests=args.num_interests,
            num_train_users=args.num_train_users,
            num_eval_users=args.num_eval_users,
            seq_len=args.seq_len,
            eval_future_steps=args.eval_future_steps,
            seed=args.seed,
        )
        return build_synthetic_gr_splits(dcfg), dcfg
    elif args.dataset == "movielens20m":
        dcfg = MovieLens20MConfig(
            data_dir=args.data_path or "data/ml-20m",
            max_seq_len=args.seq_len,
            min_user_len=args.min_user_len,
            min_item_freq=args.min_item_freq,
            max_users=args.max_users,
            eval_future_steps=args.eval_future_steps,
            seed=args.seed,
        )
        return load_movielens20m_splits(dcfg), dcfg
    elif args.dataset == "kuairand":
        dcfg = KuaiRandConfig(
            data_dir=args.data_path or "data/kuairand",
            max_seq_len=args.seq_len,
            min_user_len=args.min_user_len,
            min_item_freq=args.min_item_freq,
            eval_future_steps=args.eval_future_steps,
            seed=args.seed,
        )
        return load_kuairand_splits(dcfg), dcfg
    else:
        dcfg = Amazon2023Config(
            data_path=args.data_path,
            categories=args.categories,
            max_seq_len=args.seq_len,
            min_user_len=args.min_user_len,
            min_item_freq=args.min_item_freq,
            max_users=args.max_users,
            eval_future_steps=args.eval_future_steps,
        )
        return load_amazon2023_splits(dcfg), dcfg


def build_model(args: argparse.Namespace, num_items: int):
    if args.backbone == "hstu":
        mcfg = HSTUConfig(
            num_items=num_items,
            d_model=args.d_model,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            num_kv_heads=args.num_kv_heads,
            head_dim=args.head_dim,
            max_seq_len=args.seq_len + args.eval_future_steps + 16,
            dropout=args.dropout,
            cosine_head=args.cosine_head,
            logit_scale=args.logit_scale,
            fast_time_basis=args.fast_rab,
        )
        return HSTURecModel(mcfg), mcfg
    else:
        mcfg = SoftmaxGRConfig(
            num_items=num_items,
            d_model=args.d_model,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            num_kv_heads=args.num_kv_heads,
            head_dim=args.head_dim,
            max_seq_len=args.seq_len + args.eval_future_steps + 16,
            dropout=args.dropout,
            cosine_head=args.cosine_head,
            logit_scale=args.logit_scale,
            fast_time_basis=args.fast_rab,
        )
        return SoftmaxGRModel(mcfg), mcfg


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = torch.device(args.device)

    (train_ds, eval_ds, meta), dcfg = build_data(args)
    model, mcfg = build_model(args, meta["num_items"])
    model = model.to(device)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[Train] Backbone={args.backbone} ({n_params:.2f}M params) | Dataset={args.dataset} "
          f"| Users={len(train_ds)} | Items={meta['num_items']} | SeqLen={args.seq_len} "
          f"| CosineHead={args.cosine_head} | Device={device}")

    # Datasets are pure in-memory tensors; num_workers=0 avoids /tmp pymp-* deadlocks with zero I/O overhead!
    num_w = 0
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=num_w, pin_memory=(device.type == "cuda"))
    eval_loader = DataLoader(eval_ds, batch_size=args.batch_size, shuffle=False, num_workers=num_w, pin_memory=(device.type == "cuda"))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, args.epochs * len(train_loader))
    warmup_steps = min(total_steps // 10, 500)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    item_tiers_t = torch.from_numpy(meta["item_tiers"]).long()
    eval_every = args.eval_every if args.eval_every > 0 else max(1, args.epochs // 5)
    save_p = Path(args.save_path)
    save_p.parent.mkdir(parents=True, exist_ok=True)
    best_ndcg = -1.0

    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss = 0.0
        for batch in train_loader:
            items = batch["items"].to(device, non_blocking=True)
            ts = batch["timestamps"].to(device, non_blocking=True)
            act = batch["actions"].to(device, non_blocking=True)
            inp_i, tgt_i = items[:, :-1], items[:, 1:]
            inp_t, inp_a = ts[:, :-1], act[:, :-1]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                h_seq = model.forward_hidden(inp_i, inp_t, inp_a)
                # Score ONLY valid non-PAD target positions (100% mathematically identical, 2-4x faster!)
                flat_t = tgt_i.reshape(-1)
                valid_pos = flat_t != 0
                h_val = h_seq.reshape(-1, h_seq.shape[-1])[valid_pos]
                logits = model.score_all_items(h_val)
                loss = F.cross_entropy(logits, flat_t[valid_pos])
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot_loss += float(loss.item())

        if ep == 1 or ep % eval_every == 0 or ep == args.epochs:
            model.eval()
            all_logits, all_tgts = [], []
            with torch.no_grad():
                for bi, batch in enumerate(eval_loader):
                    if bi >= args.max_eval_batches:
                        break
                    items = batch["items"].to(device, non_blocking=True)
                    ts = batch["timestamps"].to(device, non_blocking=True)
                    act = batch["actions"].to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                        h_seq = model.forward_hidden(items[:, :-1], ts[:, :-1], act[:, :-1])
                        f_k = args.eval_future_steps
                        logits = model.score_all_items(h_seq[:, -f_k:, :])
                    all_logits.append(logits.float().reshape(-1, logits.shape[-1]).cpu())
                    all_tgts.append(items[:, -f_k:].reshape(-1).cpu())

            m = compute_ranking_metrics(torch.cat(all_logits), torch.cat(all_tgts), item_tiers=item_tiers_t)
            is_best = m["NDCG@100"] > best_ndcg
            if is_best:
                best_ndcg = m["NDCG@100"]
                torch.save(
                    {
                        "backbone": args.backbone,
                        "model_cfg": mcfg.__dict__,
                        "dataset": args.dataset,
                        "data_cfg": dcfg.__dict__,
                        "state_dict": model.state_dict(),
                        "meta": meta,
                        "args": vars(args),
                        "best_epoch": ep,
                        "best_metrics": m,
                    },
                    save_p,
                )
            tag = " [BEST]" if is_best else ""
            print(
                f"  Epoch {ep:2d}/{args.epochs} | loss={tot_loss/len(train_loader):.4f} "
                f"| NDCG@100={m['NDCG@100']:.4f} (Head={m['Head_NDCG@100']:.4f}, Mid={m['Mid_NDCG@100']:.4f}, Tail={m['Tail_NDCG@100']:.4f}) "
                f"| HR@100={m['HR@100']:.4f} | elapsed={time.time()-t0:.1f}s{tag}"
            )

    print(f"[Train] Best checkpoint saved to {save_p} (best NDCG@100={best_ndcg:.4f})")


if __name__ == "__main__":
    main()
