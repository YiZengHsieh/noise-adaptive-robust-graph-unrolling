"""Evaluate a saved NARGU checkpoint on one dataset / noise condition.

Example: python eval.py --dataset Digits --sigma 0.2 --impulse 0.05
"""
import argparse

import numpy as np
import torch

torch.set_num_threads(1)
from data import load_all
from model import NARGU, add_noise
from train import nmse_db, predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="Digits",
                    choices=["Digits", "Olivetti", "HAR"])
    ap.add_argument("--sigma", type=float, default=0.20)
    ap.add_argument("--impulse", type=float, default=0.0)
    ap.add_argument("--checkpoint", default=None)
    args = ap.parse_args()
    ds = [d for d in load_all() if d["name"] == args.dataset][0]
    L, S, lam, U = ds["graph"]
    model = NARGU(L, S, lam, U)
    ckpt = args.checkpoint or f"checkpoints/{args.dataset}_NARGU_ours.pt"
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    g = torch.Generator().manual_seed(1234)
    Y = add_noise(torch.tensor(ds["test"]), g, sigma=args.sigma,
                  impulse_p=args.impulse)
    pred = predict(model, Y)
    print(f"{args.dataset} sigma={args.sigma} impulse={args.impulse}: "
          f"noisy NMSE {nmse_db(Y.numpy(), ds['test']):.2f} dB -> "
          f"NARGU NMSE {nmse_db(pred, ds['test']):.2f} dB, "
          f"MAE {np.mean(np.abs(pred - ds['test'])):.4f}")


if __name__ == "__main__":
    main()
