"""Train NARGU + baselines + ablations on 3 public graph-signal datasets.

Usage: OMP_NUM_THREADS=1 python train.py [--epochs 50] [--figdir figs]
Writes results.json, results.csv, checkpoints/, and figures to --figdir.
All reported numbers come from this actual run (CPU, seed 0).
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)
from data import load_all
from model import NARGU, MLPDenoiser, GCNDenoiser, add_noise, estimate_sigma

CONDITIONS = [("G0.10", 0.10, 0.0), ("G0.20", 0.20, 0.0), ("G0.30", 0.30, 0.0),
              ("G0.15+I0.05", 0.15, 0.05), ("I0.10", 0.0, 0.10)]


def nmse_db(pred, clean):
    return float(10 * np.log10(np.mean((pred - clean) ** 2) /
                               np.mean(clean ** 2)))


def train_model(model, ds, epochs, seed=0):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1)
    Xtr = torch.tensor(ds["train"])
    Xva = torch.tensor(ds["val"])
    gva = torch.Generator().manual_seed(999)
    Yva = add_noise(Xva, gva, sigma=0.20, impulse_p=0.03)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    hist = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=gen)
        tot = 0.0
        for i in range(0, len(Xtr), 128):
            xb = Xtr[perm[i:i + 128]]
            yb = add_noise(xb, gen, train_mode=True)
            pred = model(yb)
            loss = F.mse_loss(pred, xb) + 0.1 * F.l1_loss(pred, xb)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(xb)
        sched.step()
        model.eval()
        with torch.no_grad():
            va = nmse_db(model(Yva).numpy(), ds["val"])
        hist.append(dict(epoch=ep + 1, train_loss=tot / len(Xtr), val_nmse_db=va))
    return hist


@torch.no_grad()
def predict(model, Y):
    model.eval()
    return torch.cat([model(Y[i:i + 256]) for i in range(0, len(Y), 256)]).numpy()


# ---- classical baselines (eigenbasis of normalized Laplacian) ----
def tikhonov(Y, lam, U, mu):
    return ((Y @ U) / (1 + mu * lam)) @ U.T


def lowpass(Y, lam, U, frac):
    c = Y @ U
    c[:, int(frac * len(lam)):] = 0
    return c @ U.T


def wiener(Y, lam, U, psd, S):
    sig = estimate_sigma(torch.tensor(Y, dtype=torch.float32),
                         torch.tensor(S)).numpy()[:, None]
    return ((Y @ U) * psd[None, :] / (psd[None, :] + sig ** 2)) @ U.T


def graph_tv(Y, edges, mu, iters=300, step=0.2):
    """Smoothed graph TV: min 0.5||x-y||^2 + mu * sum_e sqrt((x_i-x_j)^2+eps)."""
    x = Y.copy()
    i_idx, j_idx = edges
    for _ in range(iters):
        d = x[:, i_idx] - x[:, j_idx]
        w = mu * d / np.sqrt(d ** 2 + 1e-4)
        g = x - Y
        np.add.at(g.T, i_idx, w.T)
        np.add.at(g.T, j_idx, -w.T)
        x -= step * g
    return x


def edges_of(shape):
    if len(shape) == 1:
        n = shape[0]
        return np.arange(n - 1), np.arange(1, n)
    h, w = shape
    ii, jj = [], []
    for i in range(h):
        for j in range(w):
            u = i * w + j
            if i + 1 < h:
                ii.append(u); jj.append(u + w)
            if j + 1 < w:
                ii.append(u); jj.append(u + 1)
    return np.array(ii), np.array(jj)


def tune(fn, grid, ds):
    g = torch.Generator().manual_seed(999)
    Yva = add_noise(torch.tensor(ds["val"]), g, sigma=0.20,
                    impulse_p=0.03).numpy()
    best = min(grid, key=lambda v: nmse_db(fn(Yva, v), ds["val"]))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--figdir", default="figs")
    ap.add_argument("--outdir", default=".")
    args = ap.parse_args()
    os.makedirs(args.figdir, exist_ok=True)
    os.makedirs(os.path.join(args.outdir, "checkpoints"), exist_ok=True)
    t0 = time.time()
    results = dict(seed=0, epochs=args.epochs, hardware="CPU (1 thread)",
                   datasets={}, conditions=[c[0] for c in CONDITIONS])
    panels = {}

    for ds in load_all():
        name = ds["name"]
        L, S, lam, U = ds["graph"]
        n = ds["train"].shape[1]
        print(f"== {name}: train {ds['train'].shape} val {ds['val'].shape} "
              f"test {ds['test'].shape}", flush=True)
        dres = dict(source=ds["source"], n_nodes=int(n),
                    sizes=[len(ds[k]) for k in ("train", "val", "test")],
                    methods={}, history={}, runtime_s={})

        variants = {
            "NARGU (ours)": lambda: NARGU(L, S, lam, U),
            "Unrolled-L2": lambda: NARGU(L, S, lam, U, robust=False,
                                         noise_cond=False, spectral=False),
            "MLP": lambda: MLPDenoiser(n),
            "GCN": lambda: GCNDenoiser(S),
            "abl: no robust": lambda: NARGU(L, S, lam, U, robust=False),
            "abl: no noise-cond": lambda: NARGU(L, S, lam, U, noise_cond=False),
            "abl: no spectral": lambda: NARGU(L, S, lam, U, spectral=False),
            "abl: no L2 term": lambda: NARGU(L, S, lam, U, use_l2=False),
        }
        if name == "Digits":
            for k in (2, 4, 12):
                variants[f"abl: K={k}"] = (lambda k=k: NARGU(L, S, lam, U, layers=k))

        # classical hyper-parameters tuned on validation only
        mu_tik = tune(lambda Y, v: tikhonov(Y, lam, U, v),
                      [0.3, 1, 3, 10, 30], ds)
        frac_lp = tune(lambda Y, v: lowpass(Y, lam, U, v),
                       [0.1, 0.2, 0.3, 0.5, 0.7], ds)
        edges = edges_of(ds["shape"])
        mu_tv = tune(lambda Y, v: graph_tv(Y, edges, v, iters=150),
                     [0.02, 0.05, 0.1, 0.2], ds)
        psd = np.mean((ds["train"] @ U) ** 2, axis=0)
        dres["classical_params"] = dict(tikhonov_mu=mu_tik, lowpass_frac=frac_lp,
                                        tv_mu=mu_tv)
        print(f"   tuned mu_tik={mu_tik} frac_lp={frac_lp} mu_tv={mu_tv}", flush=True)

        models = {}
        for mname, make in variants.items():
            ts = time.time()
            torch.manual_seed(0)
            model = make()
            hist = train_model(model, ds, args.epochs)
            models[mname] = model
            dres["history"][mname] = hist
            dres["runtime_s"][mname] = round(time.time() - ts, 1)
            dres.setdefault("params", {})[mname] = sum(
                p.numel() for p in model.parameters())
            torch.save(model.state_dict(), os.path.join(
                args.outdir, "checkpoints",
                f"{name}_{mname.replace(' ', '_').replace(':', '').replace('(', '').replace(')', '')}.pt"))
            print(f"   trained {mname}: val NMSE {hist[-1]['val_nmse_db']:.2f} dB "
                  f"({dres['runtime_s'][mname]}s)", flush=True)

        # evaluate all methods on fixed test corruptions
        clean = ds["test"]
        for cname, sigma, ip in CONDITIONS:
            g = torch.Generator().manual_seed(1234)
            Y = add_noise(torch.tensor(clean), g, sigma=sigma, impulse_p=ip)
            Yn = Y.numpy()
            preds = {
                "Noisy": Yn,
                "Tikhonov": tikhonov(Yn, lam, U, mu_tik),
                "Low-pass": lowpass(Yn, lam, U, frac_lp),
                "Wiener": wiener(Yn, lam, U, psd, S),
                "Graph TV": graph_tv(Yn, edges, mu_tv),
            }
            for mname, model in models.items():
                preds[mname] = predict(model, Y)
            for mname, p in preds.items():
                dres["methods"].setdefault(mname, {})[cname] = dict(
                    nmse_db=round(nmse_db(p, clean), 3),
                    mae=round(float(np.mean(np.abs(p - clean))), 4))
            if cname == "G0.15+I0.05":
                panels[name] = dict(clean=clean[:5], noisy=Yn[:5],
                                    ours=preds["NARGU (ours)"][:5],
                                    shape=ds["shape"])
                # noise-estimate accuracy on this condition
                with torch.no_grad():
                    _, sig_hat = models["NARGU (ours)"](Y, return_sigma=True)
                dres["sigma_hat_mixed"] = dict(
                    true=sigma, mean=float(sig_hat.mean()),
                    std=float(sig_hat.std()))
            print(f"   {cname}: " + " ".join(
                f"{m}={dres['methods'][m][cname]['nmse_db']:.2f}"
                for m in ("Noisy", "Tikhonov", "Graph TV", "MLP", "GCN",
                          "NARGU (ours)")), flush=True)

        # learned spectral gates of full model (for figure)
        m = models["NARGU (ours)"]
        with torch.no_grad():
            gates = torch.sigmoid(
                m.spec_a[:, None] - F.softplus(m.spec_b)[:, None] * m.lam[None, :]
            ).numpy()
        dres["spectral_gates"] = gates.tolist()
        dres["eigenvalues"] = lam.tolist()
        dres["learned"] = dict(
            alpha=m.log_alpha.exp().detach().tolist(),
            beta=m.log_beta.exp().detach().tolist(),
            gamma=m.log_gamma.exp().detach().tolist(),
            tau=m.log_tau.exp().detach().tolist(),
            sigma_scale=float(m.log_sigma_scale.exp().detach()))
        results["datasets"][name] = dres

    results["total_runtime_s"] = round(time.time() - t0, 1)
    with open(os.path.join(args.outdir, "results.json"), "w") as f:
        json.dump(results, f, indent=1)
    with open(os.path.join(args.outdir, "results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "method", "condition", "nmse_db", "mae"])
        for dn, d in results["datasets"].items():
            for mn, conds in d["methods"].items():
                for cn, v in conds.items():
                    w.writerow([dn, mn, cn, v["nmse_db"], v["mae"]])
    np.savez(os.path.join(args.outdir, "panels.npz"),
             **{f"{k}_{kk}": vv for k, v in panels.items()
                for kk, vv in v.items() if kk != "shape"})
    make_figures(results, panels, args.figdir)
    print(f"DONE total {results['total_runtime_s']}s", flush=True)


def make_figures(results, panels, figdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3})
    names = list(results["datasets"].keys())

    # training curves
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=False)
    for ax, dn in zip(axes, names):
        h = results["datasets"][dn]["history"]["NARGU (ours)"]
        ax.plot([e["epoch"] for e in h], [e["val_nmse_db"] for e in h], lw=2)
        ax.set_title(dn); ax.set_xlabel("epoch"); ax.set_ylabel("val NMSE (dB)")
    fig.tight_layout(); fig.savefig(f"{figdir}/fig_train_curves.png", dpi=200)
    plt.close(fig)

    # noise sweep (Gaussian conditions)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    for ax, dn in zip(axes, names):
        meth = results["datasets"][dn]["methods"]
        for m in ("Noisy", "Tikhonov", "Graph TV", "MLP", "GCN", "NARGU (ours)"):
            ys = [meth[m][c]["nmse_db"] for c in ("G0.10", "G0.20", "G0.30")]
            ax.plot([0.1, 0.2, 0.3], ys, marker="o", lw=2 if "ours" in m else 1.2,
                    label=m)
        ax.set_title(dn); ax.set_xlabel(r"Gaussian $\sigma$")
    axes[0].set_ylabel("test NMSE (dB)"); axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{figdir}/fig_noise_sweep.png", dpi=200)
    plt.close(fig)

    # ablation bars (mixed condition)
    abl = ["NARGU (ours)", "abl: no robust", "abl: no noise-cond",
           "abl: no spectral", "abl: no L2 term", "Unrolled-L2"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=False)
    for ax, dn in zip(axes, names):
        meth = results["datasets"][dn]["methods"]
        vals = [meth[m]["G0.15+I0.05"]["nmse_db"] for m in abl]
        ax.barh([a.replace("abl: ", "") for a in abl][::-1], vals[::-1],
                color=["tab:red"] + ["tab:gray"] * 5)
        ax.set_title(dn); ax.set_xlabel("NMSE (dB), G0.15+I0.05")
        for i, v in enumerate(vals[::-1]):
            ax.text(v, i, f" {v:.2f}", va="center", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{figdir}/fig_ablation.png", dpi=200)
    plt.close(fig)

    # learned spectral gates
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    for ax, dn in zip(axes, names):
        d = results["datasets"][dn]
        lam = np.array(d["eigenvalues"]); gates = np.array(d["spectral_gates"])
        for k in (0, len(gates) // 2, len(gates) - 1):
            ax.plot(lam, gates[k], lw=2, label=f"layer {k + 1}")
        ax.set_title(dn); ax.set_xlabel(r"graph frequency $\lambda$")
    axes[0].set_ylabel("spectral gate"); axes[0].legend(fontsize=9)
    fig.tight_layout(); fig.savefig(f"{figdir}/fig_spectral_gates.png", dpi=200)
    plt.close(fig)

    # result panels: 5 examples x (clean, noisy, ours) per dataset = 45 panels
    for dn in names:
        p = panels[dn]; shape = p["shape"]
        fig, axes = plt.subplots(5, 3, figsize=(7.5, 10))
        for r in range(5):
            for c, key in enumerate(("clean", "noisy", "ours")):
                ax = axes[r][c]
                v = p[key][r]
                if len(shape) == 2:
                    ax.imshow(v.reshape(shape), cmap="gray",
                              vmin=-0.1, vmax=1.1)
                    ax.set_xticks([]); ax.set_yticks([])
                else:
                    ax.plot(v, lw=1.2); ax.set_xticks([])
                if r == 0:
                    ax.set_title(["Clean", "Noisy (G0.15+I0.05)",
                                  "NARGU (ours)"][c], fontsize=12)
        fig.suptitle(f"{dn} test examples", fontsize=14)
        fig.tight_layout()
        fig.savefig(f"{figdir}/fig_panels_{dn.lower()}.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    main()
