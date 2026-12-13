# NARGU: Noise-Adaptive Robust Graph Unrolling for Graph Signal Denoising

Unrolled proximal-gradient network for graph signal denoising with a robust
Huber data term, MAD-based noise-level estimation, noise-conditioned
thresholds, and learned spectral shrinkage in the graph Fourier basis.
Each layer corresponds one-to-one to Algorithm 1 in the paper.

## Datasets (public, downloaded on first run)
- UCI Optical Digits (8x8 grid graph, 1797 signals) via scikit-learn
- AT&T Olivetti Faces (16x16 grid graph after 4x4 block averaging, 400 signals)
- UCI HAR `total_acc_x` inertial signals (path graph, 3000-signal subset)

## Run
```bash
pip install -r requirements.txt
OMP_NUM_THREADS=1 python train.py --epochs 50 --figdir figs
python eval.py --dataset Digits --sigma 0.2 --impulse 0.05
```
`train.py` trains NARGU, MLP/GCN/unrolled-L2 baselines and all ablations,
tunes classical baselines (Tikhonov, low-pass, Wiener, graph TV) on the
validation split, and writes `results.json`, `results.csv`, checkpoints and
figures. CPU only, seed 0.

## License
MIT (see LICENSE).
