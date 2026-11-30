#!/usr/bin/env python3
"""Prepare the OOD benchmark models (Marmousi, Sigsbee) for the multiscale
inference diagnostics (lower2higher plot family).

Recipe follows the campaign notebook (marmousi01_read_view.ipynb, cells 5-6
and 19-20):
  1. bilinear resample of the raw benchmark to (672, 800) — the model size
     (nz_cut x nx_cut at encoder depth 5); the benchmarks are SMALLER, so
     this is an upscale, not a crop;
  2. divide by the campaign absmax (per-column uniform = 4162.7 m/s, fit on
     the 900 train true models — notebook cells 6/20);
  3. build the scale-version ladder with isotropic Gaussian smoothing.

The dataset's own suave/suave2/suave3 sigmas are undocumented (built in the
4th-semester project); they were CALIBRATED here (2026-11-29) by grid-
searching the sigma whose Gaussian best matches each dataset family on
training Examples (5 Examples, model files on the cluster dir):
  suave ~ 20, suave2 ~ 50, suave3 ~ 95   (relative MSE <= ~4%, isotropic;
  anisotropic (sz, sx) does not improve the fit).

Usage (inside the container):
  python scripts/prepare_ood_models.py --out /gemini/.../ood_models.npz
"""
import argparse
import os

import numpy as np
from scipy.ndimage import gaussian_filter

RAW = {
    "marmousi": "/tgdesenv/doutorado/5semestre.2024.2/estudo.orientado/projetos/Benchmarks_FWI_ML/Dados/Marmousi01/marm_true.npy",
    "sigsbee": "/tgdesenv/doutorado/5semestre.2024.2/estudo.orientado/projetos/Benchmarks_FWI_ML/Dados/Sigsbee01/sigsbee.npy",
}
SIZE = (672, 800)
ABSMAX = 4162.7
# Ladder do paper Deep-Tomography (Muller et al., GJI 232(2):975, 2023;
# arXiv:2204.10813, Seção 2.3): sigma=100 para o modelo inicial da primeira
# iteracao, sigma=50 para a segunda e sigma=20 para a terceira. Calibracao
# empirica contra os arquivos do dataset (2026-11-29) confirmou suave~20 e
# suave2~50; suave3 calibrou ~95 porque o paper preserva a water layer sem
# suavizar, enquanto gaussian_filter puro suaviza a agua tambem.
SIGMAS = {"suave": 20.0, "suave2": 50.0, "suave3": 100.0}  # paper, Secao 2.3


def resample(m, size=SIZE):
    """Bilinear upscale to (672, 800), matching notebook cells 5/19."""
    import torch
    t = torch.from_numpy(m[None, None].astype(np.float32))
    return torch.nn.functional.interpolate(
        t, size=size, mode="bilinear", align_corners=False)[0, 0].numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output .npz path")
    ap.add_argument("--absmax", type=float, default=ABSMAX)
    args = ap.parse_args()

    out = {}
    for name, path in RAW.items():
        assert os.path.exists(path), f"raw benchmark not found: {path}"
        raw = np.load(path).astype(np.float32)
        up = resample(raw) / args.absmax
        out[f"{name}__true"] = up.astype(np.float32)
        for version, sigma in SIGMAS.items():
            out[f"{name}__{version}"] = gaussian_filter(up, sigma).astype(np.float32)
        print(f"{name}: raw {raw.shape} -> {up.shape}, normalized range "
              f"[{up.min():.3f}, {up.max():.3f}] (x/absmax={args.absmax})")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **out)
    print(f"saved {len(out)} arrays -> {args.out}")


if __name__ == "__main__":
    main()
