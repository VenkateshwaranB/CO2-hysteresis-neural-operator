"""Porosity, permeability and rock type of Cases D, M and T, drawn from their random seeds.

The decks hold these fields. This script draws the 90 realizations again on the 25 x 25 x 5 grid:

    python -m hysteresis_fno.property_fields --out fields.npz
    python -m hysteresis_fno.property_fields --check decks/CASE_M/M_RP

Realizations 0-29 are P10, 30-59 are P50 and 60-89 are P90. Case T repeats the fields of Case M on
44 x 44 x 5 cells by nearest neighbor. The parameters of realization i continue the random stream
that realization i-1 leaves behind, so the order matters. The original run looped over the
ensemble twice, and ensemble() does the same.
"""
import argparse
import glob
import os
import re

import numpy as np
from scipy.ndimage import gaussian_filter

NX, NY, NZ = 25, 25, 5
PORO_MIN, PORO_MAX = 0.001, 0.25
PERM_MIN, PERM_MAX = 0.0, 1000.0                    # mD
TORTUOSITY = 2.5
# scenario: mean porosity, its half range, porosity sd, its half range, grain diameter (m)
SCENARIO = {"P10": (0.11, 0.01, 0.030, 0.005, 80e-6),
            "P50": (0.14, 0.01, 0.035, 0.005, 95e-6),
            "P90": (0.145, 0.01, 0.035, 0.005, 97e-6)}
GRAIN_HALF_RANGE = 10e-6


def correlated_field(mean, std, length, seed):
    """Gaussian random field; the kernel sd is one third of the correlation length (cells)."""
    np.random.seed(seed)
    f = gaussian_filter(np.random.randn(NX, NY, NZ), sigma=[c / 3 for c in length], mode="wrap")
    return (f - f.mean()) / f.std() * std + mean


def parameters(i, n=90):
    name = ("P10", "P50", "P90")[min(i // (n // 3), 2)]
    m, dm, s, ds, d = SCENARIO[name]
    u = np.random.uniform
    return dict(scenario=name, mean=m + u(-dm, dm), std=s + u(-ds, ds),
                grain=d + u(-GRAIN_HALF_RANGE, GRAIN_HALF_RANGE),
                length=(u(3, 8), u(3, 8), u(0.5, 2)), seed=i * 1000)


def kozeny_carman(phi, d):
    """Permeability in mD (Eq. 1 of the paper)."""
    phi = np.clip(phi, 0.001, 0.999)
    k = phi ** 3 / (1 - phi) ** 2 * d ** 2 / (180 * TORTUOSITY) / 9.869233e-16
    return np.clip(k, PERM_MIN, PERM_MAX)


def realization(i, n=90):
    p = parameters(i, n)
    phi = np.clip(correlated_field(p["mean"], p["std"], p["length"], p["seed"]), PORO_MIN, PORO_MAX)
    if np.random.rand() > 0.5:                      # thin low-porosity barrier
        k = np.random.randint(0, NZ)
        phi[:, :, k] *= np.random.uniform(0.6, 0.85)
    for _ in range(np.random.randint(1, 4)):        # meandering channels, upper three layers
        y0, width, gain = np.random.randint(0, NY), np.random.randint(2, 5), np.random.uniform(1.1, 1.3)
        for x in range(NX):
            yc = np.clip(int(y0 + 5 * np.sin(2 * np.pi * x / 15)), 0, NY - 1)
            for y in range(yc - width, yc + width + 1):
                if 0 <= y < NY:
                    phi[x, y, :3] = np.minimum(PORO_MAX, phi[x, y, :3] * gain)
    noise = np.clip(correlated_field(1.0, 0.15, (2, 2, 1), p["seed"] + 1), 0.7, 1.5)
    return phi, np.clip(kozeny_carman(phi, p["grain"]) * noise, PERM_MIN, PERM_MAX), p


def rock_type(phi, perm):
    """RT1 (channel sand) to RT5 (shale): cuts at 200, 100, 30 and 5 mD; phi < 0.06 is RT5."""
    rt = 5 - ((perm >= 5).astype(int) + (perm >= 30) + (perm >= 100) + (perm > 200))
    return np.where(phi < 0.06, 5, rt)


def ensemble(n=90):
    for _ in range(2):
        out = [realization(i, n) for i in range(n)]
    return out


def deck_array(text, key):
    """Values of a `*KEY *ALL` block, i fastest."""
    body = re.search(r"^\*?%s\s+\*?ALL\b[^\n]*\n(.*?)(?=^\s*[*A-Za-z])" % key, text, re.S | re.M).group(1)
    out = []
    for w in re.sub(r"\*\*[^\n]*", "", body).split():
        n, _, v = w.rpartition("*")
        out += [float(v)] * int(n or 1)
    return np.array(out).reshape((NX, NY, NZ), order="F")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="write phi, perm and the parameters to this .npz")
    ap.add_argument("--check", help="folder of decks to compare with, for example 01_decks/CASE_M/M_RP")
    a = ap.parse_args()
    F = ensemble()
    if a.out:
        np.savez_compressed(a.out, phi=np.stack([f[0] for f in F]), perm=np.stack([f[1] for f in F]),
                            rock_type=np.stack([rock_type(f[0], f[1]) for f in F]).astype(np.int8),
                            correlation_length=np.array([f[2]["length"] for f in F]),
                            grain_diameter=np.array([f[2]["grain"] for f in F]),
                            scenario=np.array([f[2]["scenario"] for f in F]))
    if a.check:
        ok = cells = same = 0
        for f, deck in zip(F, sorted(glob.glob(os.path.join(a.check, "*.dat")))):
            t = open(deck, errors="ignore").read()
            ok += (np.allclose(f[0], deck_array(t, "POR"), atol=2e-5)
                   and np.allclose(f[1], deck_array(t, "PERMI"), rtol=2e-3, atol=2e-3))
            if re.search(r"^\*?RTYPE\s+\*?ALL", t, re.M):
                cells += f[0].size
                same += int((rock_type(f[0], f[1]) == deck_array(t, "RTYPE")).sum())
        print("%d of %d realizations match the decks in porosity and permeability" % (ok, len(F)))
        if cells:
            print("rock type: %d of %d cells match" % (same, cells))
