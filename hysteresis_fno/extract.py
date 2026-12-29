"""CMG-GEM output (.sr3) to one .npz per realization, checked against its deck.

Put every .sr3 beside the deck that produced it:

    python -m hysteresis_fno.extract --root decks/CASE_M --out cubes

Each file holds sg, sw and sgdthy with shape (NI, NJ, NK, report step), and phi, perm, permk
and rtype with shape (NI, NJ, NK). EXTRACTION_REPORT.json lists three checks per realization:

    recovered_P_psi    initial pressure recovered from the porosity that the simulator reports
    perm_match_frac    share of cells whose permeability equals the deck
    max_sat_resid      largest deviation of sg + sw from one
"""
import argparse
import glob
import json
import os
import re

import h5py
import numpy as np

from .config import FAMILIES

CPOR, PRPOR = 4.0e-6, 3550.0        # rock compressibility (1/psi) and its reference pressure (psi)
TOL_PERM, TOL_SAT = 1e-3, 2e-3


def deck_array(text, key, n):
    """Values of `*KEY *CON x` or of a `*KEY *ALL` block, i fastest."""
    c = re.search(r"(?m)^\s*\*?%s\s+\*?CON\s+([-\d.eE+]+)" % key, text)
    if c:
        return np.full(n, float(c.group(1)))
    m = re.search(r"(?m)^\*?%s\s+\*ALL\s*\n" % key, text)
    if not m:
        return None
    rest = text[m.end():]
    stop = re.search(r"(?m)^[ \t]*(?:\*[A-Za-z]|[A-Za-z])", rest)
    out = []
    for line in (rest[:stop.start()] if stop else rest).split("\n"):
        if not line.lstrip().startswith("**"):
            for x in line.split():
                try:
                    out.append(float(x))
                except ValueError:
                    pass
    return np.array(out)


def read_sr3(path, names):
    """{name: (cells, report steps)}; a property the file does not hold is None."""
    out = {}
    with h5py.File(path, "r") as h:
        sp = h["/SpatialProperties"]
        steps = sorted(k for k in sp.keys() if k.isdigit())
        for name in names:
            cols = [np.asarray(sp[s][name][:], dtype=np.float32) if name in sp[s] else None for s in steps]
            ref = next((c for c in cols if c is not None), None)
            out[name] = None if ref is None else np.stack(
                [c if c is not None else np.full_like(ref, np.nan) for c in cols], axis=-1)
    return out


def process(sr3, deck, shape):
    n = int(np.prod(shape))
    text = open(deck, encoding="latin-1").read().replace("\r\n", "\n")
    phi, perm, permk, rtype = (deck_array(text, k, n) for k in ("POR", "PERMI", "PERMK", "RTYPE"))
    d = read_sr3(sr3, ["SG", "SW", "SGDTHY", "POROS", "PERMI"])
    if d["SG"] is None or d["SW"] is None:
        raise ValueError("no gas or water saturation in the file")
    if d["SG"].shape[0] != n:
        raise ValueError("the file has %d cells, the deck needs %d" % (d["SG"].shape[0], n))

    sg, sw, sgd = d["SG"], d["SW"], d["SGDTHY"]
    rep = {"report_steps": int(sg.shape[1]), "max_sat_resid": float(np.nanmax(np.abs(sw + sg - 1.0)))}
    if d["POROS"] is not None:
        ratio = np.nanmean(d["POROS"][:, 0]) / np.mean(phi)
        rep["recovered_P_psi"] = float((ratio - 1.0) / CPOR + PRPOR)
    if d["PERMI"] is not None:      # the file stores darcy, the deck millidarcy
        rel = np.abs(d["PERMI"][:, 0] * 1000.0 - perm) / np.maximum(np.abs(perm), 1e-9)
        rep["perm_match_frac"] = float((rel < TOL_PERM).mean())
    if sgd is not None:
        rep["trapped_le_gas"] = bool(np.nanmax(sgd - sg) < TOL_SAT)

    cube = lambda a: a.reshape(tuple(shape) + (-1,), order="F")
    out = dict(sw=cube(sw), sg=cube(sg), phi=phi.reshape(shape, order="F"), perm=perm.reshape(shape, order="F"))
    if sgd is not None:
        out["sgdthy"] = cube(sgd)
    if permk is not None:
        out["permk"] = permk.reshape(shape, order="F")
    if rtype is not None:
        out["rtype"] = rtype.reshape(shape, order="F").astype(np.int8)
    return out, rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="folder that holds M_RP, M_RPC and so on")
    ap.add_argument("--out", required=True)
    ap.add_argument("--families", nargs="*", choices=list(FAMILIES), default=list(FAMILIES))
    a = ap.parse_args()
    report = {}
    for fam in a.families:
        files = sorted(glob.glob(os.path.join(a.root, fam, "*.sr3")))
        if not files:
            continue
        os.makedirs(os.path.join(a.out, fam), exist_ok=True)
        report[fam] = {}
        for f in files:
            name = os.path.basename(f)[:-4]
            try:
                arrays, rep = process(f, f[:-4] + ".dat", FAMILIES[fam])
                np.savez_compressed(os.path.join(a.out, fam, name + ".npz"), **arrays)
            except (OSError, KeyError, ValueError) as e:
                rep = {"error": "%s: %s" % (type(e).__name__, e)}
            report[fam][name] = rep
        good = sum("error" not in r for r in report[fam].values())
        print("%-6s %d of %d extracted" % (fam, good, len(files)))
    if not report:
        raise SystemExit("no .sr3 files found under %s" % a.root)
    with open(os.path.join(a.out, "EXTRACTION_REPORT.json"), "w") as fh:
        json.dump(report, fh, indent=1)


if __name__ == "__main__":
    main()
