"""Build the synthetic CMG-GEM decks (fine, field, multi tiers).

Porosity is a correlated Gaussian field with channel/barrier overprints;
permeability follows from Kozeny-Carman. Rock-fluid tables (Corey rel-perm +
Brooks-Corey capillary pressure) come from ``hysteresis_fno.physics`` so the package
and the decks share one implementation. The two base decks in
``templates/`` supply the grid/EOS/schedule scaffolding; only the property
arrays and the rock-fluid section are rewritten.

Run ``python generate_decks.py`` (or ``--out DIR``); decks land under
``<out>/SYNTHETIC/<tier>/<RELPERM|RELPERM_PC>/``.
"""
import os
import re
import sys

import numpy as np
from scipy.ndimage import gaussian_filter

# use the package's rock-fluid physics as the single source of truth
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from hysteresis_fno import physics

# ============================================================================
# constants
# ============================================================================
HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_3D = os.path.join(HERE, "templates", "base_3d.dat")
TEMPLATE_FINE = os.path.join(HERE, "templates", "base_fine.dat")
OUT_DIR = os.environ.get("CO2FNO_DECKS", os.path.join(HERE, "decks"))

NX, NY, NZ = 25, 25, 5                    # 3-D tiers, 293.3 ft x 293.3 ft x 50 ft
FNX, FNY, FNZ = 50, 1, 200                # FINE tier, 183.3 ft x 183.3 ft x 1 ft
N_3D, N_FINE = 90, 50                     # realizations
FINE_TIER_N = {"P10": 15, "P50": 15, "P90": 20}
SEED_BASE_3D, SEED_BASE_FINE = 17, 90017  # rng seed = BASE + realization index

# --- translation-invariance (discretisation-transfer) grid -----------------
# The same 3-D geologies refined from 25x25x5 to 44x44x5 (9,680 cells < the
# 10,000 academic-licence limit), preserving the 2,235 m areal extent, so a
# model trained at 25x25 can be evaluated at 44x44 (paper Section 3.6).
TRANS_NX, TRANS_NY, TRANS_NZ = 44, 44, 5
TRANS_DIJ_FT = 25 * 293.3 / 44            # ~166.65 ft = 50.8 m per cell

# --- Kozeny-Carman ---------------------------------------------------------
KC_TORTUOSITY = 2.5
KC_CONSTANT = 180.0
MD_PER_M2 = 1.0 / 9.869233e-16
PORO_CLIP = (0.001, 0.25)
PERM_CLIP_MD = (0.0, 1000.0)

# --- quality tiers (shared by ALL tiers; boxes sampled uniformly) -----------
# Reservoir-quality tiers: mean_poro box, std_poro box, grain-diameter box (um).
#
# TIERS_V1 is the original ensemble, kept so the published decks stay
# reproducible. Its mid and high tiers overlap by 75 % in mean porosity
# (0.130-0.150 against 0.135-0.155), so the "P10/P50/P90" labelling implies far
# more ensemble spread than the decks actually contain, and the mid/high
# realizations are close to interchangeable.
TIERS_V1 = {
    "P10": dict(mean_poro=(0.100, 0.120), std_poro=(0.025, 0.035), grain_um=(70.0, 90.0)),
    "P50": dict(mean_poro=(0.130, 0.150), std_poro=(0.030, 0.040), grain_um=(85.0, 105.0)),
    "P90": dict(mean_poro=(0.135, 0.155), std_poro=(0.030, 0.040), grain_um=(87.0, 107.0)),
}

# TIERS_V2 separates the three tiers so they describe genuinely different
# reservoir quality: the boxes no longer overlap, and the grain-size ladder
# widens the permeability contrast that Kozeny-Carman produces from them. Use
# this for any new ensemble; it is what makes a low/mid/high comparison mean
# something. (These are still three parameter presets, not percentiles of a
# distribution - name them low/mid/high in text, not P10/P50/P90.)
TIERS_V2 = {
    "P10": dict(mean_poro=(0.075, 0.105), std_poro=(0.022, 0.032), grain_um=(55.0, 78.0)),
    "P50": dict(mean_poro=(0.125, 0.155), std_poro=(0.030, 0.040), grain_um=(85.0, 108.0)),
    "P90": dict(mean_poro=(0.175, 0.205), std_poro=(0.035, 0.048), grain_um=(115.0, 140.0)),
}

TIERS = {   # active tier set; switch with --tiers v2
    "P10": dict(mean_poro=(0.100, 0.120), std_poro=(0.025, 0.035), grain_um=(70.0, 90.0)),
    "P50": dict(mean_poro=(0.130, 0.150), std_poro=(0.030, 0.040), grain_um=(85.0, 105.0)),
    "P90": dict(mean_poro=(0.135, 0.155), std_poro=(0.030, 0.040), grain_um=(87.0, 107.0)),
}
CORR_XY_CELLS = (3.0, 8.0)                # areal correlation-length box
CORR_Z_CELLS = (0.5, 2.0)                 # vertical correlation-length box

# --- discrete geological features (capillary-heterogeneity structure) -------
BARRIER_PROB = 0.5                        # one low-poro baffle layer
BARRIER_MULT = (0.60, 0.85)
N_CHANNELS = (1, 3)                       # inclusive count of fluvial channels
CHANNEL_MULT = (1.10, 1.30)
CHANNEL_HALFWIDTH = (2, 4)                # cells, inclusive
CHANNEL_SINE_AMP, CHANNEL_SINE_LEN = 5.0, 15.0
CHANNEL_LAYERS = 3                        # upper layers carrying channels

# --- sub-REV permeability noise (kept: bounded, correlated, documented) -----
PERM_NOISE_STD = 0.15
PERM_NOISE_CLIP = (0.7, 1.5)
PERM_NOISE_CORR = (2.0, 2.0, 1.0)

# --- rock types: classification boxes + saturation-function ladder ----------
# lam = Brooks-Corey pore-size-distribution index (sorting): high in the clean
# channel sand, low in the poorly sorted shale. SEW_FLOOR caps the drainage Pc
# divergence at irreducible water so the deck table stays finite.
MULTI_RT = {
    1: dict(Swi=0.16, Krg=0.86, ng=2.0, nw=3.0, Pe=1.160, Sgc=0.005, HYS=0.12,
            lam=2.5, desc="Channel Sand"),
    2: dict(Swi=0.22, Krg=0.80, ng=2.2, nw=3.5, Pe=1.870, Sgc=0.005, HYS=0.18,
            lam=2.2, desc="Clean Sand"),
    3: dict(Swi=0.30, Krg=0.72, ng=2.5, nw=4.0, Pe=2.942, Sgc=0.008, HYS=0.25,
            lam=1.8, desc="Silty Sand"),
    4: dict(Swi=0.42, Krg=0.58, ng=3.0, nw=4.5, Pe=4.447, Sgc=0.012, HYS=0.32,
            lam=1.5, desc="Silt"),
    5: dict(Swi=0.55, Krg=0.45, ng=3.5, nw=5.0, Pe=6.202, Sgc=0.020, HYS=0.38,
            lam=1.2, desc="Shale baffle"),
}
FIELD_RT = {1: dict(Swi=0.16, Krg=0.858, ng=2.0, nw=3.5, Pe=1.798, Sgc=0.005,
                    HYS=0.30, lam=2.0, desc="single clastic")}
N_TABLE_NODES = 20
SEW_FLOOR = 0.02          # min normalized water sat -> drainage Pc cap = Pe*floor^(-1/lam)
PC_IMB_RATIO = 0.4        # imbibition entry pressure as a fraction of drainage Pe

# --- Leverett-J ladder provenance (checked at build time) --------------------
SIGMA_MN_M = 30.0                          # CO2-brine IFT, cos(theta) ~ 1
PSI_PER_KPA = 0.145038
PE_RT1_KPA = 8.0
RT_ANCHORS = {1: (0.175, 300.0), 2: (0.144, 95.0), 3: (0.1125, 30.0),
              4: (0.0814, 9.5), 5: (0.050, 3.0)}    # (phi, k mD)
FIELD_ANCHOR = (0.14, 100.0)

# --- initialization / stress (values live in the template; asserted here) ---
REFPRES_PSI, SH_PSI, SV_PSI = 3375.0, 5285.0, 7550.0
BHP_MAX_PSI = 4756.0                       # 0.90 * Sh
assert REFPRES_PSI < BHP_MAX_PSI < SH_PSI < SV_PSI, "stress ordering violated"

CASEIDS = {  # <= 8 characters (CMG limit)
    ("FINE", "RP", "P10"): "F10RP", ("FINE", "RP", "P50"): "F50RP",
    ("FINE", "RP", "P90"): "F90RP",
    ("FIELD", "RP", "P10"): "D10RP", ("FIELD", "RP", "P50"): "D50RP",
    ("FIELD", "RP", "P90"): "D90RP",
    ("FIELD", "RPC", "P10"): "D10RPC", ("FIELD", "RPC", "P50"): "D50RPC",
    ("FIELD", "RPC", "P90"): "D90RPC",
    ("MULTI", "RP", "P10"): "M10RP", ("MULTI", "RP", "P50"): "M50RP",
    ("MULTI", "RP", "P90"): "M90RP",
    ("MULTI", "RPC", "P10"): "M10RPC", ("MULTI", "RPC", "P50"): "M50RPC",
    ("MULTI", "RPC", "P90"): "M90RPC",
}

# ============================================================================
# physics
# ============================================================================
def kozeny_carman(phi, grain_m):
    """k[mD] = phi^3/(1-phi)^2 * d^2/(180*tau) / 9.869233e-16, clipped."""
    p = np.clip(np.asarray(phi, dtype=float), *PORO_CLIP)
    k_m2 = (p**3 / (1.0 - p)**2) * (grain_m**2 / (KC_CONSTANT * KC_TORTUOSITY))
    return np.clip(k_m2 * MD_PER_M2, *PERM_CLIP_MD)


def correlated_field(rng, nx, ny, nz, mean, std, corr):
    """Gaussian-filtered white noise (sigma = L/3, periodic), rescaled."""
    white = rng.standard_normal((nx, ny, nz))
    f = gaussian_filter(white, sigma=[c / 3.0 for c in corr], mode="wrap")
    f = (f - f.mean()) / f.std()
    return f * std + mean


def tier_of(r, n=None):
    """Quality tier of realization index r, splitting the ensemble in three.

    `n` defaults to the *current* value of N_3D rather than binding it as a
    default argument: a default is evaluated once at definition time, so binding
    it would make --n-3d silently ineffective for tier assignment while the deck
    loop honoured it, splitting the ensemble at the wrong boundaries.
    """
    n = N_3D if n is None else n
    g = n // 3
    return "P10" if r < g else ("P50" if r < 2 * g else "P90")


def sample_params(rng, tier):
    box = TIERS[tier]
    return dict(
        tier=tier,
        mean_poro=rng.uniform(*box["mean_poro"]),
        std_poro=rng.uniform(*box["std_poro"]),
        grain_um=rng.uniform(*box["grain_um"]),
        corr=(rng.uniform(*CORR_XY_CELLS), rng.uniform(*CORR_XY_CELLS),
              rng.uniform(*CORR_Z_CELLS)),
    )


def build_field_realization(r):
    """One 3-D geology: phi (with features), k = KC(phi)*noise, rock types."""
    rng = np.random.default_rng(SEED_BASE_3D + r)
    p = sample_params(rng, tier_of(r))
    phi = correlated_field(rng, NX, NY, NZ, p["mean_poro"], p["std_poro"], p["corr"])
    phi = np.clip(phi, *PORO_CLIP)
    # discrete features (porosity edits BEFORE Kozeny-Carman -> coupling holds)
    p["barrier"] = bool(rng.random() < BARRIER_PROB)
    if p["barrier"]:
        p["barrier_layer"] = int(rng.integers(0, NZ))
        p["barrier_mult"] = float(rng.uniform(*BARRIER_MULT))
        phi[:, :, p["barrier_layer"]] *= p["barrier_mult"]
    p["n_channels"] = int(rng.integers(N_CHANNELS[0], N_CHANNELS[1] + 1))
    for _ in range(p["n_channels"]):
        y0 = int(rng.integers(0, NY))
        w = int(rng.integers(CHANNEL_HALFWIDTH[0], CHANNEL_HALFWIDTH[1] + 1))
        mult = float(rng.uniform(*CHANNEL_MULT))
        for x in range(NX):
            yc = int(np.clip(y0 + CHANNEL_SINE_AMP
                             * np.sin(2 * np.pi * x / CHANNEL_SINE_LEN),
                             0, NY - 1))
            lo, hi = max(0, yc - w), min(NY, yc + w + 1)
            layers = min(CHANNEL_LAYERS, NZ)
            phi[x, lo:hi, :layers] = np.minimum(
                PORO_CLIP[1], phi[x, lo:hi, :layers] * mult)
    k = kozeny_carman(phi, p["grain_um"] * 1e-6)
    noise = correlated_field(rng, NX, NY, NZ, 1.0, PERM_NOISE_STD, PERM_NOISE_CORR)
    k = np.clip(k * np.clip(noise, *PERM_NOISE_CLIP), *PERM_CLIP_MD)
    rt = classify_rock_types(phi, k).reshape(NX, NY, NZ)
    p["seed"] = SEED_BASE_3D + r
    return phi, k, rt, p


def classify_rock_types(phi, k):
    """Joint phi-k boxes, permeability-only fallback (deterministic)."""
    p = np.asarray(phi).ravel()
    q = np.asarray(k).ravel()
    rt = np.zeros(p.size, dtype=int)
    rt[(p > 0.15) & (q > 200)] = 1
    rt[(p >= 0.12) & (p <= 0.15) & (q >= 100) & (q <= 200)] = 2
    rt[(p >= 0.09) & (p < 0.12) & (q >= 30) & (q < 100)] = 3
    rt[(p >= 0.06) & (p < 0.09) & (q >= 5) & (q < 30)] = 4
    rt[(p < 0.06) | (q < 5)] = 5
    u = rt == 0
    rt[u & (q > 200)] = 1
    rt[u & (q >= 100) & (q <= 200)] = 2
    rt[u & (q >= 30) & (q < 100)] = 3
    rt[u & (q >= 5) & (q < 30)] = 4
    rt[u & (q < 5)] = 5
    return rt


def leverett_ladder_check():
    """Assert the locked Pe values follow from the (phi,k) anchors."""
    ref = RT_ANCHORS[1][0] / RT_ANCHORS[1][1]
    for i, (p, k) in RT_ANCHORS.items():
        pe = PE_RT1_KPA * np.sqrt((p / k) / ref) * PSI_PER_KPA
        assert abs(pe - MULTI_RT[i]["Pe"]) < 7e-3, f"RT{i} ladder drift {pe}"
    pe_f = (PE_RT1_KPA * np.sqrt((FIELD_ANCHOR[0] / FIELD_ANCHOR[1]) / ref)
            * PSI_PER_KPA)
    assert abs(pe_f - FIELD_RT[1]["Pe"]) < 2e-3, "FIELD ladder drift"
    for rt in MULTI_RT.values():
        assert rt["HYS"] < 1.0 - rt["Swi"], "HYSKRG >= Sg_max (GEM SGRMAX rule)"


# ============================================================================
# saturation-function tables
# ============================================================================
def _pc_cap(pe, lam):
    """Deck cap on the divergent drainage Pc, at the SEW_FLOOR water saturation."""
    return pe * SEW_FLOOR ** (-1.0 / lam)


def _pc_drainage(sw, pe, swi, lam):
    """Brooks-Corey drainage Pc (hysteresis_fno.physics), deck-capped near Swi."""
    return float(physics.brooks_corey_pc(sw, pe, swi, lam, pc_max=_pc_cap(pe, lam)))


def _pc_imbibition(sw, pe, swi, sgr, lam):
    """Bounding imbibition Pc (hysteresis_fno.physics): below drainage, 0 at Sw=1-Sgr."""
    return float(physics.brooks_corey_pc_imbibition(
        sw, pe, swi, sgr, lam, pe_ratio=PC_IMB_RATIO, pc_max=_pc_cap(pe, lam)))


def rockfluid_block(rt_dict, with_pc):
    """*ROCKFLUID section: Corey rel-perm + Brooks-Corey capillary pressure.

    Drainage Pc = Pe * Se_w^(-1/lam) with Se_w = (Sw-Swi)/(1-Swi): equals the
    entry pressure Pe at Sw=1 and rises (capped near Swi), which the previous
    Pe*Se^0.5 form did NOT — it gave zero entry pressure and capped at Pe.
    Imbibition branch lies below drainage and returns to zero at the trapped
    endpoint (1-Sgr) for the GEM capillary scanning interpolation.
    """
    lines = [
        "*ROCKFLUID\n",
        "** Corey rel-perm + Brooks-Corey capillary pressure (Leverett-scaled "
        "Pe, sigma=30 mN/m, psi).\n",
        "** Drainage Pc = Pe*Se_w^(-1/lam): Pc(Sw=1)=Pe (entry), rises toward "
        "Swi (capped at Se_w=%.2f).\n" % SEW_FLOOR,
        "** Imbibition Pc = %.2f*Pe*Se_w^(-1/lam), -> 0 at Sw=1-Sgr "
        "(below drainage; finite for scanning).\n" % PC_IMB_RATIO,
        "** Swi rises as rock tightens; HYSKRG (Land SGRMAX) rises with "
        "tightness, < Sg_max.\n\n",
    ]
    for i, p in rt_dict.items():
        swi, sgc, krge = p["Swi"], p["Sgc"], p["Krg"]
        lam, sgr = p.get("lam", 2.0), p["HYS"]
        sgmax = round(1.0 - swi, 4)
        lines += [
            "**" + "=" * 70 + "\n",
            f"** RT{i} {p['desc']}: Swi={swi} Sg_max={sgmax} "
            f"HYSKRG={p['HYS']} Pe={p['Pe']:.3f}psi lam={lam}\n",
            "**" + "=" * 70 + "\n",
            f"*RPT {i}\n*HYSKRG {p['HYS']}\n\n*SGT\n",
            "** Sg        krg       krog     "
            + ("Pcog(psi)  Pcogi(psi)\n" if with_pc else "Pcog(psi)\n"),
        ]
        for sg in np.linspace(sgc, sgmax, N_TABLE_NODES):
            se = (sg - sgc) / (sgmax - sgc)
            krg = min(krge, krge * se**p["ng"])
            if with_pc:
                sw = 1.0 - sg
                pcd = _pc_drainage(sw, p["Pe"], swi, lam)
                pci = _pc_imbibition(sw, p["Pe"], swi, sgr, lam)
                lines.append(f"    {sg:6.4f}   {krg:7.5f}   0.0    "
                             f"{pcd:8.4f}    {pci:8.4f}\n")
            else:
                lines.append(f"    {sg:6.4f}   {krg:7.5f}   0.0    0.0\n")
        lines += ["\n*SWT\n",
                  "** Sw        krw       krow     "
                  + ("Pcow(psi)  Pcowi(psi)\n" if with_pc else "Pcow(psi)\n")]
        for sw in np.linspace(swi, 1.0, N_TABLE_NODES):
            sew = (sw - swi) / (1.0 - swi)
            krw = min(1.0, sew**p["nw"])
            if with_pc:
                pcd = _pc_drainage(sw, p["Pe"], swi, lam)
                pci = _pc_imbibition(sw, p["Pe"], swi, sgr, lam)
                lines.append(f"    {sw:6.4f}   {krw:7.5f}   0.0    "
                             f"{pcd:8.4f}    {pci:8.4f}\n")
            else:
                lines.append(f"    {sw:6.4f}   {krw:7.5f}   0.0    0.0\n")
        lines.append("\n")
    return "".join(lines)


# ============================================================================
# deck assembly
# ============================================================================
def fmt_vals(vals, fmt="{:9.6f}", per_line=8):
    v = list(vals)
    return "\n".join(" " + " ".join(fmt.format(x) for x in v[i:i + per_line])
                     for i in range(0, len(v), per_line)) + "\n"


def strip_perf_artifact(text):
    """Remove the invalid FLOW-FROM/FLOW-TO 'SURFACE' PERF tokens (F5)."""
    return re.sub(r"\s+FLOW-(?:FROM|TO)\s+'SURFACE'", "", text)


def deck_header(family, variant, r, tier, p, rt_counts=None, extra=()):
    n_cells = FNX * FNY * FNZ if family == "FINE" else NX * NY * NZ
    L = ["**" + "=" * 74 + "**\n",
         f"** CLEAN_SIMULATION_CASES_V1  {family} {variant}  "
         f"REALIZATION {r:03d}  TIER {tier}\n",
         "** Physics: correlated poro + channels/baffles -> Kozeny-Carman perm\n",
         f"**   k = phi^3/(1-phi)^2 * d^2/({KC_CONSTANT:.0f}*{KC_TORTUOSITY}),"
         f"  d = {p['grain_um']:.4f} um (effective)\n",
         f"** Grid: {FNX if family == 'FINE' else NX}x"
         f"{FNY if family == 'FINE' else NY}x"
         f"{FNZ if family == 'FINE' else NZ} = {n_cells} cells\n",
         f"** Seed: {p['seed']} (numpy default_rng; fully reproducible)\n"]
    if "mean_poro" in p:
        L.append(f"** Sampled: mean_poro={p['mean_poro']:.4f}  "
                 f"std_poro={p.get('std_poro', 0):.4f}  "
                 f"corr={tuple(round(c, 2) for c in p['corr'])} cells\n")
    if p.get("barrier"):
        L.append(f"** Baffle layer {p['barrier_layer'] + 1} x "
                 f"{p['barrier_mult']:.2f};  channels: {p['n_channels']}\n")
    if rt_counts is not None:
        L.append("** Rock types (cells): "
                 + "  ".join(f"RT{i}={int(rt_counts.get(i, 0))}"
                             for i in range(1, 6)) + "\n")
    for e in extra:
        L.append(f"** {e}\n")
    L += [f"** Init: hydrostatic REFPRES {REFPRES_PSI:.0f} psi < BHPmax "
          f"{BHP_MAX_PSI:.0f} (0.90*Sh {SH_PSI:.0f}) < Sv {SV_PSI:.0f} psi\n",
          "**" + "=" * 74 + "**\n"]
    return "".join(L)


def load_3d_segments():
    t = strip_perf_artifact(open(TEMPLATE_3D).read())
    a0 = t.index("*RESULTS *SIMULATOR *GEM")
    m_por = re.search(r"\*POR\s+\*ALL\s*\n", t)
    m_permj = re.search(r"^PERMJ\s+EQUALSI", t, re.M)
    m_rf = re.search(r"\*{2}-+\s*ROCK FLUID\s*-+\n", t)
    m_init = re.search(r"\*{2}-+\s* INITIAL CONDITION|\*{2}-+\s*INITIAL CONDITION", t)
    seg_a = t[a0:m_por.end()]                       # RESULTS .. '*POR *ALL\n'
    seg_b = t[m_permj.start():m_rf.end()]           # PERMJ .. rockfluid banner
    seg_c = t[m_init.start():]                      # INITIAL .. STOP (+trailer)
    return seg_a, seg_b, seg_c


def build_3d_deck(segs, family, variant, r, tier, phi, k, rt, p):
    seg_a, seg_b, seg_c = segs
    caseid = CASEIDS[(family, variant, tier)]
    title2 = f"V1 {family} R{r:03d} {tier} KC-coupled ensemble"
    seg_a = re.sub(r"\*TITLE2\s+'[^']*'", f"*TITLE2 '{title2}'", seg_a)
    seg_a = re.sub(r"\*CASEID\s+'[^']*'", f"*CASEID '{caseid}'", seg_a)
    with_pc = variant == "RPC"
    if family == "MULTI":
        rf = rockfluid_block(MULTI_RT, with_pc)
        counts = {i: int((rt.ravel() == i).sum()) for i in range(1, 6)}
        rtype = ("**---------------------------- ROCK TYPE ASSIGNMENT "
                 "--------------------\n"
                 "** Deterministic joint phi-k classification "
                 "(Kozeny-Carman coupled)\n\n*RTYPE *ALL\n"
                 + fmt_vals(rt.flatten(order="F"), fmt="{:4d}") + "\n")
        hdr = deck_header(family, variant, r, tier, p, counts)
    else:
        rf = rockfluid_block(FIELD_RT, with_pc)
        rtype = ""
        hdr = deck_header(family, variant, r, tier, p,
                          extra=("Single rock type (RPT 1, HYSKRG 0.30); "
                                 "same geology as MULTI R%03d" % r,))
    # CMG *ALL natural order: I fastest, then J, then K  ==  flatten(order='F')
    deck = (hdr + seg_a + fmt_vals(phi.flatten(order="F"))
            + "*PERMI *ALL\n" + fmt_vals(k.flatten(order="F"))
            + seg_b + rf + rtype + seg_c)
    return deck


def read_deck_geology(path):
    """Read the exact POR / PERMI / RTYPE *ALL arrays from an existing deck.

    Returns (phi, k, rt) as (NX, NY, NZ) arrays in CMG natural order, or rt=None
    when the deck has no rock-type field. Used to reproduce the original
    porosity and permeability fields byte-for-byte in the injection-only decks.
    """
    t = open(path, errors="replace").read()

    def rd(key):
        m = re.search(rf"\*{key}\s+\*ALL\s*\n", t)
        if not m:
            return None
        vals = []
        for ln in t[m.end():].splitlines():
            s = ln.strip()
            if not s or s.startswith("**"):
                continue
            if re.match(r"[A-Za-z*]", s):
                break
            vals.extend(float(v) for v in
                        re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s))
        return np.asarray(vals, np.float32)

    n = NX * NY * NZ
    por, permi, rtf = rd("POR"), rd("PERMI"), rd("RTYPE")
    if por is None or por.size != n or permi is None or permi.size != n:
        raise ValueError(f"{path}: missing/short POR or PERMI *ALL array")
    phi = por.reshape(NX, NY, NZ, order="F")
    k = permi.reshape(NX, NY, NZ, order="F")
    rt = (rtf.astype(int).reshape(NX, NY, NZ, order="F")
          if rtf is not None and rtf.size == n else None)
    return phi, k, rt


def build_from_decks(from_dir, family, out_root, variants=("RP", "RPC")):
    """Emit injection-only decks that reuse the original decks' geology exactly.

    For each source deck in ``from_dir`` the porosity and permeability arrays are
    read verbatim and written into the injection-only template; only the well
    schedule and rock-fluid section change. FIELD keeps a single rock type; MULTI
    reuses the source RTYPE (or the deterministic phi-k classification if absent).
    """
    import glob
    out_map = {("FIELD", "RP"): "SYNTHETIC/FIELD_25x25x5/RELPERM",
               ("FIELD", "RPC"): "SYNTHETIC/FIELD_25x25x5/RELPERM_PC",
               ("MULTI", "RP"): "SYNTHETIC/MULTI_25x25x5/RELPERM",
               ("MULTI", "RPC"): "SYNTHETIC/MULTI_25x25x5/RELPERM_PC"}
    segs = load_3d_segments()
    olds = sorted(glob.glob(os.path.join(from_dir, "*.dat")))
    if not olds:
        raise FileNotFoundError(f"no .dat files in {from_dir}")
    for r, old in enumerate(olds):
        phi, k, rt = read_deck_geology(old)
        if family == "MULTI" and rt is None:
            rt = classify_rock_types(phi, k).reshape(NX, NY, NZ)
        m = re.search(r"_(P\d0)", os.path.basename(old))
        tier = m.group(1) if m else "P50"
        p = dict(grain_um=0.0, seed=r, mean_poro=float(phi.mean()),
                 std_poro=float(phi.std()), corr=(0.0, 0.0, 0.0), barrier=False)
        for variant in variants:
            deck = build_3d_deck(segs, family, variant, r, tier, phi, k, rt, p)
            name = f"{family}_R{r:03d}_{tier}.dat"
            path = os.path.join(out_root, out_map[(family, variant)], name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            open(path, "w").write(deck)
    print(f"built {len(olds)} x {len(variants)} {family} decks from {from_dir} "
          f"(geology reused verbatim)")
    return len(olds)


def _upsample(f, shape):
    """Bilinear refinement of a 3-D field onto a finer grid."""
    from scipy.ndimage import zoom
    fac = tuple(s / o for s, o in zip(shape, f.shape))
    return zoom(f, fac, order=1)


def build_translation_deck(segs, r, tier, phi, k, rt, p):
    """A 44x44x5 MULTI RP deck: the R-th geology refined onto the finer grid."""
    seg_a, seg_b, seg_c = segs
    caseid = CASEIDS[("MULTI", "RP", tier)]
    seg_a = re.sub(r"\*GRID\s+\*CART\s+\d+\s+\d+\s+\d+",
                   f"*GRID  *CART  {TRANS_NX}  {TRANS_NY}  {TRANS_NZ}", seg_a)
    seg_a = re.sub(r"\*DI\s+\*CON\s+[\d.]+", f"*DI  *CON  {TRANS_DIJ_FT:.3f}", seg_a)
    seg_a = re.sub(r"\*DJ\s+\*CON\s+[\d.]+", f"*DJ  *CON  {TRANS_DIJ_FT:.3f}", seg_a)
    seg_a = re.sub(r"\*TITLE2\s+'[^']*'",
                   f"*TITLE2 'V1 TRANSLATION R{r:03d} {tier} 44x44x5 refined'", seg_a)
    seg_a = re.sub(r"\*CASEID\s+'[^']*'", f"*CASEID '{caseid}'", seg_a)
    ci, cj = TRANS_NX // 2 + 1, TRANS_NY // 2 + 1        # centre injector
    seg_c = re.sub(r"\n\s*\d+\s+\d+\s+1:5(\s+1\.0\s+OPEN)",
                   f"\n    {ci} {cj} 1:5\\1", seg_c)
    rf = rockfluid_block(MULTI_RT, with_pc=False)
    counts = {i: int((rt.ravel() == i).sum()) for i in range(1, 6)}
    rtype = ("**---------------------------- ROCK TYPE ASSIGNMENT "
             "--------------------\n** 44x44x5 refinement of the 25x25x5 "
             "geology (translation-invariance test)\n\n*RTYPE *ALL\n"
             + fmt_vals(rt.flatten(order="F"), fmt="{:4d}") + "\n")
    hdr = deck_header("MULTI", "RP", r, tier, p, counts)
    return (hdr + seg_a + fmt_vals(phi.flatten(order="F"))
            + "*PERMI *ALL\n" + fmt_vals(k.flatten(order="F"))
            + seg_b + rf + rtype + seg_c)


def build_fine_deck(template, r, tier, phi, k, p):
    caseid = CASEIDS[("FINE", "RP", tier)]
    t = strip_perf_artifact(template)
    t = t[t.index("*RESULTS *SIMULATOR *GEM"):]
    t = re.sub(r"\*TITLE2\s+'[^']*'",
               f"*TITLE2 'V1 FINE R{r:03d} {tier} KC-coupled homogeneous'", t)
    t = re.sub(r"\*CASEID\s+'[^']*'", f"*CASEID '{caseid}'", t)
    t = re.sub(r"\*POR\s+\*CON\s+[\d.]+", f"*POR  *CON {phi:.6f}", t)
    t = re.sub(r"\*PERMI\s+\*CON\s+[\d.]+", f"*PERMI *CON {k:.4f}", t)
    # unify the rockfluid with the FIELD single-RT Corey family (v1 change)
    rf_banner = "**---------------------------- ROCK FLUID " + "-" * 23 + "\n"
    t = re.sub(r"\*{2}-+\s*ROCK FLUID\s*-+\n.*?(?=\*{2}-+\s*INITIAL CONDITION)",
               rf_banner + rockfluid_block(FIELD_RT, with_pc=False),
               t, flags=re.S)
    hdr = deck_header("FINE", "RP", r, tier, p,
                      extra=(f"Homogeneous: phi={phi:.6f}, "
                             f"k={k:.4f} mD = KC(phi, d) exactly",))
    return hdr + t


# ============================================================================
# main build
# ============================================================================
def main(out_root=None, n_3d=None, n_fine=None):
    out_root = out_root or OUT_DIR
    leverett_ladder_check()
    out_dirs = {
        ("FINE", "RP"): "SYNTHETIC/FINE_2D_50x1x200/RELPERM",
        ("FIELD", "RP"): "SYNTHETIC/FIELD_25x25x5/RELPERM",
        ("FIELD", "RPC"): "SYNTHETIC/FIELD_25x25x5/RELPERM_PC",
        ("MULTI", "RP"): "SYNTHETIC/MULTI_25x25x5/RELPERM",
        ("MULTI", "RPC"): "SYNTHETIC/MULTI_25x25x5/RELPERM_PC",
        ("TRANS", "RP"): "SYNTHETIC/TRANSLATION_44x44x5/RELPERM",
    }
    for d in out_dirs.values():
        os.makedirs(os.path.join(out_root, d), exist_ok=True)
    os.makedirs(os.path.join(out_root, "fields"), exist_ok=True)
    segs = load_3d_segments()
    fine_template = open(TEMPLATE_FINE).read()
    manifest = ["family,variant,realization,tier,deck,seed,mean_poro,std_poro,"
                "grain_um,phi_min,phi_max,k_min_mD,k_max_mD,"
                "rt1,rt2,rt3,rt4,rt5\n"]

    # ---- 3-D tiers: 90 shared geologies -> FIELD_RP/RPC + MULTI_RP/RPC ----
    for r in range(N_3D):
        tier = tier_of(r)
        phi, k, rt, p = build_field_realization(r)
        np.savez_compressed(
            os.path.join(out_root, "fields", f"real_{r:03d}_{tier}.npz"),
            phi=phi, k=k, rtype=rt, **{kk: vv for kk, vv in p.items()
                                       if isinstance(vv, (int, float, str, bool))})
        counts = [int((rt.ravel() == i).sum()) for i in range(1, 6)]
        for family in ("FIELD", "MULTI"):
            for variant in ("RP", "RPC"):
                name = f"{family}_R{r:03d}_{tier}.dat"
                deck = build_3d_deck(segs, family, variant, r, tier,
                                     phi, k, rt, p)
                path = os.path.join(out_root, out_dirs[(family, variant)], name)
                open(path, "w").write(deck)
                manifest.append(
                    f"{family},{variant},{r},{tier},{name},{p['seed']},"
                    f"{p['mean_poro']:.4f},{p['std_poro']:.4f},"
                    f"{p['grain_um']:.1f},{phi.min():.4f},{phi.max():.4f},"
                    f"{k.min():.3f},{k.max():.3f},"
                    + ",".join(str(c) for c in counts) + "\n")
        # translation-invariance twin: the same geology refined to 44x44x5
        phi44 = np.clip(_upsample(phi, (TRANS_NX, TRANS_NY, TRANS_NZ)), *PORO_CLIP)
        k44 = np.clip(_upsample(k, (TRANS_NX, TRANS_NY, TRANS_NZ)), *PERM_CLIP_MD)
        rt44 = classify_rock_types(phi44, k44).reshape(TRANS_NX, TRANS_NY, TRANS_NZ)
        tname = f"TRANS_R{r:03d}_{tier}.dat"
        open(os.path.join(out_root, out_dirs[("TRANS", "RP")], tname), "w").write(
            build_translation_deck(segs, r, tier, phi44, k44, rt44, p))
        tcounts = [int((rt44.ravel() == i).sum()) for i in range(1, 6)]
        manifest.append(
            f"TRANS,RP,{r},{tier},{tname},{p['seed']},{p['mean_poro']:.4f},"
            f"{p['std_poro']:.4f},{p['grain_um']:.1f},{phi44.min():.4f},"
            f"{phi44.max():.4f},{k44.min():.3f},{k44.max():.3f},"
            + ",".join(str(c) for c in tcounts) + "\n")
        if r % 15 == 0:
            print(f"  3D realization {r:02d} ({tier}) "
                  f"phi {phi.min():.3f}-{phi.max():.3f}, "
                  f"k {k.min():.1f}-{k.max():.1f} mD, RT% "
                  + "/".join(f"{100 * c / rt.size:.0f}" for c in counts))

    # ---- FINE tier: 50 homogeneous, strictly K-C-coupled pairs -------------
    r = 0
    for tier, n in FINE_TIER_N.items():
        for _ in range(n):
            rng = np.random.default_rng(SEED_BASE_FINE + r)
            box = TIERS[tier]
            phi = float(rng.uniform(*box["mean_poro"]))
            grain = float(rng.uniform(*box["grain_um"]))
            k = float(kozeny_carman(phi, grain * 1e-6))
            p = dict(seed=SEED_BASE_FINE + r, grain_um=grain, mean_poro=phi,
                     corr=(0, 0, 0))
            name = f"FINE2D_R{r:03d}_{tier}.dat"
            deck = build_fine_deck(fine_template, r, tier, phi, k, p)
            open(os.path.join(out_root, out_dirs[("FINE", "RP")], name), "w").write(deck)
            manifest.append(f"FINE,RP,{r},{tier},{name},{p['seed']},"
                            f"{phi:.4f},0,{grain:.1f},{phi:.4f},{phi:.4f},"
                            f"{k:.3f},{k:.3f},0,0,0,0,0\n")
            r += 1

    open(os.path.join(out_root, "MANIFEST.csv"), "w").write("".join(manifest))
    n_decks = N_3D * 5 + N_FINE
    print(f"\nBuilt {n_decks} decks (FIELD {N_3D}x2, MULTI {N_3D}x2, FINE {N_FINE}, "
          f"TRANSLATION {N_3D}), {N_3D} field NPZs, MANIFEST.csv")
    print(f"tier boxes in use: " + ", ".join(
        f"{t}=phi{v['mean_poro']}" for t, v in TIERS.items()))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Generate CO2 CMG decks")
    ap.add_argument("--out", default=OUT_DIR, help="output root directory")
    ap.add_argument("--from-decks", help="reuse POR/PERMI/RTYPE from existing "
                    "decks in this directory (exact geology reproduction)")
    ap.add_argument("--family", choices=["FIELD", "MULTI"], default="FIELD",
                    help="rock-fluid family when using --from-decks")
    ap.add_argument("--n-3d", type=int, default=N_3D,
                    help="realizations per 3-D family (FIELD/MULTI/TRANSLATION)")
    ap.add_argument("--n-fine", type=int, default=N_FINE,
                    help="realizations for the FINE 2-D family")
    ap.add_argument("--tiers", choices=["v1", "v2"], default="v1",
                    help="v1 = published boxes (mid/high overlap 75%%); "
                         "v2 = separated low/mid/high boxes with real spread")
    args = ap.parse_args()

    # apply ensemble-size and tier choices to the module globals the builders read
    TIERS.clear()
    TIERS.update(TIERS_V2 if args.tiers == "v2" else TIERS_V1)
    N_3D = args.n_3d
    N_FINE = args.n_fine
    _base = N_FINE // 3
    FINE_TIER_N.clear()
    FINE_TIER_N.update({"P10": _base, "P50": _base, "P90": N_FINE - 2 * _base})
    print(f"[generate] tiers={args.tiers}  N_3D={N_3D}  N_FINE={N_FINE} "
          f"({FINE_TIER_N})")

    if args.from_decks:
        build_from_decks(args.from_decks, args.family, args.out)
    else:
        main(args.out)
