"""Rock-fluid physics: Kozeny-Carman permeability, Corey relative
permeability, Leverett-J entry pressure, and Land trapping.

References
---------
Land, C. S. (1968). SPE J. 8(2), 149-156.
Leverett, M. C. (1941). Trans. AIME 142, 152-169.
Holtz, M. H. (2002). SPE 75502.
"""
import numpy as np

MD_PER_M2 = 1.0 / 9.869233e-16
PSI_PER_KPA = 0.145038
TORTUOSITY = 2.5


def kozeny_carman(phi, grain_size, tau=TORTUOSITY):
    """Permeability (mD) from porosity and grain diameter (m)."""
    phi = np.clip(np.asarray(phi, float), 1e-3, 0.999)
    k_m2 = phi**3 / (1 - phi)**2 * grain_size**2 / (180.0 * tau)
    return k_m2 * MD_PER_M2


def corey(sat, s_res, s_max, endpoint, exponent):
    """Corey relative permeability for a phase over [s_res, s_max]."""
    se = np.clip((sat - s_res) / (s_max - s_res), 0.0, 1.0)
    return endpoint * se**exponent


def leverett_pe(phi, k, pe_ref_kpa=8.0, ref=(0.175, 300.0)):
    """Entry (threshold) pressure (psi) scaled from a reference rock by sqrt(phi/k).

    The reference entry pressure pe_ref_kpa (default 8 kPa for the channel
    sand) already absorbs the interfacial tension; it cancels in the ratio.
    This is the *threshold* pressure: the minimum capillary pressure at which
    the non-wetting phase first enters (Sw -> 1), i.e. Pc(Sw=1) = Pe.
    """
    ref_ratio = ref[0] / ref[1]
    pe_kpa = pe_ref_kpa * np.sqrt((phi / k) / ref_ratio)
    return pe_kpa * PSI_PER_KPA


def brooks_corey_pc(sw, pe, swi, lam=2.0, pc_max=None):
    """Primary-drainage capillary pressure (Brooks-Corey, 1964).

        Pc(Sw) = Pe * Se_w^(-1/lam),   Se_w = (Sw - Swi) / (1 - Swi)

    Physically correct endpoints, unlike a Pe*Se^0.5 form:
      * Sw -> 1     : Se_w -> 1, Pc -> Pe          (the entry/threshold pressure)
      * Sw -> Swi   : Se_w -> 0, Pc -> infinity    (capped at pc_max for the deck)
    `lam` is the pore-size-distribution index: large (well sorted) -> flat curve,
    small (poorly sorted) -> broad. Monotonically decreasing in Sw.
    """
    sw = np.asarray(sw, float)
    sew = np.clip((sw - swi) / (1.0 - swi), 1e-6, 1.0)
    pc = pe * sew ** (-1.0 / lam)
    if pc_max is not None:
        pc = np.minimum(pc, pc_max)
    return pc


def brooks_corey_pc_imbibition(sw, pe, swi, sgr, lam=2.0, pe_ratio=0.4, pc_max=None):
    """Bounding *imbibition* capillary pressure for hysteresis.

    Lies below the drainage branch everywhere (lower entry pressure
    pe_ratio*Pe, typical 0.3-0.5) and is defined only up to the maximum
    trapped gas (Sw >= 1 - sgr), so it is finite and differentiable for the
    GEM scanning-curve interpolation (Doughty, 2007). Shares the drainage
    Se_w normalization so the two branches meet at irreducible water.
    """
    sw = np.asarray(sw, float)
    sew = np.clip((sw - swi) / (1.0 - swi), 1e-6, 1.0)
    sew_top = max(1e-6, ((1.0 - sgr) - swi) / (1.0 - swi))   # trapped endpoint
    pc = pe_ratio * pe * (sew ** (-1.0 / lam) - sew_top ** (-1.0 / lam))
    pc = np.maximum(0.0, pc)                  # 0 and differentiable at Sw=1-Sgr
    if pc_max is not None:
        pc = np.minimum(pc, pc_max)
    return pc


def land_coefficient(sgr_max, sg_max):
    """Land C = 1/Sgr_max - 1/Sg_max (Land 1968)."""
    return 1.0 / sgr_max - 1.0 / sg_max


def trapped_gas(sg_reversal, sgr_max, sg_max):
    """Residual gas after imbibition from a reversal saturation."""
    c = land_coefficient(sgr_max, sg_max)
    return sg_reversal / (1.0 + c * sg_reversal)


def rock_type(phi, k):
    """Assign rock type 1-5 from joint porosity-permeability boxes.

    RT1 channel sand ... RT5 shale. Off-box cells fall back to k bins.
    """
    phi, k = np.asarray(phi).ravel(), np.asarray(k).ravel()
    rt = np.zeros(phi.size, int)
    rt[(phi > 0.15) & (k > 200)] = 1
    rt[(phi >= 0.12) & (phi <= 0.15) & (k >= 100) & (k <= 200)] = 2
    rt[(phi >= 0.09) & (phi < 0.12) & (k >= 30) & (k < 100)] = 3
    rt[(phi >= 0.06) & (phi < 0.09) & (k >= 5) & (k < 30)] = 4
    rt[(phi < 0.06) | (k < 5)] = 5
    unset = rt == 0
    rt[unset & (k > 200)] = 1
    rt[unset & (k >= 100) & (k <= 200)] = 2
    rt[unset & (k >= 30) & (k < 100)] = 3
    rt[unset & (k >= 5) & (k < 30)] = 4
    rt[unset & (k < 5)] = 5
    return rt
