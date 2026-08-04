"""Study configuration: cases, scenarios, channels, grids.

The study is organised around three **cases** of increasing geological
complexity, run under two rock-fluid physics settings, and sampled over three
temporal **scenarios**. "Case" and "scenario" are the only structural terms;
the three architectures (FNO, U-FNO, AFNO) are variants trained on every
case/scenario, not a separate axis.

  Case F (fine)   50x200 homogeneous vertical section, 1 rock type
  Case D (field)  25x25x5 heterogeneous phi,k, 1 rock type
  Case M (multi)  25x25x5 heterogeneous, 5 rock types

Physics settings: RP (relative-permeability hysteresis) and RPC (+ capillary
pressure hysteresis). Case F is RP only.
"""

# --- cases ------------------------------------------------------------------
CASES = {
    "F": dict(name="fine",  nx=50, ny=1,  nz=200, n_rock_types=1,
              in_channels=5, orientations=["vertical"], physics=["RP"]),
    "D": dict(name="field", nx=25, ny=25, nz=5,   n_rock_types=1,
              in_channels=6, orientations=["vertical", "horizontal"],
              physics=["RP", "RPC"]),
    "M": dict(name="multi", nx=25, ny=25, nz=5,   n_rock_types=5,
              in_channels=7, orientations=["vertical", "horizontal"],
              physics=["RP", "RPC"]),
}

ARCHITECTURES = ["fno", "ufno", "afno"]

# --- input channels ---------------------------------------------------------
# Fixed order. Channel 3 is the vertical anisotropy ratio kv/kh.
CHANNELS = {
    5: ["porosity", "log_perm", "injector", "kv_kh", "timestep"],
    6: ["porosity", "log_perm", "injector", "kv_kh", "layer", "timestep"],
    7: ["porosity", "log_perm", "injector", "kv_kh", "layer", "timestep", "rock_type"],
}
KVKH_CHANNEL = 3             # channel carrying kv/kh
KVKH_VALUE = 0.1            # PERMK = 0.1 * PERMI in the decks -> kv/kh = 0.1

# outputs: (SG, SW, hysteresis-class)
OUTPUT_CHANNELS = ["SG", "SW", "hysteresis"]
N_HYS_CLASSES = 5             # brine, primary drainage, 1st imb, 2nd drain, 2nd imb

# --- dataset build: injector cell and rock-type classification --------------
# Injector index in the 2-D slice, from each case's well placement.
INJECTOR = {
    "F": dict(vertical=(0, 0)),                     # updip column of the section
    "D": dict(vertical=(12, 4), horizontal=(12, 12)),
    "M": dict(vertical=(12, 4), horizontal=(12, 12)),
}
# (phi, k) thresholds -> RT1..RT5 (multi only), matching
# simulation/generate_decks.py: classify_rock_types.
ROCK_TYPE_BOUNDS = [
    (1, 0.15, 200.0),      # RT1 channel sand : phi > 0.15 and k > 200
    (2, 0.12, 100.0),      # RT2 clean sand
    (3, 0.09, 30.0),       # RT3 silty sand
    (4, 0.06, 5.0),        # RT4 silt
]                          # else RT5 shale

# --- Fourier modes per slice grid -------------------------------------------
def modes_for(grid_h, grid_w):
    """(modes1, modes2), capped by the Nyquist limit of each axis."""
    return min(12, grid_h // 2), max(1, min(12, grid_w // 2))

# --- temporal scenarios (day ranges over the 150-year lifecycle) ------------
# injection: 0-25 yr; withdrawal: post-injection monitoring; both: full cycle.
SCENARIOS = {
    "injection":  {"start": 0,    "end": 9132},
    "withdrawal": {"start": 9497, "end": 54787},
    "both":       {"start": 0,    "end": 54787},
}

# the 161 report-step days (monthly through year 1, annually thereafter)
ALL_TIMESTEPS = [
    0, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, 366, 731, 1096, 1461,
    1827, 2192, 2557, 2922, 3288, 3653, 4018, 4383, 4749, 5114, 5479, 5844,
    6210, 6575, 6940, 7305, 7671, 8036, 8401, 8766, 9132, 9497, 9862, 10227,
    10593, 10958, 11323, 11688, 12054, 12419, 12784, 13149, 13515, 13880,
    14245, 14610, 14976, 15341, 15706, 16071, 16437, 16802, 17167, 17532,
    17898, 18263, 18628, 18993, 19359, 19724, 20089, 20454, 20820, 21185,
    21550, 21915, 22281, 22646, 23011, 23376, 23742, 24107, 24472, 24837,
    25203, 25568, 25933, 26298, 26664, 27029, 27394, 27759, 28125, 28490,
    28855, 29220, 29586, 29951, 30316, 30681, 31047, 31412, 31777, 32142,
    32508, 32873, 33238, 33603, 33969, 34334, 34699, 35064, 35430, 35795,
    36160, 36525, 36890, 37255, 37620, 37985, 38351, 38716, 39081, 39446,
    39812, 40177, 40542, 40907, 41273, 41638, 42003, 42368, 42734, 43099,
    43464, 43829, 44195, 44560, 44925, 45290, 45656, 46021, 46386, 46751,
    47117, 47482, 47847, 48212, 48578, 48943, 49308, 49673, 50039, 50404,
    50769, 51134, 51500, 51865, 52230, 52595, 52961, 53326, 53691, 54056,
    54422, 54787,
]

# Report steps held out from training to test temporal generalisation.
# Every entry below is asserted to exist in ALL_TIMESTEPS at import time: an entry
# that is not an actual report step is silently never held out, which previously
# let a claimed temporal holdout be reported without one ever taking effect.
TEST_TIMESTEPS = {
    "injection":  [243, 1461, 2557, 4749, 6210, 7305, 8766],
    "withdrawal": [9862, 12054, 13515, 14976, 17167, 20820, 24472, 28125,
                   31777, 35430, 39081, 42734, 46386, 50039, 53691],
}
TEST_TIMESTEPS["both"] = TEST_TIMESTEPS["injection"] + TEST_TIMESTEPS["withdrawal"]

_missing = {k: [t for t in v if t not in set(ALL_TIMESTEPS)]
            for k, v in TEST_TIMESTEPS.items()}
assert not any(_missing.values()), (
    f"TEST_TIMESTEPS contains steps absent from ALL_TIMESTEPS: {_missing}. "
    "A held-out step that is not a report step is never actually held out.")
del _missing

# --- training ---------------------------------------------------------------
# Realization-level split. The validation partition exists so the checkpoint is
# selected without ever touching the test partition; selecting on test and then
# reporting on test is leakage and biases every reported metric optimistically.
TEST_FRAC = 0.20
VAL_FRAC = 0.15          # fraction of the NON-test realizations used for selection
SEED = 0
WIDTH = 32
EPOCHS = 50
BATCH_SIZE = 12
LR = 1e-3
LR_STEP = 20
LR_GAMMA = 0.5


def scenario_timesteps(scenario):
    """Report-step days that fall inside a scenario window."""
    lo, hi = SCENARIOS[scenario]["start"], SCENARIOS[scenario]["end"]
    return [t for t in ALL_TIMESTEPS if lo <= t <= hi]
