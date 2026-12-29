"""Settings of the study: cases, grids, input channels, report steps and training defaults."""

# Case and physics setting -> grid (NI, NJ, NK).
# RP: relative permeability hysteresis. RPC: capillary pressure with hysteresis added.
FAMILIES = {"F_RP": (50, 1, 200), "F_RPC": (50, 1, 200),
            "D_RP": (25, 25, 5), "D_RPC": (25, 25, 5),
            "M_RP": (25, 25, 5), "M_RPC": (25, 25, 5),
            "T_RP": (44, 44, 5), "T_RPC": (44, 44, 5)}

# Input channels. Case F has no layer index, because its sections have one position along j.
# The rock type is used in Cases M and T only.
CHANNELS = {
    5: ["porosity", "log_perm", "injector", "kv_kh", "timestep"],
    6: ["porosity", "log_perm", "injector", "kv_kh", "layer", "timestep"],
    7: ["porosity", "log_perm", "injector", "kv_kh", "layer", "timestep", "rock_type"],
}

# Targets: gas saturation, dynamic trapped-gas saturation (CMG-GEM SGDTHY) and the class.
TARGETS = ["SG", "SGDTHY", "hysteresis_class"]
CLASSES = ["brine", "primary drainage", "first imbibition", "second drainage", "second imbibition"]
HYS_THRESHOLD = 1e-4        # change in water saturation that counts as a reversal
PLUME = 1e-3                # gas saturation above which a cell belongs to the plume

# Day of each of the 161 report steps: monthly in the first year, then yearly to 150 years.
REPORT_DAYS = [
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
NT = len(REPORT_DAYS)
INJ_END_STEP = 35           # day 9132, the last report step before shut-in

# Report steps withheld from training and validation, as days.
WITHHELD_DAYS = [243, 1461, 2557, 4749, 6210, 7305, 8766,
                 9862, 12054, 13515, 14976, 17167, 20820, 24472, 28125,
                 31777, 35430, 39081, 42734, 46386, 50039, 53691]
WITHHELD_STEPS = [i for i, d in enumerate(REPORT_DAYS) if d in set(WITHHELD_DAYS)]

# Split by realization, stratified by scenario (P10, P50, P90).
TEST_FRAC = 0.15
VAL_FRAC = 0.15             # of the realizations that are not in the test set
SPLIT_SEED = 0

# Training settings of Table 3.
MODES = 12
WIDTH = {"fno": 32, "ufno": 32, "afno": 32, "unet": 36, "fnoloc": 32}
BATCH = 12
LR = 1e-3
EPOCHS = 150
PATIENCE = 15
PLUME_BETA = 40.0           # extra weight of plume cells in the saturation loss
