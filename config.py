"""Design constants shared by NB1, NB2 and NB3."""
import math

WIDTH = 256
IN_DIM, N_CLASSES = 784, 10


def effective_depth(depth: int, alpha: float) -> float:
    """L * (1 - alpha^2)."""
    return depth * (1.0 - alpha ** 2)


def alpha_for_effective_depth(depth: int, eff_depth: float) -> float:
    """The alpha that gives a depth-block network this effective depth."""
    return math.sqrt(1.0 - eff_depth / depth)


ALPHA_UDL = 2 ** -0.5            # UDL Fig. 11.6b rescaling
DEPTH_MAIN = 32
ALPHA_32_PAIR_D = alpha_for_effective_depth(32, effective_depth(16, 0.5))    # 0.7906
ALPHAS_32 = (0.0, 0.5, ALPHA_UDL, ALPHA_32_PAIR_D, 0.9, 0.97)
ALPHA_16_PAIR_B = alpha_for_effective_depth(16, effective_depth(32, 0.9))    # 0.7874
ALPHA_16_PAIR_C = alpha_for_effective_depth(16, effective_depth(32, 0.97))   # 0.9390
ALPHAS_16 = (0.0, 0.5, ALPHA_UDL, ALPHA_16_PAIR_B, 0.9, ALPHA_16_PAIR_C, 0.97)
ALPHAS = {32: ALPHAS_32, 16: ALPHAS_16}
ALPHA_BASELINE = ALPHA_UDL

# Pairs with the same effective depth: A 16, D 12, B 6.08, C 1.89
MATCHED_PAIRS = (
    ((32, ALPHA_UDL), (16, 0.0)),
    ((32, ALPHA_32_PAIR_D), (16, 0.5)),
    ((32, 0.9), (16, ALPHA_16_PAIR_B)),
    ((32, 0.97), (16, ALPHA_16_PAIR_C)),
)
# As many block parameters as 32 blocks at width 256, and effective depth 16
PARAM_MATCHED = {"depth": 16, "width": 362, "alpha": 0.0}

MOMENTUM = 0.9
BATCH_SIZE = 128
EPOCHS = 6                       # preliminary experiment; the improved one uses 12 (NB2 §12)
EARLY_EPOCH = 1
EPOCHS_SENSITIVITY = 12
LR_GRID = (3e-4, 1e-3, 2e-3, 3e-3, 5e-3, 1e-2, 2e-2, 3e-2)

TUNE_SEED = 0
FINAL_SEEDS = (1, 2, 3)
MATCHED_PAIR_SEEDS = (1, 2, 3, 4, 5)
SPLIT_SEED = 0
CALIB_SEED = 1
N_VAL = 10_000
N_CALIB = 512


def final_seeds(depth: int, alpha: float) -> tuple:
    """Five seeds for matched-pair conditions, three otherwise."""
    in_pair = any(abs(a - alpha) < 1e-9 and d == depth
                  for pair in MATCHED_PAIRS for d, a in pair)
    return MATCHED_PAIR_SEEDS if in_pair else FINAL_SEEDS


RESULTS_DIR = "results"
