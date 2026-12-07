import numpy as np


# PHASE ADAPTATION PARAMETERS
N_SURR = 5000
N_BINS = 200 # for density estimation
KAPPA = 20  # for density estimation


# LMEM PARAMETERS
N_NULL_LMEM = 10_000
SIMPLE_MODEL = True

# lmem sensitivity
DELTA_CENTER = np.pi/20
WIDTH = np.pi/4
MIN_TRIALS_PER_BIN = 30

# lmem rt
OUTLIER_THRESHOLD_RT = 3
RT_COL = "log_rt"


