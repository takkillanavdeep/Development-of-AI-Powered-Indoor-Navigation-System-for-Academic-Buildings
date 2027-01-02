"""All settings in one place. Change values here, then re-run the scripts."""
SCALE = 0.095            # metres per drawing unit; satellite-based estimate, physical validation pending.
SEED = 42

# Wi-Fi access points are ASSUMED to sit at these graph nodes (first 11 = main set, last 4 = extras for experiments).
AP_NODES = ["centre", "R_A3", "L_A3", "R_H1UR", "L_H1UL", "R_H1LL", "L_H1LR", "R_H2R", "L_H2L", "R_B", "L_B"]
AP_EXTRA = ["R_E", "L_E", "R_H1L", "L_H1R"]

# Signal model
P0 = -40.0              # signal strength (dBm) at 1 m from an access point
PATH_LOSS_N = 3.0       # how fast the signal fades with distance (indoor: 2 to 4)
SHADOW_SIGMA = 3.5      # smooth ups and downs caused by walls (dB)
NOISE_SIGMA = 4.0       # random fluctuation of every reading (dB)
DRIFT_DB = 4.0          # per-AP change between map recording and use (stale map)
DEVICES = {"A": 0.0, "B": -4.0, "C": 2.5}   # phone offsets (dB); the map is recorded with phone A
NOT_DETECTED = -105.0   # value stored when an access point is not heard
DETECTION_LIMIT = -95.0 # weaker than this = not heard

# Dataset sizes
SPACING = 2.0           # metres between reference points
SCANS_PER_POINT = 5
N_TEST = 300
K = 9                   # best tested k for the updated simulated dataset

# Walking simulation
FS = 50                 # sensor samples per second
CADENCE = 1.8           # steps per second
TRUE_STEP = 0.74        # real step length (m)
ASSUMED_STEP = 0.70     # step length the app assumes (m)
WALK_ROUTES = [("305", "324"), ("314", "304"), ("316", "320"), ("309", "311")]
