"""Loader for the public UJIIndoorLoc dataset (UCI repository). Not downloadable from this environment:
download trainingData.csv and validationData.csv yourself, then use 07_evaluate_ujiindoorloc.py."""
import numpy as np
import pandas as pd
from config import NOT_DETECTED


def load_ujiindoorloc(csv_path):
    """Returns X (signal matrix), xy (LONGITUDE, LATITUDE in metres), building, floor."""
    df = pd.read_csv(csv_path)
    waps = [c for c in df.columns if c.startswith("WAP")]
    X = df[waps].replace(100, NOT_DETECTED).values.astype(float)    # the dataset uses 100 for "not detected"
    return X, df[["LONGITUDE", "LATITUDE"]].values, df["BUILDINGID"].values, df["FLOOR"].values
