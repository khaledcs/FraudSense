"""Loading, feature prep and the chronological split."""
from __future__ import annotations

import urllib.request

import numpy as np
import pandas as pd

from . import config

PCA_COLS = [f"V{i}" for i in range(1, 29)]
FEATURES = PCA_COLS + ["LogAmount", "Hour"]


def download(force: bool = False) -> None:
    """Fetch the ULB credit card dataset (the same file as Kaggle's mlg-ulb release)."""
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    if config.DATA_PATH.exists() and not force:
        return
    print(f"Downloading dataset to {config.DATA_PATH} ...")
    urllib.request.urlretrieve(config.DATA_URL, config.DATA_PATH)


def load() -> pd.DataFrame:
    if not config.DATA_PATH.exists():
        download()
    df = pd.read_csv(config.DATA_PATH)
    df = df.sort_values("Time", kind="stable").reset_index(drop=True)
    df["Hour"] = (df["Time"] // 3600) % 24
    df["LogAmount"] = np.log1p(df["Amount"])
    df["TxnId"] = np.arange(len(df))
    return df


def chrono_split(df: pd.DataFrame):
    """Oldest 60% train, next 20% validation, newest 20% test.

    Fraud patterns drift, so a random split flatters the model. Training on
    the past and scoring the future is how a bank would actually run it.
    """
    n = len(df)
    a = int(n * config.TRAIN_FRAC)
    b = int(n * (config.TRAIN_FRAC + config.VAL_FRAC))
    return df.iloc[:a].copy(), df.iloc[a:b].copy(), df.iloc[b:].copy()
