"""Veri yukleme ve (minimal) onisleme.

Agac ve foundation modeller ham veriyi iyi sindirdigi icin onislemeyi hafif tuttuk:
kategorikler category dtype, eksik degerler NaN olarak birakiliyor, tek sert islem
tahminleri gecerli araliga clip'lemek (cikista yapiliyor).
"""
import numpy as np
import pandas as pd

import config


def load_data():
    """train/test'i yukle, hedefi ayir -> (train_df, test_df, y)."""
    train = pd.read_csv(config.TRAIN_PATH)
    test = pd.read_csv(config.TEST_PATH)
    y = train[config.TARGET].to_numpy(dtype=np.float32)
    return train, test, y


def set_categorical(df: pd.DataFrame, categories: dict | None = None):
    """Kategorik kolonlari category dtype yap.

    categories verilirse (train'de ogrenilen sinif seti) test ayni encoding'i kullanir.
    """
    df = df.copy()
    cats = {}
    for col in config.CATEGORICAL:
        if col not in df.columns:
            continue
        if categories is None:
            df[col] = df[col].astype("category")
            cats[col] = df[col].cat.categories
        else:
            df[col] = pd.Categorical(df[col], categories=categories[col])
    return df, cats


def clip_target(pred: np.ndarray) -> np.ndarray:
    """Tahminleri gecerli araliga [0, 100] kis."""
    return np.clip(pred, config.TARGET_MIN, config.TARGET_MAX)
