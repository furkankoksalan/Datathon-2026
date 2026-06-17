"""Zaman-kaymali veri icin validasyon yardimcilari.

Test seti son yillarda yogunlastigi icin duz CV metrigi iyimser cikiyor. Her train satirini
`P_test(yil) / P_train(yil)` ile agirliklandirip offline metrigi test dagilimina hizaliyoruz.
Ayni agirliklar stacking'i fit ederken de kullaniliyor.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

import config


def temporal_weights(train_years: pd.Series, test_years: pd.Series) -> np.ndarray:
    """Satir basi agirlik = P_test(yil) / P_train(yil), ortalamasi 1'e normalize."""
    p_test  = test_years.value_counts(normalize=True)
    p_train = train_years.value_counts(normalize=True)
    w = train_years.map(p_test / p_train).to_numpy(dtype=np.float64)
    return w / w.mean()


def folds(n_rows: int, seed: int = config.FOLD_SEED):
    """Deterministik K-fold bolucu (tum OOF hesaplari ayni fold'lari kullansin diye)."""
    return KFold(config.N_FOLDS, shuffle=True, random_state=seed).split(np.arange(n_rows))


def weighted_mse(y_true, y_pred, weights):
    return mean_squared_error(y_true, np.clip(y_pred, config.TARGET_MIN, config.TARGET_MAX),
                              sample_weight=weights)


def recent_mask(years: pd.Series) -> np.ndarray:
    return years.isin(config.RECENT_YEARS).to_numpy()
