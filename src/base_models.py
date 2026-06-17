"""Gradient boosting ve TabPFN temel uyeleri.

Her fonksiyon (oof, test) donduruyor: train uzerinde OOF tahmin, test uzerinde ortalanmis
tahmin. Boylece stacking katmani sizinti olmadan fit edilebiliyor.
"""
import numpy as np
import lightgbm as lgb
from catboost import CatBoostRegressor

import config
from src.data import clip_target
from src.validation import folds


def _lgbm_oof(X, X_test, y, objective=None):
    """LightGBM regresor icin seed-bagged 5-fold OOF (istege bagli Huber kaybi)."""
    oof = np.zeros(len(y)); test_pred = np.zeros(len(X_test))
    n = len(config.SEED_BAG)
    extra = dict(objective="huber", alpha=config.HUBER_ALPHA) if objective == "huber" else {}
    for seed in config.SEED_BAG:
        for tr_idx, va_idx in folds(len(y)):
            model = lgb.LGBMRegressor(**config.LGBM_PARAMS, **extra,
                                      random_state=seed, verbose=-1)
            model.fit(X.iloc[tr_idx], y[tr_idx],
                      eval_set=[(X.iloc[va_idx], y[va_idx])],
                      callbacks=[lgb.early_stopping(config.LGBM_EARLY_STOPPING, verbose=False)])
            oof[va_idx] += model.predict(X.iloc[va_idx]) / n
            test_pred += model.predict(X_test) / (config.N_FOLDS * n)
    return clip_target(oof), clip_target(test_pred)


def _catboost_oof(X, X_test, y):
    cat_idx = [X.columns.get_loc(c) for c in config.CATEGORICAL if c in X.columns]
    Xc, Xtc = X.copy(), X_test.copy()
    for c in config.CATEGORICAL:
        if c in Xc.columns:
            Xc[c] = Xc[c].astype(str); Xtc[c] = Xtc[c].astype(str)
    oof = np.zeros(len(y)); test_pred = np.zeros(len(X_test))
    n = len(config.SEED_BAG)
    for seed in config.SEED_BAG:
        for tr_idx, va_idx in folds(len(y)):
            model = CatBoostRegressor(**config.CATBOOST_PARAMS, random_seed=seed,
                                      verbose=0, early_stopping_rounds=200,
                                      cat_features=cat_idx)
            model.fit(Xc.iloc[tr_idx], y[tr_idx], eval_set=(Xc.iloc[va_idx], y[va_idx]))
            oof[va_idx] += model.predict(Xc.iloc[va_idx]) / n
            test_pred += model.predict(Xtc) / (config.N_FOLDS * n)
    return clip_target(oof), clip_target(test_pred)


def _tabpfn_oof(X, X_test, y):
    """TabPFN (tablo foundation model) icin 5-fold OOF."""
    from tabpfn import TabPFNRegressor
    Xv = X.apply(lambda c: c.cat.codes if str(c.dtype) == "category" else c).fillna(-1).to_numpy("float32")
    Xtv = X_test.apply(lambda c: c.cat.codes if str(c.dtype) == "category" else c).fillna(-1).to_numpy("float32")
    oof = np.zeros(len(y)); test_pred = np.zeros(len(X_test))
    for tr_idx, va_idx in folds(len(y)):
        model = TabPFNRegressor(device="cuda", ignore_pretraining_limits=True)
        model.fit(Xv[tr_idx], y[tr_idx])
        oof[va_idx] = model.predict(Xv[va_idx])
        test_pred += model.predict(Xtv) / config.N_FOLDS
    return clip_target(oof), clip_target(test_pred)


def gradient_boosting_members(X, X_test, y):
    """LightGBM, CatBoost ve Huber-LightGBM uyeleri."""
    return {
        "lgbm":  _lgbm_oof(X, X_test, y),
        "cat":   _catboost_oof(X, X_test, y),
        "huber": _lgbm_oof(X, X_test, y, objective="huber"),
    }


def tabpfn_members(X_with_text, X_with_text_test, X_no_text, X_no_text_test, y):
    """Metin meta-feature'li ve metinsiz TabPFN (iki dekorele gorus)."""
    return {
        "tabpfn":    _tabpfn_oof(X_with_text, X_with_text_test, y),
        "tabpfn_nt": _tabpfn_oof(X_no_text, X_no_text_test, y),
    }
