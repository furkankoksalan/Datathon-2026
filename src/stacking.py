"""Stacking katmani ve tavan kalibrasyonu.

Uyeler, zaman agirliklari altinda fit edilen non-negatif Ridge ile harmanlaniyor. Held-out
skoru durust kestirmek icin stack cross-fit ediliyor. Son kalibrasyon adimi sansurlu
maksimumun (skor = 100) sistematik dusuk tahminini duzeltiyor.
"""
import numpy as np
import lightgbm as lgb
from sklearn.linear_model import Ridge

import config
from src.data import clip_target
from src.validation import folds, weighted_mse


def _stack_matrix(members: dict):
    """members: ad -> (oof, test). Doner: (adlar, OOF matrisi, TEST matrisi)."""
    names = list(members)
    oof = np.column_stack([members[n][0] for n in names])
    test = np.column_stack([members[n][1] for n in names])
    return names, oof, test


def fit_stack(members: dict, y, weights):
    """Uye tahminleri uzerinde cross-fit edilmis non-negatif Ridge.

    Doner: (oof_blend, test_blend, weighted_cv, coef_dict).
    """
    names, P, T = _stack_matrix(members)
    oof_blend = np.zeros(len(y))
    for tr_idx, va_idx in folds(len(y)):
        ridge = Ridge(alpha=config.RIDGE_ALPHA, positive=True)
        ridge.fit(P[tr_idx], y[tr_idx], sample_weight=weights[tr_idx])
        oof_blend[va_idx] = ridge.predict(P[va_idx])
    final = Ridge(alpha=config.RIDGE_ALPHA, positive=True).fit(P, y, sample_weight=weights)
    test_blend = final.predict(T)
    wcv = weighted_mse(y, oof_blend, weights)
    return clip_target(oof_blend), clip_target(test_blend), wcv, dict(zip(names, final.coef_.round(3)))


def ceiling_calibration(members: dict, y, oof_blend, test_blend):
    """Yuksek `P(skor=100)` olan satirlari tavana dogru it.

    Bir siniflandirici uye tahminlerinden P(skor = 100)'u kestiriyor (cross-fit), sonra
    `pred += alpha * P(100) * (100 - pred)` ile dusuk tahmin edilen tavan duzeltiliyor.
    """
    _names, P, T = _stack_matrix(members)
    is_max = (y >= config.TARGET_MAX - 1e-3).astype(int)
    p_oof = np.zeros(len(y)); p_test = np.zeros(T.shape[0])
    for tr_idx, va_idx in folds(len(y)):
        clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03,
                                 num_leaves=16, max_depth=4, verbose=-1)
        clf.fit(P[tr_idx], is_max[tr_idx])
        p_oof[va_idx] = clf.predict_proba(P[va_idx])[:, 1]
        p_test += clf.predict_proba(T)[:, 1] / config.N_FOLDS
    a = config.CEILING_ALPHA
    oof_cal = clip_target(oof_blend + a * p_oof * (config.TARGET_MAX - oof_blend))
    test_cal = clip_target(test_blend + a * p_test * (config.TARGET_MAX - test_blend))
    return oof_cal, test_cal
