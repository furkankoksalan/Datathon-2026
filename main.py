"""Uctan uca pipeline: veri -> feature -> uyeler -> stack -> kalibre submission.

Agir uyeler (metin encoder'lari, LLM) ilk kosudan sonra `config.CACHE_DIR`'e cache'leniyor;
boylece stacking katmanini ucuz ucuz tekrar tekrar deneyebiliyoruz.
"""
import numpy as np
import pandas as pd

import config
from src import data, features, validation, text_features, llm_regressor, base_models, stacking


def _cached(name, fn):
    """`fn`'i bir kez kosup (oof, test) dizilerini cache'le; sonraki kosularda diskten yukle."""
    f_oof = config.CACHE_DIR / f"{name}_oof.npy"
    f_test = config.CACHE_DIR / f"{name}_test.npy"
    if f_oof.exists() and f_test.exists():
        return np.load(f_oof), np.load(f_test)
    oof, test = fn()
    np.save(f_oof, oof); np.save(f_test, test)
    return oof, test


def main():
    # 1. yukle + onisle
    train, test, y = data.load_data()
    train, cats = data.set_categorical(train)
    test, _ = data.set_categorical(test, categories=cats)
    weights = validation.temporal_weights(train[config.YEAR], test[config.YEAR])

    # 2. tablo feature'lari
    X_tr, X_te = features.build_features(
        train.drop(columns=[config.TARGET]), test)

    # 3. metin feature (encoder toplulugu, OOF) -> meta-feature
    txt_oof, txt_test = _cached("text", lambda: text_features.text_features(
        train[config.TEXT].fillna("").astype(str).tolist(),
        test[config.TEXT].fillna("").astype(str).tolist(), y))
    X_tr_txt, X_te_txt = features.add_text_meta(
        X_tr, X_te, txt_oof, txt_test, train[config.YEAR], test[config.YEAR])

    # 4. uyeler
    members = {}
    gb = base_models.gradient_boosting_members(X_tr_txt, X_te_txt, y)
    members.update(gb)

    tp = base_models.tabpfn_members(X_tr_txt, X_te_txt, X_tr, X_te, y)
    members.update(tp)

    members["llm"] = _cached("llm", lambda: llm_regressor.llm_features(
        train.drop(columns=[config.TARGET]), test, y))

    # 5. stack (zaman agirlikli non-negatif Ridge)
    oof_blend, test_blend, wcv, coef = stacking.fit_stack(members, y, weights)
    print(f"stack weighted-CV: {wcv:.3f}")
    print(f"stack agirliklari: {coef}")

    # 6. tavan kalibrasyonu
    oof_cal, test_cal = stacking.ceiling_calibration(members, y, oof_blend, test_blend)
    print(f"kalibre weighted-CV: {validation.weighted_mse(y, oof_cal, weights):.3f}")

    # 7. submission
    submission = pd.DataFrame({
        config.ID_COLS[0]: test[config.ID_COLS[0]],
        config.TARGET: data.clip_target(test_cal),
    })
    submission.to_csv(config.OUT_PATH, index=False)
    print(f"wrote {config.OUT_PATH}  ({len(submission)} rows)")


if __name__ == "__main__":
    main()
