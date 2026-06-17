"""Tablo feature engineering.

Sadece agacin kendi kolayca turetemeyecegi feature'lari ekliyoruz: satir-ici agregatlar,
oranlar, kolonlar-arasi etkilesimler, grup-bagil istatistikler. Tek kolonluk monoton
donusumleri ekleme zahmetine girmiyoruz (agac zaten hallediyor).

Hedefe bagli feature'lar (metin meta-feature'i vs.) sizinti olmasin diye cagiran tarafta
OOF uretiliyor.
"""
import numpy as np
import pandas as pd

import config


def _row_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    sk = config.SKILLS

    # eksiklik bayraklari (MNAR sinyali)
    for c in config.MISSING_FLAG_COLS:
        if c in df.columns:
            df[f"{c}_missing"] = df[c].isna().astype(np.int8)

    # beceri profili (satir-ici agregatlar)
    df["skill_mean"] = df[sk].mean(axis=1)
    df["skill_max"]  = df[sk].max(axis=1)
    df["skill_min"]  = df[sk].min(axis=1)
    df["skill_std"]  = df[sk].std(axis=1)
    df["skill_top3_mean"] = np.sort(df[sk].values, axis=1)[:, -3:].mean(axis=1)

    # rol-fit: hedef role ait becerilerin ortalamasi + genel ortalamaya gore fark
    fit = np.zeros(len(df)); gap = np.zeros(len(df))
    for role, cols in config.ROLE_SKILLS.items():
        m = (df["target_role"] == role).values
        if m.any():
            rf = df.loc[m, cols].mean(axis=1).values
            fit[m] = rf
            gap[m] = rf - df.loc[m, "skill_mean"].values
    df["role_fit_score"] = fit
    df["role_fit_gap"]   = gap

    # bilesik sinyaller
    df["interview_mean"] = df[["technical_interview_score", "hr_interview_score"]].mean(axis=1)
    df["soft_mean"] = df[["communication_score", "teamwork_score",
                          "leadership_score", "presentation_score"]].mean(axis=1)
    df["tech_soft_gap"] = df["skill_mean"] - df["soft_mean"]
    df["exp_score"] = (df["internship_count"] * 2 + df["real_client_project_count"] * 3
                       + df["freelance_project_count"] * 2
                       + df["open_source_contribution_count"].fillna(0))
    df["years_since_grad"] = df["application_year"] - df["graduation_year"]

    # en guclu sinyal (proje kalitesi) etrafindaki etkilesimler
    df["pq_x_interview"] = df["project_quality_score"] * df["technical_interview_score"]
    df["pq_x_skill"]     = df["project_quality_score"] * df["skill_mean"]
    df["pq_x_portfolio"] = df["project_quality_score"] * df["portfolio_score"]

    # yil etkilesimleri (zaman kaymasini modellemek icin)
    yy = df["application_year"] - config.BASE_YEAR
    for name, col in [("pq_x_year", "project_quality_score"),
                      ("skill_x_year", "skill_mean"),
                      ("interview_x_year", "technical_interview_score"),
                      ("comm_x_year", "communication_score"),
                      ("soft_x_year", "soft_mean")]:
        df[name] = df[col] * yy
    df["pqsk_x_year"] = df["pq_x_skill"] * yy
    df["pq_x_year2"]  = df["project_quality_score"] * (yy ** 2)
    return df


def build_features(train: pd.DataFrame, test: pd.DataFrame):
    """train ve test icin tablo feature matrisini olustur.

    Yil-ici z-skorlari transductive hesaplaniyor (train+test birlikte) — sadece feature
    dagilimini kullaniyorlar, hedefe dokunmuyorlar, dolayisiyla sizinti yok.
    """
    n_tr = len(train)
    full = _row_features(pd.concat([train, test], ignore_index=True))

    # yil-ici z-skorlari (grup-bagil; zaman kaymasina karsi)
    for c in ["project_quality_score", "technical_interview_score",
              "skill_mean", "portfolio_score"]:
        g = full.groupby(config.YEAR)[c]
        full[f"{c}_yrz"] = (full[c] - g.transform("mean")) / (g.transform("std") + 1e-6)

    feat_cols = [c for c in full.columns if c not in config.ID_COLS + [config.TEXT, config.TARGET]]
    X_train = full.iloc[:n_tr][feat_cols].copy()
    X_test  = full.iloc[n_tr:][feat_cols].copy()
    return X_train, X_test


def add_text_meta(X_train, X_test, txt_oof, txt_test, year_train, year_test):
    """OOF metin tahminini (+ bir yil etkilesimini) feature olarak ekle."""
    X_train = X_train.copy(); X_test = X_test.copy()
    X_train["txt_pred"] = txt_oof
    X_test["txt_pred"]  = txt_test
    X_train["txt_x_year"] = txt_oof * (year_train - config.BASE_YEAR)
    X_test["txt_x_year"]  = txt_test * (year_test - config.BASE_YEAR)
    return X_train, X_test
