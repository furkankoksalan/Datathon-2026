"""Tum yollar, kolon gruplari ve hiperparametreler burada. Kolon adlarini kendi verine
gore degistir."""
from pathlib import Path

# yollar
DATA_DIR   = Path("data")
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH  = DATA_DIR / "test.csv"
CACHE_DIR  = Path("cache")          # her uyenin OOF/test tahminleri buraya
OUT_PATH   = Path("submission.csv")
CACHE_DIR.mkdir(exist_ok=True, parents=True)

# kolonlar
TARGET   = "career_success_score"
YEAR     = "application_year"
TEXT     = "mentor_feedback_text"
ID_COLS  = ["student_id"]

CATEGORICAL = ["department", "university_tier", "target_role",
               "hobby", "preferred_social_media_platform"]

SKILLS = ["coding_score", "problem_solving_score", "data_structures_score",
          "sql_score", "machine_learning_score", "backend_score",
          "frontend_score", "cloud_score", "devops_score"]

# eksikligi rastgele olmayan (MNAR) kolonlar -> eksikligi bayrak olarak veriyoruz
MISSING_FLAG_COLS = ["english_exam_score", "internship_duration_months",
                     "portfolio_score", "github_avg_stars",
                     "open_source_contribution_count",
                     "linkedin_profile_score", "hr_interview_score"]

# her hedef rol icin onemli olan beceriler (rol-fit feature'i icin)
ROLE_SKILLS = {
    "Backend Developer":   ["backend_score", "sql_score", "data_structures_score"],
    "Frontend Developer":  ["frontend_score", "coding_score"],
    "Software Developer":  ["coding_score", "data_structures_score", "problem_solving_score"],
    "Data Scientist":      ["machine_learning_score", "sql_score", "problem_solving_score"],
    "Data Analyst":        ["sql_score", "problem_solving_score"],
    "AI Engineer":         ["machine_learning_score", "coding_score", "cloud_score"],
    "Cloud Engineer":      ["cloud_score", "devops_score"],
    "DevOps Engineer":     ["devops_score", "cloud_score"],
    "MLOps Engineer":      ["machine_learning_score", "devops_score", "cloud_score"],
    "Cybersecurity Analyst": ["problem_solving_score", "backend_score"],
    "Product Analyst":     ["sql_score", "problem_solving_score"],
}

BASE_YEAR    = 2019
RECENT_YEARS = [2024, 2025, 2026]
TARGET_MIN, TARGET_MAX = 0.0, 100.0

# validasyon
N_FOLDS   = 5
FOLD_SEED = 42
SEED_BAG  = [42, 2026, 7]          # boosting uyelerinde model-seed bagging

# gradient boosting
LGBM_PARAMS = dict(learning_rate=0.0149, num_leaves=55, max_depth=4,
                   min_child_samples=20, colsample_bytree=0.36, subsample=0.64,
                   subsample_freq=1, reg_alpha=0.045, reg_lambda=0.008,
                   n_estimators=6000)
LGBM_EARLY_STOPPING = 200
HUBER_ALPHA = 5.0

CATBOOST_PARAMS = dict(learning_rate=0.0127, depth=7, l2_leaf_reg=12.5,
                       random_strength=4.5, bootstrap_type="Bayesian",
                       bagging_temperature=0.879, border_count=150, iterations=6000)

# metin encoder'lari: (model, amp_kullan, batch, lr, query_prefix)
TEXT_ENCODERS = [
    ("ytu-ce-cosmos/turkish-e5-large",       True,  16, 2e-5, "query: "),
    ("microsoft/mdeberta-v3-base",           False, 8,  1e-5, ""),
    ("dbmdz/convbert-base-turkish-cased",    True,  16, 2e-5, ""),
]
TEXT_EPOCHS  = 3
TEXT_MAXLEN  = 256

# LLM regresor
LLM_MODEL   = "Qwen/Qwen3-4B-Instruct-2507"
LLM_MAXLEN  = 512
LLM_EPOCHS  = 3
LLM_BS      = 4
LLM_LR      = 1e-4
LORA = dict(r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"])

# her gorus = (ad, pooling, serilestirme, head, egitim_seed)
#   pooling       : "mean" | "last"
#   serilestirme  : "natural" | "keyvalue"
#   head          : "regression" | "decoding"
LLM_VIEWS = [
    ("seed42",  "last", "keyvalue",  "regression", 42),
    ("seed2026","last", "keyvalue",  "regression", 2026),
    ("seed7",   "last", "keyvalue",  "regression", 7),
    ("mp",      "mean", "natural",   "regression", 42),
    ("mp2",     "mean", "natural",   "regression", 2026),
    ("mp3",     "mean", "natural",   "regression", 7),
    ("ltnat",   "last", "natural",   "regression", 42),
    ("distreg", "mean", "natural",   "decoding",   42),
]
DECODING_BINS = 101   # decoding head'inde skor kutusu sayisi

# stacking / kalibrasyon
RIDGE_ALPHA   = 1.0
CEILING_ALPHA = 0.3   # tavana itme siddeti
