"""LLM regresor: tablo + metni erken fuzyonla birlikte okuyor.

Her ogrencinin tum satiri + mentor metni tek bir string'e serilestirilip LoRA adapterli bir
LLM'e (Qwen3-4B) veriliyor. Pooled gizli durum uzerindeki head skoru tahmin ediyor.

Iki head var:
  - "regression": Smooth-L1 ile egitilen lineer head (skoru dogrudan tahmin eder)
  - "decoding"  : N skor kutusu uzerinde cross-entropy ile egitilen head; tahmin = tahmin
                  edilen dagilimin beklenen degeri (decoding-tabanli regresyon)

Varyansi dusurmek icin birkac "gorus" (farkli pooling / serilestirme / head / seed) uretilip
ortalaniyor.
"""
import gc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer
from peft import LoraConfig, get_peft_model

import config
from src.validation import folds

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------- serilestirme
def serialize(df, mode: str):
    """Her satiri (tablo + mentor metni) tek bir string'e cevir."""
    rows = []
    for _, r in df.iterrows():
        if mode == "natural":
            pf = f"{r.portfolio_score:.0f}" if r.portfolio_score == r.portfolio_score else "unknown"
            hr = f"{r.hr_interview_score:.0f}" if r.hr_interview_score == r.hr_interview_score else "unknown"
            s = (f"A candidate applying in {r.application_year} for the {r.target_role} role, "
                 f"{r.department} department, university {r.university_tier}, graduated {r.graduation_year}. "
                 f"Skills: coding {r.coding_score:.0f}, problem-solving {r.problem_solving_score:.0f}, "
                 f"data-structures {r.data_structures_score:.0f}, SQL {r.sql_score:.0f}, "
                 f"ML {r.machine_learning_score:.0f}, backend {r.backend_score:.0f}, "
                 f"frontend {r.frontend_score:.0f}, cloud {r.cloud_score:.0f}, devops {r.devops_score:.0f}. "
                 f"Project quality {r.project_quality_score:.0f}; {r.real_client_project_count} client projects, "
                 f"{r.internship_count} internships, {r.hackathon_count} hackathons. "
                 f"Portfolio {pf}, {r.github_repo_count} repos, CV {r.cv_quality_score:.0f}. "
                 f"Technical interview {r.technical_interview_score:.0f}, HR interview {hr}. "
                 f"Communication {r.communication_score:.0f}, teamwork {r.teamwork_score:.0f}, "
                 f"leadership {r.leadership_score:.0f}, presentation {r.presentation_score:.0f}. "
                 f"Mentor feedback: {r.mentor_feedback_text}")
        else:  # keyvalue
            s = (f"year:{r.application_year} dept:{r.department} role:{r.target_role} "
                 f"tier:{r.university_tier} coding:{r.coding_score:.0f} problem:{r.problem_solving_score:.0f} "
                 f"sql:{r.sql_score:.0f} ml:{r.machine_learning_score:.0f} backend:{r.backend_score:.0f} "
                 f"frontend:{r.frontend_score:.0f} cloud:{r.cloud_score:.0f} devops:{r.devops_score:.0f} "
                 f"project_quality:{r.project_quality_score:.0f} tech_interview:{r.technical_interview_score:.0f} "
                 f"communication:{r.communication_score:.0f} teamwork:{r.teamwork_score:.0f} "
                 f"leadership:{r.leadership_score:.0f} presentation:{r.presentation_score:.0f}\n"
                 f"mentor: {r.mentor_feedback_text}")
        rows.append(s)
    return rows


# ----------------------------------------------------------------- dataset
class _Dataset(Dataset):
    def __init__(self, enc, labels=None):
        self.enc, self.labels = enc, labels

    def __len__(self):
        return len(self.enc["input_ids"])

    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[i])
        return item


def _collate(batch):
    keys = [k for k in batch[0] if k != "labels"]
    max_len = max(len(x["input_ids"]) for x in batch)
    out = {k: torch.stack([torch.cat([x[k], torch.zeros(max_len - len(x[k]), dtype=x[k].dtype)])
                           for x in batch]) for k in keys}
    if "labels" in batch[0]:
        out["labels"] = torch.stack([x["labels"] for x in batch])
    return out


# ----------------------------------------------------------------- model
class _LLMRegressor(nn.Module):
    def __init__(self, pooling: str, head: str):
        super().__init__()
        base = AutoModel.from_pretrained(config.LLM_MODEL, trust_remote_code=True,
                                         torch_dtype=torch.bfloat16)
        base.gradient_checkpointing_enable()
        base.config.use_cache = False
        self.encoder = get_peft_model(base, LoraConfig(bias="none", **config.LORA))
        self.encoder.enable_input_require_grads()
        hidden = getattr(base.config, "hidden_size", None) or base.config.text_config.hidden_size
        self.pooling = pooling
        self.head_type = head
        out_dim = config.DECODING_BINS if head == "decoding" else 1
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(hidden, out_dim)).to(torch.bfloat16)

    def forward(self, **kw):
        kw.pop("labels", None)
        mask = kw["attention_mask"]
        h = self.encoder(**kw).last_hidden_state
        if self.pooling == "mean":
            m = mask.unsqueeze(-1).to(h.dtype)
            pooled = (h * m).sum(1) / m.sum(1).clamp(min=1e-6)
        else:  # son padding olmayan token
            idx = mask.sum(1) - 1
            pooled = h[torch.arange(h.size(0)), idx]
        return self.head(pooled).float()   # regresyonda (B,1), decoding'de (B,bins)


def _bin_centers():
    return torch.arange(config.DECODING_BINS, dtype=torch.float32)   # 0..100


def _train_view(enc_tr, enc_te, y, view):
    """Tek bir gorus icin OOF + test tahmini."""
    name, pooling, _ser, head, seed = view
    centers = _bin_centers().to(DEVICE)
    if head == "regression":
        ymean, ystd = y.mean(), y.std()
        labels_all = (y - ymean) / ystd
        loss_fn = nn.SmoothL1Loss()
    else:  # decoding: sinif etiketi olarak tam sayi skor kutusu
        labels_all = np.clip(np.round(y), 0, config.DECODING_BINS - 1).astype(np.int64)
        loss_fn = nn.CrossEntropyLoss()

    oof = np.zeros(len(y)); test_pred = np.zeros(len(enc_te["input_ids"]))
    for tr_idx, va_idx in folds(len(y)):
        torch.manual_seed(seed)
        model = _LLMRegressor(pooling, head).to(DEVICE)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                lr=config.LLM_LR, weight_decay=0.01)
        sub = {k: [v[i] for i in tr_idx] for k, v in enc_tr.items()}
        dl = DataLoader(_Dataset(sub, labels_all[tr_idx]), batch_size=config.LLM_BS,
                        shuffle=True, collate_fn=_collate)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=config.LLM_LR,
                                                    total_steps=len(dl) * config.LLM_EPOCHS,
                                                    pct_start=0.05)
        for _ in range(config.LLM_EPOCHS):
            model.train()
            for b in dl:
                labels = b.pop("labels").to(DEVICE)
                b = {k: v.to(DEVICE) for k, v in b.items()}
                opt.zero_grad()
                logits = model(**b)
                if head == "regression":
                    loss = loss_fn(logits.squeeze(-1), labels.float())
                else:
                    loss = loss_fn(logits, labels.long())
                loss.backward(); opt.step(); sched.step()

        def _predict(enc):
            model.eval(); preds = []
            dl2 = DataLoader(_Dataset(enc), batch_size=16, collate_fn=_collate)
            with torch.no_grad():
                for b in dl2:
                    b = {k: v.to(DEVICE) for k, v in b.items()}
                    logits = model(**b)
                    if head == "regression":
                        preds.append(logits.squeeze(-1).cpu().numpy())
                    else:                       # tahmin edilen dagilimin beklenen degeri
                        ev = (F.softmax(logits, dim=-1) * centers).sum(-1)
                        preds.append(ev.cpu().numpy())
            return np.concatenate(preds)

        va_sub = {k: [v[i] for i in va_idx] for k, v in enc_tr.items()}
        oof[va_idx] = _predict(va_sub)
        test_pred += _predict(enc_te) / config.N_FOLDS
        del model; gc.collect(); torch.cuda.empty_cache()

    if head == "regression":
        oof = oof * ystd + ymean
        test_pred = test_pred * ystd + ymean
    return np.clip(oof, 0, 100), np.clip(test_pred, 0, 100)


def llm_features(train_df, test_df, y):
    """Tanimli tum LLM goruslerini ortalayip tek bir uye tahmini uret."""
    tok = AutoTokenizer.from_pretrained(config.LLM_MODEL, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    cache = {}   # serilestirme modu -> tokenize edilmis (train, test)
    oofs, tests = [], []
    for view in config.LLM_VIEWS:
        _name, _pool, ser, _head, _seed = view
        if ser not in cache:
            enc_tr = tok(serialize(train_df, ser), truncation=True, max_length=config.LLM_MAXLEN)
            enc_te = tok(serialize(test_df, ser), truncation=True, max_length=config.LLM_MAXLEN)
            cache[ser] = (enc_tr, enc_te)
        enc_tr, enc_te = cache[ser]
        oof, test_pred = _train_view(enc_tr, enc_te, y, view)
        oofs.append(oof); tests.append(test_pred)
    return np.mean(oofs, axis=0), np.mean(tests, axis=0)
