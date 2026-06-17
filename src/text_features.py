"""Fine-tune edilmis metin encoder toplulugu -> tek bir OOF metin feature'i.

Her encoder mentor metninden skoru regrese etmek uzere fine-tune ediliyor (mean-pool +
lineer head). Birkac encoder'in OOF tahmini ortalanip tablo modellerine tek skaler feature
olarak veriliyor. Disari sadece bu skaler cikiyor; ham embedding kullanmiyoruz.
"""
import gc
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

import config
from src.validation import folds

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class _TextDataset(Dataset):
    def __init__(self, enc, labels=None):
        self.enc, self.labels = enc, labels

    def __len__(self):
        return len(self.enc["input_ids"])

    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[i], dtype=torch.float32)
        return item


def _collate(batch):
    keys = [k for k in batch[0] if k != "labels"]
    max_len = max(len(x["input_ids"]) for x in batch)
    out = {k: torch.stack([torch.cat([x[k], torch.zeros(max_len - len(x[k]), dtype=x[k].dtype)])
                           for x in batch]) for k in keys}
    if "labels" in batch[0]:
        out["labels"] = torch.stack([x["labels"] for x in batch])
    return out


class _Regressor(nn.Module):
    def __init__(self, model_name):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(self.encoder.config.hidden_size, 1))

    def forward(self, input_ids, attention_mask, **_):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-6)   # maskeli mean-pool
        return self.head(pooled).squeeze(-1)


def _train_one_encoder(texts_train, texts_test, y, name, use_amp, batch_size, lr, prefix):
    """Tek bir encoder icin 5-fold OOF tahmin."""
    ymean, ystd = y.mean(), y.std()
    yn = (y - ymean) / ystd
    rt = [prefix + t for t in texts_train]
    re = [prefix + t for t in texts_test]
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    enc_tr = tok(rt, truncation=True, max_length=config.TEXT_MAXLEN)
    enc_te = tok(re, truncation=True, max_length=config.TEXT_MAXLEN)

    oof = np.zeros(len(y)); test_pred = np.zeros(len(texts_test))
    for tr_idx, va_idx in folds(len(y)):
        torch.manual_seed(config.FOLD_SEED)
        model = _Regressor(name).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        sub = {k: [v[i] for i in tr_idx] for k, v in enc_tr.items()}
        dl = DataLoader(_TextDataset(sub, yn[tr_idx]), batch_size=batch_size,
                        shuffle=True, collate_fn=_collate)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr,
                                                    total_steps=len(dl) * config.TEXT_EPOCHS,
                                                    pct_start=0.1)
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
        loss_fn = nn.SmoothL1Loss()
        for _ in range(config.TEXT_EPOCHS):
            model.train()
            for b in dl:
                labels = b.pop("labels").to(DEVICE)
                b = {k: v.to(DEVICE) for k, v in b.items()}
                opt.zero_grad()
                with torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.float16):
                    loss = loss_fn(model(**b), labels)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); sched.step()

        def _predict(enc):
            model.eval()
            preds = []
            dl2 = DataLoader(_TextDataset(enc), batch_size=32, collate_fn=_collate)
            with torch.no_grad():
                for b in dl2:
                    b = {k: v.to(DEVICE) for k, v in b.items()}
                    with torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.float16):
                        preds.append(model(**b).float().cpu().numpy())
            return np.concatenate(preds)

        va_sub = {k: [v[i] for i in va_idx] for k, v in enc_tr.items()}
        oof[va_idx] = _predict(va_sub)
        test_pred += _predict(enc_te) / config.N_FOLDS
        del model; gc.collect(); torch.cuda.empty_cache()

    return oof * ystd + ymean, test_pred * ystd + ymean


def text_features(texts_train, texts_test, y):
    """Tanimli tum encoder'larin OOF tahminlerini ortala."""
    oofs, tests = [], []
    for name, use_amp, bs, lr, prefix in config.TEXT_ENCODERS:
        oof, test_pred = _train_one_encoder(texts_train, texts_test, y, name, use_amp, bs, lr, prefix)
        oofs.append(oof); tests.append(test_pred)
    return np.mean(oofs, axis=0), np.mean(tests, axis=0)
