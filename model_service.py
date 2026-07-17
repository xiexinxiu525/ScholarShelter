"""MacBERT 情緒模型的推論服務。

只有 models/macbert_emotion/model.pt 存在時才載入 PyTorch 與 Transformers，
所以展示版 App 在未安裝 ML 套件時仍可使用規則式基線。
"""
from __future__ import annotations

import json
from pathlib import Path

MODEL_NAME = "hfl/chinese-macbert-base"
MODEL_DIR = Path(__file__).resolve().parent / "models" / "macbert_emotion"
STRESS_LABELS = ["導師關係", "論文寫作", "實驗／程式卡關", "生涯就業", "個人生活"]

_model = _tokenizer = _torch = None


def is_ready() -> bool:
    return (MODEL_DIR / "model.pt").exists() and (MODEL_DIR / "config.json").exists()


def create_model(base_model: str = MODEL_NAME):
    """建立 V/A 雙輸出 MacBERT；僅在訓練或已安裝 ML 套件時呼叫。"""
    import torch
    from transformers import AutoModel

    class MacBertVAModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = AutoModel.from_pretrained(base_model)
            self.dropout = torch.nn.Dropout(0.1)
            self.va_head = torch.nn.Linear(self.encoder.config.hidden_size, 2)

        def forward(self, **inputs):
            pooled = self.dropout(self.encoder(**inputs).last_hidden_state[:, 0])
            return self.va_head(pooled)

    return MacBertVAModel()


def _load() -> None:
    global _model, _tokenizer, _torch
    if _model is not None:
        return
    import torch
    from transformers import AutoTokenizer

    config = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))

    _torch = torch
    _tokenizer = AutoTokenizer.from_pretrained(config["base_model"])
    _model = create_model(config["base_model"])
    _model.load_state_dict(torch.load(MODEL_DIR / "model.pt", map_location="cpu", weights_only=True))
    _model.eval()


def predict(text: str) -> dict | None:
    """回傳微調模型預測；若尚未訓練模型則回傳 None。"""
    if not is_ready():
        return None
    _load()
    inputs = _tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
    with _torch.no_grad():
        va = _model(**inputs)
    valence, arousal = va[0].tolist()
    return {
        "valence": max(-1.0, min(1.0, float(valence))),
        "arousal": max(-1.0, min(1.0, float(arousal))),
        "model_used": "MacBERT-base fine-tuned",
    }
