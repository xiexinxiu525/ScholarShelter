# 學術共鳴防空洞

### Theory-guided AI Wellbeing Support for Graduate Students

> 以 Chinese MacBERT、Valence–Arousal 情緒圓環與情緒調節原則，協助研究生從日記中看見情緒狀態，並獲得符合當下狀態的低強度自我調節建議。

研究生面對的壓力可能來自論文、導師溝通、實驗卡關、生涯焦慮與生活失衡。本系統不將情緒簡化成「正向／負向」，而是預測 Valence（愉悅度）與 Arousal（喚醒度），再依情緒所在象限提供差異化支持。

> 本專案是研究與作品集原型，不是醫療器材、心理診斷、危機判定或心理治療服務。

## 核心特色

- **Theory-guided emotion mapping**：以 Russell 的 Valence × Arousal 情緒圓環定位情緒狀態。
- **Chinese NLP**：使用微調後的 `hfl/chinese-macbert-base` 從中文日記預測 V/A 分數。
- **Adaptive support**：依四個情緒象限提供不同的具體自我調節步驟。
- **Emotion timeline**：以二維情緒圓環與歷史紀錄呈現使用者情緒變化。
- **Resonance Shelter**：提供匿名共鳴配對、24 小時自動刪除聊天室與 AI 陪伴模式。
- **Safety by design**：高風險文字僅顯示求助資源與安全提醒，不進行診斷。

## 系統架構

```text
研究生文字日記
      ↓
Fine-tuned Chinese MacBERT
      ↓
Valence × Arousal 預測
      ↓
Russell 情緒圓環四象限
      ↓
差異化自我調節支持
      ↓
情緒軌跡 / 匿名防空洞 / AI 陪伴
```

## 四象限支持策略

| 情緒狀態 | 典型經驗 | 系統支持方向 |
|---|---|---|
| 負向 × 高喚醒 | 焦慮、憤怒、恐慌 | Grounding、節奏呼吸、先穩定後再釐清問題 |
| 負向 × 低喚醒 | 低落、疲憊、無力 | 接納感受、五分鐘微小行動、生活參與 |
| 正向 × 高喚醒 | 興奮、動力充沛 | 聚焦目標、規劃下一步、避免衝動決策 |
| 正向 × 低喚醒 | 平靜、滿足、放鬆 | 維持健康節奏、當下覺察、恢復能量 |

詳細理論與設計請見 [方法說明](docs/methodology.md) 與 [安全原則](docs/ethics-and-safety.md)。

## 初步模型評估

模型以 SinoMultiAffect 共識資料集的 4,058 筆中文文本進行訓練，使用 80/10/10 訓練、驗證與測試切分。SinoMultiAffect 的 1–9 分 V/A 標註會轉成 App 使用的 `-1～1` 座標：

```text
normalized score = (original score - 5) / 4
```

| 測試指標 | Valence | Arousal |
|---|---:|---:|
| MAE | 0.1903 | 0.2587 |
| Pearson Correlation (PCC) | 0.8009 | 0.6459 |

這是單次、1 epoch 訓練的初步原型結果，不代表臨床效度，也尚未在真實研究生諮商文本上驗證。更多資訊請見 [模型卡](docs/model-card.md)。

## 快速開始

### 1. 啟動 App

```powershell
cd C:\Users\USER\Documents\情緒分析模型
python app.py
```

開啟 `http://127.0.0.1:8000`。

### 2. 訓練 MacBERT V/A 模型

本專案不包含 SinoMultiAffect 原始資料與訓練後權重。確認資料授權後，於本機執行：

```powershell
python -m pip install -r requirements-ml.txt
python train.py --base-model C:\path\to\chinese-macbert-base
```

訓練完成後，App 會從下列位置自動載入模型：

```text
models/macbert_emotion/model.pt
models/macbert_emotion/config.json
models/macbert_emotion/metrics.json
```

## 專案結構

```text
app.py                    # 本機 Web server、API、四象限分流與 SQLite 邏輯
model_service.py          # MacBERT V/A 推論服務
train.py                  # SinoMultiAffect 微調流程
static/                   # HTML、CSS、JavaScript 介面
docs/                     # 方法、模型卡與倫理安全文件
```

## 資料與引用

- 情緒理論：Russell, J. A. (1980). *A Circumplex Model of Affect*.
- 情緒調節：Gross, J. J. (1998; 2015). *Emotion Regulation*.
- 預訓練模型：Cui et al. (2020). *Revisiting Pre-trained Models for Chinese Natural Language Processing*.
- 訓練資料：Ni, Huang, Song, & Wang (2026). *SinoMultiAffect*.

原始資料集、使用者日記、SQLite 資料庫與模型權重均不應直接提交到 GitHub。請參考 [資料與安全說明](docs/ethics-and-safety.md)。

若使用或延伸本專案，請參考 [CITATION.cff](CITATION.cff)。
