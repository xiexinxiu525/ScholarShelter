# 方法說明

## 設計問題

系統的目標不是判斷使用者「是否有心理疾病」，而是把研究生的日記轉換成可理解的情緒狀態，並提供與該狀態相符的低強度支持。

## 理論架構

### Valence × Arousal

系統採用 Russell（1980）的情緒圓環概念，以兩個連續軸表示情緒：

- **Valence**：由不愉快（-1）至愉快（1）。
- **Arousal**：由低喚醒（-1）至高喚醒（1）。

此設計使「焦慮」與「低落」雖然都可能具有負向 Valence，仍能因 Arousal 不同而得到不同支持。

### 情緒調節順序

高喚醒負向狀態採「先穩定、後處理」順序：先提供 Grounding 或節奏呼吸，再協助使用者辨識下一個可處理的小問題。低喚醒負向狀態則採接納與行為活化導向的微小行動。

## 模型流程

```text
文字日記 → MacBERT tokenizer → MacBERT encoder → V/A regression head → 四象限策略
```

MacBERT 模型輸出兩個連續值：Valence 與 Arousal。壓力來源目前使用規則式關鍵字分類，原因是目前訓練資料沒有「論文、導師、實驗、就業、生活」等研究生情境標籤。

## 訓練資料與前處理

訓練使用 SinoMultiAffect 的 `samples_consensus_4058.csv`。使用欄位：

- `text`
- `valence9_mean`
- `arousal9_mean`

分數轉換公式：

```text
normalized = (score - 5) / 4
```

資料以固定 random seed 切分為 80% 訓練、10% 驗證、10% 測試。損失函數為 V/A 雙輸出的 Mean Squared Error。

## 評估

使用：

- **MAE**：預測分數與人工標註的平均絕對差異。
- **PCC**：預測與人工標註在情緒高低趨勢上的線性一致性。

請勿將此結果解讀為心理診斷準確率或臨床效度。
