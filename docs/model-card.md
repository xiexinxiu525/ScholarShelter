# Model Card：MacBERT Valence–Arousal Regressor

## 模型摘要

- Base model：`hfl/chinese-macbert-base`
- Task：中文文本的 Valence 與 Arousal 回歸
- Output：兩個 `-1～1` 連續分數
- Intended use：情緒自我覺察與作品集研究原型

## 訓練設定

- Dataset：SinoMultiAffect consensus subset
- Samples：4,058
- Split：80% train / 10% validation / 10% test
- Training run：1 epoch
- Loss：MSE
- Test metrics：Valence MAE 0.1903、PCC 0.8009；Arousal MAE 0.2587、PCC 0.6459。

## 已知限制

- 訓練文字來自一般中文社群內容，不等同研究生諮商、醫療或危機文本。
- Arousal 預測表現低於 Valence，需以更多資料、更多訓練回合及外部測試改善。
- 模型不預測精神疾病、危險程度或治療需求。
- 情緒標籤可能受語言風格、文化脈絡、反諷與資料分布影響。

## 不適用情境

本模型不得作為自傷／自殺風險判定、臨床診斷、醫療決策、招生、考核或任何高風險自動化決策的唯一依據。
