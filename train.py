"""以 SinoMultiAffect 共識資料微調 MacBERT-base 的 Valence / Arousal 模型。"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from model_service import MODEL_NAME, create_model


def parse_args() -> argparse.Namespace:
    project = Path(__file__).resolve().parent
    default_data = Path(r"C:\Users\USER\Downloads\情緒資料庫\SupplementaryFile_20251121_rebuttal\dataset_SinoMultiAffect\samples_consensus_4058.csv")
    parser = argparse.ArgumentParser(description="Fine-tune MacBERT-base for V/A regression.")
    parser.add_argument("--data", type=Path, default=default_data, help="SinoMultiAffect consensus CSV")
    parser.add_argument("--output", type=Path, default=project / "models" / "macbert_emotion")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base-model", default=MODEL_NAME, help="Hugging Face model ID or downloaded local model folder")
    return parser.parse_args()


def to_russell_scale(value: str) -> float:
    """將 SinoMultiAffect 的 1–9 V/A 平均分數轉成 App 使用的 -1～1。"""
    return (float(value) - 5.0) / 4.0


def load_rows(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"找不到資料集：{path}")
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    required = {"text", "valence9_mean", "arousal9_mean"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError("CSV 必須包含 text、valence9_mean、arousal9_mean 欄位。")
    return [{"text": row["text"].strip(), "labels": [to_russell_scale(row["valence9_mean"]), to_russell_scale(row["arousal9_mean"])]} for row in rows if row["text"].strip()]


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    numerator = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    denominator = (sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) ** 0.5
    return numerator / denominator if denominator else 0.0


def evaluate(model, loader, device, torch) -> dict:
    model.eval(); predictions, labels = [], []
    with torch.no_grad():
        for batch in loader:
            targets = batch.pop("labels").to(device)
            outputs = model(**{key: value.to(device) for key, value in batch.items()})
            predictions.extend(outputs.cpu().tolist()); labels.extend(targets.cpu().tolist())
    mae_v = sum(abs(a[0] - b[0]) for a, b in zip(predictions, labels)) / len(labels)
    mae_a = sum(abs(a[1] - b[1]) for a, b in zip(predictions, labels)) / len(labels)
    return {"valence_mae": round(mae_v, 4), "arousal_mae": round(mae_a, 4), "valence_pcc": round(pearson([x[0] for x in predictions], [x[0] for x in labels]), 4), "arousal_pcc": round(pearson([x[1] for x in predictions], [x[1] for x in labels]), 4)}


def main() -> None:
    args = parse_args()
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoTokenizer

    random.seed(args.seed); torch.manual_seed(args.seed)
    rows = load_rows(args.data); random.shuffle(rows)
    train_end, valid_end = int(len(rows) * .8), int(len(rows) * .9)
    train_rows, valid_rows, test_rows = rows[:train_end], rows[train_end:valid_end], rows[valid_end:]
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)

    class VADataset(Dataset):
        def __init__(self, records): self.records = records
        def __len__(self): return len(self.records)
        def __getitem__(self, index):
            record = self.records[index]
            item = tokenizer(record["text"], truncation=True, max_length=args.max_length, padding="max_length", return_tensors="pt")
            item = {key: value.squeeze(0) for key, value in item.items()}
            item["labels"] = torch.tensor(record["labels"], dtype=torch.float32)
            return item

    loaders = [DataLoader(VADataset(split), batch_size=args.batch_size, shuffle=(i == 0)) for i, split in enumerate([train_rows, valid_rows, test_rows])]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(args.base_model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    loss_fn = torch.nn.MSELoss(); best_loss = float("inf"); args.output.mkdir(parents=True, exist_ok=True)
    print(f"device={device}; train={len(train_rows)} valid={len(valid_rows)} test={len(test_rows)}")
    for epoch in range(1, args.epochs + 1):
        model.train(); running = 0.0
        for batch in loaders[0]:
            labels = batch.pop("labels").to(device)
            prediction = model(**{key: value.to(device) for key, value in batch.items()})
            loss = loss_fn(prediction, labels); optimizer.zero_grad(); loss.backward(); optimizer.step(); running += loss.item()
        metrics = evaluate(model, loaders[1], device, torch); valid_loss = (metrics["valence_mae"] + metrics["arousal_mae"]) / 2
        print(f"epoch={epoch} train_mse={running / len(loaders[0]):.4f} valid={metrics}")
        if valid_loss < best_loss:
            best_loss = valid_loss; torch.save(model.cpu().state_dict(), args.output / "model.pt"); model.to(device)
    model.load_state_dict(torch.load(args.output / "model.pt", map_location=device, weights_only=True)); test_metrics = evaluate(model, loaders[2], device, torch)
    (args.output / "config.json").write_text(json.dumps({"base_model": args.base_model, "task": "valence_arousal_regression", "scale": "(score - 5) / 4", "dataset": "SinoMultiAffect samples_consensus_4058", "max_length": args.max_length}, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output / "metrics.json").write_text(json.dumps(test_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成。模型：{args.output / 'model.pt'}；測試結果：{test_metrics}")


if __name__ == "__main__":
    main()
