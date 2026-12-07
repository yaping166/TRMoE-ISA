import re

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


POLARITY_LABELS = ["positive", "negative", "neutral"]
EXPRESSION_LABELS = ["implicit", "explicit"]

_REA_POLARITY_PREFIX_RE = re.compile(
    r"^The sentiment towards .+? in the given sentence is\s+"
    r"(positive|negative|neutral)\s*\.\s*(?:Because|Beacause)\b",
    flags=re.IGNORECASE | re.DOTALL,
)


def parse_polarity_from_rationale(text: str) -> str | None:
    match = _REA_POLARITY_PREFIX_RE.match(text.strip())
    return match.group(1).lower() if match else None


def _norm(text):
    return (text or "").strip().lower()


def compute_label_metrics(pred_labels, true_labels, label_vocab):
    preds = [_norm(x) for x in pred_labels]
    trues = [_norm(x) for x in true_labels]
    if not trues:
        return {"accuracy": 0.0, "f1": 0.0, "count": 0}
    acc = accuracy_score(trues, preds)
    f1 = f1_score(
        trues, preds, labels=label_vocab, average="macro", zero_division=0
    )
    return {"accuracy": round(acc, 4), "f1": round(f1, 4), "count": len(trues)}


def compute_rationale_metrics(pred_rationales, gold_polarities):
    n = len(gold_polarities)
    pred_polarities = []
    parsed = 0
    for text in pred_rationales:
        pol = parse_polarity_from_rationale(text)
        parsed += pol is not None
        pred_polarities.append(pol or "")
    metrics = compute_label_metrics(pred_polarities, gold_polarities, POLARITY_LABELS)
    parse_rate = round(parsed / n, 4) if n else 0.0
    return {**metrics, "parse_rate": parse_rate}


def _bucket_by_task(eval_dataset, decoded_preds, decoded_labels):
    buckets = {"polarity": ([], []), "expression": ([], []), "rationale": ([], [])}
    n = min(len(eval_dataset), len(decoded_preds), len(decoded_labels))
    task_field = eval_dataset["task_dataset"]
    polarity_field = eval_dataset["polarity"]
    for i in range(n):
        task = task_field[i]
        buckets[task][0].append(decoded_preds[i])
        if task == "rationale":
            buckets[task][1].append(polarity_field[i])
        else:
            buckets[task][1].append(decoded_labels[i])
    return buckets


def compute_task_metrics(eval_dataset, decoded_preds, decoded_labels):
    buckets = _bucket_by_task(eval_dataset, decoded_preds, decoded_labels)

    pol = compute_label_metrics(*buckets["polarity"], POLARITY_LABELS)
    exp = compute_label_metrics(*buckets["expression"], EXPRESSION_LABELS)
    rat = compute_rationale_metrics(*buckets["rationale"])

    task_f1s = []
    if pol["count"] > 0:
        task_f1s.append(pol["f1"])
    if exp["count"] > 0:
        task_f1s.append(exp["f1"])
    if rat["count"] > 0:
        task_f1s.append(rat["f1"])
    combined_f1 = round(float(np.mean(task_f1s)), 4) if task_f1s else 0.0
    return {"combined_f1": combined_f1}


def build_compute_metrics(tokenizer, eval_dataset):
    pad_id = tokenizer.pad_token_id

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        predictions = np.where(predictions == -100, pad_id, predictions)
        labels = np.where(labels == -100, pad_id, labels)

        decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        return compute_task_metrics(eval_dataset, decoded_preds, decoded_labels)

    return compute_metrics
