"""Train a separate offline multilingual intent router for the Current journey tab.

NOTE: Full float32 base Qwen weights (`qwen/`) are not present on this machine,
so this script trains a lightweight Unicode-aware char-ngram + LogisticRegression
classifier saved to `journey_router/` (existing `router/` and `edge_model/` are
left completely untouched). Works fully offline on English, Hindi, Kannada,
Hinglish, and typos without blocking non-English characters.
"""

import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from journey_routing_data import DATA


def main():
    out = Path("journey_router")
    out.mkdir(exist_ok=True)

    train = [r for r in DATA if r[0] == "train"]
    val = [r for r in DATA if r[0] == "validation"]
    test = [r for r in DATA if r[0] == "test"]

    # Ensure strictly disjoint phrasings across splits
    assert not ({r[3].lower() for r in train} & {r[3].lower() for r in val})
    assert not ({r[3].lower() for r in train} & {r[3].lower() for r in test})
    assert not ({r[3].lower() for r in val} & {r[3].lower() for r in test})

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)),
        ("clf", LogisticRegression(C=8.0, max_iter=1000, random_state=42)),
    ])
    pipe.fit([r[3].lower() for r in train], [r[2] for r in train])

    # Evaluate on test split
    test_texts = [r[3].lower() for r in test]
    test_labels = [r[2] for r in test]
    test_langs = [r[1] for r in test]
    probs = pipe.predict_proba(test_texts)
    classes = list(pipe.classes_)
    preds = [classes[i] for i in probs.argmax(axis=1)]
    confs = probs.max(axis=1).tolist()

    correct = sum(p == y for p, y in zip(preds, test_labels))
    per_lang = {}
    for lang in sorted(set(test_langs)):
        idxs = [i for i, l in enumerate(test_langs) if l == lang]
        c = sum(preds[i] == test_labels[i] for i in idxs)
        per_lang[lang] = {"correct": c, "total": len(idxs), "accuracy": round(c / len(idxs), 3)}

    per_cat = {}
    for cat in sorted(set(test_labels)):
        idxs = [i for i, y in enumerate(test_labels) if y == cat]
        c = sum(preds[i] == test_labels[i] for i in idxs)
        per_cat[cat] = {"correct": c, "total": len(idxs), "accuracy": round(c / len(idxs), 3)}

    false_accepts = [
        {"text": test[i][3], "predicted": preds[i], "confidence": round(confs[i], 3)}
        for i, y in enumerate(test_labels)
        if y == "unsupported" and preds[i] != "unsupported"
    ]

    metrics = {
        "backend": "char_wb_tfidf_logreg (base qwen/ weights not present locally)",
        "train_n": len(train),
        "val_n": len(val),
        "test_n": len(test),
        "test_correct": correct,
        "test_accuracy": round(correct / len(test), 3),
        "per_language": per_lang,
        "per_category": per_cat,
        "unsupported_false_accepts": len(false_accepts),
        "false_accept_examples": false_accepts,
        "confidence_threshold": 0.22,
    }
    joblib.dump(pipe, out / "model.joblib")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
