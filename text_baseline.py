"""Run a text-only baseline on the supplied training and development splits."""

import csv
import unicodedata
from pathlib import Path

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline


DATA = Path(__file__).resolve().parent / "data"


def read_split(filename):
    with (DATA / filename).open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source)
        pairs = [(row["comment"], int(row["label"])) for row in rows]
    comments, labels = zip(*pairs)
    return comments, labels


def normalize_comment(comment):
    normalized = unicodedata.normalize("NFC", comment.lower())
    return " ".join(normalized.split())


def print_scores(name, labels, predictions):
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    print(name)
    print(f"  Accuracy {accuracy_score(labels, predictions):.4f}")
    print(f"  Spam precision {precision:.4f}, recall {recall:.4f}, F1 {f1:.4f}")
    print(f"  True negatives {tn}, false positives {fp}, false negatives {fn}, true positives {tp}")


def main():
    train_comments, train_labels = read_split("train.csv")
    dev_comments, dev_labels = read_split("dev.csv")
    print(f"Train {len(train_labels)} reviews, including {sum(train_labels)} spam")
    print(f"Dev {len(dev_labels)} reviews, including {sum(dev_labels)} spam")

    majority = DummyClassifier(strategy="most_frequent")
    majority.fit([[0]] * len(train_labels), train_labels)
    print_scores("Majority class", dev_labels, majority.predict([[0]] * len(dev_labels)))

    vectorizer = TfidfVectorizer(
        preprocessor=normalize_comment,
        token_pattern=r"(?u)\b\w+\b",
        ngram_range=(1, 2),
        min_df=2,
    )
    model = make_pipeline(vectorizer, LogisticRegression(C=1.0, max_iter=1000))
    model.fit(train_comments, train_labels)
    print_scores("TF-IDF + logistic regression", dev_labels, model.predict(dev_comments))
    print(f"  Vocabulary size {len(vectorizer.vocabulary_)}")


if __name__ == "__main__":
    main()
