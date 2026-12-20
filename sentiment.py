"""
Roman Urdu Sentiment Analysis
A beginner-friendly ML project by Muhammad Jamshaid Rasool.

It trains a Naive Bayes classifier (written in pure Python, no libraries
needed) to predict whether a Roman Urdu sentence is positive or negative.

Run:  python3 sentiment.py
"""

import csv
import math
import re
from collections import Counter, defaultdict


def tokenize(text):
    """Lowercase the text and split it into words."""
    return re.findall(r"[a-z]+", text.lower())


def load_data(path="data.csv"):
    rows = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append((row["text"], row["label"]))
    return rows


class NaiveBayes:
    def __init__(self):
        self.class_counts = Counter()
        self.word_counts = defaultdict(Counter)
        self.vocab = set()

    def train(self, rows):
        for text, label in rows:
            self.class_counts[label] += 1
            for word in tokenize(text):
                self.word_counts[label][word] += 1
                self.vocab.add(word)

    def predict(self, text):
        words = tokenize(text)
        total_docs = sum(self.class_counts.values())
        best_label, best_score = None, None
        for label in self.class_counts:
            # Start with how common this class is (prior probability)
            score = math.log(self.class_counts[label] / total_docs)
            total_words = sum(self.word_counts[label].values())
            for word in words:
                # Laplace smoothing: +1 so unseen words do not break the math
                count = self.word_counts[label][word] + 1
                score += math.log(count / (total_words + len(self.vocab)))
            if best_score is None or score > best_score:
                best_label, best_score = label, score
        return best_label


def main():
    rows = load_data()
    # Simple split: every 5th sentence is used for testing, rest for training
    test = rows[::5]
    train = [row for i, row in enumerate(rows) if i % 5 != 0]

    model = NaiveBayes()
    model.train(train)

    # Confusion matrix: "positive" is the positive class
    tp = tn = fp = fn = 0
    for text, label in test:
        predicted = model.predict(text)
        if label == "positive" and predicted == "positive":
            tp += 1  # True Positive: sahi pakra
        elif label == "negative" and predicted == "negative":
            tn += 1  # True Negative: sahi chhora
        elif label == "negative" and predicted == "positive":
            fp += 1  # False Positive: galat alarm
        else:
            fn += 1  # False Negative: miss kar diya

    correct = tp + tn
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0

    print(f"Training sentences: {len(train)}")
    print(f"Test sentences:     {len(test)}")
    print(f"Accuracy:           {correct}/{len(test)} = {correct / len(test):.0%}")
    print(f"Confusion matrix:   TP={tp}  TN={tn}  FP={fp}  FN={fn}")
    print(f"Precision:          {precision:.0%}  (jo positive kaha, kitna sahi tha)")
    print(f"Recall:             {recall:.0%}  (asal positive kitne pakray)")
    print(f"F1-score:           {f1:.0%}  (precision aur recall ka balance)")
    print()
    print("Try your own sentences (type 'quit' to stop):")
    while True:
        try:
            text = input("> ").strip()
        except EOFError:
            break
        if not text or text.lower() == "quit":
            break
        print("  Sentiment:", model.predict(text))


if __name__ == "__main__":
    main()
