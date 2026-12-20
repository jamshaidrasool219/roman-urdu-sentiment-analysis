# Roman Urdu Sentiment Analysis

A beginner-friendly machine learning project that predicts whether a
Roman Urdu sentence is **positive** or **negative**.

Built by **Muhammad Jamshaid Rasool** — ADP in Artificial Intelligence,
UET Model Town, Lahore.

## Why this project?

Most sentiment analysis tools work for English. In Pakistan, people write
every day in Roman Urdu (Urdu written in English letters), for example on
WhatsApp and social media. This project is a small first step toward
understanding that text with machine learning.

## How it works

- `data.csv` — 60 hand-written Roman Urdu sentences, labelled
  `positive` (30) or `negative` (30)
- `sentiment.py` — a Naive Bayes classifier written in pure Python
  (no external libraries needed)
  - Tokenizes text into words
  - Learns how often each word appears in positive vs negative sentences
  - Uses Laplace smoothing so unseen words do not break the model
  - Splits data into training and test sets and reports accuracy

## Run it

```bash
python3 sentiment.py
```

Then type your own Roman Urdu sentence, for example:

```
> ye khana boht mazay ka hai
  Sentiment: positive
> traffic boht zyada tha dair ho gayi
  Sentiment: negative
```

## Results (12 test sentences: 6 positive, 6 negative)

- Accuracy: 11/12 = 92%
- Confusion matrix: TP=6, TN=5, FP=1, FN=0
- Precision: 86%, Recall: 100%, F1-score: 92%

The test set is balanced (6 positive, 6 negative), so the 92% accuracy
is not an "accuracy trap" from guessing the majority class. The one
mistake was a false positive: a negative sentence predicted as positive.

## What I learned

- How Naive Bayes classification works, step by step
- Train/test split and measuring accuracy
- Confusion matrix (TP/TN/FP/FN) and precision, recall and F1-score —
  why accuracy alone is not enough
- Why low-resource languages like Roman Urdu need their own datasets

## Future improvements

- Add more sentences (500+) from real Roman Urdu text
- Try scikit-learn models (Logistic Regression, SVM) and compare
- Add a neutral class
- Handle spelling variations, e.g. "boht" / "bahut" / "bht"
