# SMS Spam Classifier

Classical ML text classification on the [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection). The bundled file yields 5,572 rows. Removing 403 repeated message texts leaves 5,169 unique messages, of which 12.6% are spam.

## Results

A stratified split holds back 1,034 messages for the final test. The remaining 4,135 messages are split into 3,308 training examples and 827 validation examples.

| Model | Validation spam precision | Validation spam recall | Validation spam F1 |
|---|---|---|---|
| Logistic regression | 0.928 | 0.865 | 0.896 |
| Multinomial Naive Bayes | 0.944 | 0.817 | 0.876 |

Logistic regression had the higher validation spam F1. After refitting on all 4,135 development messages, it achieved **97.8% accuracy** on the held-out test set, with spam precision of 0.915, recall of 0.908 and F1 of 0.912.

![Confusion matrix](confusion_matrix.png)

## Design decisions

- **TF-IDF with 1–2 grams, sublinear TF, min_df=2** — bigrams capture spam phrasings ("free entry", "txt stop") that unigrams miss; `min_df=2` prunes one-off tokens (phone numbers, typos) that would otherwise inflate the vocabulary and overfit.
- **Stratified splits** keep the spam proportion similar across training, validation and test data.
- **Validation spam F1** balances precision and recall. Predicting every message as ham would yield about 87.4% accuracy while missing all spam.
- **Trade-off** On validation data, Naive Bayes flagged fewer legitimate messages, while logistic regression caught more spam.

## Run it

```bash
pip install -r requirements.txt
# dataset ships in the repo (SMSSpamCollection, tab-separated)
python train.py                      # trains both models, saves best + confusion matrix
python predict.py "WINNER!! Claim your free prize now"
# -> SPAM  (spam probability: 0.987)
```

## Files

```
train.py               # training + evaluation, saves model.joblib and confusion_matrix.png
predict.py             # CLI inference on a single message
SMSSpamCollection      # UCI dataset (tab-separated: label \t text)
requirements.txt
```

## Limitations / next steps

- No cross-validation or hyperparameter search — one validation split; adding `GridSearchCV` over `C`, `alpha`, and n-gram range is the obvious next step.
- English-only stop words; the dataset mixes in Singlish, which TF-IDF handles only incidentally.
- A linear-kernel SVM and a fine-tuned DistilBERT baseline would bracket this from both directions (simpler and heavier).
