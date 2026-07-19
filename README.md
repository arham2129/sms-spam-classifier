# SMS Spam Classifier

Classical ML text classification on the [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (5,574 labeled messages, 13.4% spam). Compares TF-IDF + Logistic Regression against Multinomial Naive Bayes with a stratified 80/20 train/test split.

## Results (held-out test set, n=1,115)

| Model | Spam Precision | Spam Recall | Spam F1 | Accuracy |
|---|---|---|---|---|
| Logistic Regression (TF-IDF, balanced) | 0.919 | 0.919 | 0.919 | 0.978 |
| **Multinomial Naive Bayes (TF-IDF)** | **0.978** | 0.879 | **0.926** | **0.981** |

![Confusion matrix](confusion_matrix.png)

## Design decisions

- **TF-IDF with 1–2 grams, sublinear TF, min_df=2** — bigrams capture spam phrasings ("free entry", "txt stop") that unigrams miss; `min_df=2` prunes one-off tokens (phone numbers, typos) that would otherwise inflate the vocabulary and overfit.
- **Stratified split** — spam is only 13.4% of the data; stratification keeps the class ratio identical in train and test so metrics are comparable.
- **Spam F1 as the selection metric, not accuracy** — with 86.6% ham, a model that predicts "ham" for everything scores 0.866 accuracy while catching zero spam. F1 on the minority class is the honest number.
- **Precision/recall trade-off is a product decision** — NB has higher precision (fewer legitimate messages flagged), LogReg higher recall (more spam caught). For an SMS inbox, false positives (lost real messages) are costlier, favoring NB.

## Run it

```bash
pip install -r requirements.txt
# dataset ships in the repo (SMSSpamCollection, tab-separated)
python train.py                      # trains both models, saves best + confusion matrix
python predict.py "WINNER!! Claim your free prize now"
# -> SPAM  (spam probability: 0.999)
```

## Files

```
train.py               # training + evaluation, saves model.joblib and confusion_matrix.png
predict.py             # CLI inference on a single message
SMSSpamCollection      # UCI dataset (tab-separated: label \t text)
requirements.txt
```

## Limitations / next steps

- No cross-validation or hyperparameter search — single split; adding `GridSearchCV` over `C`, `alpha`, and n-gram range is the obvious next step.
- English-only stop words; the dataset mixes in Singlish, which TF-IDF handles only incidentally.
- A linear-kernel SVM and a fine-tuned DistilBERT baseline would bracket this from both directions (simpler and heavier).
