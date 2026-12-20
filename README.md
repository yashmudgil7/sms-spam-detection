# SMS Spam Detection

An end-to-end machine learning pipeline that classifies SMS messages as **spam** or **ham** (not spam), with a Streamlit web app for real-time classification.

## Results

The deployed model is a **Multinomial Naive Bayes** classifier on TF-IDF features, evaluated on a held-out test set (20% split, `random_state=2`):

| Metric | Score |
|---|---|
| Accuracy | 97.10% |
| Precision | 100% |
| Recall | 76.19% |
| F1-score | 86.49% |

![Confusion matrix](assets/confusion-matrix.png)

Confusion matrix on the test set: 908 ham and 96 spam messages classified correctly, with **zero false positives** (no genuine message flagged as spam) — important for a spam filter, where blocking a real message is costlier than missing a spam.

### Model comparison

Six classifiers were trained and compared in the notebook. Multinomial Naive Bayes was selected for deployment because of its perfect precision:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| **Naive Bayes (deployed)** | **97.10** | **100.00** | **76.19** | **86.49** |
| Support Vector Machine | 97.29 | 99.00 | 78.57 | 87.61 |
| Random Forest | 97.20 | 97.09 | 79.37 | 87.34 |
| Logistic Regression | 95.16 | 97.50 | 61.90 | 75.73 |
| Decision Tree | 94.78 | 80.00 | 76.19 | 78.05 |
| K-Nearest Neighbors | 91.88 | 100.00 | 33.33 | 50.00 |

## How it works

1. **Data cleaning** — load the SMS Spam Collection, drop duplicate messages (5,574 → 5,169 rows)
2. **EDA** — message length analysis, word clouds and most-common-word charts for spam vs ham
3. **Text preprocessing** — tokenization, punctuation and digit removal, lowercasing, English stopword removal, Porter stemming
4. **Feature extraction** — TF-IDF vectorizer (`max_features=3000`)
5. **Model training** — Multinomial Naive Bayes, compared against Gaussian/Bernoulli Naive Bayes, Logistic Regression, SVM, Random Forest, Decision Tree and KNN
6. **Deployment** — trained model and vectorizer saved with pickle; Streamlit app applies the identical preprocessing and predicts in real time

## Tech stack

Python · NLP (NLTK) · Scikit-learn · Pandas · Streamlit · Matplotlib · Seaborn

## Dataset

[SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) from the UCI Machine Learning Repository — 5,574 SMS messages labeled spam or ham.

The dataset is not committed to this repository. To retrain the model, download it from the link above and place the extracted `SMSSpamCollection` file in the project root (the notebook also extracts `sms+spam+collection.zip` automatically if you place the zip there instead).

## Run the app

```bash
git clone https://github.com/yashmudgil7/sms-spam-detection.git
cd sms-spam-detection
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL Streamlit prints, type a message, and click **Predict**.

## Retrain the model

Open `sms_spam_detection.ipynb` and run all cells (with `SMSSpamCollection` in the project root). The notebook cleans the data, trains and compares the models, and regenerates `model.pkl` and `vectorizer.pkl`.

## Project structure

```
sms-spam-detection/
├── app.py                    # Streamlit web app
├── sms_spam_detection.ipynb  # Training notebook (EDA → preprocessing → models)
├── model.pkl                 # Trained Multinomial Naive Bayes model
├── vectorizer.pkl            # Fitted TF-IDF vectorizer
├── requirements.txt
├── assets/
│   └── confusion-matrix.png
├── LICENSE
└── README.md
```

## Author

**Yash Mudgil** — BTech CSE '27, Sharda University
[LinkedIn](https://www.linkedin.com/in/yashmudgil7) · [GitHub](https://github.com/yashmudgil7)

## License

This project is licensed under the [MIT License](LICENSE).
