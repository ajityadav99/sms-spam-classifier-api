# SMS Spam Classifier API

![CI](https://github.com/ajityadav99/sms-spam-classifier-api/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-NLP-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED)

This project builds a text classifier that flags SMS messages as **spam or ham** (legitimate). It is served as a **REST API** that also says **which words drove each decision**. The project runs end to end: checksum-verified data download, model comparison, a FastAPI service, Docker and CI.

## Highlights

- **Two kinds of text features:** word uni- and bi-grams plus character 3-5-grams. The character features catch obfuscated spam such as `fr33` or `txt NOW` that word tokens miss.
- **Model comparison with cross-validation:** Multinomial Naive Bayes, Logistic Regression and a calibrated linear SVM are compared with stratified 5-fold CV.
- **A metric suited to imbalanced data:** only 13% of messages are spam, so models are compared on **average precision** (PR-AUC) rather than accuracy. A model that labels everything "ham" would already score 87% accuracy.
- **Explainable predictions:** every response lists the words in the message that pushed it towards spam.
- **Reproducible and secure data pipeline:** the dataset is downloaded at build time and verified against a pinned SHA-256 checksum, so raw data never sits in the repo.
- **Production-style serving:** typed schemas, input-length limits, a batch endpoint, a health check, a non-root Docker image, and CI that trains, tests and builds the image.

## Results

The data is 5,574 messages, split 80/20 into training and test sets with stratification. The exact numbers are in [`reports/metrics.json`](reports/metrics.json).

| Model | CV average precision | CV F1 | CV precision | CV recall |
|---|---:|---:|---:|---:|
| naive bayes | 0.981 | 0.961 | 0.978 | 0.945 |
| logistic regression | 0.987 | 0.959 | 0.982 | 0.937 |
| **linear SVM (calibrated)** | **0.988** | 0.958 | 0.983 | 0.935 |

**Held-out test set (linear SVM):** average precision **0.988**, precision **100%** (0 of 966 legitimate messages wrongly flagged), recall **96%** (143 of 149 spam messages caught), F1 **0.980**.

In a spam filter, a false positive (hiding a real message from a friend) is worse than letting one spam message through. The model makes **zero** false positives on the test set.

| Precision-recall curve | Confusion matrix |
|---|---|
| ![PR curve](reports/figures/precision_recall.png) | ![Confusion matrix](reports/figures/confusion_matrix.png) |

![Top spam terms](reports/figures/top_spam_terms.png)

## Quick start

```bash
git clone https://github.com/ajityadav99/sms-spam-classifier-api.git
cd sms-spam-classifier-api
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

python -m src.train          # downloads data, compares models, saves models/model.joblib
pytest -q                    # runs the API tests
uvicorn app.main:app --reload
```

Open **http://127.0.0.1:8000/docs** for interactive Swagger docs.

### With Docker

```bash
docker build -t sms-spam-api .
docker run -p 8000:8000 sms-spam-api
```

## API

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Liveness check, and whether the model is loaded |
| GET | `/model-info` | Model name, threshold and test metrics |
| POST | `/predict` | Classify one message, with an explanation |
| POST | `/predict/batch` | Classify up to 500 messages |

```bash
curl -X POST http://127.0.0.1:8000/predict \
     -H "Content-Type: application/json" \
     -d @examples/sample_request.json
```

```json
{
  "label": "spam",
  "spam_probability": 0.9998,
  "top_spam_tokens": [
    {"token": "txt", "weight": 0.1371},
    {"token": "won", "weight": 0.1015},
    {"token": "free", "weight": 0.0999},
    {"token": "have won", "weight": 0.0983},
    {"token": "you have", "weight": 0.0903}
  ]
}
```

## Project structure

```
├── app/main.py               FastAPI service
├── src/download_data.py      dataset download with SHA-256 check
├── src/model.py              feature pipeline, candidate models, explanations
├── src/train.py              training, model comparison, figures
├── tests/test_api.py         API and model-quality tests
├── reports/                  metrics.json and figures
├── Dockerfile                self-contained image (downloads and trains at build)
└── .github/workflows/ci.yml  CI: train, test, docker build
```

## Limitations and next steps

- The dataset is from 2011 and mostly UK English, so modern spam (crypto, delivery scams, links behind URL shorteners) is under-represented. Retraining on recent data would be the first step before real use.
- The threshold stays at 0.5. A product team would choose it from the precision-recall curve to fit its own tolerance for false positives.
- A small transformer (DistilBERT) would be a natural comparison. It's planned for a later project.

## Dataset

T. A. Almeida and J. M. Gómez Hidalgo, *SMS Spam Collection*, UCI Machine Learning Repository (CC BY 4.0).

## License

MIT
