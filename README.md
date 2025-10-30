# 🍽️ Restaurant Review Sentiment Classifier

A machine learning project that predicts whether a restaurant review expresses positive or negative sentiment. Built with Python, scikit-learn, and Streamlit, this app demonstrates a full NLP pipeline from preprocessing to deployment.

## 🚀 Demo

Try the live app: 

![App Screenshot](Positive.png)

![App Screenshot](Negative.png)

---

## 📦 Features

- Text preprocessing with NLTK (stopword removal, stemming)
- TF-IDF vectorization for feature extraction
- Sentiment classification using Random Forest
- Streamlit UI with styled background and emoji feedback
- Model and vectorizer saved via pickle for reuse

---

## 🧠 Workflow Overview

```mermaid
graph TD;
    A[Raw Reviews] --> B[Text Cleaning];
    B --> C[Stemming + Stopword Removal];
    C --> D[TF-IDF Vectorization];
    D --> E[Train-Test Split];
    E --> F[Random Forest Classifier];
    F --> G[Model Evaluation];
    G --> H[Streamlit Deployment];
```

---

## 📁 Project Structure

```
Restaurant_Review_Classifier/
│
├── sentiment_model.pkl          # Trained Random Forest model
├── tfidf_vectorizer.pkl         # Fitted TF-IDF vectorizer
├── new_dataset.csv              # Duplicated dataset for demo
├── Restaurant_Reviews.tsv       # Original dataset
├── app.py                       # Streamlit app
└── README.md                    # Project documentation
```

---

## 🧪 How to Run Locally

### 1. Clone the repo

```bash
git clone [link]
```

### 2. Launch the app

```bash
streamlit run app.py
```

---

## 📊 Model Performance

| Metric           | Score |
|------------------|-------|
| Accuracy         | 0.945 |
| Train Accuracy   | 0.9975|
| Test Accuracy    | 0.945 |
| Confusion Matrix | See console output |

---

## 🛠️ Tech Stack

- Python 🐍
- scikit-learn
- NLTK
- pandas, numpy
- Streamlit
- matplotlib (optional for future visualizations)

---

## 📚 Dataset

- Source: [Restaurant_Reviews.tsv]
- Format: Tab-separated values with two columns:
  - `Review`: Text of the review
  - `Liked`: Binary label (1 = liked, 0 = not liked)

---

## 🙋‍♂️ Author

**Aleem** — Passionate about making ML workflows accessible for beginners.  
Connect on [LinkedIn](https://www.linkedin.com/in/aleem-shaikh-377a9a2b7/) 
---
