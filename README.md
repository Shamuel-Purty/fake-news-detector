# 📰 Fake News Detection System

<p align="center">
  <a href="https://fake-news-detector-io07.onrender.com">
    <img src="https://img.shields.io/badge/🚀_Live_Demo-Open_Website-brightgreen?style=for-the-badge" alt="Live Demo">
  </a>
</p>

A machine learning-based Fake News Detection System built using **Python, Scikit-learn, and Flask**. The application analyzes news article text and predicts whether it is likely to be **Fake News or Real News** based on patterns learned from a training dataset.

🔗 **Live Application:** https://fake-news-detector-io07.onrender.com

---

##  Project Overview

This project uses supervised machine learning techniques to classify news articles into two categories: Fake News and Real News.

The system uses the **WELFake dataset** to train and evaluate multiple classification algorithms. Text is processed using Natural Language Processing techniques and converted into numerical features using TF-IDF vectorization.

The best-performing model is integrated into a Flask web application, allowing users to paste a news article and receive a prediction through a simple web interface.

---

##  Objectives

- Detect patterns associated with fake and real news articles.
- Apply Natural Language Processing techniques to clean and prepare text.
- Convert textual data into numerical features using TF-IDF.
- Train and compare multiple machine learning algorithms.
- Select the best-performing classification model.
- Deploy the trained model through a Flask web application.

---

##  Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data processing and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning algorithms and evaluation |
| TF-IDF | Text feature extraction |
| Flask | Web application framework |
| HTML & CSS | User interface |
| Joblib | Model serialization and loading |

---

##  Dataset

The project uses the **WELFake Dataset**, containing news articles with corresponding labels for fake and real news classification.

| Label | Classification |
|---|---|
| `0` | Fake News |
| `1` | Real News |

The dataset is used for text preprocessing, feature extraction, model training, and performance evaluation.

---

##  Methodology

The project follows the following machine learning workflow:

1. Dataset loading and inspection
2. Data cleaning and duplicate removal
3. Text preprocessing and normalization
4. TF-IDF feature extraction using unigrams and bigrams
5. Train-test split using an 80:20 ratio
6. Training multiple classification algorithms
7. Model evaluation and comparison
8. Selection of the best-performing model
9. Integration with Flask
10. Deployment of the web application

---

##  Machine Learning Algorithms

The following algorithms were trained and evaluated:

- Multinomial Naive Bayes
- Logistic Regression
- Random Forest
- Linear Support Vector Machine (SVM)

The models were compared using classification performance metrics to identify the most suitable configuration.

---

## Model Performance

The best-performing configuration was:

**Linear Support Vector Machine (SVM) — Without English Stopword Removal**

| Metric | Score |
|---|---:|
| Accuracy | **96.48%** |
| F1-Score (Real News Class) | **96.11%** |

These results were obtained using the project's held-out test dataset. Performance on new, real-world news articles may differ.

---

## ✨ Application Features

- Clean and user-friendly web interface
- News article text input
- Basic input validation
- Automatic text preprocessing
- TF-IDF-based feature transformation
- Fake News or Real News prediction
- Machine learning model integration with Flask
- Live web deployment

---

##  Live Demo

Try the application here:

###  [Open Fake News Detector](https://fake-news-detector-io07.onrender.com)

Paste a news article into the text area and click **Analyze News** to receive the model's prediction.

---

##  Project Structure

```text
Fake-News-Detection/
│
├── app/
│   └── app.py
│
├── models/
│
├── src/
│
├── reports/
│
├── data/
│
├── requirements.txt
├── README.md
└── .gitignore
```

*Note: The directory structure above represents the project's main organization.*

---

##  Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Shamuel-Purty/fake-news-detector.git
cd fake-news-detector
```

### 2. Create a Virtual Environment

```bash
python3 -m venv venv
```

### 3. Activate the Virtual Environment

**Linux / macOS**

```bash
source venv/bin/activate
```

**Windows**

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
python app/app.py
```

### 6. Open in Your Browser

Visit:

```text
http://127.0.0.1:5000/
```

---

## Model Requirements

The trained Linear SVM model and TF-IDF vectorizer must be available in the expected model directory:

```text
models/experiments/no_stopwords/
```

The dataset is not required to run the Flask application if the trained model and vectorizer files are already available.

---

## Limitations

- The model identifies patterns learned from its training dataset.
- It does not independently verify the truth of claims.
- Predictions may be inaccurate for unfamiliar topics or writing styles.
- The model may be affected by bias or limitations in the training dataset.
- A prediction should not be considered definitive proof that an article is true or false.

---

## Future Improvements

- Integration with fact-checking APIs
- News article URL extraction
- External source credibility verification
- Multilingual news analysis
- Advanced NLP models and transformer-based approaches
- Improved explainability of predictions
- Additional datasets and model evaluation

---

## Disclaimer

This project is developed for **educational and academic purposes**. The predictions generated by the system are model-based estimates and should not be treated as definitive proof of the authenticity or factual accuracy of any news article.

---

## Author

**Shamuel Purty**

Machine Learning | Python | Web Development

---

 If you find this project interesting, feel free to explore the repository and try the live demo.
