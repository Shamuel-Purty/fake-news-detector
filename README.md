Fake News Detection System

A Machine Learning-based Fake News Detection System developed using Python, Scikit-learn and Flask.

1. Project Overview

This project classifies news articles into two categories: Fake News and Real News using supervised machine learning techniques.

It uses the WELFake dataset to train and evaluate multiple classification algorithms. The best-performing model is integrated into a Flask web application that allows users to enter news text and receive a prediction.

2. Objectives

* Detect patterns associated with fake and real news articles.
* Apply Natural Language Processing techniques to clean and prepare text.
* Convert text into numerical features using TF-IDF.
* Compare multiple machine learning algorithms.
* Develop a simple web interface for news classification.

3. Technologies Used

* Python
* Pandas and NumPy
* Scikit-learn
* TF-IDF Vectorization
* Flask
* HTML and CSS
* Joblib

4. Dataset

The project uses the WELFake dataset, which contains news articles with labels.

* Label 0: Fake News
* Label 1: Real News

5. Methodology

1. Dataset collection and loading.
2. Data cleaning and duplicate removal.
3. Text preprocessing and normalization.
4. TF-IDF feature extraction using unigrams and bigrams.
5. Train-test split using an 80:20 ratio.
6. Training and comparison of four machine learning algorithms.
7. Selection of the best-performing model.
8. Integration with Flask for user interaction.

6. Machine Learning Algorithms

* Multinomial Naive Bayes
* Logistic Regression
* Random Forest
* Linear Support Vector Machine (SVM)

7. Model Performance

The best-performing configuration was Linear SVM without English stopword removal.

* Accuracy: 96.48%
* F1-score for the Real News class: 96.11%

These results are based on the project’s held-out test dataset and do not guarantee equivalent performance on real-world news.

8. Application Features

* User-friendly web interface.
* News text input.
* Basic input validation.
* Automatic text preprocessing.
* Fake News or Real News prediction.

9. Project Structure

Fake-News-Detection/
├── app/
├── models/
├── src/
├── reports/
├── data/
├── requirements.txt
├── README.md
└── .gitignore

10. How to Run the Project

Clone the repository:

git clone YOUR_GITHUB_REPOSITORY_URL
cd Fake-News-Detection

Create and activate a virtual environment:

python -m venv venv
venv\Scripts\activate

Install dependencies:

pip install -r requirements.txt

Run the Flask application:

python app/app.py

Open the following address in your browser:

http://127.0.0.1:5000/

Note: The trained Linear SVM model and TF-IDF vectorizer must be present in the expected models/experiments/no_stopwords/ directory. The dataset is not required to run the already-trained Flask application.

11. Limitations and Future Scope

The system identifies textual patterns learned from the training dataset. It does not independently verify the factual accuracy of news claims.

Future improvements may include:

* Integration with fact-checking APIs.
* Article URL extraction.
* External news-source verification.
* Support for additional languages.
* More advanced NLP models.

12. Disclaimer

This project is developed for educational and academic purposes. Its predictions should not be treated as definitive proof that a news article is true or false.