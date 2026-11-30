from flask import Flask, render_template, request
import joblib
import re
from pathlib import Path

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "experiments" / "no_stopwords" / "linear_svm.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "experiments" / "no_stopwords" / "tfidf_vectorizer.pkl"

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)


def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def validate_article(text):
    cleaned = preprocess_text(text)
    words = cleaned.split()

    if len(words) < 10:
        return False, "Please enter a longer article (at least 10 words)."

    if len(cleaned) < 60:
        return False, "The text is too short to analyse."

    unique_ratio = len(set(words)) / len(words)

    if unique_ratio < 0.25:
        return False, "This text appears repetitive or meaningless. Please enter a proper news article."

    return True, cleaned


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    news_text = ""

    if request.method == "POST":
        news_text = request.form.get("news", "").strip()

        if not news_text:
            prediction = "Please enter a news article."
        else:
            valid, result = validate_article(news_text)

            if not valid:
                prediction = result
            else:
                features = vectorizer.transform([result])

                if features.nnz == 0:
                    prediction = "Unable to analyse this text. Please enter a relevant English news article."
                else:
                    label = model.predict(features)[0]
                    prediction = "Fake News" if label == 0 else "Real News"

    return render_template(
        "index.html",
        prediction=prediction,
        news_text=news_text
    )


if __name__ == "__main__":
    app.run(debug=True)