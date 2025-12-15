from flask import Flask, render_template, request
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import os

# Absolute path of this file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Explicit templates folder
TEMPLATE_DIR = os.path.join(BASE_DIR, "templates")

print("Using template folder:", TEMPLATE_DIR)

app = Flask(__name__, template_folder=TEMPLATE_DIR)

# Load dataset
data = pd.read_csv("spam.csv", sep="\t", header=None, names=["label", "message"])
data["label"] = data["label"].map({"ham": 0, "spam": 1})

# Train model
X_train, X_test, y_train, y_test = train_test_split(
    data["message"], data["label"], test_size=0.2, random_state=42
)

vectorizer = TfidfVectorizer(stop_words="english")
X_train_vec = vectorizer.fit_transform(X_train)

model = MultinomialNB()
model.fit(X_train_vec, y_train)

@app.route("/", methods=["GET", "POST"])
def home():
    result = ""
    if request.method == "POST":
        msg = request.form.get("message", "")
        msg_vec = vectorizer.transform([msg])
        prediction = model.predict(msg_vec)
        result = "SPAM ❌" if prediction[0] == 1 else "NOT SPAM ✅"
    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
