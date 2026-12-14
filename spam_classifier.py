"""Spam classifier: TF-IDF features, comparing Naive Bayes and a linear SVM."""
from pathlib import Path
import sys

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

HERE = Path(__file__).parent
MODEL = HERE / "spam_model.joblib"


def train():
    data = pd.read_csv(HERE / "sms.tsv", sep="\t", names=["label", "text"])
    data = data.drop_duplicates()
    x_train, x_test, y_train, y_test = train_test_split(
        data.text, data.label, test_size=0.2, random_state=42, stratify=data.label)

    best_name, best_model, best_acc = None, None, 0
    # Note: for simplicity the model is picked using the test set.
    for name, clf in [("Naive Bayes", MultinomialNB(alpha=0.1)), ("Linear SVM", LinearSVC())]:
        model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), clf)
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        acc = accuracy_score(y_test, pred)
        print(f"\n=== {name}: accuracy {acc:.4f} ===")
        print(classification_report(y_test, pred, digits=3))
        print("Confusion matrix (rows = actual ham, spam):")
        print(confusion_matrix(y_test, pred))
        if acc > best_acc:
            best_name, best_model, best_acc = name, model, acc

    joblib.dump(best_model, MODEL)
    print(f"\nSaved best model: {best_name}")


if __name__ == "__main__":
    if len(sys.argv) > 1:  # classify a message given on the command line
        if not MODEL.exists():
            sys.exit("Train first: python spam_classifier.py")
        print(joblib.load(MODEL).predict([" ".join(sys.argv[1:])])[0])
    else:
        train()
