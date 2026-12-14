# Machine Learning Projects

## 1. Spam Classifier
TF-IDF (words and word pairs) with Naive Bayes and Linear SVM, compared on a 20% hold-out set.

| Model | Accuracy | Spam precision | Spam recall |
|---|---|---|---|
| Naive Bayes | 98.65% | 1.000 | 0.893 |
| Linear SVM | 98.07% | 0.959 | 0.885 |

Data: SMS Spam Collection (UCI), duplicates removed. These are SMS messages, not emails, so accuracy on real email will likely differ.

    python spam-classifier/spam_classifier.py
    python spam-classifier/spam_classifier.py "You have won a free prize"

## 2. Handwritten Digit Recognizer
A CNN (two convolution and pooling blocks, dropout, dense layer) trained for 5 epochs on MNIST.
Test accuracy: **98.99%**.

    python digit-recognizer/digit_recognizer.py

![Sample predictions](digit-recognizer/sample_predictions.png)

## Setup
    pip install -r requirements.txt
