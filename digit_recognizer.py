"""Handwritten digit recognizer: a small CNN trained on MNIST."""
import gzip
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

HERE = Path(__file__).parent
DATA = HERE / "data"
URL = "https://raw.githubusercontent.com/fgnt/mnist/master/"


def load(name, offset):
    path = DATA / name
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL + name, path)
    with gzip.open(path) as f:
        return np.frombuffer(f.read(), np.uint8, offset=offset)


def images(name):
    return load(name, 16).reshape(-1, 28, 28, 1).astype("float32") / 255


tf.keras.utils.set_random_seed(42)
x_train = images("train-images-idx3-ubyte.gz")
y_train = load("train-labels-idx1-ubyte.gz", 8)
x_test = images("t10k-images-idx3-ubyte.gz")
y_test = load("t10k-labels-idx1-ubyte.gz", 8)

model = tf.keras.Sequential([
    layers.Input((28, 28, 1)),
    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dropout(0.4),
    layers.Dense(128, activation="relu"),
    layers.Dense(10, activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(x_train, y_train, epochs=5, batch_size=128, validation_split=0.1, verbose=2)

_, acc = model.evaluate(x_test, y_test, verbose=0)
print(f"Test accuracy: {acc:.4f}")
model.save(HERE / "mnist_cnn.keras")

pred = model.predict(x_test[:10], verbose=0).argmax(axis=1)
fig, axes = plt.subplots(2, 5, figsize=(10, 4.5))
for ax, img, p, t in zip(axes.flat, x_test, pred, y_test):
    ax.imshow(img.squeeze(), cmap="gray")
    ax.set_title(f"predicted {p}, actual {t}")
    ax.axis("off")
plt.tight_layout()
plt.savefig(HERE / "sample_predictions.png", dpi=120)
