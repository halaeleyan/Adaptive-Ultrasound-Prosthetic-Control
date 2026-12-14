
import os
import json
import time
import numpy as np
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Dataset location
ROOT = r"D:\Data_Upload"
MODE = "mirror"
SUBJECT = "Subject_1"

# Experiment settings
IMAGE_STEP = 4       # 224x224 -> 56x56
MAX_TRAIN = 1000
RANDOM_SEED = 42

def load_data():
    folder = os.path.join(ROOT, MODE, SUBJECT)

    X_train = np.load(os.path.join(folder, "X_m_train.npy"))
    X_test = np.load(os.path.join(folder, "X_m_test.npy"))
    y_train = np.load(os.path.join(folder, "y_m_train.npy")).ravel()
    y_test = np.load(os.path.join(folder, "y_m_test.npy")).ravel()

    print("Original training shape:", X_train.shape)
    print("Original testing shape:", X_test.shape)

    # Reduce image dimensions without creating a huge flattened array
    X_train = X_train[:, ::IMAGE_STEP, ::IMAGE_STEP]
    X_test = X_test[:, ::IMAGE_STEP, ::IMAGE_STEP]

    X_train = X_train.reshape(len(X_train), -1).astype(np.float32)
    X_test = X_test.reshape(len(X_test), -1).astype(np.float32)

    # Normalize pixel values if stored as 8-bit intensity
    if X_train.max() > 1:
        X_train /= 255.0
        X_test /= 255.0

    return X_train, y_train, X_test, y_test


def balanced_sample(X, y, max_samples):
    rng = np.random.default_rng(RANDOM_SEED)
    classes = np.unique(y)
    per_class = max_samples // len(classes)

    selected = []

    for label in classes:
        indices = np.where(y == label)[0]
        count = min(per_class, len(indices))
        selected.extend(rng.choice(indices, count, replace=False))

    selected = np.array(selected)
    rng.shuffle(selected)

    return X[selected], y[selected]


def main():
    os.makedirs("results_light", exist_ok=True)

    print("Loading and resizing data...")
    X_train, y_train, X_test, y_test = load_data()

    print("Resized training shape:", X_train.shape)
    print("Resized testing shape:", X_test.shape)

    X_train, y_train = balanced_sample(X_train, y_train, MAX_TRAIN)

    print("Training samples selected:", len(X_train))
    print("Training SVM...")

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            kernel="rbf",
            C=10,
            gamma="scale",
            cache_size=512
        ))
    ])

    start = time.time()
    model.fit(X_train, y_train)
    training_seconds = time.time() - start

    print("Training finished in", round(training_seconds, 2), "seconds")

    print("Evaluating test set...")
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    print("\n===== SVM RESULTS =====")
    print("Test Accuracy:", round(accuracy, 4))
    print("Macro Precision:", round(precision, 4))
    print("Macro Recall:", round(recall, 4))
    print("Macro F1:", round(f1, 4))
    print("Training time:", round(training_seconds, 2), "seconds")

    # Save trained model
    import joblib
    joblib.dump(model, "results_light/svm_rbf_model.joblib")

    # Save metrics
    metrics = {
        "model": "SVM RBF",
        "dataset": "Forearm Ultrasound Gestures",
        "mode": MODE,
        "subject": SUBJECT,
        "image_size": "56x56",
        "training_samples": int(len(X_train)),
        "testing_samples": int(len(X_test)),
        "accuracy": float(accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "training_time_seconds": float(training_seconds)
    }

    with open("results_light/metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    # Save confusion matrix
    labels = np.unique(np.concatenate([y_test, y_pred]))
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=labels
    )
    display.plot(cmap="Blues", xticks_rotation=45)
    plt.title("SVM RBF - Confusion Matrix")
    plt.tight_layout()
    plt.savefig("results_light/confusion_matrix.png", dpi=200)
    plt.close()

    print("\nAll results saved in results_light/")
    print("Experiment completed.")


if __name__ == "__main__":
    main()
