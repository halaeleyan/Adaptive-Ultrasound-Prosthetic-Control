
import os
import json
import time
import argparse

import numpy as np
import cv2
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)


def load_arrays(root, mode, subject):
    folder = os.path.join(root, mode, subject)

    x_train = np.load(
        os.path.join(folder, "X_m_train.npy"),
        mmap_mode="r"
    )
    x_test = np.load(
        os.path.join(folder, "X_m_test.npy"),
        mmap_mode="r"
    )
    y_train = np.load(
        os.path.join(folder, "y_m_train.npy")
    ).ravel()
    y_test = np.load(
        os.path.join(folder, "y_m_test.npy")
    ).ravel()

    return x_train, x_test, y_train, y_test


def resize_images(images, indices, size):
    processed = []

    for i in indices:
        img = np.asarray(images[int(i)])

        if img.ndim == 3 and img.shape[-1] == 1:
            img = img[..., 0]
        elif img.ndim == 3 and img.shape[0] == 1:
            img = img[0]

        if img.ndim != 2:
            raise ValueError(
                f"Unexpected image shape: {img.shape}"
            )

        img = cv2.resize(
            img,
            (size, size),
            interpolation=cv2.INTER_AREA
        )

        img = img.astype(np.float32)

        if img.max() > 1.0:
            img /= 255.0

        processed.append(img.reshape(-1))

    return np.stack(processed)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--root", default=r"D:\Data_Upload")
    parser.add_argument("--mode", default="mirror")
    parser.add_argument("--subject", default="Subject_1")
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--C", type=float, default=1.0)

    args = parser.parse_args()

    output_dir = "results_light"
    os.makedirs(output_dir, exist_ok=True)

    print("Loading dataset...")
    x_train, x_test, y_train, y_test = load_arrays(
        args.root, args.mode, args.subject
    )

    print("Original training shape:", x_train.shape)
    print("Original testing shape:", x_test.shape)

    if args.samples > len(y_train):
        raise ValueError("Requested samples exceed training data size.")

    selected_indices, _ = train_test_split(
        np.arange(len(y_train)),
        train_size=args.samples,
        stratify=y_train,
        random_state=42
    )

    print(f"Preparing {len(selected_indices)} training images...")
    X_train = resize_images(
        x_train, selected_indices, args.size
    )
    y_train_selected = y_train[selected_indices]

    print("Preparing test images...")
    X_test = resize_images(
        x_test, np.arange(len(y_test)), args.size
    )

    print("Training data shape:", X_train.shape)
    print("Testing data shape:", X_test.shape)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            kernel="linear",
            C=args.C,
            max_iter=2000
        ))
    ])

    print("\nTraining Linear SVM...")
    start = time.perf_counter()
    model.fit(X_train, y_train_selected)
    training_time = time.perf_counter() - start

    print(f"Training completed in {training_time:.2f} seconds.")

    print("Evaluating model...")
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    labels = np.unique(np.concatenate([y_train, y_test]))
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    print("\n===== Linear SVM Results =====")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"Training time: {training_time:.2f} seconds")

    model_path = os.path.join(
        output_dir, "svc_linear_64px.joblib"
    )
    json_path = os.path.join(
        output_dir, "svc_linear_64px.json"
    )
    cm_path = os.path.join(
        output_dir, "svc_linear_64px_cm.png"
    )

    joblib.dump(model, model_path)

    results = {
        "model": "SVM Linear",
        "mode": args.mode,
        "subject": args.subject,
        "image_size": args.size,
        "training_samples": len(y_train_selected),
        "test_samples": len(y_test),
        "kernel": "linear",
        "C": args.C,
        "accuracy": float(accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "training_time_seconds": float(training_time)
    }

    with open(json_path, "w") as f:
        json.dump(results, f, indent=4)

    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Linear SVM Confusion Matrix")
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.xticks(range(len(labels)), labels)
    plt.yticks(range(len(labels)), labels)
    plt.colorbar()

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=7
            )

    plt.tight_layout()
    plt.savefig(cm_path, dpi=300)
    plt.close()

    print("\nFiles saved in:", output_dir)
    print("Model:", model_path)
    print("Metrics:", json_path)
    print("Confusion matrix:", cm_path)


if __name__ == "__main__":
    main()
