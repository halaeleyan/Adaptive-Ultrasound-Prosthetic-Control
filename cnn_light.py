import os
import json
import time
import argparse

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)


def set_seed(seed):
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_labels(folder):
    y_train = np.load(os.path.join(folder, "y_m_train.npy")).astype(np.int64).ravel()
    y_test = np.load(os.path.join(folder, "y_m_test.npy")).astype(np.int64).ravel()
    return y_train, y_test


def resize_in_batches(x_source, image_size, batch_size=64):
    """Resize mmap-backed ultrasound images in small batches to limit RAM use."""
    n = len(x_source)
    output = np.empty((n, image_size, image_size, 1), dtype=np.float32)

    # Determine scaling from a small sample rather than copying the full source array.
    sample = np.asarray(x_source[:min(32, n)])
    max_value = float(np.max(sample)) if sample.size else 1.0
    scale = 255.0 if max_value > 1.0 else 1.0
    del sample

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch = np.asarray(x_source[start:end])
        if batch.ndim == 3:
            batch = batch[..., np.newaxis]
        elif batch.ndim == 4 and batch.shape[-1] != 1:
            raise ValueError(f"Expected grayscale images with 1 channel; got {batch.shape}")
        batch = tf.convert_to_tensor(batch, dtype=tf.float32)
        batch = tf.image.resize(batch, (image_size, image_size), method="area")
        batch = batch / scale
        output[start:end] = batch.numpy()
        if start == 0 or end == n or end % (batch_size * 10) == 0:
            print(f"  Resized {end}/{n} images")
    return output


def build_cnn(input_shape, num_classes, learning_rate=1e-3, dropout=0.4):
    inputs = tf.keras.layers.Input(shape=input_shape)
    x = inputs
    for filters in [16, 16, 16, 16, 16]:
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.MaxPooling2D(pool_size=2)(x)

    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    outputs = tf.keras.layers.Dense(num_classes)(x)  # logits

    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )
    return model


def main():
    parser = argparse.ArgumentParser(description="Memory-conscious CNN for forearm ultrasound gesture classification")
    parser.add_argument("--root", default=r"D:\Data_Upload")
    parser.add_argument("--mode", choices=["mirror", "perp"], default="mirror")
    parser.add_argument("--subject", default="Subject_1")
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    set_seed(args.seed)
    tf.keras.backend.clear_session()

    folder = os.path.join(args.root, args.mode, args.subject)
    print(f"Loading dataset from: {folder}")
    x_train_raw = np.load(os.path.join(folder, "X_m_train.npy"), mmap_mode="r")
    x_test_raw = np.load(os.path.join(folder, "X_m_test.npy"), mmap_mode="r")
    y_train, y_test = load_labels(folder)

    print("Original training shape:", x_train_raw.shape)
    print("Original testing shape:", x_test_raw.shape)
    print(f"Resizing training images to {args.image_size}x{args.image_size} in batches...")
    x_train = resize_in_batches(x_train_raw, args.image_size)
    print("Resizing test images...")
    x_test = resize_in_batches(x_test_raw, args.image_size)
    del x_train_raw, x_test_raw

    num_classes = int(max(y_train.max(), y_test.max()) + 1)
    x_train_fit, x_val, y_train_fit, y_val = train_test_split(
        x_train,
        y_train,
        test_size=0.1,
        random_state=args.seed,
        stratify=y_train,
        shuffle=True,
    )
    print(f"Training samples: {len(x_train_fit)} | Validation samples: {len(x_val)} | Test samples: {len(x_test)}")
    print(f"Number of classes: {num_classes}")

    model = build_cnn(
        (args.image_size, args.image_size, 1),
        num_classes,
        learning_rate=args.lr,
    )
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=2, restore_best_weights=True
        )
    ]

    print("\nStarting CNN training...")
    start = time.perf_counter()
    history = model.fit(
        x_train_fit,
        y_train_fit,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1,
    )
    training_seconds = time.perf_counter() - start

    print("\nEvaluating on the held-out test set...")
    logits = model.predict(x_test, batch_size=args.batch_size, verbose=1)
    y_pred = np.argmax(logits, axis=1)

    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    labels = np.arange(num_classes)
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    print("\n===== CNN Results =====")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"Training time: {training_seconds:.2f} seconds")

    output_dir = "results_light"
    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, "cnn_mirror_subject1_64px.keras")
    metrics_path = os.path.join(output_dir, "cnn_mirror_subject1_64px.json")
    cm_path = os.path.join(output_dir, "cnn_mirror_subject1_64px_cm.png")
    history_path = os.path.join(output_dir, "cnn_mirror_subject1_64px_history.png")

    model.save(model_path)

    results = {
        "model": "Custom CNN",
        "mode": args.mode,
        "subject": args.subject,
        "image_size": args.image_size,
        "epochs_requested": args.epochs,
        "epochs_completed": len(history.history["loss"]),
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "training_samples": int(len(x_train_fit)),
        "validation_samples": int(len(x_val)),
        "test_samples": int(len(y_test)),
        "accuracy": float(accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "training_time_seconds": float(training_seconds),
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation="nearest")
    plt.title("CNN Confusion Matrix")
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.xticks(labels)
    plt.yticks(labels)
    plt.colorbar()
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=7)
    plt.tight_layout()
    plt.savefig(cm_path, dpi=300)
    plt.close()

    epochs_axis = range(1, len(history.history["loss"]) + 1)
    plt.figure(figsize=(10, 4))
    plt.plot(epochs_axis, history.history["accuracy"], label="Training accuracy")
    plt.plot(epochs_axis, history.history["val_accuracy"], label="Validation accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("CNN Training and Validation Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(history_path, dpi=300)
    plt.close()

    print("\nSaved files:")
    print("Model:", model_path)
    print("Metrics:", metrics_path)
    print("Confusion matrix:", cm_path)
    print("Training history:", history_path)


if __name__ == "__main__":
    main()
