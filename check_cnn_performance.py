
import os
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score

root = r"D:\Data_Upload\mirror\Subject_1"
model_path = r"results_light\cnn_mirror_subject1_64px.keras"

model = tf.keras.models.load_model(model_path)

def load_images(name):
    x = np.load(
        os.path.join(root, f"X_m_{name}.npy"),
        mmap_mode="r"
    )
    y = np.load(
        os.path.join(root, f"y_m_{name}.npy")
    ).ravel()

    images = np.empty(
        (len(y), 64, 64, 1),
        dtype=np.float32
    )

    for start in range(0, len(y), 64):
        end = min(start + 64, len(y))
        batch = np.asarray(x[start:end])

        if batch.ndim == 3:
            batch = batch[..., None]

        batch = tf.image.resize(
            batch,
            (64, 64),
            method="area"
        )

        images[start:end] = batch.numpy() / 255.0

    return images, y

for split in ["train", "test"]:
    X, y = load_images(split)
    predictions = np.argmax(
        model.predict(X, batch_size=32, verbose=0),
        axis=1
    )

    print(
        split.upper(),
        "accuracy:",
        round(accuracy_score(y, predictions) * 100, 2),
        "%"
    )
