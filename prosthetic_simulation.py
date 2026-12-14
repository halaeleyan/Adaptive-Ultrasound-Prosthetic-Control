import os
import json
import time
import joblib
import cv2
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation, PillowWriter
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# --------------------------------------------------
# 1. Paths and settings
# --------------------------------------------------

DATA_DIR = r"D:\Data_Upload\mirror\Subject_1"
MODEL_PATH = r"results_light\svc_linear_64px.joblib"
OUTPUT_DIR = "prosthetic_results"

IMAGE_SIZE = 64

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------------------------
# 2. Official gesture class mapping
# --------------------------------------------------

GESTURE_NAMES = {
    0: "IndFlex",
    1: "MidFlex",
    2: "RinFlex",
    3: "PinFlex",
    4: "IndPinch",
    5: "IndMidPinch",
    6: "IndMidRinPinch",
    7: "AllPinch",
    8: "MidRinPinch",
    9: "Fist",
    10: "Hook",
    11: "Open"
}

GESTURE_DESCRIPTIONS = {
    0: "Index finger flexion",
    1: "Middle finger flexion",
    2: "Ring finger flexion",
    3: "Pinky finger flexion",
    4: "Index pinch",
    5: "Index-middle pinch",
    6: "Index-middle-ring pinch",
    7: "All-finger pinch",
    8: "Middle-ring pinch",
    9: "Fist",
    10: "Hook",
    11: "Open hand"
}

# --------------------------------------------------
# 3. Load trained SVM model
# --------------------------------------------------

print("Loading trained Linear SVM model...")

model = joblib.load(MODEL_PATH)

# --------------------------------------------------
# 4. Load test dataset
# --------------------------------------------------

print("Loading test dataset...")

X_test = np.load(
    os.path.join(DATA_DIR, "X_m_test.npy"),
    mmap_mode="r"
)

y_test = np.load(
    os.path.join(DATA_DIR, "y_m_test.npy")
).ravel()

print("Test images:", len(X_test))
print("Test labels:", len(y_test))

# --------------------------------------------------
# 5. Image preprocessing
# --------------------------------------------------

def prepare_images(images, size):

    processed = []

    for i in range(len(images)):

        img = np.asarray(images[i])

        if img.ndim == 3 and img.shape[-1] == 1:
            img = img[..., 0]

        elif img.ndim == 3 and img.shape[0] == 1:
            img = img[0]

        if img.ndim != 2:
            raise ValueError(
                f"Unexpected image shape at index {i}: {img.shape}"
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


print("Preprocessing test images...")

X_features = prepare_images(X_test, IMAGE_SIZE)

print("Prepared data shape:", X_features.shape)

# --------------------------------------------------
# 6. SVM prediction
# --------------------------------------------------

print("Predicting gestures...")

start_time = time.perf_counter()

y_pred = model.predict(X_features)

prediction_time = time.perf_counter() - start_time

accuracy = accuracy_score(y_test, y_pred)

print("\n========== LINEAR SVM RESULTS ==========")

print(f"Test accuracy: {accuracy * 100:.2f}%")

print(
    f"Prediction time for {len(y_test)} images: "
    f"{prediction_time:.2f} seconds"
)

print("\nClassification report:")

class_ids = list(range(12))

class_labels = [
    f"{i}: {GESTURE_NAMES[i]}"
    for i in class_ids
]

print(
    classification_report(
        y_test,
        y_pred,
        labels=class_ids,
        target_names=class_labels,
        zero_division=0
    )
)

# --------------------------------------------------
# 7. Gesture recognition functions
# --------------------------------------------------

def get_gesture_name(class_id):

    class_id = int(class_id)

    return GESTURE_NAMES.get(
        class_id,
        f"Unknown class {class_id}"
    )


def get_finger_states(class_id):

    """
    Finger order:
    Thumb, Index, Middle, Ring, Pinky

    0 = extended
    1 = flexed

    These are illustrative visual states.
    """

    states = {

        0: [0.15, 1.00, 0.05, 0.05, 0.05],

        1: [0.15, 0.05, 1.00, 0.05, 0.05],

        2: [0.15, 0.05, 0.05, 1.00, 0.05],

        3: [0.15, 0.05, 0.05, 0.05, 1.00],

        4: [0.75, 0.85, 0.05, 0.05, 0.05],

        5: [0.80, 0.85, 0.85, 0.05, 0.05],

        6: [0.85, 0.85, 0.85, 0.85, 0.05],

        7: [1.00, 0.90, 0.90, 0.90, 0.90],

        8: [0.80, 0.05, 0.85, 0.85, 0.05],

        9: [1.00, 1.00, 1.00, 1.00, 1.00],

        10: [0.20, 0.90, 0.90, 0.90, 0.10],

        11: [0.05, 0.00, 0.00, 0.00, 0.00]
    }

    return states.get(
        int(class_id),
        [0, 0, 0, 0, 0]
    )


# --------------------------------------------------
# 8. Draw prosthetic hand
# --------------------------------------------------

def draw_hand(ax, class_id):

    states = get_finger_states(class_id)

    ax.clear()

    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-1.0, 4.3)

    ax.set_aspect("equal")
    ax.axis("off")

    # Palm

    palm = plt.Rectangle(
        (-0.85, 0.0),
        1.7,
        1.55,
        linewidth=2,
        edgecolor="black",
        facecolor="lightgray"
    )

    # Wrist

    wrist = plt.Rectangle(
        (-0.42, -0.75),
        0.84,
        0.75,
        linewidth=2,
        edgecolor="black",
        facecolor="silver"
    )

    ax.add_patch(palm)
    ax.add_patch(wrist)

    # Finger starting positions

    roots = [
        (-0.78, 0.95),
        (-0.62, 1.45),
        (-0.20, 1.55),
        (0.23, 1.55),
        (0.62, 1.43)
    ]

    lengths = [
        [0.48, 0.40, 0.30],
        [0.55, 0.48, 0.36],
        [0.65, 0.53, 0.40],
        [0.58, 0.48, 0.36],
        [0.46, 0.40, 0.30]
    ]

    for finger_idx, ((x, y), seg_lengths) in enumerate(
        zip(roots, lengths)
    ):

        flex = float(states[finger_idx])

        if finger_idx == 0:

            base_angle = 2.45 - 0.95 * flex
            curl = 0.45 * flex

        else:

            base_angle = (
                np.pi / 2 - 0.12 * (finger_idx - 2)
            )

            curl = 1.45 * flex

        points = [(x, y)]

        angle = base_angle

        for segment_idx, seg_len in enumerate(seg_lengths):

            if segment_idx > 0:

                angle -= curl * (
                    0.75 if segment_idx == 1 else 0.55
                )

            x += seg_len * np.cos(angle)
            y += seg_len * np.sin(angle)

            points.append((x, y))

        px, py = zip(*points)

        ax.plot(
            px,
            py,
            linewidth=7,
            solid_capstyle="round",
            color="dimgray"
        )

        ax.scatter(
            [points[-1][0]],
            [points[-1][1]],
            s=55,
            color="black",
            zorder=5
        )

    name = get_gesture_name(class_id)

    description = GESTURE_DESCRIPTIONS[int(class_id)]

    ax.set_title(
        f"Predicted gesture: {name}\n{description}",
        fontsize=12,
        pad=12
    )


# --------------------------------------------------
# 9. Select representative predictions
# --------------------------------------------------

selected_indices = []

seen_classes = set()

for idx, predicted_class in enumerate(y_pred):

    predicted_class = int(predicted_class)

    if (
        predicted_class not in seen_classes
        and predicted_class in GESTURE_NAMES
    ):

        selected_indices.append(idx)

        seen_classes.add(predicted_class)

    if len(seen_classes) == len(GESTURE_NAMES):
        break


if not selected_indices:

    raise RuntimeError(
        "The classifier did not predict any known gesture classes."
    )


# --------------------------------------------------
# 10. Run prosthetic hand simulation
# --------------------------------------------------

simulation_results = []

print("\n========== PROSTHETIC HAND SIMULATION ==========")

for idx in selected_indices:

    predicted_class = int(y_pred[idx])

    actual_class = int(y_test[idx])

    predicted_gesture = get_gesture_name(predicted_class)

    actual_gesture = get_gesture_name(actual_class)

    correct = predicted_class == actual_class

    result = {

        "sample_index": int(idx),

        "predicted_class": predicted_class,

        "predicted_gesture": predicted_gesture,

        "actual_class": actual_class,

        "actual_gesture": actual_gesture,

        "correct": bool(correct),

        "visual_hand_state": get_finger_states(predicted_class)
    }

    simulation_results.append(result)

    print(
        f"Sample {idx} | "
        f"Predicted: {predicted_gesture} | "
        f"Actual: {actual_gesture} | "
        f"Correct: {correct}"
    )


# --------------------------------------------------
# 11. Save simulation results
# --------------------------------------------------

results = {

    "model": "Linear SVM",

    "dataset": "mirror / Subject_1",

    "test_samples": int(len(y_test)),

    "accuracy": float(accuracy),

    "prediction_time_seconds_for_all_test_samples": float(
        prediction_time
    ),

    "gesture_mapping": {
        str(k): v
        for k, v in GESTURE_NAMES.items()
    },

    "simulation_samples": simulation_results,

    "note": (
        "The hand drawing is a simplified illustrative visualization. "
        "It is not a physical prosthesis model and does not represent "
        "measured joint angles."
    )
}

json_path = os.path.abspath(
    os.path.join(
        OUTPUT_DIR,
        "simulation_results.json"
    )
)

with open(json_path, "w", encoding="utf-8") as f:

    json.dump(
        results,
        f,
        indent=4,
        ensure_ascii=False
    )

print("\nMetrics saved:", json_path)


# --------------------------------------------------
# 12. Confusion matrix with gesture names
# --------------------------------------------------

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=class_ids
)

fig, ax = plt.subplots(figsize=(13, 10))

im = ax.imshow(
    cm,
    interpolation="nearest",
    cmap="Blues"
)

ax.set_title("Linear SVM Confusion Matrix")

ax.set_xlabel("Predicted Gesture")

ax.set_ylabel("Actual Gesture")

ax.set_xticks(range(len(class_ids)))

ax.set_yticks(range(len(class_ids)))

ax.set_xticklabels(
    class_labels,
    rotation=45,
    ha="right",
    fontsize=8
)

ax.set_yticklabels(
    class_labels,
    fontsize=8
)

fig.colorbar(im, ax=ax)

fig.tight_layout()

cm_path = os.path.abspath(
    os.path.join(
        OUTPUT_DIR,
        "confusion_matrix_named.png"
    )
)

fig.savefig(
    cm_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("Named confusion matrix saved:", cm_path)


# --------------------------------------------------
# 13. Create prosthetic hand animation
# --------------------------------------------------

print("\nCreating prosthetic hand animation...")

fig, ax = plt.subplots(figsize=(6, 6))


def update(frame):

    item = simulation_results[frame]

    draw_hand(
        ax,
        item["predicted_class"]
    )

    status = (
        "Correct classification"
        if item["correct"]
        else "Classification error"
    )

    ax.text(
        0.5,
        -0.03,
        f"Test sample: {item['sample_index']} | {status}",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=9
    )

    return []


animation = FuncAnimation(
    fig,
    update,
    frames=len(simulation_results),
    interval=900,
    blit=False,
    repeat=True
)

gif_path = os.path.abspath(
    os.path.join(
        OUTPUT_DIR,
        "prosthetic_hand_simulation.gif"
    )
)

animation.save(
    gif_path,
    writer=PillowWriter(fps=1)
)

plt.close(fig)

print("Hand animation saved:", gif_path)

print("\nSimulation completed successfully.")
