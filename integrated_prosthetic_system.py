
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
    confusion_matrix,
    classification_report
)

# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_DIR = r"D:\Data_Upload\mirror\Subject_1"

SVM_MODEL_PATH = r"results_light\svc_linear_64px.joblib"

Q_TABLE_PATH = os.path.join(
    "adaptive_prosthetic_results",
    "adaptive_q_table.npy"
)

OUTPUT_DIR = "integrated_system_results"

IMAGE_SIZE = 64
N_CLASSES = 12
MAX_STEPS = 20

RANDOM_SEED = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)

rng = np.random.default_rng(RANDOM_SEED)

GESTURE_NAMES = [
    "IndFlex",
    "MidFlex",
    "RinFlex",
    "PinFlex",
    "IndPinch",
    "IndMidPinch",
    "IndMidRinPinch",
    "AllPinch",
    "MidRinPinch",
    "Fist",
    "Hook",
    "Open"
]

# ============================================================
# 2. TARGET HAND CONFIGURATIONS
# ============================================================

# Six simulated control variables:
# 0 Thumb flexion
# 1 Thumb opposition
# 2 Index flexion
# 3 Middle flexion
# 4 Ring flexion
# 5 Pinky flexion
#
# Each variable: 0, 1, or 2
# These configurations are illustrative.

TARGET_CONFIGURATIONS = {
    0: [0, 0, 2, 0, 0, 0],
    1: [0, 0, 0, 2, 0, 0],
    2: [0, 0, 0, 0, 2, 0],
    3: [0, 0, 0, 0, 0, 2],
    4: [1, 2, 2, 0, 0, 0],
    5: [1, 2, 2, 2, 0, 0],
    6: [1, 2, 2, 2, 2, 0],
    7: [1, 2, 1, 1, 1, 1],
    8: [1, 2, 0, 2, 2, 0],
    9: [2, 0, 2, 2, 2, 2],
    10: [0, 0, 2, 2, 2, 0],
    11: [0, 0, 0, 0, 0, 0]
}

N_JOINTS = 6
N_LEVELS = 3
N_CONFIGURATIONS = N_LEVELS ** N_JOINTS

# ============================================================
# 3. LOAD TRAINED MODELS
# ============================================================

print("Loading SVM model...")

svm_model = joblib.load(SVM_MODEL_PATH)

print("Loading Q-Learning table...")

Q_table = np.load(Q_TABLE_PATH)

expected_shape = (
    N_CLASSES * N_CONFIGURATIONS,
    N_JOINTS * 2
)

if Q_table.shape != expected_shape:
    raise ValueError(
        f"Unexpected Q-table shape: {Q_table.shape}. "
        f"Expected: {expected_shape}"
    )

print("SVM and Q-Learning models loaded successfully.")

# ============================================================
# 4. LOAD TEST DATA
# ============================================================

print("\nLoading test dataset...")

X_test = np.load(
    os.path.join(DATA_DIR, "X_m_test.npy"),
    mmap_mode="r"
)

y_test = np.load(
    os.path.join(DATA_DIR, "y_m_test.npy")
).ravel()

print("Test samples:", len(X_test))

# ============================================================
# 5. IMAGE PREPROCESSING
# ============================================================

def preprocess_images(images):

    processed = []

    for i in range(len(images)):

        img = np.asarray(images[i])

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
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_AREA
        )

        img = img.astype(np.float32)

        if img.max() > 1.0:
            img /= 255.0

        processed.append(img.reshape(-1))

    return np.stack(processed)


print("\nPreprocessing ultrasound images...")

X_test_processed = preprocess_images(X_test)

# ============================================================
# 6. SVM GESTURE CLASSIFICATION
# ============================================================

print("\nClassifying ultrasound images using SVM...")

classification_start = time.perf_counter()

y_predicted = svm_model.predict(X_test_processed)

classification_time = (
    time.perf_counter() - classification_start
)

svm_accuracy = accuracy_score(
    y_test,
    y_predicted
)

print(
    f"\nSVM Test Accuracy: {svm_accuracy * 100:.2f}%"
)

print(
    f"Classification time: {classification_time:.3f} seconds"
)

print("\nClassification report:")

print(
    classification_report(
        y_test,
        y_predicted,
        labels=list(range(N_CLASSES)),
        target_names=GESTURE_NAMES,
        zero_division=0
    )
)

# ============================================================
# 7. Q-LEARNING STATE ENCODING
# ============================================================

def encode_configuration(configuration):

    code = 0

    for value in configuration:
        code = code * N_LEVELS + int(value)

    return code


def encode_state(target_class, configuration):

    configuration_code = encode_configuration(
        configuration
    )

    return (
        int(target_class) * N_CONFIGURATIONS
        + configuration_code
    )


# ============================================================
# 8. CONTROL ACTIONS
# ============================================================

def apply_action(configuration, action):

    new_configuration = configuration.copy()

    if action < N_JOINTS:
        joint = action
        direction = 1
    else:
        joint = action - N_JOINTS
        direction = -1

    new_configuration[joint] = np.clip(
        new_configuration[joint] + direction,
        0,
        N_LEVELS - 1
    )

    return new_configuration


def calculate_distance(configuration, target):

    return int(
        np.sum(
            np.abs(
                np.array(configuration)
                - np.array(target)
            )
        )
    )


# ============================================================
# 9. Q-LEARNING CONTROLLER
# ============================================================

def control_hand(predicted_class, initial_configuration):

    target = np.array(
        TARGET_CONFIGURATIONS[int(predicted_class)],
        dtype=np.int32
    )

    configuration = np.array(
        initial_configuration,
        dtype=np.int32
    )

    trajectory = [configuration.copy()]

    total_reward = 0.0

    reached_target = False

    for step in range(MAX_STEPS):

        state = encode_state(
            predicted_class,
            configuration
        )

        # Use the learned greedy policy.
        action = int(
            np.argmax(Q_table[state])
        )

        new_configuration = apply_action(
            configuration,
            action
        )

        old_distance = calculate_distance(
            configuration,
            target
        )

        new_distance = calculate_distance(
            new_configuration,
            target
        )

        reward = (
            2.0 * (old_distance - new_distance)
            - 0.1
        )

        if new_distance == 0:
            reward += 15.0

        total_reward += reward

        configuration = new_configuration.copy()

        trajectory.append(configuration.copy())

        if new_distance == 0:
            reached_target = True
            break

    final_distance = calculate_distance(
        configuration,
        target
    )

    return {
        "predicted_class": int(predicted_class),
        "target_configuration": target.tolist(),
        "final_configuration": configuration.tolist(),
        "trajectory": [
            item.tolist() for item in trajectory
        ],
        "steps": len(trajectory) - 1,
        "total_reward": float(total_reward),
        "final_distance": int(final_distance),
        "reached_target": bool(reached_target)
    }


# ============================================================
# 10. CONNECT SVM TO Q-LEARNING
# ============================================================

print("\nConnecting SVM predictions to Q-Learning...")

integrated_results = []

controller_start = time.perf_counter()

for i, predicted_class in enumerate(y_predicted):

    # Start every test simulation from a random hand position.
    initial_configuration = rng.integers(
        0,
        N_LEVELS,
        size=N_JOINTS
    )

    # The SVM prediction becomes the controller's target.
    control_result = control_hand(
        predicted_class,
        initial_configuration
    )

    actual_class = int(y_test[i])

    integrated_results.append({

        "sample_id": int(i),

        "actual_class": actual_class,

        "actual_gesture": GESTURE_NAMES[actual_class],

        "predicted_class": int(predicted_class),

        "predicted_gesture": GESTURE_NAMES[
            int(predicted_class)
        ],

        "classification_correct": bool(
            actual_class == predicted_class
        ),

        "controller_reached_commanded_target":
            control_result["reached_target"],

        "controller_steps": control_result["steps"],

        "controller_reward": control_result["total_reward"],

        "controller_final_distance":
            control_result["final_distance"],

        "target_configuration":
            control_result["target_configuration"],

        "final_configuration":
            control_result["final_configuration"],

        "trajectory":
            control_result["trajectory"]
    })

controller_time = (
    time.perf_counter() - controller_start
)

# ============================================================
# 11. INTEGRATED SYSTEM METRICS
# ============================================================

classification_correct = np.array([
    item["classification_correct"]
    for item in integrated_results
])

controller_success = np.array([
    item["controller_reached_commanded_target"]
    for item in integrated_results
])

integrated_classification_accuracy = (
    np.mean(classification_correct) * 100
)

controller_command_success = (
    np.mean(controller_success) * 100
)

average_controller_steps = np.mean([
    item["controller_steps"]
    for item in integrated_results
])

average_controller_reward = np.mean([
    item["controller_reward"]
    for item in integrated_results
])

print("\n========== INTEGRATED SYSTEM RESULTS ==========")

print(
    f"SVM Classification Accuracy: "
    f"{integrated_classification_accuracy:.2f}%"
)

print(
    f"Controller Command Execution Success: "
    f"{controller_command_success:.2f}%"
)

print(
    f"Average Controller Steps: "
    f"{average_controller_steps:.2f}"
)

print(
    f"Average Controller Reward: "
    f"{average_controller_reward:.2f}"
)

print(
    f"Controller Processing Time: "
    f"{controller_time:.3f} seconds"
)

# ============================================================
# 12. CLASSIFICATION CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_predicted,
    labels=list(range(N_CLASSES))
)

plt.figure(figsize=(12, 10))

plt.imshow(
    cm,
    interpolation="nearest",
    cmap="Blues"
)

plt.title("Integrated System - SVM Confusion Matrix")

plt.colorbar()

positions = np.arange(N_CLASSES)

plt.xticks(
    positions,
    GESTURE_NAMES,
    rotation=45,
    ha="right"
)

plt.yticks(
    positions,
    GESTURE_NAMES
)

plt.xlabel("Predicted Gesture")
plt.ylabel("Actual Gesture")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "integrated_confusion_matrix.png"
    ),
    dpi=300
)

plt.close()

# ============================================================
# 13. SELECT ONE SAMPLE PER GESTURE FOR VISUALIZATION
# ============================================================

selected_samples = []

for gesture_id in range(N_CLASSES):

    candidates = np.where(
        (y_test == gesture_id)
        & (y_predicted == gesture_id)
    )[0]

    if len(candidates) == 0:
        candidates = np.where(
            y_predicted == gesture_id
        )[0]

    if len(candidates) > 0:
        selected_samples.append(int(candidates[0]))

# ============================================================
# 14. DRAW SIMULATED PROSTHETIC HAND
# ============================================================

def draw_hand(ax, configuration, title):

    ax.clear()

    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-1.0, 4.5)

    ax.set_aspect("equal")
    ax.axis("off")

    ax.set_title(
        title,
        fontsize=11
    )

    # Palm and wrist.
    palm = plt.Rectangle(
        (-0.8, 0.0),
        1.6,
        1.5,
        facecolor="lightgray",
        edgecolor="black",
        linewidth=2
    )

    wrist = plt.Rectangle(
        (-0.4, -0.8),
        0.8,
        0.8,
        facecolor="silver",
        edgecolor="black",
        linewidth=2
    )

    ax.add_patch(palm)
    ax.add_patch(wrist)

    # Finger drawing parameters.
    finger_bases = [-0.58, -0.19, 0.19, 0.58]

    finger_lengths = [1.35, 1.65, 1.5, 1.25]

    # Index, middle, ring and pinky.
    for j in range(4):

        flexion = int(configuration[j + 2])

        x = finger_bases[j]
        y = 1.5

        length = finger_lengths[j] / 3

        if j == 0:
            base_bend = -0.05
        elif j == 1:
            base_bend = 0.0
        elif j == 2:
            base_bend = 0.08
        else:
            base_bend = 0.15

        bend_amount = [0.0, 0.28, 0.55][flexion]

        points_x = [x]
        points_y = [y]

        for segment in range(3):

            x += base_bend + bend_amount * (
                segment + 1
            ) * 0.25

            y += length * (
                1.0 - 0.12 * flexion
            )

            points_x.append(x)
            points_y.append(y)

        ax.plot(
            points_x,
            points_y,
            color="dimgray",
            linewidth=8,
            solid_capstyle="round"
        )

        ax.scatter(
            points_x[1:],
            points_y[1:],
            color="black",
            s=18
        )

    # Thumb.
    thumb_flexion = int(configuration[0])
    opposition = int(configuration[1])

    thumb_bend = [0.0, 0.25, 0.48][thumb_flexion]
    thumb_opposition = [0.0, 0.25, 0.5][opposition]

    thumb_x = [
        -0.8,
        -1.15 + thumb_opposition,
        -1.45 + thumb_opposition + thumb_bend
    ]

    thumb_y = [
        0.75,
        1.15,
        1.55 - thumb_bend * 0.35
    ]

    ax.plot(
        thumb_x,
        thumb_y,
        color="dimgray",
        linewidth=8,
        solid_capstyle="round"
    )

    ax.scatter(
        thumb_x[1:],
        thumb_y[1:],
        color="black",
        s=18
    )


# ============================================================
# 15. CREATE INTEGRATED HAND ANIMATION
# ============================================================

animation_frames = []

for sample_id in selected_samples:

    result = integrated_results[sample_id]

    predicted_class = result["predicted_class"]

    for configuration in result["trajectory"]:

        animation_frames.append({

            "configuration": configuration,

            "gesture": result["predicted_gesture"],

            "sample_id": sample_id,

            "actual_gesture": result["actual_gesture"],

            "correct": result["classification_correct"]
        })

if animation_frames:

    fig, ax = plt.subplots(figsize=(6, 6))

    def update(frame_index):

        frame = animation_frames[frame_index]

        status = (
            "Correct classification"
            if frame["correct"]
            else "Classification error"
        )

        title = (
            f"Predicted: {frame['gesture']}\n"
            f"Actual: {frame['actual_gesture']}\n"
            f"{status}"
        )

        draw_hand(
            ax,
            frame["configuration"],
            title
        )

        return []

    animation = FuncAnimation(
        fig,
        update,
        frames=len(animation_frames),
        interval=350,
        blit=False
    )

    animation.save(
        os.path.join(
            OUTPUT_DIR,
            "integrated_prosthetic_hand.gif"
        ),
        writer=PillowWriter(fps=3)
    )

    plt.close(fig)

# ============================================================
# 16. SAVE RESULTS
# ============================================================

summary = {

    "system": "Integrated Ultrasound-Based Prosthetic Control",

    "classifier": "Linear SVM",

    "controller": "Trained Q-Learning",

    "test_samples": int(len(y_test)),

    "svm_classification_accuracy_percent": float(
        integrated_classification_accuracy
    ),

    "controller_command_execution_success_percent": float(
        controller_command_success
    ),

    "average_controller_steps": float(
        average_controller_steps
    ),

    "average_controller_reward": float(
        average_controller_reward
    ),

    "classification_time_seconds": float(
        classification_time
    ),

    "controller_processing_time_seconds": float(
        controller_time
    ),

    "sample_results": integrated_results,

    "interpretation": (
        "The SVM predicts a gesture from each ultrasound image. "
        "The predicted gesture is passed to the trained Q-learning "
        "controller as the desired simulated hand configuration. "
        "Controller success measures whether the simulated hand "
        "reaches the commanded configuration. It does not measure "
        "physical prosthesis performance."
    )
}

with open(
    os.path.join(
        OUTPUT_DIR,
        "integrated_system_results.json"
    ),
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=4,
        ensure_ascii=False
    )

print("\n============================================")
print("INTEGRATED SYSTEM EXECUTION COMPLETED")
print("Results saved in:", OUTPUT_DIR)
print("============================================")
