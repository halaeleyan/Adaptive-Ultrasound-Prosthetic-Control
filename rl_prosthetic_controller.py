
import os
import json
import time
import joblib
import cv2
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==================================================
# 1. Configuration
# ==================================================

DATA_DIR = r"D:\Data_Upload\mirror\Subject_1"
MODEL_PATH = r"results_light\svc_linear_64px.joblib"
OUTPUT_DIR = "rl_prosthetic_results"

IMAGE_SIZE = 64
N_CLASSES = 12

EPISODES = 100
LEARNING_RATE = 0.1
GAMMA = 0.0
EPSILON_START = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.95

REWARD_CORRECT = 10
REWARD_WRONG = -3

os.makedirs(OUTPUT_DIR, exist_ok=True)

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

# ==================================================
# 2. Load SVM model
# ==================================================

print("Loading Linear SVM model...")

svm_model = joblib.load(MODEL_PATH)

# ==================================================
# 3. Load dataset
# ==================================================

print("Loading ultrasound dataset...")

X_train = np.load(
    os.path.join(DATA_DIR, "X_m_train.npy"),
    mmap_mode="r"
)

y_train = np.load(
    os.path.join(DATA_DIR, "y_m_train.npy")
).ravel()

X_test = np.load(
    os.path.join(DATA_DIR, "X_m_test.npy"),
    mmap_mode="r"
)

y_test = np.load(
    os.path.join(DATA_DIR, "y_m_test.npy")
).ravel()

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# ==================================================
# 4. Preprocessing
# ==================================================

def prepare_images(images):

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


print("Preprocessing training images...")
X_train_features = prepare_images(X_train)

print("Preprocessing testing images...")
X_test_features = prepare_images(X_test)

# ==================================================
# 5. SVM predictions
# ==================================================

print("Generating SVM predictions...")

svm_train_predictions = svm_model.predict(
    X_train_features
)

svm_test_predictions = svm_model.predict(
    X_test_features
)

baseline_accuracy = accuracy_score(
    y_test,
    svm_test_predictions
)

print("\nSVM baseline accuracy:",
      f"{baseline_accuracy * 100:.2f}%")

# ==================================================
# 6. Q-Learning controller
# ==================================================

# State: SVM predicted gesture (0-11)
# Action: Prosthetic hand gesture (0-11)
#
# The reward is based on the training label.
# Gamma = 0 because each sample is treated as
# an independent decision, not a continuous
# physical movement sequence.

Q_table = np.zeros(
    (N_CLASSES, N_CLASSES),
    dtype=np.float32
)

rng = np.random.default_rng(42)

epsilon = EPSILON_START

episode_rewards = []

print("\nTraining Q-Learning controller...")

start_time = time.perf_counter()

for episode in range(EPISODES):

    total_reward = 0

    # Shuffle training examples for learning.
    indices = rng.permutation(len(y_train))

    for idx in indices:

        state = int(svm_train_predictions[idx])

        true_gesture = int(y_train[idx])

        # Epsilon-greedy action selection.
        if rng.random() < epsilon:

            action = int(
                rng.integers(0, N_CLASSES)
            )

        else:

            action = int(
                np.argmax(Q_table[state])
            )

        # Reward from training feedback.
        if action == true_gesture:

            reward = REWARD_CORRECT

        else:

            reward = REWARD_WRONG

        # Q-learning update.
        old_value = Q_table[state, action]

        best_future_value = np.max(
            Q_table[state]
        )

        new_value = old_value + LEARNING_RATE * (
            reward
            + GAMMA * best_future_value
            - old_value
        )

        Q_table[state, action] = new_value

        total_reward += reward

    episode_rewards.append(
        total_reward / len(y_train)
    )

    epsilon = max(
        EPSILON_MIN,
        epsilon * EPSILON_DECAY
    )

    if (episode + 1) % 10 == 0:

        print(
            f"Episode {episode + 1}/{EPISODES} | "
            f"Average reward: {episode_rewards[-1]:.3f} | "
            f"Epsilon: {epsilon:.3f}"
        )

training_time = time.perf_counter() - start_time

# ==================================================
# 7. Evaluate RL controller
# ==================================================

print("\nEvaluating adaptive controller...")

rl_predictions = []

for predicted_gesture in svm_test_predictions:

    state = int(predicted_gesture)

    selected_action = int(
        np.argmax(Q_table[state])
    )

    rl_predictions.append(selected_action)

rl_predictions = np.array(rl_predictions)

rl_accuracy = accuracy_score(
    y_test,
    rl_predictions
)

improvement = (
    rl_accuracy - baseline_accuracy
) * 100

print("\n========== FINAL RESULTS ==========")

print(
    f"SVM baseline accuracy: "
    f"{baseline_accuracy * 100:.2f}%"
)

print(
    f"SVM + Q-Learning accuracy: "
    f"{rl_accuracy * 100:.2f}%"
)

print(
    f"Accuracy difference: "
    f"{improvement:+.2f} percentage points"
)

print(
    f"RL training time: {training_time:.2f} seconds"
)

print("\nRL Classification Report:")

print(
    classification_report(
        y_test,
        rl_predictions,
        labels=list(range(N_CLASSES)),
        target_names=[
            GESTURE_NAMES[i]
            for i in range(N_CLASSES)
        ],
        zero_division=0
    )
)

# ==================================================
# 8. Save Q-table
# ==================================================

np.save(
    os.path.join(OUTPUT_DIR, "q_table.npy"),
    Q_table
)

# ==================================================
# 9. Save reward curve
# ==================================================

plt.figure(figsize=(9, 5))

plt.plot(
    range(1, EPISODES + 1),
    episode_rewards
)

plt.xlabel("Episode")
plt.ylabel("Average Reward")
plt.title("Q-Learning Training Reward")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "reward_curve.png"),
    dpi=300
)

plt.close()

# ==================================================
# 10. Accuracy comparison
# ==================================================

plt.figure(figsize=(7, 5))

models = [
    "Linear SVM",
    "SVM + Q-Learning"
]

accuracies = [
    baseline_accuracy * 100,
    rl_accuracy * 100
]

bars = plt.bar(
    models,
    accuracies
)

plt.ylabel("Accuracy (%)")
plt.title("Baseline vs Adaptive Controller")
plt.ylim(0, 100)

for bar, value in zip(bars, accuracies):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"{value:.2f}%",
        ha="center"
    )

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "accuracy_comparison.png"
    ),
    dpi=300
)

plt.close()

# ==================================================
# 11. RL confusion matrix
# ==================================================

cm = confusion_matrix(
    y_test,
    rl_predictions,
    labels=list(range(N_CLASSES))
)

plt.figure(figsize=(12, 10))

plt.imshow(
    cm,
    interpolation="nearest",
    cmap="Blues"
)

plt.title("Q-Learning Controller Confusion Matrix")

plt.xlabel("Predicted Gesture")
plt.ylabel("Actual Gesture")

labels = [
    f"{i}: {GESTURE_NAMES[i]}"
    for i in range(N_CLASSES)
]

plt.xticks(
    range(N_CLASSES),
    labels,
    rotation=45,
    ha="right"
)

plt.yticks(
    range(N_CLASSES),
    labels
)

plt.colorbar()

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "rl_confusion_matrix.png"
    ),
    dpi=300
)

plt.close()

# ==================================================
# 12. Save results
# ==================================================

results = {

    "controller": "Q-Learning",

    "classifier": "Linear SVM",

    "dataset": "mirror / Subject_1",

    "training_samples": int(len(y_train)),

    "testing_samples": int(len(y_test)),

    "episodes": EPISODES,

    "learning_rate": LEARNING_RATE,

    "discount_factor": GAMMA,

    "baseline_svm_accuracy": float(
        baseline_accuracy
    ),

    "adaptive_controller_accuracy": float(
        rl_accuracy
    ),

    "accuracy_difference_percentage_points": float(
        improvement
    ),

    "rl_training_time_seconds": float(
        training_time
    ),

    "final_average_reward": float(
        episode_rewards[-1]
    ),

    "reward_correct": REWARD_CORRECT,

    "reward_wrong": REWARD_WRONG,

    "gesture_mapping": {
        str(k): v
        for k, v in GESTURE_NAMES.items()
    },

    "method_note": (
        "The Q-learning controller uses the SVM predicted "
        "gesture as its state and a prosthetic gesture "
        "configuration as its action. Training labels provide "
        "reward feedback. Gamma is zero because samples are "
        "treated as independent decisions rather than a "
        "continuous physical movement sequence."
    )
}

with open(
    os.path.join(OUTPUT_DIR, "rl_results.json"),
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        results,
        f,
        indent=4,
        ensure_ascii=False
    )

print("\nAll results saved in:", OUTPUT_DIR)

print("\nQ-Learning controller evaluation completed.")
