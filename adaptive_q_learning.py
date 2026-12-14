
import os
import json
import random
import time
import joblib
import cv2
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score, classification_report

# ==================================================
# 1. CONFIGURATION
# ==================================================

DATA_DIR = r"D:\Data_Upload\mirror\Subject_1"
MODEL_PATH = r"results_light\svc_linear_64px.joblib"
OUTPUT_DIR = "adaptive_rl_results"

IMAGE_SIZE = 64
NUM_CLASSES = 12
NUM_EPISODES = 100

LEARNING_RATE = 0.1
DISCOUNT_FACTOR = 0.9
INITIAL_EPSILON = 1.0
MIN_EPSILON = 0.05
EPSILON_DECAY = 0.95

random.seed(42)
np.random.seed(42)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================================================
# 2. LOAD SVM
# ==================================================

print("Loading trained SVM model...")
svm_model = joblib.load(MODEL_PATH)

# ==================================================
# 3. LOAD DATA
# ==================================================

print("Loading dataset...")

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

# ==================================================
# 4. PREPROCESSING
# Same preprocessing used for SVM
# ==================================================

def prepare_images(images):

    features = np.empty(
        (len(images), IMAGE_SIZE * IMAGE_SIZE),
        dtype=np.float32
    )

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

        features[i] = img.reshape(-1)

    return features


print("Preprocessing training images...")
X_train_features = prepare_images(X_train)

print("Preprocessing testing images...")
X_test_features = prepare_images(X_test)

# ==================================================
# 5. SVM PREDICTIONS
# ==================================================

print("Generating SVM predictions...")

train_predictions = svm_model.predict(X_train_features)
test_predictions = svm_model.predict(X_test_features)

baseline_accuracy = accuracy_score(
    y_test,
    test_predictions
)

print(
    f"Baseline SVM accuracy: "
    f"{baseline_accuracy * 100:.2f}%"
)

# ==================================================
# 6. Q-LEARNING ENVIRONMENT
# State = previous predicted gesture + current
# predicted gesture.
#
# Number of states = 12 * 12 = 144
# Number of actions = 12
# ==================================================

NUM_STATES = NUM_CLASSES * NUM_CLASSES

q_table = np.zeros(
    (NUM_STATES, NUM_CLASSES),
    dtype=np.float32
)


def encode_state(previous_gesture, current_gesture):

    return (
        int(previous_gesture) * NUM_CLASSES
        + int(current_gesture)
    )


def choose_action(state, epsilon):

    if random.random() < epsilon:
        return random.randrange(NUM_CLASSES)

    return int(np.argmax(q_table[state]))


def get_reward(action, correct_gesture):

    if action == int(correct_gesture):
        return 10.0

    return -2.0


# ==================================================
# 7. TRAIN Q-LEARNING
# Training labels are used only for feedback.
# ==================================================

print("\nStarting adaptive Q-Learning training...")

epsilon = INITIAL_EPSILON
reward_history = []

start_time = time.perf_counter()

for episode in range(NUM_EPISODES):

    total_reward = 0.0

    # Preserve the original sample sequence.
    previous_prediction = int(train_predictions[0])

    for i in range(len(train_predictions)):

        current_prediction = int(train_predictions[i])
        correct_gesture = int(y_train[i])

        state = encode_state(
            previous_prediction,
            current_prediction
        )

        action = choose_action(state, epsilon)

        reward = get_reward(
            action,
            correct_gesture
        )

        # Calculate next state
        if i < len(train_predictions) - 1:

            next_prediction = int(train_predictions[i + 1])

            next_state = encode_state(
                current_prediction,
                next_prediction
            )

            future_value = np.max(q_table[next_state])

        else:
            future_value = 0.0

        # Q-learning update
        old_value = q_table[state, action]

        q_table[state, action] = (
            old_value
            + LEARNING_RATE
            * (
                reward
                + DISCOUNT_FACTOR * future_value
                - old_value
            )
        )

        total_reward += reward
        previous_prediction = current_prediction

    average_reward = total_reward / len(train_predictions)
    reward_history.append(float(average_reward))

    epsilon = max(
        MIN_EPSILON,
        epsilon * EPSILON_DECAY
    )

    if (episode + 1) % 10 == 0:
        print(
            f"Episode {episode + 1}/{NUM_EPISODES} | "
            f"Average reward: {average_reward:.3f} | "
            f"Epsilon: {epsilon:.3f}"
        )

rl_training_time = time.perf_counter() - start_time

# ==================================================
# 8. TEST ADAPTIVE CONTROLLER
# No test labels are used to choose actions.
# ==================================================

print("\nTesting adaptive controller...")

adaptive_predictions = []

previous_prediction = int(test_predictions[0])

for i in range(len(test_predictions)):

    current_prediction = int(test_predictions[i])

    state = encode_state(
        previous_prediction,
        current_prediction
    )

    # Select the best learned action
    action = int(np.argmax(q_table[state]))

    adaptive_predictions.append(action)

    previous_prediction = current_prediction


adaptive_predictions = np.array(adaptive_predictions)

adaptive_accuracy = accuracy_score(
    y_test,
    adaptive_predictions
)

accuracy_difference = (
    adaptive_accuracy - baseline_accuracy
) * 100

# ==================================================
# 9. RESULTS
# ==================================================

print("\n========== ADAPTIVE CONTROL RESULTS ==========")

print(f"SVM baseline accuracy: {baseline_accuracy * 100:.2f}%")
print(f"Adaptive controller accuracy: {adaptive_accuracy * 100:.2f}%")
print(f"Difference: {accuracy_difference:+.2f} percentage points")
print(f"Q-Learning training time: {rl_training_time:.2f} seconds")

print("\nAdaptive controller classification report:")

print(
    classification_report(
        y_test,
        adaptive_predictions,
        zero_division=0
    )
)

# ==================================================
# 10. SIMULATED PROSTHETIC HAND
# ==================================================

print("\n========== PROSTHETIC HAND SIMULATION ==========")

for i in range(min(20, len(adaptive_predictions))):

    print(
        f"Sample {i + 1}: "
        f"Previous state = {test_predictions[i - 1] if i > 0 else 'Initial'} | "
        f"SVM gesture = {test_predictions[i]} | "
        f"Selected command = {adaptive_predictions[i]}"
    )

# ==================================================
# 11. SAVE RESULTS
# ==================================================

np.save(
    os.path.join(OUTPUT_DIR, "q_table.npy"),
    q_table
)

results = {
    "method": "SVM with Sequential Q-Learning",
    "episodes": NUM_EPISODES,
    "test_samples": int(len(y_test)),
    "baseline_svm_accuracy": float(baseline_accuracy),
    "adaptive_controller_accuracy": float(adaptive_accuracy),
    "accuracy_difference_percentage_points": float(accuracy_difference),
    "rl_training_time_seconds": float(rl_training_time),
    "final_average_reward": float(reward_history[-1])
}

with open(
    os.path.join(OUTPUT_DIR, "adaptive_results.json"),
    "w"
) as f:
    json.dump(results, f, indent=4)

# ==================================================
# 12. REWARD CURVE
# ==================================================

plt.figure(figsize=(9, 5))

plt.plot(
    range(1, NUM_EPISODES + 1),
    reward_history
)

plt.title("Sequential Q-Learning Training Reward")
plt.xlabel("Episode")
plt.ylabel("Average Reward")
plt.grid(True)
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "reward_curve.png"),
    dpi=300
)

plt.close()

# ==================================================
# 13. ACCURACY COMPARISON
# ==================================================

plt.figure(figsize=(7, 5))

plt.bar(
    ["SVM", "SVM + Adaptive Q-Learning"],
    [
        baseline_accuracy * 100,
        adaptive_accuracy * 100
    ]
)

plt.ylabel("Test Accuracy (%)")
plt.title("Baseline and Adaptive Controller Comparison")
plt.ylim(0, 100)
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "accuracy_comparison.png"),
    dpi=300
)

plt.close()

# ==================================================
# 14. SAVE CONFUSION MATRIX
# ==================================================

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(
    y_test,
    adaptive_predictions,
    labels=np.arange(NUM_CLASSES)
)

plt.figure(figsize=(9, 8))
plt.imshow(cm, cmap="Blues")
plt.title("Adaptive Controller Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.colorbar()
plt.xticks(range(NUM_CLASSES))
plt.yticks(range(NUM_CLASSES))
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "adaptive_confusion_matrix.png"),
    dpi=300
)

plt.close()

print("\nAll results saved in:")
print(os.path.abspath(OUTPUT_DIR))

print("\nAdaptive Q-Learning simulation completed.")
