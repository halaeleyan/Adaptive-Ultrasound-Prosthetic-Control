
import os
import json
import time
import random
import joblib
import cv2
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score, confusion_matrix

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

DATA_DIR = r"D:\Data_Upload\mirror\Subject_1"
MODEL_PATH = r"results_light\svc_linear_64px.joblib"
OUTPUT_DIR = "rl_results"

IMAGE_SIZE = 64
EPISODES = 100
LEARNING_RATE = 0.1
DISCOUNT_FACTOR = 0.0
INITIAL_EPSILON = 1.0
MIN_EPSILON = 0.05
EPSILON_DECAY = 0.95

NUM_CLASSES = 12

os.makedirs(OUTPUT_DIR, exist_ok=True)

np.random.seed(42)
random.seed(42)

# --------------------------------------------------
# 2. Load SVM model
# --------------------------------------------------

print("Loading SVM model...")
svm_model = joblib.load(MODEL_PATH)

# --------------------------------------------------
# 3. Load dataset
# --------------------------------------------------

print("Loading training and testing data...")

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

# --------------------------------------------------
# 4. Same preprocessing as SVM training
# --------------------------------------------------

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

# --------------------------------------------------
# 5. Get SVM predictions
# --------------------------------------------------

print("Getting SVM predictions...")

train_predictions = svm_model.predict(X_train_features)
test_predictions = svm_model.predict(X_test_features)

baseline_accuracy = accuracy_score(
    y_test,
    test_predictions
)

print(
    f"Baseline SVM test accuracy: "
    f"{baseline_accuracy * 100:.2f}%"
)

# --------------------------------------------------
# 6. Q-Learning agent
# --------------------------------------------------

# State: SVM predicted gesture class
# Action: selected prosthetic command class
# Reward: feedback based on the correct training label

q_table = np.zeros(
    (NUM_CLASSES, NUM_CLASSES),
    dtype=np.float32
)

epsilon = INITIAL_EPSILON
reward_history = []

print("\nStarting Q-Learning training...")

start_time = time.time()

for episode in range(EPISODES):

    indices = np.random.permutation(len(y_train))
    total_reward = 0

    for idx in indices:

        state = int(train_predictions[idx])
        correct_action = int(y_train[idx])

        # Epsilon-greedy action selection
        if random.random() < epsilon:
            action = random.randrange(NUM_CLASSES)
        else:
            action = int(np.argmax(q_table[state]))

        # Reward from feedback
        if action == correct_action:
            reward = 10.0
        else:
            reward = -2.0

        # Terminal contextual feedback
        old_value = q_table[state, action]

        q_table[state, action] = (
            old_value
            + LEARNING_RATE * (reward - old_value)
        )

        total_reward += reward

    reward_history.append(
        total_reward / len(y_train)
    )

    epsilon = max(
        MIN_EPSILON,
        epsilon * EPSILON_DECAY
    )

    if (episode + 1) % 10 == 0:
        print(
            f"Episode {episode + 1}/{EPISODES} | "
            f"Average reward: {reward_history[-1]:.3f} | "
            f"Epsilon: {epsilon:.3f}"
        )

training_time = time.time() - start_time

# --------------------------------------------------
# 7. Evaluate adaptive controller
# --------------------------------------------------

print("\nEvaluating Q-Learning controller...")

rl_predictions = np.array([
    np.argmax(q_table[int(prediction)])
    for prediction in test_predictions
])

rl_accuracy = accuracy_score(
    y_test,
    rl_predictions
)

improvement = (
    rl_accuracy - baseline_accuracy
) * 100

print("\n========== RESULTS ==========")
print(f"Baseline SVM accuracy: {baseline_accuracy * 100:.2f}%")
print(f"SVM + Q-Learning accuracy: {rl_accuracy * 100:.2f}%")
print(f"Accuracy difference: {improvement:+.2f} percentage points")
print(f"RL training time: {training_time:.2f} seconds")

# --------------------------------------------------
# 8. Simulated prosthetic commands
# --------------------------------------------------

print("\n========== ADAPTIVE PROSTHETIC SIMULATION ==========")

for i in range(min(20, len(rl_predictions))):

    print(
        f"Sample {i + 1}: "
        f"SVM prediction = {test_predictions[i]} | "
        f"RL command = {rl_predictions[i]} | "
        f"Actual class = {y_test[i]}"
    )

# --------------------------------------------------
# 9. Save Q-table and results
# --------------------------------------------------

q_table_path = os.path.abspath(
    os.path.join(OUTPUT_DIR, "q_table.npy")
)

np.save(q_table_path, q_table)

results = {
    "method": "Linear SVM + Q-Learning",
    "test_samples": int(len(y_test)),
    "episodes": EPISODES,
    "baseline_svm_accuracy": float(baseline_accuracy),
    "svm_q_learning_accuracy": float(rl_accuracy),
    "accuracy_difference_percentage_points": float(improvement),
    "rl_training_time_seconds": float(training_time),
    "final_average_training_reward": float(reward_history[-1])
}

json_path = os.path.abspath(
    os.path.join(OUTPUT_DIR, "rl_results.json")
)

with open(json_path, "w") as f:
    json.dump(results, f, indent=4)

# --------------------------------------------------
# 10. Plot reward curve
# --------------------------------------------------

plt.figure(figsize=(9, 5))
plt.plot(range(1, EPISODES + 1), reward_history)
plt.title("Q-Learning Training Reward")
plt.xlabel("Episode")
plt.ylabel("Average Reward")
plt.grid(True)
plt.tight_layout()

reward_path = os.path.abspath(
    os.path.join(OUTPUT_DIR, "reward_curve.png")
)

plt.savefig(reward_path, dpi=300)
plt.close()

# --------------------------------------------------
# 11. Plot comparison
# --------------------------------------------------

plt.figure(figsize=(7, 5))

plt.bar(
    ["SVM", "SVM + Q-Learning"],
    [baseline_accuracy * 100, rl_accuracy * 100]
)

plt.ylabel("Test Accuracy (%)")
plt.title("Baseline vs Adaptive Controller")
plt.ylim(0, 100)
plt.tight_layout()

comparison_path = os.path.abspath(
    os.path.join(OUTPUT_DIR, "accuracy_comparison.png")
)

plt.savefig(comparison_path, dpi=300)
plt.close()

print("\nFiles saved in:", os.path.abspath(OUTPUT_DIR))
print("Q-table:", q_table_path)
print("Results:", json_path)
print("Reward curve:", reward_path)
print("Accuracy comparison:", comparison_path)

print("\nQ-Learning simulation completed.")
