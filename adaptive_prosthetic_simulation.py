
import os
import json
import time
import joblib
import cv2
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score

# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_DIR = r"D:\Data_Upload\mirror\Subject_1"
MODEL_PATH = r"results_light\svc_linear_64px.joblib"
OUTPUT_DIR = "adaptive_prosthetic_results"

IMAGE_SIZE = 64
N_CLASSES = 12

N_EPISODES = 30000
MAX_STEPS = 20

LEARNING_RATE = 0.1
GAMMA = 0.95
EPSILON_START = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.9997

N_EVALUATION_TRIALS = 50

RANDOM_SEED = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)

rng = np.random.default_rng(RANDOM_SEED)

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

# ============================================================
# 2. SIMULATED PROSTHETIC HAND CONFIGURATIONS
# ============================================================

# Six control variables:
#
# 0 = Thumb flexion
# 1 = Thumb opposition
# 2 = Index flexion
# 3 = Middle finger flexion
# 4 = Ring finger flexion
# 5 = Pinky flexion
#
# Each variable has three possible levels:
# 0 = extended / inactive
# 1 = partially flexed
# 2 = fully flexed
#
# These are illustrative configurations, not measured
# anatomical joint angles.

TARGET_CONFIGURATIONS = {

    0: [0, 0, 2, 0, 0, 0],       # Index flexion
    1: [0, 0, 0, 2, 0, 0],       # Middle flexion
    2: [0, 0, 0, 0, 2, 0],       # Ring flexion
    3: [0, 0, 0, 0, 0, 2],       # Pinky flexion

    4: [1, 2, 2, 0, 0, 0],       # Index pinch
    5: [1, 2, 2, 2, 0, 0],       # Index-middle pinch
    6: [1, 2, 2, 2, 2, 0],       # Index-middle-ring pinch

    7: [1, 2, 1, 1, 1, 1],       # All-finger pinch
    8: [1, 2, 0, 2, 2, 0],       # Middle-ring pinch

    9: [2, 0, 2, 2, 2, 2],       # Fist
    10: [0, 0, 2, 2, 2, 0],      # Hook
    11: [0, 0, 0, 0, 0, 0]       # Open hand
}

N_JOINTS = 6
N_LEVELS = 3

N_CONFIGURATIONS = N_LEVELS ** N_JOINTS

N_STATES = N_CLASSES * N_CONFIGURATIONS
N_ACTIONS = N_JOINTS * 2

# ============================================================
# 3. LOAD TRAINED SVM
# ============================================================

print("Loading trained Linear SVM...")

svm_model = joblib.load(MODEL_PATH)

# ============================================================
# 4. LOAD DATASET
# ============================================================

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

print("Training images:", len(X_train))
print("Testing images:", len(X_test))

# ============================================================
# 5. IMAGE PREPROCESSING
# ============================================================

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


print("\nPreprocessing test images...")

X_test_features = prepare_images(X_test)

# ============================================================
# 6. SVM CLASSIFICATION
# ============================================================

print("Running SVM predictions...")

svm_test_predictions = svm_model.predict(
    X_test_features
)

svm_accuracy = accuracy_score(
    y_test,
    svm_test_predictions
)

print(
    f"\nSVM classification accuracy: "
    f"{svm_accuracy * 100:.2f}%"
)

# ============================================================
# 7. STATE ENCODING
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
# 8. ACTIONS
# ============================================================

# Each action changes one joint by one level.
#
# Actions 0-5: increase flexion of one joint.
# Actions 6-11: decrease flexion of one joint.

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


# ============================================================
# 9. ENVIRONMENT REWARD
# ============================================================

def calculate_distance(configuration, target):

    return int(
        np.sum(
            np.abs(
                np.array(configuration)
                - np.array(target)
            )
        )
    )


def calculate_reward(
    old_configuration,
    new_configuration,
    target
):

    old_distance = calculate_distance(
        old_configuration,
        target
    )

    new_distance = calculate_distance(
        new_configuration,
        target
    )

    # Reward progress toward the desired hand configuration.
    progress_reward = 2.0 * (
        old_distance - new_distance
    )

    # Small cost for every control action.
    movement_cost = -0.1

    reward = progress_reward + movement_cost

    # Additional reward when the target is reached.
    if new_distance == 0:
        reward += 15.0

    return reward


# ============================================================
# 10. INITIALIZE Q-TABLE
# ============================================================

print("\nInitializing Q-Learning agent...")

Q_table = np.zeros(
    (N_STATES, N_ACTIONS),
    dtype=np.float32
)

episode_rewards = []
episode_success_rates = []

epsilon = EPSILON_START

# ============================================================
# 11. TRAIN Q-LEARNING AGENT
# ============================================================

print("\nTraining adaptive prosthetic controller...")

training_start = time.perf_counter()

for episode in range(N_EPISODES):

    # Choose a desired gesture using training labels.
    target_class = int(
        rng.choice(y_train)
    )

    target = np.array(
        TARGET_CONFIGURATIONS[target_class],
        dtype=np.int32
    )

    # Start from a random hand configuration.
    configuration = rng.integers(
        0,
        N_LEVELS,
        size=N_JOINTS
    )

    total_reward = 0
    reached_target = False

    for step in range(MAX_STEPS):

        state = encode_state(
            target_class,
            configuration
        )

        # Epsilon-greedy action selection.
        if rng.random() < epsilon:

            action = int(
                rng.integers(0, N_ACTIONS)
            )

        else:

            action = int(
                np.argmax(Q_table[state])
            )

        new_configuration = apply_action(
            configuration,
            action
        )

        reward = calculate_reward(
            configuration,
            new_configuration,
            target
        )

        new_distance = calculate_distance(
            new_configuration,
            target
        )

        next_state = encode_state(
            target_class,
            new_configuration
        )

        # Q-learning update.
        old_q_value = Q_table[state, action]

        if new_distance == 0:

            best_future_value = 0.0
            reached_target = True

        else:

            best_future_value = np.max(
                Q_table[next_state]
            )

        new_q_value = old_q_value + LEARNING_RATE * (
            reward
            + GAMMA * best_future_value
            - old_q_value
        )

        Q_table[state, action] = new_q_value

        configuration = new_configuration

        total_reward += reward

        if reached_target:
            break

    episode_rewards.append(total_reward)

    episode_success_rates.append(
        1.0 if reached_target else 0.0
    )

    epsilon = max(
        EPSILON_MIN,
        epsilon * EPSILON_DECAY
    )

    if (episode + 1) % 3000 == 0:

        recent_success = np.mean(
            episode_success_rates[-3000:]
        ) * 100

        recent_reward = np.mean(
            episode_rewards[-3000:]
        )

        print(
            f"Episode {episode + 1}/{N_EPISODES} | "
            f"Average reward: {recent_reward:.2f} | "
            f"Success rate: {recent_success:.2f}% | "
            f"Epsilon: {epsilon:.3f}"
        )

training_time = (
    time.perf_counter() - training_start
)

print(
    f"\nTraining completed in "
    f"{training_time:.2f} seconds"
)

# ============================================================
# 12. EVALUATE CONTROLLER
# ============================================================

print("\nEvaluating prosthetic hand controller...")

evaluation_results = []

all_steps = []
all_rewards = []
all_final_distances = []
all_successes = []

# Evaluate all 12 target gestures.
for target_class in range(N_CLASSES):

    target = np.array(
        TARGET_CONFIGURATIONS[target_class],
        dtype=np.int32
    )

    class_steps = []
    class_rewards = []
    class_distances = []
    class_successes = []

    for trial in range(N_EVALUATION_TRIALS):

        # Random starting hand configuration.
        configuration = rng.integers(
            0,
            N_LEVELS,
            size=N_JOINTS
        )

        total_reward = 0
        reached_target = False
        steps_used = 0

        for step in range(MAX_STEPS):

            state = encode_state(
                target_class,
                configuration
            )

            # Greedy action after training.
            action = int(
                np.argmax(Q_table[state])
            )

            new_configuration = apply_action(
                configuration,
                action
            )

            reward = calculate_reward(
                configuration,
                new_configuration,
                target
            )

            configuration = new_configuration

            total_reward += reward
            steps_used += 1

            if calculate_distance(
                configuration,
                target
            ) == 0:

                reached_target = True
                break

        final_distance = calculate_distance(
            configuration,
            target
        )

        class_steps.append(steps_used)
        class_rewards.append(total_reward)
        class_distances.append(final_distance)
        class_successes.append(
            1 if reached_target else 0
        )

    success_rate = np.mean(class_successes) * 100

    result = {

        "class_id": target_class,

        "gesture": GESTURE_NAMES[target_class],

        "target_configuration": target.tolist(),

        "success_rate_percent": float(success_rate),

        "average_steps": float(
            np.mean(class_steps)
        ),

        "average_reward": float(
            np.mean(class_rewards)
        ),

        "average_final_distance": float(
            np.mean(class_distances)
        )
    }

    evaluation_results.append(result)

    all_steps.extend(class_steps)
    all_rewards.extend(class_rewards)
    all_final_distances.extend(class_distances)
    all_successes.extend(class_successes)

    print(
        f"{GESTURE_NAMES[target_class]:18s} | "
        f"Success: {success_rate:6.2f}% | "
        f"Average steps: {np.mean(class_steps):.2f} | "
        f"Final distance: {np.mean(class_distances):.2f}"
    )

# ============================================================
# 13. OVERALL CONTROL METRICS
# ============================================================

overall_success_rate = (
    np.mean(all_successes) * 100
)

average_steps = np.mean(all_steps)

average_reward = np.mean(all_rewards)

average_final_distance = np.mean(
    all_final_distances
)

print("\n========== CONTROL RESULTS ==========")

print(
    f"Task success rate: "
    f"{overall_success_rate:.2f}%"
)

print(
    f"Average control steps: "
    f"{average_steps:.2f}"
)

print(
    f"Average reward: "
    f"{average_reward:.2f}"
)

print(
    f"Average final distance: "
    f"{average_final_distance:.2f}"
)

# ============================================================
# 14. PLOT REWARD CURVE
# ============================================================

window = 500

if len(episode_rewards) >= window:

    smoothed_rewards = np.convolve(
        episode_rewards,
        np.ones(window) / window,
        mode="valid"
    )

    plt.figure(figsize=(10, 5))

    plt.plot(smoothed_rewards)

    plt.xlabel("Episode")
    plt.ylabel("Average Reward")
    plt.title(
        "Adaptive Prosthetic Controller - "
        "Training Reward"
    )

    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "training_reward.png"
        ),
        dpi=300
    )

    plt.close()

# ============================================================
# 15. PLOT TRAINING SUCCESS RATE
# ============================================================

if len(episode_success_rates) >= window:

    smoothed_success = np.convolve(
        episode_success_rates,
        np.ones(window) / window,
        mode="valid"
    ) * 100

    plt.figure(figsize=(10, 5))

    plt.plot(smoothed_success)

    plt.xlabel("Episode")
    plt.ylabel("Success Rate (%)")

    plt.title(
        "Adaptive Controller - "
        "Training Success Rate"
    )

    plt.ylim(0, 105)
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "training_success_rate.png"
        ),
        dpi=300
    )

    plt.close()

# ============================================================
# 16. PLOT SUCCESS RATE PER GESTURE
# ============================================================

gesture_names = [
    result["gesture"]
    for result in evaluation_results
]

gesture_success = [
    result["success_rate_percent"]
    for result in evaluation_results
]

plt.figure(figsize=(12, 6))

plt.bar(
    gesture_names,
    gesture_success
)

plt.xlabel("Gesture")
plt.ylabel("Task Success Rate (%)")

plt.title(
    "Prosthetic Controller Success Rate "
    "for Each Gesture"
)

plt.xticks(rotation=45, ha="right")
plt.ylim(0, 105)

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "gesture_success_rate.png"
    ),
    dpi=300
)

plt.close()

# ============================================================
# 17. SAVE Q-TABLE
# ============================================================

np.save(
    os.path.join(
        OUTPUT_DIR,
        "adaptive_q_table.npy"
    ),
    Q_table
)

# ============================================================
# 18. SAVE RESULTS
# ============================================================

results = {

    "project": "Adaptive Ultrasound-Based Prosthetic Control",

    "classifier": "Linear SVM",

    "reinforcement_learning_algorithm": "Q-Learning",

    "dataset": "mirror / Subject_1",

    "training_episodes": N_EPISODES,

    "maximum_steps_per_episode": MAX_STEPS,

    "learning_rate": LEARNING_RATE,

    "discount_factor": GAMMA,

    "initial_epsilon": EPSILON_START,

    "final_epsilon": float(epsilon),

    "svm_test_accuracy": float(svm_accuracy),

    "controller_task_success_rate_percent": float(
        overall_success_rate
    ),

    "average_control_steps": float(average_steps),

    "average_control_reward": float(average_reward),

    "average_final_distance": float(
        average_final_distance
    ),

    "training_time_seconds": float(training_time),

    "evaluation_trials_per_gesture": N_EVALUATION_TRIALS,

    "joint_variables": [
        "Thumb flexion",
        "Thumb opposition",
        "Index flexion",
        "Middle finger flexion",
        "Ring finger flexion",
        "Pinky flexion"
    ],

    "gesture_results": evaluation_results,

    "methodological_note": (
        "The controller learns to move a simulated hand "
        "from an initial configuration toward a target "
        "configuration. Target configurations are illustrative "
        "and are not measured anatomical joint angles. "
        "Task success measures reaching the simulated target, "
        "not real-world prosthesis performance."
    )
}

with open(
    os.path.join(
        OUTPUT_DIR,
        "adaptive_control_results.json"
    ),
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

print("\nAdaptive prosthetic simulation completed.")
