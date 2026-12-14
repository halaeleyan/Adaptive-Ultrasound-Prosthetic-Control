
import os
import json
import time
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# CONFIGURATION
# ============================================================

Q_TABLE_PATH = os.path.join(
    "adaptive_prosthetic_results",
    "adaptive_q_table.npy"
)

OUTPUT_DIR = "sensitivity_analysis_results"

N_CLASSES = 12
N_JOINTS = 6
N_LEVELS = 3

N_CONFIGURATIONS = N_LEVELS ** N_JOINTS
N_STATES = N_CLASSES * N_CONFIGURATIONS
N_ACTIONS = N_JOINTS * 2

RESPONSE_LEVELS = [1.00, 0.60, 0.35, 0.15]

ADAPTATION_EPISODES = 6000
EVALUATION_TRIALS = 30
MAX_STEPS = 25

LEARNING_RATE = 0.10
GAMMA = 0.95

EPSILON_START = 0.20
EPSILON_MIN = 0.03
EPSILON_DECAY = 0.9995

IMPAIRED_JOINT = 2
RANDOM_SEED = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGET_CONFIGURATIONS = {
    0:  [0, 0, 2, 0, 0, 0],
    1:  [0, 0, 0, 2, 0, 0],
    2:  [0, 0, 0, 0, 2, 0],
    3:  [0, 0, 0, 0, 0, 2],
    4:  [1, 2, 2, 0, 0, 0],
    5:  [1, 2, 2, 2, 0, 0],
    6:  [1, 2, 2, 2, 2, 0],
    7:  [1, 2, 1, 1, 1, 1],
    8:  [1, 2, 0, 2, 2, 0],
    9:  [2, 0, 2, 2, 2, 2],
    10: [0, 0, 2, 2, 2, 0],
    11: [0, 0, 0, 0, 0, 0]
}

# ============================================================
# LOAD ORIGINAL Q-TABLE
# ============================================================

print("Loading original Q-table...")

if not os.path.exists(Q_TABLE_PATH):
    raise FileNotFoundError(
        f"Q-table not found: {Q_TABLE_PATH}"
    )

original_q_table = np.load(Q_TABLE_PATH)

if original_q_table.shape != (N_STATES, N_ACTIONS):
    raise ValueError(
        f"Unexpected Q-table shape: {original_q_table.shape}"
    )

print("Original Q-table loaded:", original_q_table.shape)

# ============================================================
# STATE ENCODING
# ============================================================

def encode_configuration(configuration):

    code = 0

    for value in configuration:
        code = code * N_LEVELS + int(value)

    return code


def encode_state(target_class, configuration):

    return (
        int(target_class) * N_CONFIGURATIONS
        + encode_configuration(configuration)
    )


# ============================================================
# DISTANCE AND REWARD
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


def calculate_reward(old_configuration, new_configuration, target):

    old_distance = calculate_distance(
        old_configuration, target
    )

    new_distance = calculate_distance(
        new_configuration, target
    )

    reward = 2.0 * (
        old_distance - new_distance
    ) - 0.1

    if new_distance == 0:
        reward += 15.0

    return reward


# ============================================================
# ACTUATOR MODEL
# ============================================================

def apply_action(
    configuration,
    action,
    response_probability,
    random_generator
):

    new_configuration = configuration.copy()

    if action < N_JOINTS:
        joint = action
        direction = 1
    else:
        joint = action - N_JOINTS
        direction = -1

    # Only the index finger actuator is affected.
    if joint == IMPAIRED_JOINT:

        if random_generator.random() >= response_probability:
            return new_configuration

    new_configuration[joint] = np.clip(
        new_configuration[joint] + direction,
        0,
        N_LEVELS - 1
    )

    return new_configuration


# ============================================================
# RUN ONE EPISODE
# ============================================================

def run_episode(
    q_table,
    target_class,
    initial_configuration,
    response_probability,
    random_generator,
    learning=False,
    epsilon=0.0
):

    target = np.array(
        TARGET_CONFIGURATIONS[target_class],
        dtype=np.int32
    )

    configuration = np.array(
        initial_configuration,
        dtype=np.int32
    )

    total_reward = 0.0
    steps = 0
    success = False

    for _ in range(MAX_STEPS):

        state = encode_state(
            target_class,
            configuration
        )

        if learning and random_generator.random() < epsilon:

            action = int(
                random_generator.integers(0, N_ACTIONS)
            )

        else:

            action = int(
                np.argmax(q_table[state])
            )

        new_configuration = apply_action(
            configuration,
            action,
            response_probability,
            random_generator
        )

        reward = calculate_reward(
            configuration,
            new_configuration,
            target
        )

        next_state = encode_state(
            target_class,
            new_configuration
        )

        distance = calculate_distance(
            new_configuration,
            target
        )

        if learning:

            future_value = (
                0.0 if distance == 0
                else np.max(q_table[next_state])
            )

            q_table[state, action] += (
                LEARNING_RATE * (
                    reward
                    + GAMMA * future_value
                    - q_table[state, action]
                )
            )

        configuration = new_configuration.copy()

        total_reward += reward
        steps += 1

        if distance == 0:
            success = True
            break

    return {
        "success": success,
        "reward": total_reward,
        "steps": steps,
        "final_distance": calculate_distance(
            configuration, target
        )
    }


# ============================================================
# CREATE COMMON EVALUATION TRIALS
# ============================================================

def create_evaluation_trials(seed):

    trial_rng = np.random.default_rng(seed)

    trials = []

    for target_class in range(N_CLASSES):

        for _ in range(EVALUATION_TRIALS):

            initial_configuration = trial_rng.integers(
                0,
                N_LEVELS,
                size=N_JOINTS
            )

            trials.append({
                "target_class": target_class,
                "initial_configuration": (
                    initial_configuration.copy()
                )
            })

    return trials


# ============================================================
# EVALUATE CONTROLLER
# ============================================================

def evaluate_controller(
    q_table,
    trials,
    response_probability,
    seed
):

    evaluation_rng = np.random.default_rng(seed)

    successes = []
    rewards = []
    steps = []
    distances = []

    for trial in trials:

        result = run_episode(
            q_table,
            trial["target_class"],
            trial["initial_configuration"],
            response_probability,
            evaluation_rng,
            learning=False
        )

        successes.append(int(result["success"]))
        rewards.append(result["reward"])
        steps.append(result["steps"])
        distances.append(result["final_distance"])

    return {
        "success_rate_percent": float(
            np.mean(successes) * 100
        ),
        "average_reward": float(np.mean(rewards)),
        "average_steps": float(np.mean(steps)),
        "average_final_distance": float(np.mean(distances))
    }


# ============================================================
# SENSITIVITY ANALYSIS
# ============================================================

evaluation_trials = create_evaluation_trials(
    RANDOM_SEED + 100
)

all_results = {}

total_start = time.perf_counter()

for level_index, response_probability in enumerate(
    RESPONSE_LEVELS
):

    print("\n====================================")
    print(
        f"Actuator response: "
        f"{response_probability * 100:.0f}%"
    )
    print("====================================")

    # Each condition starts from the original Q-table.
    frozen_q_table = original_q_table.copy()
    adaptive_q_table = original_q_table.copy()

    # --------------------------------------------------------
    # Frozen controller
    # --------------------------------------------------------

    frozen_metrics = evaluate_controller(
        frozen_q_table,
        evaluation_trials,
        response_probability,
        RANDOM_SEED + 200
    )

    print("\nFrozen controller:")
    print(frozen_metrics)

    # --------------------------------------------------------
    # Adaptive controller training
    # --------------------------------------------------------

    training_rng = np.random.default_rng(
        RANDOM_SEED + 300 + level_index
    )

    epsilon = EPSILON_START

    training_start = time.perf_counter()

    for episode in range(ADAPTATION_EPISODES):

        target_class = int(
            training_rng.integers(0, N_CLASSES)
        )

        initial_configuration = training_rng.integers(
            0,
            N_LEVELS,
            size=N_JOINTS
        )

        run_episode(
            adaptive_q_table,
            target_class,
            initial_configuration,
            response_probability,
            training_rng,
            learning=True,
            epsilon=epsilon
        )

        epsilon = max(
            EPSILON_MIN,
            epsilon * EPSILON_DECAY
        )

    training_time = (
        time.perf_counter() - training_start
    )

    # --------------------------------------------------------
    # Adaptive controller evaluation
    # --------------------------------------------------------

    adaptive_metrics = evaluate_controller(
        adaptive_q_table,
        evaluation_trials,
        response_probability,
        RANDOM_SEED + 200
    )

    improvement = (
        adaptive_metrics["success_rate_percent"]
        - frozen_metrics["success_rate_percent"]
    )

    all_results[str(int(response_probability * 100))] = {

        "response_probability": response_probability,

        "frozen_controller": frozen_metrics,

        "adaptive_controller": adaptive_metrics,

        "success_rate_improvement_percentage_points": (
            float(improvement)
        ),

        "adaptation_training_time_seconds": float(
            training_time
        )
    }

    print("\nAdaptive controller:")
    print(adaptive_metrics)

    print(
        f"\nSuccess rate improvement: "
        f"{improvement:+.2f} percentage points"
    )

    print(
        f"Training time: {training_time:.2f} seconds"
    )

    # Save the adapted table for this condition.
    np.save(
        os.path.join(
            OUTPUT_DIR,
            f"adapted_q_table_{int(response_probability * 100)}.npy"
        ),
        adaptive_q_table
    )


total_time = time.perf_counter() - total_start


# ============================================================
# SAVE JSON RESULTS
# ============================================================

results = {
    "experiment": "Actuator Response Sensitivity Analysis",

    "response_levels": RESPONSE_LEVELS,

    "adaptation_episodes_per_condition": (
        ADAPTATION_EPISODES
    ),

    "evaluation_trials_per_gesture": (
        EVALUATION_TRIALS
    ),

    "impaired_joint": "Index finger flexion",

    "results": all_results,

    "total_experiment_time_seconds": float(total_time),

    "note": (
        "Each actuator response condition starts from the same "
        "original Q-table. Frozen and adaptive controllers are "
        "evaluated using the same initial configurations and "
        "evaluation random seed. Adaptation is assessed only "
        "within the simulated actuator environment."
    )
}

json_path = os.path.join(
    OUTPUT_DIR,
    "sensitivity_analysis_results.json"
)

with open(json_path, "w", encoding="utf-8") as file:

    json.dump(
        results,
        file,
        indent=4,
        ensure_ascii=False
    )


# ============================================================
# PLOT SUCCESS RATE COMPARISON
# ============================================================

labels = [
    f"{int(p * 100)}%"
    for p in RESPONSE_LEVELS
]

frozen_values = [
    all_results[label]["frozen_controller"][
        "success_rate_percent"
    ]
    for label in labels
]

adaptive_values = [
    all_results[label]["adaptive_controller"][
        "success_rate_percent"
    ]
    for label in labels
]

x = np.arange(len(labels))
width = 0.35

plt.figure(figsize=(10, 6))

plt.bar(
    x - width / 2,
    frozen_values,
    width,
    label="Frozen controller"
)

plt.bar(
    x + width / 2,
    adaptive_values,
    width,
    label="Adaptive controller"
)

plt.xlabel("Index Finger Actuator Response (%)")
plt.ylabel("Task Success Rate (%)")

plt.title(
    "Sensitivity Analysis: Frozen vs Adaptive Controller"
)

plt.xticks(x, labels)
plt.ylim(0, 105)

plt.grid(axis="y", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "sensitivity_success_comparison.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# PLOT ADAPTIVE IMPROVEMENT
# ============================================================

improvements = [
    all_results[label][
        "success_rate_improvement_percentage_points"
    ]
    for label in labels
]

plt.figure(figsize=(9, 5))

plt.plot(
    labels,
    improvements,
    marker="o"
)

plt.axhline(0, linestyle="--")

plt.xlabel("Index Finger Actuator Response (%)")
plt.ylabel("Success Rate Improvement (Percentage Points)")

plt.title(
    "Adaptive Control Improvement at Different Response Levels"
)

plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "sensitivity_improvement.png"
    ),
    dpi=300
)

plt.close()


print("\n====================================")
print("SENSITIVITY ANALYSIS COMPLETED")
print("Results folder:", OUTPUT_DIR)
print(f"Total time: {total_time:.2f} seconds")
print("====================================")
