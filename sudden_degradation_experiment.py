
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

OUTPUT_DIR = "sudden_degradation_results"

N_CLASSES = 12
N_JOINTS = 6
N_LEVELS = 3

N_CONFIGURATIONS = N_LEVELS ** N_JOINTS
N_STATES = N_CLASSES * N_CONFIGURATIONS
N_ACTIONS = N_JOINTS * 2

MAX_STEPS = 25
EVALUATION_TRIALS = 30
ADAPTATION_EPISODES = 6000

LEARNING_RATE = 0.10
GAMMA = 0.95

EPSILON_START = 0.20
EPSILON_MIN = 0.03
EPSILON_DECAY = 0.9995

# Normal operation: full actuator response.
NORMAL_RESPONSE = 1.0

# Sudden degradation: only 15% of index finger
# actuator commands produce the requested movement.
DEGRADED_RESPONSE = 0.15

IMPAIRED_JOINT = 2

RANDOM_SEED = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)

rng = np.random.default_rng(RANDOM_SEED)

# ============================================================
# TARGET HAND CONFIGURATIONS
# ============================================================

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
        f"Original Q-table not found: {Q_TABLE_PATH}"
    )

original_q_table = np.load(Q_TABLE_PATH)

expected_shape = (N_STATES, N_ACTIONS)

if original_q_table.shape != expected_shape:
    raise ValueError(
        f"Unexpected Q-table shape: {original_q_table.shape}. "
        f"Expected: {expected_shape}"
    )

frozen_q_table = original_q_table.copy()
adaptive_q_table = original_q_table.copy()

print("Q-table shape:", original_q_table.shape)

# ============================================================
# STATE ENCODING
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

    progress_reward = 2.0 * (
        old_distance - new_distance
    )

    movement_cost = -0.1

    reward = progress_reward + movement_cost

    if new_distance == 0:
        reward += 15.0

    return reward


# ============================================================
# ACTUATOR RESPONSE MODEL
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

    # Only the index finger actuator is degraded.
    if joint == IMPAIRED_JOINT:

        movement_success = (
            random_generator.random()
            < response_probability
        )

        if not movement_success:
            return new_configuration

    new_configuration[joint] = np.clip(
        new_configuration[joint] + direction,
        0,
        N_LEVELS - 1
    )

    return new_configuration


# ============================================================
# ONE CONTROL EPISODE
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
    steps_used = 0
    success = False

    for step in range(MAX_STEPS):

        state = encode_state(
            target_class,
            configuration
        )

        # Epsilon-greedy action selection.
        if learning and random_generator.random() < epsilon:

            action = int(
                random_generator.integers(0, N_ACTIONS)
            )

        else:

            action = int(
                np.argmax(q_table[state])
            )

        # Execute action and observe actual hand movement.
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

        new_distance = calculate_distance(
            new_configuration,
            target
        )

        # Online Q-learning update using actual feedback.
        if learning:

            if new_distance == 0:
                future_value = 0.0
            else:
                future_value = np.max(
                    q_table[next_state]
                )

            old_value = q_table[state, action]

            q_table[state, action] = (
                old_value
                + LEARNING_RATE * (
                    reward
                    + GAMMA * future_value
                    - old_value
                )
            )

        configuration = new_configuration.copy()

        total_reward += reward
        steps_used += 1

        if new_distance == 0:

            success = True
            break

    final_distance = calculate_distance(
        configuration,
        target
    )

    return {
        "success": success,
        "reward": total_reward,
        "steps": steps_used,
        "final_distance": final_distance
    }


# ============================================================
# MATCHED EVALUATION TRIALS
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
            q_table=q_table,
            target_class=trial["target_class"],
            initial_configuration=trial[
                "initial_configuration"
            ],
            response_probability=response_probability,
            random_generator=evaluation_rng,
            learning=False,
            epsilon=0.0
        )

        successes.append(int(result["success"]))
        rewards.append(result["reward"])
        steps.append(result["steps"])
        distances.append(result["final_distance"])

    return {
        "success_rate_percent": float(
            np.mean(successes) * 100
        ),
        "average_reward": float(
            np.mean(rewards)
        ),
        "average_steps": float(
            np.mean(steps)
        ),
        "average_final_distance": float(
            np.mean(distances)
        )
    }


# ============================================================
# PHASE 1: NORMAL OPERATION
# ============================================================

print("\nPHASE 1: Normal actuator operation")

evaluation_trials = create_evaluation_trials(
    RANDOM_SEED + 100
)

normal_metrics = evaluate_controller(
    frozen_q_table,
    evaluation_trials,
    NORMAL_RESPONSE,
    RANDOM_SEED + 200
)

print("Normal success rate:",
      normal_metrics["success_rate_percent"])


# ============================================================
# PHASE 2: SUDDEN ACTUATOR DEGRADATION
# ============================================================

print("\nPHASE 2: Sudden actuator degradation")

degraded_metrics = evaluate_controller(
    frozen_q_table,
    evaluation_trials,
    DEGRADED_RESPONSE,
    RANDOM_SEED + 200
)

print("Degraded success rate:",
      degraded_metrics["success_rate_percent"])


# ============================================================
# PHASE 3: ONLINE ADAPTATION
# ============================================================

print("\nPHASE 3: Online Q-learning adaptation")

training_start = time.perf_counter()

epsilon = EPSILON_START

checkpoint_episodes = []
checkpoint_success_rates = []
checkpoint_rewards = []
checkpoint_distances = []

for episode in range(ADAPTATION_EPISODES):

    target_class = int(
        rng.integers(0, N_CLASSES)
    )

    initial_configuration = rng.integers(
        0,
        N_LEVELS,
        size=N_JOINTS
    )

    run_episode(
        q_table=adaptive_q_table,
        target_class=target_class,
        initial_configuration=initial_configuration,
        response_probability=DEGRADED_RESPONSE,
        random_generator=rng,
        learning=True,
        epsilon=epsilon
    )

    epsilon = max(
        EPSILON_MIN,
        epsilon * EPSILON_DECAY
    )

    if (episode + 1) % 500 == 0:

        metrics = evaluate_controller(
            adaptive_q_table,
            evaluation_trials,
            DEGRADED_RESPONSE,
            RANDOM_SEED + 200
        )

        checkpoint_episodes.append(episode + 1)

        checkpoint_success_rates.append(
            metrics["success_rate_percent"]
        )

        checkpoint_rewards.append(
            metrics["average_reward"]
        )

        checkpoint_distances.append(
            metrics["average_final_distance"]
        )

        print(
            f"Episode {episode + 1}: "
            f"Success = "
            f"{metrics['success_rate_percent']:.2f}% | "
            f"Reward = "
            f"{metrics['average_reward']:.2f} | "
            f"Distance = "
            f"{metrics['average_final_distance']:.3f}"
        )

adaptation_time = time.perf_counter() - training_start


# ============================================================
# FINAL EVALUATION
# ============================================================

print("\nFinal evaluation after adaptation")

adapted_metrics = evaluate_controller(
    adaptive_q_table,
    evaluation_trials,
    DEGRADED_RESPONSE,
    RANDOM_SEED + 200
)

print("\n========== RESULTS ==========")

print("\nNormal operation:")
print(normal_metrics)

print("\nAfter sudden degradation:")
print(degraded_metrics)

print("\nAfter adaptation:")
print(adapted_metrics)

degradation_drop = (
    normal_metrics["success_rate_percent"]
    - degraded_metrics["success_rate_percent"]
)

recovery = (
    adapted_metrics["success_rate_percent"]
    - degraded_metrics["success_rate_percent"]
)

remaining_gap = (
    normal_metrics["success_rate_percent"]
    - adapted_metrics["success_rate_percent"]
)

print("\nPerformance drop:",
      f"{degradation_drop:.2f} percentage points")

print("Recovery after adaptation:",
      f"{recovery:+.2f} percentage points")

print("Remaining gap from normal:",
      f"{remaining_gap:.2f} percentage points")

print("Adaptation time:",
      f"{adaptation_time:.2f} seconds")


# ============================================================
# PLOT 1: THREE-PHASE COMPARISON
# ============================================================

phase_names = [
    "Normal",
    "After degradation",
    "After adaptation"
]

success_values = [
    normal_metrics["success_rate_percent"],
    degraded_metrics["success_rate_percent"],
    adapted_metrics["success_rate_percent"]
]

plt.figure(figsize=(9, 5))

plt.bar(
    phase_names,
    success_values
)

plt.ylabel("Task Success Rate (%)")
plt.xlabel("System Operating Phase")

plt.title(
    "Performance Before and After Actuator Degradation"
)

plt.ylim(0, 105)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "three_phase_success_comparison.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# PLOT 2: ADAPTATION PROGRESS
# ============================================================

plt.figure(figsize=(9, 5))

plt.plot(
    checkpoint_episodes,
    checkpoint_success_rates,
    marker="o",
    label="Adaptive controller"
)

plt.axhline(
    degraded_metrics["success_rate_percent"],
    linestyle="--",
    label="Frozen controller after degradation"
)

plt.axhline(
    normal_metrics["success_rate_percent"],
    linestyle=":",
    label="Normal operation"
)

plt.xlabel("Adaptation Episodes")
plt.ylabel("Task Success Rate (%)")

plt.title(
    "Recovery During Online Adaptation"
)

plt.ylim(0, 105)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "sudden_degradation_adaptation_curve.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# SAVE ADAPTED Q-TABLE
# ============================================================

np.save(
    os.path.join(
        OUTPUT_DIR,
        "sudden_degradation_adapted_q_table.npy"
    ),
    adaptive_q_table
)


# ============================================================
# SAVE EXPERIMENT RESULTS
# ============================================================

results = {

    "experiment": (
        "Sudden Actuator Degradation and Online Adaptation"
    ),

    "method": "Online Q-Learning",

    "impaired_joint": "Index finger flexion",

    "normal_response_probability": NORMAL_RESPONSE,

    "degraded_response_probability": DEGRADED_RESPONSE,

    "adaptation_episodes": ADAPTATION_EPISODES,

    "evaluation_trials_per_gesture": EVALUATION_TRIALS,

    "normal_operation": normal_metrics,

    "after_degradation": degraded_metrics,

    "after_adaptation": adapted_metrics,

    "performance_drop_percentage_points": float(
        degradation_drop
    ),

    "recovery_percentage_points": float(
        recovery
    ),

    "remaining_gap_percentage_points": float(
        remaining_gap
    ),

    "adaptation_time_seconds": float(
        adaptation_time
    ),

    "checkpoint_episodes": checkpoint_episodes,

    "checkpoint_success_rates": checkpoint_success_rates,

    "checkpoint_average_rewards": checkpoint_rewards,

    "checkpoint_final_distances": checkpoint_distances,

    "note": (
        "The experiment simulates a sudden reduction in the "
        "index finger actuator response. The frozen controller "
        "is evaluated before and after degradation. The adaptive "
        "controller then updates its Q-table using feedback from "
        "the simulated hand. This is a simulation-only experiment."
    )
}

with open(
    os.path.join(
        OUTPUT_DIR,
        "sudden_degradation_results.json"
    ),
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        results,
        file,
        indent=4,
        ensure_ascii=False
    )

print("\n======================================")
print("EXPERIMENT COMPLETED")
print("Results saved in:", OUTPUT_DIR)
print("======================================")
