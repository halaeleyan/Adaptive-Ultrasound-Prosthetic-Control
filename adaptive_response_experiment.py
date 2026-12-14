
import os
import json
import time
import joblib
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 1. CONFIGURATION
# ============================================================

Q_TABLE_PATH = os.path.join(
    "adaptive_prosthetic_results",
    "adaptive_q_table.npy"
)

OUTPUT_DIR = "adaptive_response_experiment_results"

N_CLASSES = 12
N_JOINTS = 6
N_LEVELS = 3

N_CONFIGURATIONS = N_LEVELS ** N_JOINTS
N_STATES = N_CLASSES * N_CONFIGURATIONS
N_ACTIONS = N_JOINTS * 2

ADAPTATION_EPISODES = 6000
EVALUATION_TRIALS = 30
MAX_STEPS = 25

LEARNING_RATE = 0.10
GAMMA = 0.95

EPSILON_START = 0.20
EPSILON_MIN = 0.03
EPSILON_DECAY = 0.9995

RANDOM_SEED = 42

# Simulated reduction in the index finger actuator response.
# An attempted index movement succeeds only 35% of the time.
IMPAIRED_JOINT = 2
IMPAIRED_RESPONSE_PROBABILITY = 0.35

os.makedirs(OUTPUT_DIR, exist_ok=True)

rng = np.random.default_rng(RANDOM_SEED)

GESTURE_NAMES = [
    "IndFlex",
    "MidFlex",
    "RinFlex",
    "PinFlex",
    "IndMidPinch",
    "IndMidRinPinch",
    "AllPinch",
    "AllPinch",
    "MidRinPinch",
    "Fist",
    "Hook",
    "Open"
]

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

# ============================================================
# 2. LOAD PREVIOUSLY TRAINED Q-TABLE
# ============================================================

print("Loading previously trained Q-table...")

if not os.path.exists(Q_TABLE_PATH):
    raise FileNotFoundError(
        f"Q-table not found: {Q_TABLE_PATH}"
    )

original_q_table = np.load(Q_TABLE_PATH)

expected_shape = (N_STATES, N_ACTIONS)

if original_q_table.shape != expected_shape:
    raise ValueError(
        f"Unexpected Q-table shape: {original_q_table.shape}. "
        f"Expected: {expected_shape}"
    )

# Keep one frozen copy for the non-adaptive controller.
frozen_q_table = original_q_table.copy()

# The adaptive controller starts from the same learned policy.
adaptive_q_table = original_q_table.copy()

print("Q-table loaded:", original_q_table.shape)

# ============================================================
# 3. STATE ENCODING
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
# 4. TARGET DISTANCE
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


# ============================================================
# 5. SIMULATED ACTUATOR
# ============================================================

def apply_actuator_action(configuration, action, random_generator):

    new_configuration = configuration.copy()

    if action < N_JOINTS:
        joint = action
        direction = 1
    else:
        joint = action - N_JOINTS
        direction = -1

    # Simulate reduced actuator response for one joint.
    if joint == IMPAIRED_JOINT:

        movement_success = (
            random_generator.random()
            < IMPAIRED_RESPONSE_PROBABILITY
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
# 6. REWARD FUNCTION
# ============================================================

def calculate_reward(old_configuration, new_configuration, target):

    old_distance = calculate_distance(
        old_configuration,
        target
    )

    new_distance = calculate_distance(
        new_configuration,
        target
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
# 7. CONTROLLER EXECUTION
# ============================================================

def run_controller(
    q_table,
    target_class,
    initial_configuration,
    random_generator,
    adaptive=False,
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
    reached_target = False
    steps_used = 0

    for step in range(MAX_STEPS):

        state = encode_state(
            target_class,
            configuration
        )

        # Epsilon-greedy selection during adaptation.
        if adaptive and random_generator.random() < epsilon:

            action = int(
                random_generator.integers(0, N_ACTIONS)
            )

        else:

            action = int(
                np.argmax(q_table[state])
            )

        # Actual actuator response may differ from
        # the commanded action.
        new_configuration = apply_actuator_action(
            configuration,
            action,
            random_generator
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

        # Update the Q-table only for the adaptive controller.
        if adaptive:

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

            reached_target = True
            break

    final_distance = calculate_distance(
        configuration,
        target
    )

    return {
        "success": reached_target,
        "steps": steps_used,
        "reward": total_reward,
        "final_distance": final_distance,
        "final_configuration": configuration.tolist()
    }


# ============================================================
# 8. EVALUATION FUNCTION
# ============================================================

def evaluate_controller(q_table, seed):

    evaluation_rng = np.random.default_rng(seed)

    successes = []
    rewards = []
    steps = []
    distances = []

    for target_class in range(N_CLASSES):

        for trial in range(EVALUATION_TRIALS):

            initial_configuration = evaluation_rng.integers(
                0,
                N_LEVELS,
                size=N_JOINTS
            )

            result = run_controller(
                q_table=q_table,
                target_class=target_class,
                initial_configuration=initial_configuration,
                random_generator=evaluation_rng,
                adaptive=False,
                epsilon=0.0
            )

            successes.append(
                int(result["success"])
            )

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
# 9. INITIAL EVALUATION
# ============================================================

print("\nEvaluating frozen controller under actuator impairment...")

baseline_metrics = evaluate_controller(
    frozen_q_table,
    RANDOM_SEED + 100
)

print("\nFrozen controller:")
print(
    f"Success rate: "
    f"{baseline_metrics['success_rate_percent']:.2f}%"
)

print(
    f"Average reward: "
    f"{baseline_metrics['average_reward']:.2f}"
)

# ============================================================
# 10. ADAPTATION TRAINING
# ============================================================

print("\nStarting online adaptation...")

training_start = time.perf_counter()

epsilon = EPSILON_START

episode_rewards = []
episode_successes = []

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

    result = run_controller(
        q_table=adaptive_q_table,
        target_class=target_class,
        initial_configuration=initial_configuration,
        random_generator=rng,
        adaptive=True,
        epsilon=epsilon
    )

    episode_rewards.append(result["reward"])
    episode_successes.append(
        int(result["success"])
    )

    epsilon = max(
        EPSILON_MIN,
        epsilon * EPSILON_DECAY
    )

    if (episode + 1) % 500 == 0:

        # Evaluate on separate trials without exploration.
        metrics = evaluate_controller(
            adaptive_q_table,
            RANDOM_SEED + episode + 1000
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
            f"Episode {episode + 1}/{ADAPTATION_EPISODES} | "
            f"Success: "
            f"{metrics['success_rate_percent']:.2f}% | "
            f"Reward: {metrics['average_reward']:.2f} | "
            f"Distance: "
            f"{metrics['average_final_distance']:.3f} | "
            f"Epsilon: {epsilon:.3f}"
        )

training_time = time.perf_counter() - training_start

# ============================================================
# 11. FINAL EVALUATION
# ============================================================

print("\nEvaluating adapted controller...")

final_metrics = evaluate_controller(
    adaptive_q_table,
    RANDOM_SEED + 99999
)

print("\n========== FINAL COMPARISON ==========")

print("\nFrozen controller:")
for key, value in baseline_metrics.items():
    print(f"{key}: {value:.3f}")

print("\nAdaptive controller:")
for key, value in final_metrics.items():
    print(f"{key}: {value:.3f}")

success_improvement = (
    final_metrics["success_rate_percent"]
    - baseline_metrics["success_rate_percent"]
)

reward_improvement = (
    final_metrics["average_reward"]
    - baseline_metrics["average_reward"]
)

print(
    f"\nSuccess rate improvement: "
    f"{success_improvement:+.2f} percentage points"
)

print(
    f"Reward improvement: {reward_improvement:+.2f}"
)

print(
    f"Adaptation training time: {training_time:.2f} seconds"
)

# ============================================================
# 12. PLOT SUCCESS RATE DURING ADAPTATION
# ============================================================

plt.figure(figsize=(10, 5))

plt.plot(
    checkpoint_episodes,
    checkpoint_success_rates,
    marker="o",
    label="Adaptive controller"
)

plt.axhline(
    baseline_metrics["success_rate_percent"],
    linestyle="--",
    label="Frozen controller baseline"
)

plt.xlabel("Adaptation Episodes")
plt.ylabel("Task Success Rate (%)")

plt.title(
    "Controller Adaptation Under Reduced Actuator Response"
)

plt.ylim(0, 105)
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "adaptation_success_rate.png"
    ),
    dpi=300
)

plt.close()

# ============================================================
# 13. PLOT REWARD DURING ADAPTATION
# ============================================================

plt.figure(figsize=(10, 5))

plt.plot(
    checkpoint_episodes,
    checkpoint_rewards,
    marker="o",
    label="Adaptive controller"
)

plt.axhline(
    baseline_metrics["average_reward"],
    linestyle="--",
    label="Frozen controller baseline"
)

plt.xlabel("Adaptation Episodes")
plt.ylabel("Average Reward")

plt.title(
    "Reward During Adaptive Controller Training"
)

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "adaptation_reward.png"
    ),
    dpi=300
)

plt.close()

# ============================================================
# 14. SAVE ADAPTED Q-TABLE
# ============================================================

np.save(
    os.path.join(
        OUTPUT_DIR,
        "adapted_q_table.npy"
    ),
    adaptive_q_table
)

# ============================================================
# 15. SAVE RESULTS
# ============================================================

results = {

    "experiment": (
        "Adaptive Control Under Changing Actuator Conditions"
    ),

    "adaptation_method": "Online Q-Learning",

    "impaired_joint": "Index finger flexion",

    "impaired_joint_index": IMPAIRED_JOINT,

    "actuator_response_probability": (
        IMPAIRED_RESPONSE_PROBABILITY
    ),

    "adaptation_episodes": ADAPTATION_EPISODES,

    "evaluation_trials_per_gesture": EVALUATION_TRIALS,

    "max_steps": MAX_STEPS,

    "learning_rate": LEARNING_RATE,

    "discount_factor": GAMMA,

    "baseline_frozen_controller": baseline_metrics,

    "adapted_controller": final_metrics,

    "success_rate_improvement_percentage_points": (
        float(success_improvement)
    ),

    "average_reward_improvement": float(
        reward_improvement
    ),

    "adaptation_training_time_seconds": float(
        training_time
    ),

    "checkpoint_episodes": checkpoint_episodes,

    "checkpoint_success_rates": checkpoint_success_rates,

    "checkpoint_average_rewards": checkpoint_rewards,

    "checkpoint_final_distances": checkpoint_distances,

    "note": (
        "This is a simulated actuator impairment experiment. "
        "The index finger actuator responds successfully to "
        "35 percent of commands. The adaptive controller updates "
        "its Q-table using feedback from the simulated hand. "
        "Results demonstrate adaptation only within this "
        "simulated environment, not physical prosthesis performance."
    )
}

with open(
    os.path.join(
        OUTPUT_DIR,
        "adaptation_experiment_results.json"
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

print("\n==========================================")
print("ADAPTATION EXPERIMENT COMPLETED")
print("Results saved in:", OUTPUT_DIR)
print("==========================================")
