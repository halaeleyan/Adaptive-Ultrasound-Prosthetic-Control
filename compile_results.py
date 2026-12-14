# retrieves and parses results files, generates results plots
import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from run_training_sequence import AttentionBiasType


## test accuracy
### histogram
#### 50 epochs (n=30)
#### 150 epochs (n=30)
#### 250 epochs (n=10)
### summary metrics table
#### 50 epochs (n=30)
#### 150 epochs (n=30)
#### 250 epochs (n=10)

## precision
### summary metrics table
#### 50 epochs (n=30)
#### 150 epochs (n=30)
#### 250 epochs (n=10)

## recall
### summary metrics table
#### 50 epochs (n=30)
#### 150 epochs (n=30)
#### 250 epochs (n=10)

## F1 score
### summary metrics table
#### 50 epochs (n=30)
#### 150 epochs (n=30)
#### 250 epochs (n=10)

# batch result files used in analysis
## 50 epochs (n=30)
# batch_20260911_095721.json (combo)
# batch_20260910_194457.json (sigmoid)

## 150 epochs (n=30)

## 250 epochs (n=10)
# results/batches/batch_20260909_050054.json
# results/batches/batch_20260910_071618.json
# results/batches/batch_20260910_135057.json
# results/batches/batch_20260913_000028.json (no bias)

def get_batch_results(batch_results_filepath: Path) -> dict[str, object]:
    """
    Builds a json-like dictionary from a batch results json file.
    """
    with open(batch_results_filepath, "r") as f:
        batch_results  = json.load(f)
    return batch_results

def get_test_accuracies(batch_results: dict[str, object], bias_type: AttentionBiasType, bias_strength: float) -> list[float]:
    """
    Given a batch results dictionary, returns a list of test accuracies for a given bias type and strength.
    """
    if bias_type.value not in batch_results:
        return []
    trial_data: list[dict[str, object]] = batch_results[bias_type.value]
    test_accuracies: list[float] = [float(x["test_accuracy"]) for x in trial_data if x["attn_bias_strength"] == bias_strength]
    # print(f'returning test_accuracies: {test_accuracies}')
    return test_accuracies

def get_metrics_results(metrics_results_filepath: Path) -> dict[str, object]:
    """
    Builds a json-like dictionary from a metrics results json file.
    """
    with open(metrics_results_filepath, "r") as f:
        metrics_results = json.load(f)
    return metrics_results

def get_metrics_accuracies(metrics_filepaths: list[Path]) -> list[float]:
    """
    Given a list of metrics results filepaths, returns a list of test accuracies.
    NOTE: unlike `get_test_accuracies()`, this function does not check the bias 
    type and strength. You will need to confirm that the correct metrics results
    filepaths are passed to this function.
    """
    metrics_accuracies: list[float] = []
    for metrics_filepath in metrics_filepaths:
        metrics_results = get_metrics_results(metrics_filepath)
        metrics_accuracies.append(float(metrics_results['training_details']['test_accuracy']))
    return metrics_accuracies

# NOTE: these colours have been chosen to have distinct and evenly spaced luminance
# in an HCL (Hue, Chroma, Luminance) color space. The resulting plot should have
# distinct bar colours whether the figure is printed in colour or greyscale.
chart_colors: dict[str, str] = {
    "bright_lime": "#63ff79",
    "deep_blue": "#0000f7",
    "mid_pink": "#d7117c",
    "dim_orange": "#dc870d",
    "midnight_green": "#001607",
}

hist_colors = [
    chart_colors["bright_lime"],
    chart_colors["deep_blue"],
    chart_colors["mid_pink"],
    chart_colors["dim_orange"],
    chart_colors["midnight_green"],
]

config_labels = [
    "0.00 strength (no bias)",
    "0.25 strength sigmoid bias",
    "0.25 strength combo bias",
    "4.00 strength sigmoid bias",
    "4.00 strength combo bias",
]

# def get_metrics_files_for_epochs_and_

def plot_50_epochs_histogram() -> None:

    batch_results_filepath_sigmoid_50: Path = Path("results/batches/batch_20260910_194457.json")
    batch_results_filepath_combo_50: Path = Path("results/batches/batch_20260911_095721.json")

    test_configurations: list[dict[str, AttentionBiasType | float | Path]] = [
        {
            "bias_type": AttentionBiasType.SIGMOID,
            "bias_strength": 0.0,
            "batch_filepath": batch_results_filepath_sigmoid_50,
        },
        {
            "bias_type": AttentionBiasType.SIGMOID,
            "bias_strength": 0.25,
            "batch_filepath": batch_results_filepath_sigmoid_50
        },
        {
            "bias_type": AttentionBiasType.COMBO,
            "bias_strength": 0.25,
            "batch_filepath": batch_results_filepath_combo_50
        },
        {
            "bias_type": AttentionBiasType.SIGMOID,
            "bias_strength": 4.00,
            "batch_filepath": batch_results_filepath_sigmoid_50
        },
        {
            "bias_type": AttentionBiasType.COMBO,
            "bias_strength": 4.00,
            "batch_filepath": batch_results_filepath_combo_50
        },
    ]

    datasets: list[list[float]] = []

    for test_config in test_configurations:
        batch_json: dict[str, object] = get_batch_results(test_config["batch_filepath"])
        test_accuracies: list[float] = get_test_accuracies(batch_json, test_config["bias_type"], float(test_config["bias_strength"]))
        print(f'{test_config["bias_type"]} strength {test_config["bias_strength"]} accuracies count: {len(test_accuracies)}')
        datasets.append(test_accuracies)

    hist_bins = np.linspace(0, 1, 41)
    # print(f'hisxt bins: {hist_bins}')
    # print(f'hist bins length: {len(hist_bins)}')

    x_axis_labels: list[str] = []
    for i in range(0, 41):
        x_axis_labels.append(f'{i*0.025:.4f}')

    # calculate frequency max
    all_frequencies = [
        # frequency, bins = np.histogram(dataset, bins)
        np.histogram(dataset, bins=hist_bins)[0]
        for dataset in datasets
    ]

    frequency_max = max(
        int(max(frequencies))
        for frequencies in all_frequencies
    )

    y_axis_ticks: list[int] = list(range(0, (frequency_max + 1)))

    fig, ax0 = plt.subplots(nrows=1, ncols=1, figsize=(16, 6), dpi=150)
    ax0.hist(
        datasets,
        bins=hist_bins,
        density=False,
        histtype="bar",
        color=hist_colors,
        rwidth=0.98,
        label=config_labels
    )
    ax0.legend(prop={"size": 10}, loc="upper center")
    ax0.set_yticks(y_axis_ticks)
    ax0.grid(
        axis="y",
        linestyle="--",
        linewidth=0.8,
        alpha=0.6
    )
    ax0.set_xticks(ticks=hist_bins, labels=x_axis_labels, rotation=-90)
    ax0.set_xlim(left=0, right=1)
    # highlight the random chance bin (1/12 ≈ 0.0833)
    ax0.axvspan(
        0.0750,
        0.1000,
        ymin=0,
        ymax=1,
        color="gray",
        alpha=0.15
    )
    ax0.set_title("Test accuracy histogram for ViT trained for 50 epochs\nwith and without attention bias (n=30)")

    fig.tight_layout()
    plt.show()


def plot_150_epochs_histogram() -> None:
    metrics_results_filepaths_sigmoid_150_0p25: list[Path] = [
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_145648.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260828_201049.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260828_203023.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260828_205009.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_100300.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_102253.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_104305.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_110215.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_112134.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_114058.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_120038.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_123912.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_125833.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_131802.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_133748.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_135726.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_141708.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_143701.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_151631.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_153603.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_155543.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_161523.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_163457.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_165438.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_171412.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_173352.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_175336.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_181318.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_183254.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_185238.json"),
    ]
    
    metrics_results_filepaths_sigmoid_150_4p0: list[Path] = [
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_104439.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_102444.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_100452.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_094506.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_092517.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_090531.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_084541.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_082554.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_080619.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_074638.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_070719.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_064738.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_062754.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_060811.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_054831.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_052849.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_050912.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_044936.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_043000.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_041033.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_035054.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_033117.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_031147.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_025226.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_023308.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_021337.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_015401.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_013427.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_011452.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_072700.json"),
    ]
    
    batch_results_filepaths_sigmoid_150: list[Path] = [
        Path("results/batches/batch_20260828_151611.json"),
        Path("results/batches/batch_20260907_123912.json"),
        Path("results/batches/batch_20260912_011452.json"),
        Path("results/batches/batch_20260907_004113.json"),
    ]

    batch_results_filepaths_combo_150: list[Path] = [
        Path("results/batches/batch_20260907_201614.json"),
        Path("results/batches/batch_20260912_011452.json"),
    ]

    test_configurations: list[dict[str, AttentionBiasType | float | list[Path]]] = [
        {
            "bias_type": AttentionBiasType.SIGMOID,
            "bias_strength": 0.0,
            "batch_filepaths": batch_results_filepaths_sigmoid_150,
            "use_metrics_filepaths": False,
        },
        {
            "bias_type": AttentionBiasType.SIGMOID,
            "bias_strength": 0.25,
            "batch_filepaths": metrics_results_filepaths_sigmoid_150_4p0,
            "use_metrics_filepaths": True,
        },
        {
            "bias_type": AttentionBiasType.COMBO,
            "bias_strength": 0.25,
            "batch_filepaths": batch_results_filepaths_combo_150,
            "use_metrics_filepaths": False,
        },
        {
            "bias_type": AttentionBiasType.SIGMOID,
            "bias_strength": 4.00,
            "batch_filepaths": metrics_results_filepaths_sigmoid_150_0p25,
            "use_metrics_filepaths": True,
        },
        {
            "bias_type": AttentionBiasType.COMBO,
            "bias_strength": 4.00,
            "batch_filepaths": batch_results_filepaths_combo_150,
            "use_metrics_filepaths": False,
        },
    ]

    datasets: list[list[float]] = []

    for test_config in test_configurations:
        test_accuracies: list[float] = []
        if not test_config["use_metrics_filepaths"]:
            for filepath in test_config["batch_filepaths"]:
                batch_json: dict[str, object] = get_batch_results(filepath)
                test_accuracies.extend(get_test_accuracies(batch_json, test_config["bias_type"], float(test_config["bias_strength"])))
        else:
            test_accuracies = get_metrics_accuracies(test_config["batch_filepaths"])
        print(f'{test_config["bias_type"]} strength {test_config["bias_strength"]} accuracies count: {len(test_accuracies)}')
        if len(test_accuracies) > 0:
            datasets.append(test_accuracies)

    hist_bins = np.linspace(0, 1, 41)
    # print(f'hisxt bins: {hist_bins}')
    # print(f'hist bins length: {len(hist_bins)}')

    x_axis_labels: list[str] = []
    for i in range(0, 41):
        x_axis_labels.append(f'{i*0.025:.4f}')

    # calculate frequency max
    all_frequencies = [
        # frequency, bins = np.histogram(dataset, bins)
        np.histogram(dataset, bins=hist_bins)[0]
        for dataset in datasets
    ]

    frequency_max = max(
        int(max(frequencies))
        for frequencies in all_frequencies
    )

    hist_colors = [
        chart_colors["bright_lime"],
        chart_colors["deep_blue"],
        chart_colors["mid_pink"],
        chart_colors["dim_orange"],
        chart_colors["midnight_green"],
    ]

    config_labels = [
        "0.00 strength (no bias)",
        "0.25 strength sigmoid bias",
        "0.25 strength combo bias",
        "4.00 strength sigmoid bias",
        "4.00 strength combo bias",
    ]

    y_axis_ticks: list[int] = list(range(0, (frequency_max + 1)))

    fig, ax0 = plt.subplots(nrows=1, ncols=1, figsize=(16, 6), dpi=150)
    ax0.hist(
        datasets,
        bins=hist_bins,
        density=False,
        histtype="bar",
        color=hist_colors,
        rwidth=0.98,
        label=config_labels
    )
    ax0.legend(prop={"size": 10})
    ax0.set_yticks(y_axis_ticks)
    ax0.grid(
        axis="y",
        linestyle="--",
        linewidth=0.8,
        alpha=0.6
    )
    ax0.set_xticks(ticks=hist_bins, labels=x_axis_labels, rotation=-90)
    ax0.set_xlim(left=0, right=1)
    # highlight the random chance bin (1/12 ≈ 0.0833)
    ax0.axvspan(
        0.0750,
        0.1000,
        ymin=0,
        ymax=1,
        color="gray",
        alpha=0.15
    )
    ax0.set_title("Test accuracy histogram for ViT trained for 150 epochs\nwith and without attention bias (n=30)")

    fig.tight_layout()
    plt.show()



def plot_250_epochs_histogram() -> None:
    batch_results_filepaths_sigmoid_250: list[Path] = [
        Path("results/batches/batch_20260913_000028.json"),
        Path("results/batches/batch_20260909_050054.json"),
        Path("results/batches/batch_20260910_071618.json"),
        Path("results/batches/batch_20260910_135057.json"),
    ]

    batch_results_filepaths_combo_250: list[Path] = [
        Path("results/batches/batch_20260913_000028.json"),
        Path("results/batches/batch_20260909_050054.json"),
        Path("results/batches/batch_20260910_071618.json"),
        Path("results/batches/batch_20260910_135057.json"),
    ]

    test_configurations: list[dict[str, AttentionBiasType | float | list[Path]]] = [
        {
            "bias_type": AttentionBiasType.SIGMOID,
            "bias_strength": 0.0,
            "batch_filepaths": batch_results_filepaths_sigmoid_250,
        },
        {
            "bias_type": AttentionBiasType.SIGMOID,
            "bias_strength": 0.25,
            "batch_filepaths": batch_results_filepaths_sigmoid_250
        },
        {
            "bias_type": AttentionBiasType.COMBO,
            "bias_strength": 0.25,
            "batch_filepaths": batch_results_filepaths_combo_250
        },
        {
            "bias_type": AttentionBiasType.SIGMOID,
            "bias_strength": 4.00,
            "batch_filepaths": batch_results_filepaths_sigmoid_250
        },
        {
            "bias_type": AttentionBiasType.COMBO,
            "bias_strength": 4.00,
            "batch_filepaths": batch_results_filepaths_combo_250
        },
    ]

    datasets: list[list[float]] = []

    for test_config in test_configurations:
        test_accuracies: list[float] = []
        for filepath in test_config["batch_filepaths"]:
            batch_json: dict[str, object] = get_batch_results(filepath)
            test_accuracies.extend(get_test_accuracies(batch_json, test_config["bias_type"], float(test_config["bias_strength"])))
        print(f'{test_config["bias_type"]} strength {test_config["bias_strength"]} accuracies count: {len(test_accuracies)}')
        if len(test_accuracies) > 0:
            datasets.append(test_accuracies)
        
    hist_bins = np.linspace(0, 1, 41)
    # print(f'hisxt bins: {hist_bins}')
    # print(f'hist bins length: {len(hist_bins)}')

    x_axis_labels: list[str] = []
    for i in range(0, 41):
        x_axis_labels.append(f'{i*0.025:.4f}')

    # calculate frequency max
    all_frequencies = [
        # frequency, bins = np.histogram(dataset, bins)
        np.histogram(dataset, bins=hist_bins)[0]
        for dataset in datasets
    ]

    frequency_max = max(
        int(max(frequencies))
        for frequencies in all_frequencies
    )

    hist_colors = [
        chart_colors["bright_lime"],
        # chart_colors["deep_blue"],
        # chart_colors["mid_pink"],
        chart_colors["dim_orange"],
        chart_colors["midnight_green"],
    ]
    
    config_labels = [
        "0.00 strength (no bias)",
        # "0.25 strength sigmoid bias",
        # "0.25 strength combo bias",
        "4.00 strength sigmoid bias",
        "4.00 strength combo bias",
    ]

    y_axis_ticks: list[int] = list(range(0, (frequency_max + 1)))

    fig, ax0 = plt.subplots(nrows=1, ncols=1, figsize=(16, 6), dpi=150)
    ax0.hist(
        datasets,
        bins=hist_bins,
        density=False,
        histtype="bar",
        color=hist_colors,
        rwidth=0.98,
        label=config_labels
    )
    ax0.legend(prop={"size": 10})
    ax0.set_yticks(y_axis_ticks)
    ax0.grid(
        axis="y",
        linestyle="--",
        linewidth=0.8,
        alpha=0.6
    )
    ax0.set_xticks(ticks=hist_bins, labels=x_axis_labels, rotation=-90)
    ax0.set_xlim(left=0, right=1)
    # highlight the random chance bin (1/12 ≈ 0.0833)
    ax0.axvspan(
        0.0750,
        0.1000,
        ymin=0,
        ymax=1,
        color="gray",
        alpha=0.15
    )
    ax0.set_title("Test accuracy histogram for ViT trained for 250 epochs\nwith and without attention bias (n=10)")

    fig.tight_layout()
    plt.show()

# TODO: add summary metrics tables for all epochs counts (piggyback on histogram functions for now)
# TODO: (maybe) do batch runs for 250 epochs, 0.25 strength?


def generate_summary_metrics_table() -> None:
    pass

if __name__ == "__main__":
    plot_50_epochs_histogram()
    plot_150_epochs_histogram()
    plot_250_epochs_histogram()
