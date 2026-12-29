# battery-failure-prediction
# Battery Failure Prediction Using Neural Networks

A machine learning and deep learning project focused on predicting lithium-ion battery failure using real experimental data from NASA.

## Overview

This project develops and evaluates machine learning models to classify lithium-ion battery discharge cycles as either healthy or failed.

The main objective is to investigate whether battery operating characteristics can be used to identify potential failures.

The project includes a neural network implemented from scratch using NumPy, with manually implemented backpropagation and numerical gradient verification.

## Dataset

**Source:** NASA Li-ion Battery Aging Dataset

The project uses data from four batteries:

- B0005
- B0006
- B0007
- B0018

Dataset summary:

| Property | Value |
|---|---:|
| Total samples | 636 |
| Healthy samples | 505 |
| Failed samples | 131 |
| Input features | 4 |

### Input Features

- Cycle Number
- Temperature
- Voltage
- Usage Time

### Target Variable

Battery condition is defined using discharge capacity:

- `0`: Healthy (capacity ≥ 1.4 Ah)
- `1`: Failed (capacity < 1.4 Ah)

Capacity is used only to generate the target labels and is excluded from model inputs.

## Methodology

### Data Preparation

- Battery-level train, validation, and test splitting.
- StandardScaler normalization.
- Class weighting to address class imbalance.
- Prevention of data leakage.

### Models

Four models were developed and evaluated:

1. Logistic Regression (Baseline)
2. Manual Neural Network (NumPy)
3. Neural Network (TensorFlow/Keras)
4. Optimized Manual Neural Network

### Neural Network Architecture

Initial architecture:

`4 → 16 → 8 → 1`

Optimized architecture:

`4 → 32 → 16 → 8 → 1`

The manually implemented neural network includes:

- Forward Propagation
- ReLU Activation
- Sigmoid Activation
- Binary Cross-Entropy Loss
- Manual Backpropagation
- Adam Optimizer
- Gradient Checking

## Results

Final evaluation on the held-out B0006 test battery:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.839 | 0.686 | 1.000 | 0.814 | 0.987 |
| Manual Neural Network | 0.756 | 0.590 | 1.000 | 0.742 | 0.986 |
| Keras Neural Network | 0.696 | 0.536 | 1.000 | 0.698 | 0.999 |
| Optimized Manual Neural Network | 0.762 | 0.596 | 1.000 | 0.747 | 0.997 |

### Key Findings

- All four models achieved a recall of 1.0 on the test battery.
- Logistic Regression achieved the highest F1-score.
- Keras achieved the highest ROC-AUC.
- Increasing neural network complexity did not necessarily improve classification performance.
- Feature quality and differences between batteries significantly affected model behavior.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- TensorFlow
- Keras
- Jupyter Notebook

## Project Structure

```text
battery-failure-prediction/
├── README.md
├── notebooks/
│   └── battery_failure_prediction.ipynb
├── dataset/
│   └── README.md
├── results/
│   ├── figures/
│   └── model_comparison.csv
├── requirements.txt
└── LICENSE
```

## Limitations

- The dataset contains only four batteries.
- The test set represents a single held-out battery.
- Results may not generalize to different battery types or operating conditions.
- Further validation using additional batteries is necessary.

## Future Improvements

- Evaluate the models on additional battery datasets.
- Investigate alternative neural network architectures.
- Improve probability calibration and decision thresholds.
- Develop an interactive battery health prediction interface.

## Disclaimer

This project is an academic research and machine learning experiment. It is not a certified battery safety or diagnostic system.
