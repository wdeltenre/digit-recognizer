# Digit Recognizer

A neural network solution to the [Kaggle Digit Recognizer competition](https://www.kaggle.com/competitions/digit-recognizer) — classifying handwritten digits (0–9) from the MNIST dataset.

## Overview

Each image is a 28×28 grayscale handwritten digit, flattened into 784 pixel features. The goal is to predict which digit (0–9) each image represents and submit predictions to Kaggle for evaluation.

## Approach

1. **Exploratory Data Analysis** — using [QuickEDA](https://github.com/wdeltenre/QuickEDA) to sanity-check shape, types, missing values and pixel distributions.
2. **Dimensionality Reduction** — PCA retaining 95% of explained variance, cutting 784 pixel features down to a much smaller set of components.
3. **Model Training** — a feedforward neural network (TensorFlow/Keras) with a 64-unit ReLU hidden layer and a 10-unit softmax output layer.
4. **Evaluation & Submission** — predictions generated on the Kaggle test set and formatted for submission.

## Results

The model reaches **~95.5% validation accuracy** after training.

## Tech stack

- Python, pandas, NumPy
- scikit-learn (PCA)
- TensorFlow / Keras (neural network)
- matplotlib, seaborn (visualization)

## Project structure

```
digit_recognizer/
├── digit_recognizer.ipynb   # full pipeline: EDA → PCA → model → predictions
├── train.csv                # Kaggle training data (labeled)
├── test.csv                 # Kaggle test data (unlabeled)
├── sample_submission.csv    # Kaggle submission format
└── requirements.txt
```

## Getting started

```bash
git clone https://github.com/wdeltenre/digit-recognizer.git
cd digit-recognizer
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

## Acknowledgments

EDA powered by [QuickEDA](https://github.com/wdeltenre/QuickEDA), a Streamlit tool I designed and built myself to speed up dataset exploration across all my projects.
