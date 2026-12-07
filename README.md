# Capstone Project: Income Prediction with GPU Acceleration

This project demonstrates the application of Deep Learning and GPU acceleration to predict income levels based on census data. It uses the  Adult dataset to classify individuals as earning above or below $50,000 per year.

## Features
- **Deep Neural Network**: A Multi-Layer Perceptron (MLP) built with PyTorch.
- **GPU Acceleration**: Utilizes Metal Performance Shaders (MPS) on macOS for fast training.

## Project Structure
- `src/`: Contains source code modules.
    - `data_loader.py`: Data loading and preprocessing.
    - `model.py`: Neural network architecture. 
    - `trainer.py`: Training and evaluation logic.
    - `utils.py`: Utility functions.
- `main.py`: Entry point for the application.

## Requirements
- Python 3.8+
- PyTorch
- Pandas
- Scikit-learn
- NumPy

## Installation

1.  **Install dependencies**:
    ```bash
    pipenv install
    ```

## Usage

1.  **Activate the virtual environment**:
    ```bash
    pipenv shell
    ```

2.  **Run the training script**:
    ```bash
    python main.py
    ```

3.  **Check Logs**:
    Execution logs are saved to `logs/execution.log`.

## Model Architecture
The model is a feedforward neural network with:
- **Input Layer**: Matches the number of features (after encoding).
- **Hidden Layers**: 3 fully connected layers with ReLU activation, Batch Normalization, and Dropout for regularization.
- **Output Layer**: Single neuron with Sigmoid activation for binary classification.
