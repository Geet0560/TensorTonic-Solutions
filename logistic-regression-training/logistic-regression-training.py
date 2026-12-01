
import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(
        z >= 0,
        1 / (1 + np.exp(-z)),
        np.exp(z) / (1 + np.exp(z))
    )


def train_logistic_regression(
    X: np.ndarray,
    y: np.ndarray,
    lr: float = 0.1,
    steps: int = 1000
) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """

    m, n = X.shape

    # Initialize weights and bias
    w = np.zeros(n)
    b = 0.0

    # Gradient descent
    for _ in range(steps):

        # 1. Calculate predictions
        z = np.dot(X, w) + b
        y_pred = _sigmoid(z)

        # 2. Calculate errors
        error = y_pred - y

        # 3. Calculate gradients
        dw = np.dot(X.T, error) / m
        db = np.sum(error) / m

        # 4. Update parameters
        w -= lr * dw
        b -= lr * db

    return w, b