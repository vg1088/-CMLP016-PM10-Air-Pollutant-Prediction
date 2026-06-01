"""Support Vector Regression model definition."""

from sklearn.svm import SVR

from src import config


def build_svr_estimator(
    kernel: str = config.SVR_KERNEL,
    C: float = config.SVR_C,
    epsilon: float = config.SVR_EPSILON,
    gamma: str | float = config.SVR_GAMMA,
) -> SVR:
    """Create an SVR estimator (features are scaled in preprocessing)."""
    return SVR(kernel=kernel, C=C, epsilon=epsilon, gamma=gamma)
