"""The two models, with every setting fixed before the first backtest run.

Both see only the three fundamental features. Momentum is deliberately left out:
it is the baseline they have to beat.
"""
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["storage_surprise", "hdd_anomaly", "cdd_anomaly"]


def ridge():
    # The scaler is inside the pipeline, so its mean and std are re-estimated from
    # each training window. Scaling the full dataset first would leak the future.
    return make_pipeline(StandardScaler(), Ridge(alpha=10.0))


def gradient_boosting():
    # Deliberately small: shallow trees and a low learning rate, because we have
    # a few hundred noisy rows. Trees do not need feature scaling.
    return GradientBoostingRegressor(
        n_estimators=100, max_depth=2, learning_rate=0.05, random_state=0)


MODELS = {"ridge": ridge, "gradient_boosting": gradient_boosting}
