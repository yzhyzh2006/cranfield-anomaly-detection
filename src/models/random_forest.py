"""Train and evaluate fold-specific supervised random forest detectors."""

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

if __package__:
    from .experiment import build_parser, run_cli
else:
    from experiment import build_parser, run_cli


N_ESTIMATORS = 300
MIN_SAMPLES_LEAF = 5
CLASS_WEIGHT = "balanced_subsample"
RANDOM_STATE = 42


def fit_random_forest(features, labels, *, class_weight=CLASS_WEIGHT):
    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        class_weight=class_weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ).fit(features, labels)
    # Accumulate probabilities in a stable order for threshold comparisons.
    return model.set_params(n_jobs=1)


class RandomForestDetector:
    def __init__(self, features, labels, *, class_weight=CLASS_WEIGHT):
        normal = int(np.count_nonzero(labels == 0))
        anomalous = int(np.count_nonzero(labels == 1))
        if not normal or not anomalous or normal + anomalous != len(labels):
            raise ValueError("Random forest fitting requires normal and anomalous labels (0, 1)")
        self.model = fit_random_forest(features, labels, class_weight=class_weight)
        self.details = {
            "n_estimators": len(self.model.estimators_),
            "fit_normal_windows": normal,
            "fit_anomaly_windows": anomalous,
        }

    def score(self, features):
        return self.model.predict_proba(features)[:, 1]

    def save(self, output_dir, fold, feature_names, threshold):
        joblib.dump(
            {
                "model": self.model,
                "feature_names": feature_names,
                "threshold": threshold,
                "score": "positive_class_probability",
            },
            output_dir / f"model_{fold}.joblib",
            compress=3,
        )


def fit_detector(features, labels, _args):
    return RandomForestDetector(features, labels)


def main():
    parser = build_parser(__doc__)
    args = parser.parse_args()
    run_cli(
        parser,
        args,
        output_name="random_forest",
        fit_detector=fit_detector,
        settings={
            "model": "random_forest_binary",
            "score": "positive_class_probability",
            "fit_roles": ["normal_fit", "fault_fit"],
            "n_estimators": N_ESTIMATORS,
            "min_samples_leaf": MIN_SAMPLES_LEAF,
            "class_weight": CLASS_WEIGHT,
            "random_state": RANDOM_STATE,
        },
        model_label="Random Forest",
        score_label="Anomaly class probability",
        supervised=True,
    )


if __name__ == "__main__":
    main()
