"""Train and evaluate fold-specific Isolation Forest anomaly detectors."""

import joblib
from sklearn.ensemble import IsolationForest

if __package__:
    from .experiment import build_parser, run_cli
else:
    from experiment import build_parser, run_cli


N_ESTIMATORS = 300
MAX_SAMPLES = 256
RANDOM_STATE = 42


class IsolationForestDetector:
    def __init__(self, features):
        self.model = IsolationForest(
            n_estimators=N_ESTIMATORS,
            max_samples=min(MAX_SAMPLES, len(features)),
            contamination="auto",
            random_state=RANDOM_STATE,
        ).fit(features)
        self.details = {
            "n_estimators": len(self.model.estimators_),
            "max_samples": self.model.max_samples_,
        }

    def score(self, features):
        return -self.model.score_samples(features)

    def save(self, output_dir, fold, feature_names, threshold):
        joblib.dump(
            {
                "model": self.model,
                "feature_names": feature_names,
                "threshold": threshold,
                "score": "negative_score_samples",
            },
            output_dir / f"model_{fold}.joblib",
            compress=3,
        )


def fit_detector(features, _labels, _args):
    return IsolationForestDetector(features)


def main():
    parser = build_parser(__doc__)
    args = parser.parse_args()
    run_cli(
        parser,
        args,
        output_name="isolation_forest",
        fit_detector=fit_detector,
        settings={
            "model": "isolation_forest",
            "score": "negative_score_samples",
            "n_estimators": N_ESTIMATORS,
            "max_samples_limit": MAX_SAMPLES,
            "contamination": "auto",
            "random_state": RANDOM_STATE,
        },
        model_label="Isolation Forest",
        score_label="-score_samples",
    )


if __name__ == "__main__":
    main()
