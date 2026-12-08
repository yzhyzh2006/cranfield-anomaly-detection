"""Train and evaluate fold-specific PCA reconstruction-error detectors."""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

if __package__:
    from .experiment import build_parser, run_cli
else:
    from experiment import build_parser, run_cli


def reconstruction_errors(features, scaler, model):
    standardized = scaler.transform(features)
    reconstruction = model.inverse_transform(model.transform(standardized))
    return np.square(standardized - reconstruction)


class PCADetector:
    def __init__(self, features, variance):
        self.scaler = StandardScaler().fit(features)
        if not np.any(self.scaler.var_ > 0):
            raise ValueError("All fitting features are constant")
        self.model = PCA(n_components=variance, svd_solver="full")
        self.model.fit(self.scaler.transform(features))
        self.details = {
            "components": self.model.n_components_,
            "retained_variance": float(self.model.explained_variance_ratio_.sum()),
        }

    def score(self, features):
        return reconstruction_errors(features, self.scaler, self.model).sum(axis=1)

    def save(self, output_dir, fold, feature_names, threshold):
        np.savez_compressed(
            output_dir / f"model_{fold}.npz",
            feature_names=np.asarray(feature_names),
            scaler_mean=self.scaler.mean_,
            scaler_scale=self.scaler.scale_,
            pca_mean=self.model.mean_,
            pca_components=self.model.components_,
            explained_variance_ratio=self.model.explained_variance_ratio_,
            threshold=threshold,
        )


def fit_detector(features, _labels, args):
    return PCADetector(features, args.variance)


def main():
    parser = build_parser(__doc__)
    parser.add_argument("--variance", type=float, default=0.95)
    args = parser.parse_args()
    if not 0 < args.variance < 1:
        parser.error("--variance must be between 0 and 1")
    run_cli(
        parser,
        args,
        output_name="pca",
        fit_detector=fit_detector,
        settings={
            "model": "pca_reconstruction_error",
            "explained_variance_target": args.variance,
            "score": "sum_squared_standardized_residuals",
        },
        model_label="PCA",
        score_label="Squared reconstruction error",
    )


if __name__ == "__main__":
    main()
