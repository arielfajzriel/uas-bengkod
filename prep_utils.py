import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class IQRClipper(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1, q3 = np.percentile(X, [25, 75], axis=0)
        iqr = q3 - q1
        self.low_ = np.where(iqr > 0, q1 - 1.5*iqr, -np.inf)
        self.high_ = np.where(iqr > 0, q3 + 1.5*iqr, np.inf)
        self.n_features_in_ = X.shape[1]
        return self
    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)
    def get_feature_names_out(self, names=None):
        return np.asarray(names, dtype=object)
