from sklearn.base import BaseEstimator, TransformerMixin

class UpperQuantileClipper(BaseEstimator, TransformerMixin):

    def __init__(self, columns, quantile=0.99):
        self.columns = columns
        self.quantile = quantile

    def fit(self, X, y=None):
        self.upper_bounds_ = X[self.columns].quantile(
            self.quantile
        )
        return self

    def transform(self, X):
        X = X.copy()

        for col in self.columns:
            X[col] = X[col].clip(
                upper=self.upper_bounds_[col]
            )

        return X