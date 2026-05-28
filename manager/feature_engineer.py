import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class FeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        df=X.copy()
        df = df.sort_values(by=['<DTYYYYMMDD>'], ascending=True).reset_index(drop=True)
        df["log_return"] = np.log(df["<CLOSE>"] / df["<CLOSE>"].shift(1))
        df["target"] = df["log_return"].shift(-1)
        df["return_lag1"] = df["log_return"].shift(1)
        df["return_lag2"] = df["log_return"].shift(2)
        df["return_lag3"] = df["log_return"].shift(3)
        df["ranges"] = df["<HIGH>"] - df["<LOW>"]
        df["body"] = df["<CLOSE>"] - df["<OPEN>"]
        df["volatility"] = df["ranges"] / df["<CLOSE>"].shift(1)
        df["ma_5"] = df["<CLOSE>"].rolling(window=5).mean()
        df["ma_5_diff"] = df["<CLOSE>"] - df["ma_5"]
        df["volume_ratio"] = df["<VOL>"] / df["<VOL>"].rolling(window=5).mean()
        df = df.dropna()
        col_features = ["log_return", "return_lag1", "return_lag2", "return_lag3", "ranges", "body", "volatility",
                        "ma_5", "ma_5_diff", "volume_ratio"]
        df =df[col_features + ["target"]]
        return df