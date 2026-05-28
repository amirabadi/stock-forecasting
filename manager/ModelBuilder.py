from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from manager.feature_engineer import FeatureEngineer


class ModelBuilder:

    @staticmethod
    def build_xgb_pipeline():
        return Pipeline([
            ("feature_engineering",FeatureEngineer()),
            ("scaler",StandardScaler())
        ])
