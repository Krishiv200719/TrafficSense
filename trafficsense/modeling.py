"""Model pipelines. Each pipeline takes raw-schema rows and does all preprocessing itself."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .features import NUMERIC_FEATURES, TIME_CATEGORICAL, WEATHER_CATEGORICAL, build_features

RANDOM_STATE = 42


def make_preprocessor(scale_numeric: bool) -> Pipeline:
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:  # only distance/gradient-based linear models need it
        numeric_steps.append(("scale", StandardScaler()))
    encode = ColumnTransformer(
        [
            ("numeric", Pipeline(numeric_steps), NUMERIC_FEATURES),
            ("time", OneHotEncoder(handle_unknown="ignore", sparse_output=False), TIME_CATEGORICAL),
            (
                "weather",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                WEATHER_CATEGORICAL,
            ),
        ]
    )
    return Pipeline([("features", FunctionTransformer(build_features)), ("encode", encode)])


def make_pipeline(estimator, scale_numeric: bool = False) -> Pipeline:
    return Pipeline([("preprocess", make_preprocessor(scale_numeric)), ("model", estimator)])


def regression_models() -> dict:
    return {
        "Linear Regression": make_pipeline(LinearRegression(), scale_numeric=True),
        "Decision Tree": make_pipeline(
            DecisionTreeRegressor(max_depth=12, min_samples_leaf=5, random_state=RANDOM_STATE)
        ),
        "Random Forest": make_pipeline(
            RandomForestRegressor(n_estimators=150, min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE)
        ),
        "Gradient Boosting": make_pipeline(HistGradientBoostingRegressor(random_state=RANDOM_STATE)),
    }


def classification_models() -> dict:
    return {
        "Logistic Regression": make_pipeline(LogisticRegression(max_iter=3000), scale_numeric=True),
        "Decision Tree": make_pipeline(
            DecisionTreeClassifier(max_depth=12, min_samples_leaf=5, random_state=RANDOM_STATE)
        ),
        "Random Forest": make_pipeline(
            RandomForestClassifier(n_estimators=150, min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE)
        ),
        "Gradient Boosting": make_pipeline(HistGradientBoostingClassifier(random_state=RANDOM_STATE)),
    }
