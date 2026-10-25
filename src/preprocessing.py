"""Preprocessing shared by every model, kept inside the Pipeline so it is refit on each fold."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["Age", "Deductible"]
BINARY = ["age_zero"]
# Year is a time marker, not something a model can use on future claims.
EXCLUDED_BY_DEFAULT = ["Year"]
RARE_CATEGORY_MIN_CLAIMS = 30


def make_preprocessor(X, use_year=False):
    excluded = [] if use_year else EXCLUDED_BY_DEFAULT
    numeric = [c for c in NUMERIC if c in X.columns]
    binary = [c for c in BINARY if c in X.columns]
    categorical = [c for c in X.columns if c not in numeric + binary + excluded]
    coded = [c for c in categorical if pd.api.types.is_numeric_dtype(X[c])]
    text = [c for c in categorical if c not in coded]

    one_hot = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=RARE_CATEGORY_MIN_CLAIMS, sparse_output=False)
    return ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("binary", "passthrough", binary),
        ("coded", one_hot, coded),
        ("text", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="missing")), ("onehot", one_hot)]), text),
    ], remainder="drop")


def build_pipeline(model, X, use_year=False):
    return Pipeline([("preprocess", make_preprocessor(X, use_year)), ("model", model)])
