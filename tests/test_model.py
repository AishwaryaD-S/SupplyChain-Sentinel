from sentinel.data import make_demo_data, FEATURES, TARGET
from sentinel.model import CAT, NUM
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def test_feature_partition_is_complete():
    assert set(CAT).isdisjoint(NUM)
    assert set(CAT + NUM) == set(FEATURES)


def test_training_pipeline_can_fit_and_predict():
    df = make_demo_data(500, seed=7)
    prep = ColumnTransformer([
        ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('ohe', OneHotEncoder(handle_unknown='ignore'))]), CAT),
        ('num', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), NUM),
    ])
    pipe = Pipeline([('prep', prep), ('model', RandomForestClassifier(n_estimators=20, random_state=7))])
    pipe.fit(df[FEATURES], df[TARGET])
    assert pipe.predict_proba(df[FEATURES].head(5)).shape == (5, 2)
