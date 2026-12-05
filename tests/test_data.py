from sentinel.data import make_demo_data, FEATURES, TARGET

def test_demo_data_schema_and_labels():
    df = make_demo_data(250)
    assert set(FEATURES + [TARGET]).issubset(df.columns)
    assert set(df[TARGET].unique()).issubset({0, 1})
    assert len(df) == 250

def test_demo_data_has_both_classes():
    df = make_demo_data(2000)
    assert df[TARGET].nunique() == 2
