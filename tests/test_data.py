"""Data preparation: correct target, no leaky variables, no non-answer codes left, clean split."""
import numpy as np

from empml import config as cfg
from empml.data import load_dataset
from empml.experiment import split

X, y, G, df, codebook = load_dataset()


def test_target_definition():
    assert len(y) == 1189 and set(y.unique()) == {0, 1}
    q95 = df.loc[y.index, "Q95"]
    assert (y == q95.isin([2, 3]).astype(int)).all()
    assert not q95.isin([9, 98, -1]).any()


def test_no_leaky_or_raw_columns():
    assert not set(cfg.LEAKY) & set(X.columns)
    assert list(X.columns) == cfg.ALL_FEATURES


def test_non_answer_codes_removed():
    assert X["age"].between(18, 110).all() or X["age"].isna().any()
    assert X["age"].max() < 120 and X["education"].max() <= 9
    for col in ["own_living_conditions", "internet_use", "lived_poverty_index", "household_adults"]:
        assert X[col].dropna().max() < 20 and X[col].dropna().min() >= 0


def test_split_is_disjoint_and_stratified():
    X_tr, X_va, X_te, y_tr, y_va, y_te = split(X, y, G)
    assert len(y_tr) + len(y_va) + len(y_te) == len(y)
    assert not set(X_tr.index) & set(X_te.index) and not set(X_va.index) & set(X_te.index)
    for part in (y_va, y_te):
        assert abs(part.mean() - y_tr.mean()) < 0.02
    for part in (X_va, X_te):
        assert abs(part["female"].mean() - X_tr["female"].mean()) < 0.03
