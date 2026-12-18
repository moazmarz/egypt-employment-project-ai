"""Loading, cleaning, target definition and feature engineering for Afrobarometer R6 Egypt (2015)."""
import json
import os

import numpy as np
import pandas as pd

from . import config as cfg

# Answers that mean "no real answer" in the codebook. We find their codes from the labels.
NON_ANSWERS = ("missing", "don't know", "don’t know", "refused", "refused to answer")


def find_file(name, extra_dirs=()):
    """Look for a data file in the usual places (project folder, data/, Colab's /content)."""
    for d in (".", "data", "..", "../data", "/content", "/content/data", *extra_dirs):
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"{name} not found. Put it in the project folder or in data/.")


def load_raw():
    """Return the survey table and a dict {variable: {code: label}}."""
    df = pd.read_csv(find_file(cfg.DATA_FILE), low_memory=False)
    lab = pd.read_csv(find_file(cfg.LABEL_FILE))
    codebook = {}
    for _, r in lab.iterrows():
        vals = json.loads(r["value_labels"]) if isinstance(r["value_labels"], str) else {}
        codebook[r["variable"]] = {float(k): str(v).strip() for k, v in vals.items()}
    return df, codebook


def clean_value(series, codes):
    """Replace the codebook's non-answer codes (Missing / Don't know / Refused) with NaN."""
    bad = [k for k, v in codes.items() if v.lower().replace("’", "'") in [n.replace("’", "'") for n in NON_ANSWERS]]
    return series.where(~series.isin(bad))


def make_target(df):
    """Employed (1) = part time or full time; Not employed (0) = not working (looking or not).
    Rows with 'Don't know' are removed because their status is unknown."""
    keep = df["Q95"].isin([0, 1, 2, 3])
    y = df.loc[keep, "Q95"].isin([2, 3]).astype(int)
    return keep, y.rename("employed")


def build_features(df, codebook):
    """Turn raw survey answers into the engineered features of config.BLOCKS."""
    c = {col: clean_value(df[col], codebook.get(col, {})) for col in df.columns}
    region_name = df["REGION"].map(codebook["REGION"])
    group_of = {p: g for g, ps in cfg.REGION_GROUPS.items() for p in ps}
    region = region_name.map(group_of)

    X = pd.DataFrame(index=df.index)
    # --- Demographics
    X["age"] = c["Q1"]
    X["female"] = (c["Q101"] == 2).astype(float).where(c["Q101"].notna())
    X["education"] = c["Q97"]                                   # 0 = none ... 9 = post-graduate
    X["urban"] = (df["URBRUR"] == 1).astype(float)
    X["household_adults"] = df["ADULT_CT"].where(df["ADULT_CT"].between(1, 15))   # -1 and >15 are implausible
    X["region_lower"] = (region == "Lower Egypt").astype(float)
    X["region_upper"] = (region == "Upper Egypt").astype(float)
    X["region_frontier"] = (region == "Frontier").astype(float)  # reference group = urban governorates
    # --- Living conditions. Lived Poverty Index = mean of Q8A-Q8D (food, water, medical care, fuel).
    #     Q8E (cash income) is left out on purpose: it leaks the target.
    X["lived_poverty_index"] = pd.concat([c[q] for q in ["Q8A", "Q8B", "Q8C", "Q8D"]], axis=1).mean(axis=1)
    X["own_living_conditions"] = c["Q4B"]
    X["relative_living_conditions"] = c["Q5"]
    X["remittances"] = c["Q9"]
    # --- Assets and connectivity
    for name, q in [("owns_radio", "Q91A"), ("owns_tv", "Q91B"), ("owns_vehicle", "Q91C"), ("owns_mobile", "Q91D"),
                    ("mobile_use", "Q92A"), ("internet_use", "Q92B"), ("social_media_news", "Q12E"), ("tv_news", "Q12B")]:
        X[name] = c[q]
    # --- Housing and services
    X["lives_in_flat"] = (df["Q104"] == 4).astype(float).where(c["Q104"].notna())
    X["concrete_roof"] = (df["Q105"] == 8).astype(float).where(df["Q105"].between(1, 9))
    X["electricity_reliability"] = c["Q94"]
    # --- Civic life and attitudes
    for name, q in [("interest_public_affairs", "Q13"), ("discuss_politics", "Q14"), ("community_meeting", "Q20A"),
                    ("raise_issue", "Q20B"), ("contact_official", "Q27C"), ("close_to_party", "Q90A"),
                    ("voluntary_member", "Q19B")]:
        X[name] = c[q]
    X["religious_practice"] = c["Q98B"].where(c["Q98B"] <= 6)
    # Q18: 1-2 = only men should lead, 3-4 = women leaders are fine, 5 = neither (treated as missing)
    X["women_leaders_ok"] = c["Q18"].where(c["Q18"] <= 4)
    return X[cfg.ALL_FEATURES]


def subgroup_frame(df, codebook):
    """Readable subgroup labels for EDA, error analysis and fairness (never used as model input as text)."""
    group_of = {p: g for g, ps in cfg.REGION_GROUPS.items() for p in ps}
    G = pd.DataFrame(index=df.index)
    G["Gender"] = df["Q101"].map({1: "Male", 2: "Female"})
    age = clean_value(df["Q1"], codebook["Q1"])
    G["Age group"] = pd.cut(age, [17, 29, 44, 59, 120], labels=["18-29", "30-44", "45-59", "60+"]).astype(object)
    G["Area"] = df["URBRUR"].map({1: "Urban", 2: "Rural"})
    G["Region"] = df["REGION"].map(codebook["REGION"]).map(group_of)
    edu = clean_value(df["Q97"], codebook["Q97"])
    G["Education"] = pd.cut(edu, [-1, 3, 6, 9], labels=["Primary or less", "Secondary", "University"]).astype(object)
    G["Occupation"] = clean_value(df["Q96A"], codebook["Q96A"]).map(codebook["Q96A"])   # diagnostic only
    return G


def load_dataset():
    """Full preparation: returns X (features), y (target), G (subgroups), raw df and codebook."""
    df, codebook = load_raw()
    keep, y = make_target(df)
    X = build_features(df, codebook).loc[keep]
    G = subgroup_frame(df, codebook).loc[keep]
    assert not set(cfg.LEAKY) & set(X.columns)
    return X, y, G, df, codebook
