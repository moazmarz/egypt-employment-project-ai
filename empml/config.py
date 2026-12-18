"""Project settings: random seed, file names and the feature blocks.

Every feature is chosen by meaning (not by an automatic search) and belongs to one block.
The blocks are added one by one in the ablation study (experiment.block_ablation).
"""
SEED = 42

DATA_FILE = "afrobarometer_egypt_r6_2015_official_csv.txt"
LABEL_FILE = "afrobarometer_egypt_r6_2015_variable_labels_csv.txt"

# Variables that must NEVER be used as inputs because they reveal the answer (data leakage)
LEAKY = {
    "Q95": "the target itself (employment status)",
    "Q96A": "occupation: contains 'Student', 'Housewife', 'Never had a job'",
    "Q96B": "employer: 'Not applicable' is given only by people without a job",
    "Q8E": "gone without a cash income: almost a direct measure of having earnings",
}

# Egypt's official (CAPMAS) grouping of governorates
REGION_GROUPS = {
    "Urban governorates": ["Cairo", "Alexandria", "Port Said", "Suez"],
    "Lower Egypt": ["Damietta", "Dakahlia", "Charqia", "Qalyubia", "Kafr el-Sheikh",
                    "Gharbia", "Monufia", "Beheira", "Ismailia"],
    "Upper Egypt": ["Giza", "Beni Souif", "El Feyoum", "El Menya", "Assyout",
                    "Souhag", "Qena", "Aswan", "Luxor"],
    "Frontier": ["Red Sea", "Matrouh", "New Valley", "North Sinai", "South Sinai"],
}

# Feature blocks (engineered column names, built in data.build_features)
BLOCKS = {
    "Demographics": ["age", "female", "education", "urban", "household_adults",
                     "region_lower", "region_upper", "region_frontier"],
    "Living conditions": ["lived_poverty_index", "own_living_conditions",
                          "relative_living_conditions", "remittances"],
    "Assets & connectivity": ["owns_radio", "owns_tv", "owns_vehicle", "owns_mobile",
                              "mobile_use", "internet_use", "social_media_news", "tv_news"],
    "Housing & services": ["lives_in_flat", "concrete_roof", "electricity_reliability"],
    "Civic life & attitudes": ["interest_public_affairs", "discuss_politics", "community_meeting",
                               "raise_issue", "contact_official", "close_to_party",
                               "voluntary_member", "religious_practice", "women_leaders_ok"],
}
ALL_FEATURES = [f for cols in BLOCKS.values() for f in cols]
SENSITIVE = ["female"]          # used in the fairness experiments
