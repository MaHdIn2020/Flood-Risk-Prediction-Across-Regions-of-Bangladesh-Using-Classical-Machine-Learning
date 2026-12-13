"""Shared configuration, constants, station-to-division mapping, and hyperparameter grids."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "FloodPrediction.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
PREPARED_DATA_PATH = RESULTS_DIR / "prepared_flood_data.parquet"
PREPARED_CSV_PATH = RESULTS_DIR / "prepared_flood_data.csv"
TUNED_PARAMS_PATH = RESULTS_DIR / "tuned_hyperparameters.json"

RANDOM_STATE = 42
N_REPEATS = 10
MIN_RELIABLE_POSITIVES = 30
CUTOFF_YEAR = 2000
INNER_GROUP_FOLDS = 4
NESTED_N_ITER = 8
NESTED_INNER_K = 3
BOOTSTRAP_DRAWS = 5000

MODEL_NAMES = ["LogisticRegression", "RandomForest", "XGBoost", "LightGBM"]

FEATURE_COLS = [
    "Max Temp",
    "Min Temp",
    "Rainfall",
    "Relative Humidity",
    "Wind Speed",
    "Cloud Coverage",
    "Bright Sunshine",
    "Latitude",
    "Longitude",
    "Altitude",
    "Month_sin",
    "Month_cos",
]

NOGEO_COLS = [c for c in FEATURE_COLS if c not in ("Latitude", "Longitude", "Altitude")]

COASTAL_DIVISIONS = {"Barisal", "Chittagong", "Khulna"}

STATION_TO_DIVISION = {
    # Dhaka division
    "Dhaka": "Dhaka",
    "Tangail": "Dhaka",
    "Faridpur": "Dhaka",
    "Madaripur": "Dhaka",
    "Gopalganj": "Dhaka",
    "Manikganj": "Dhaka",
    "Narayanganj": "Dhaka",
    # Mymensingh division
    "Mymensingh": "Mymensingh",
    "Netrokona": "Mymensingh",
    "Jamalpur": "Mymensingh",
    # Chittagong division
    "Chittagong": "Chittagong",
    "Sandwip": "Chittagong",
    "Rangamati": "Chittagong",
    "Comilla": "Chittagong",
    "Maijdee Court": "Chittagong",
    "M.Court": "Chittagong",
    "Hatiya": "Chittagong",
    "Coxs Bazar": "Chittagong",
    "Cox's Bazar": "Chittagong",
    "Feni": "Chittagong",
    "Teknaf": "Chittagong",
    "Chandpur": "Chittagong",
    "Sitakunda": "Chittagong",
    "Kutubdia": "Chittagong",
    "Chittagong (City-Ambagan)": "Chittagong",
    "Chittagong (IAP-Patenga)": "Chittagong",
    # Sylhet division
    "Sylhet": "Sylhet",
    "Srimangal": "Sylhet",
    # Rajshahi division
    "Rajshahi": "Rajshahi",
    "Ishurdi": "Rajshahi",
    "Bogra": "Rajshahi",
    "Bogura": "Rajshahi",
    "Pabna": "Rajshahi",
    "Sirajganj": "Rajshahi",
    "Naogaon": "Rajshahi",
    # Rangpur division
    "Rangpur": "Rangpur",
    "Dinajpur": "Rangpur",
    "Syedpur": "Rangpur",
    "Tetulia": "Rangpur",
    # Khulna division
    "Khulna": "Khulna",
    "Satkhira": "Khulna",
    "Jessore": "Khulna",
    "Jashore": "Khulna",
    "Chuadanga": "Khulna",
    "Mongla": "Khulna",
    "Kumarkhali": "Khulna",
    # Barisal division
    "Barisal": "Barisal",
    "Patuakhali": "Barisal",
    "Khepupara": "Barisal",
    "Bhola": "Barisal",
}

PARAM_DISTRIBUTIONS = {
    "LogisticRegression": {"C": [0.01, 0.1, 1, 10, 100]},
    "RandomForest": {
        "n_estimators": [200, 300, 400, 600],
        "max_depth": [None, 8, 12, 16],
        "min_samples_leaf": [1, 2, 4],
    },
    "XGBoost": {
        "n_estimators": [200, 300, 400, 600],
        "max_depth": [3, 4, 5, 6, 8],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "subsample": [0.7, 0.85, 1.0],
    },
    "LightGBM": {
        "n_estimators": [200, 300, 400, 600],
        "num_leaves": [15, 31, 63],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
    },
}

DEFAULT_TUNED_PARAMS = {
    "LogisticRegression": {"C": 100},
    "RandomForest": {"n_estimators": 200, "min_samples_leaf": 2, "max_depth": 16},
    "XGBoost": {
        "subsample": 0.85,
        "n_estimators": 300,
        "max_depth": 8,
        "learning_rate": 0.05,
    },
    "LightGBM": {"num_leaves": 63, "n_estimators": 200, "learning_rate": 0.05},
}
