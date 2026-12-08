import os
import io
import base64
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from django.conf import settings
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

_CACHE = None

CITY_PROFILES = {
    "Mumbai": ("Tier-1 Metro", 2.15),
    "Delhi NCR": ("Tier-1 Metro", 1.75),
    "Bengaluru": ("Tier-1 Metro", 1.50),
    "Hyderabad": ("Tier-1 Metro", 1.25),
    "Chennai": ("Tier-1 Metro", 1.25),
    "Pune": ("Tier-1 Metro", 1.22),
    "Kolkata": ("Tier-1 Metro", 1.12),
    "Ahmedabad": ("Tier-1 Metro", 1.05),
    "Goa": ("Tier-2 City", 1.15),
    "Kochi": ("Tier-2 City", 0.88),
    "Jaipur": ("Tier-2 City", 0.85),
    "Indore": ("Tier-2 City", 0.82),
    "Coimbatore": ("Tier-2 City", 0.82),
    "Nagpur": ("Tier-2 City", 0.80),
    "Surat": ("Tier-2 City", 0.84),
    "Lucknow": ("Tier-2 City", 0.80),
    "Mangaluru": ("Tier-2 City", 0.74),
    "Mysuru": ("Tier-2 City", 0.70),
    "Hubli-Dharwad": ("Tier-2 City", 0.64),
    "Belagavi": ("Tier-2 City", 0.60),
    "Udupi": ("Tier-2 City", 0.62),
    "Davanagere": ("Tier-3 Town", 0.54),
    "Shivamogga": ("Tier-3 Town", 0.54),
    "Ballari": ("Tier-3 Town", 0.52),
    "Kalaburagi": ("Tier-3 Town", 0.50),
}

TIER_DEFAULT_MULT = {
    "Tier-1 Metro": 1.35,
    "Tier-2 City": 0.72,
    "Tier-3 Town": 0.52,
}

BASE_LAND_RATES = {
    "Prime City Center": 3400,
    "Posh Residential Area": 2800,
    "IT / Airport Corridor": 2300,
    "Developing Suburb": 1650,
    "Outskirts / Rural Land": 1100,
}

CONSTRUCTION_COST_RATES = {
    "Poor": 1200,
    "Average": 1650,
    "Good": 2100,
    "Excellent": 2750,
}


def get_city_tier_and_mult(city: str, selected_tier: str):
    if city in CITY_PROFILES:
        return CITY_PROFILES[city]
    return selected_tier, TIER_DEFAULT_MULT.get(selected_tier, 0.72)


def format_inr(amount: float) -> str:
    amount = round(float(amount))
    s = str(abs(amount))
    if len(s) <= 3:
        formatted = s
    else:
        last3 = s[-3:]
        rest = s[:-3]
        parts = []
        while len(rest) > 2:
            parts.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            parts.append(rest)
        formatted = ",".join(reversed(parts)) + "," + last3

    prefix = "-₹" if amount < 0 else "₹"
    if abs(amount) >= 10000000:
        short = f" ({abs(amount)/10000000:.2f} Cr)"
    elif abs(amount) >= 100000:
        short = f" ({abs(amount)/100000:.2f} Lakhs)"
    else:
        short = ""
    return f"{prefix}{formatted}{short}"


def calculate_land_and_construction(city: str, selected_tier: str, zone: str, area_sqft: float, quality: str, ready_house_price: float):
    tier_name, c_mult = get_city_tier_and_mult(city, selected_tier)
    land_rate = round(BASE_LAND_RATES.get(zone, 2000) * c_mult)
    const_rate = CONSTRUCTION_COST_RATES.get(quality, 2100)

    plot_value = area_sqft * land_rate
    built_up_sqft = area_sqft * 0.75
    construction_cost = built_up_sqft * const_rate
    total_project_cost = plot_value + construction_cost
    projected_value_gain = ready_house_price - total_project_cost

    return {
        "tier_name": tier_name,
        "land_rate": format_inr(land_rate),
        "const_rate": format_inr(const_rate),
        "plot_value": format_inr(plot_value),
        "construction_cost": format_inr(construction_cost),
        "total_project_cost": format_inr(total_project_cost),
        "ready_house_price": format_inr(ready_house_price),
        "projected_gain": format_inr(projected_value_gain),
        "is_profitable": projected_value_gain >= 0,
    }


def _fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def get_trained_artifacts():
    global _CACHE
    if _CACHE is not None:
        return _CACHE

    csv_path = os.path.join(settings.BASE_DIR, "data", "housing_data.csv")
    df = pd.read_csv(csv_path)
    initial_rows = len(df)
    missing_count = int(df.isnull().sum().sum())

    df = df.dropna(subset=["SalePrice"]).copy()
    temp_area = df["Area_SqFt"].fillna(df["Area_SqFt"].median())
    price_per_sqft = df["SalePrice"] / temp_area
    q1, q3 = price_per_sqft.quantile(0.25), price_per_sqft.quantile(0.75)
    iqr = q3 - q1
    df = df[(price_per_sqft >= q1 - 2.0 * iqr) & (price_per_sqft <= q3 + 2.0 * iqr)].copy()
    outliers_removed = initial_rows - len(df)

    X = df.drop(columns=["SalePrice"])
    y = df["SalePrice"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

    numeric_features = ["Area_SqFt", "Bedrooms", "Bathrooms", "Property_Age", "Garage_Cars"]
    nominal_features = ["City", "City_Tier", "Location"]
    ordinal_features = ["Construction_Quality"]

    preprocessor = ColumnTransformer(transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric_features),
        ("nom", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore"))
        ]), nominal_features),
        ("ord", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ordinal", OrdinalEncoder(categories=[["Poor", "Average", "Good", "Excellent"]]))
        ]), ordinal_features),
    ])

    models = {
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=240, learning_rate=0.08, max_depth=4, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
        "Linear Regression": LinearRegression(),
    }

    metrics_list = []
    pipelines = {}
    predictions = {}

    for name, reg in models.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("model", reg)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        pipelines[name] = pipe
        predictions[name] = y_pred
        metrics_list.append({
            "name": name,
            "mae": format_inr(mean_absolute_error(y_test, y_pred)),
            "rmse": format_inr(np.sqrt(mean_squared_error(y_test, y_pred))),
            "r2": round(r2_score(y_test, y_pred), 4),
            "r2_pct": round(r2_score(y_test, y_pred) * 100, 2),
        })

    metrics_list.sort(key=lambda x: x["r2"], reverse=True)
    best_model_name = metrics_list[0]["name"]

    fig1, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    y_test_lakhs = y_test / 100000.0
    for ax, (name, y_pred) in zip(axes, predictions.items()):
        y_pred_lakhs = y_pred / 100000.0
        ax.scatter(y_test_lakhs, y_pred_lakhs, alpha=0.55, color="#0d6efd", edgecolors="white", linewidth=0.5)
        lo, hi = min(y_test_lakhs.min(), y_pred_lakhs.min()), max(y_test_lakhs.max(), y_pred_lakhs.max())
        ax.plot([lo, hi], [lo, hi], "r--", lw=1.8, label="Ideal Fit (y = x)")
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Actual Price (₹ Lakhs)")
        ax.set_ylabel("Predicted Price (₹ Lakhs)")
        ax.legend(fontsize=8)
    plt.tight_layout()
    actual_vs_pred_b64 = _fig_to_base64(fig1)

    best_pipe = pipelines[best_model_name]
    fitted_prep = best_pipe.named_steps["preprocessor"]
    fitted_reg = best_pipe.named_steps["model"]
    ohe_names = list(
        fitted_prep.named_transformers_["nom"]
        .named_steps["onehot"]
        .get_feature_names_out(nominal_features)
    )
    all_features = numeric_features + ohe_names + ordinal_features
    fi_df = pd.DataFrame({
        "Feature": all_features,
        "Importance": fitted_reg.feature_importances_ * 100
    }).sort_values(by="Importance", ascending=False).head(12)

    fig2, ax2 = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=fi_df, x="Importance", y="Feature", palette="Blues_r", ax=ax2)
    ax2.set_title(f"Top Feature Importance % ({best_model_name})", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Contribution to Price (%)")
    ax2.set_ylabel("")
    plt.tight_layout()
    feature_imp_b64 = _fig_to_base64(fig2)

    _CACHE = {
        "pipelines": pipelines,
        "metrics": metrics_list,
        "best_model_name": best_model_name,
        "actual_vs_pred_b64": actual_vs_pred_b64,
        "feature_imp_b64": feature_imp_b64,
        "stats": {
            "initial_rows": initial_rows,
            "clean_rows": len(df),
            "missing_fixed": missing_count,
            "outliers_removed": outliers_removed,
        },
        "cities": sorted(list(CITY_PROFILES.keys())),
        "city_tiers": ["Tier-1 Metro", "Tier-2 City", "Tier-3 Town"],
        "locations": [
            "Prime City Center",
            "Posh Residential Area",
            "IT / Airport Corridor",
            "Developing Suburb",
            "Outskirts / Rural Land",
        ],
        "qualities": ["Poor", "Average", "Good", "Excellent"],
    }
    return _CACHE
