import os
import numpy as np
import pandas as pd

# 1. City Tiers & Exact Market Multipliers across India
CITY_PROFILES = {
    # Tier-1 Metros
    "Mumbai": ("Tier-1 Metro", 2.15),
    "Delhi NCR": ("Tier-1 Metro", 1.75),
    "Bengaluru": ("Tier-1 Metro", 1.50),
    "Hyderabad": ("Tier-1 Metro", 1.25),
    "Chennai": ("Tier-1 Metro", 1.25),
    "Pune": ("Tier-1 Metro", 1.22),
    "Kolkata": ("Tier-1 Metro", 1.12),
    "Ahmedabad": ("Tier-1 Metro", 1.05),
    # Tier-2 Cities (Karnataka & Pan-India)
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
    # Tier-3 Developing Towns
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

ZONES = {
    "Prime City Center": (1600000, 4400),
    "Posh Residential Area": (1300000, 3700),
    "IT / Airport Corridor": (1100000, 3200),
    "Developing Suburb": (750000, 2200),
    "Outskirts / Rural Land": (450000, 1450),
}

QUALITY_MULT = {"Poor": 0.74, "Average": 1.00, "Good": 1.18, "Excellent": 1.38}

np.random.seed(42)
n_samples = 2000
city_names = list(CITY_PROFILES.keys())
zone_names = list(ZONES.keys())
qual_names = list(QUALITY_MULT.keys())

city_col = np.random.choice(city_names, size=n_samples)
tier_col = [CITY_PROFILES[c][0] for c in city_col]
zone_col = np.random.choice(zone_names, size=n_samples, p=[0.18, 0.25, 0.22, 0.22, 0.13])
qual_col = np.random.choice(qual_names, size=n_samples, p=[0.10, 0.40, 0.35, 0.15])
area_col = np.random.normal(loc=1650, scale=520, size=n_samples).clip(600, 4500).round(0)
bedrooms_col = np.clip(np.round(area_col / 600) + np.random.choice([-1, 0, 0, 1], size=n_samples), 1, 6).astype(int)
bathrooms_col = np.clip(np.round(bedrooms_col * 0.75) + np.random.choice([0, 1], size=n_samples, p=[0.7, 0.3]), 1, 5).astype(int)
property_age_col = 2026 - np.random.randint(1980, 2026, size=n_samples)
garage_cars_col = np.random.choice([0, 1, 2, 3], size=n_samples, p=[0.15, 0.40, 0.35, 0.10])

prices = []
for i in range(n_samples):
    c_mult = CITY_PROFILES[city_col[i]][1]
    base, sqft_rate = ZONES[zone_col[i]]
    land_and_base = (base + area_col[i] * sqft_rate) * c_mult
    structure_val = (bedrooms_col[i] * 210000 + bathrooms_col[i] * 140000 + garage_cars_col[i] * 110000) * (0.7 + 0.3 * c_mult)
    age_factor = max(0.65, 1.0 - (property_age_col[i] * 0.006))
    raw_price = (land_and_base + structure_val) * QUALITY_MULT[qual_col[i]] * age_factor
    noise = np.random.normal(0, 140000 * c_mult)
    prices.append(max(850000, round(raw_price + noise, -3)))

df = pd.DataFrame({
    "City": city_col,
    "City_Tier": tier_col,
    "Location": zone_col,
    "Area_SqFt": area_col,
    "Bedrooms": bedrooms_col,
    "Bathrooms": bathrooms_col,
    "Property_Age": property_age_col,
    "Garage_Cars": garage_cars_col,
    "Construction_Quality": qual_col,
    "SalePrice": prices
})

for col in ["Area_SqFt", "Bathrooms", "Property_Age", "Construction_Quality"]:
    df.loc[np.random.choice(df.index, size=int(0.03 * n_samples), replace=False), col] = np.nan

outlier_rows = pd.DataFrame({
    "City": ["Bengaluru", "Mumbai", "Hubli-Dharwad", "Pune", "Mangaluru", "Hyderabad"],
    "City_Tier": ["Tier-1 Metro", "Tier-1 Metro", "Tier-2 City", "Tier-1 Metro", "Tier-2 City", "Tier-1 Metro"],
    "Location": ["Posh Residential Area", "Prime City Center", "Outskirts / Rural Land", "Developing Suburb", "Prime City Center", "IT / Airport Corridor"],
    "Area_SqFt": [4400, 4300, 620, 4200, 650, 4450],
    "Bedrooms": [5, 5, 1, 5, 1, 5],
    "Bathrooms": [4, 4, 1, 4, 1, 4],
    "Property_Age": [3, 2, 45, 4, 50, 2],
    "Garage_Cars": [3, 3, 0, 2, 0, 3],
    "Construction_Quality": ["Excellent", "Excellent", "Poor", "Good", "Poor", "Excellent"],
    "SalePrice": [1200000, 1500000, 45000000, 1100000, 38000000, 1300000]
})
os.makedirs("data", exist_ok=True)
pd.concat([df, outlier_rows], ignore_index=True).to_csv("data/housing_data.csv", index=False)

# 2. Update ml_engine.py with exact Pan-India city & tier calculations
ml_code = '''import os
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
'''
with open("predictor/ml_engine.py", "w", encoding="utf-8") as f:
    f.write(ml_code)

# 3. Update views.py so both listed and custom cities pass exact City_Tier into ML model
views_code = '''import pandas as pd
from django.shortcuts import render, redirect
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.models import User
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from .models import ValuationHistory
from .ml_engine import get_trained_artifacts, format_inr, calculate_land_and_construction, get_city_tier_and_mult


def _ensure_default_users():
    if not User.objects.filter(username="admin").exists():
        User.objects.create_superuser("admin", "admin@smartrealty.in", "admin123")
    if not User.objects.filter(username="valuer1").exists():
        User.objects.create_user("valuer1", "valuer1@smartrealty.in", "valuer123")


def home(request):
    _ensure_default_users()
    artifacts = get_trained_artifacts()
    return render(request, "predictor/home.html", {"artifacts": artifacts})


def login_view(request):
    _ensure_default_users()
    if request.user.is_authenticated:
        return redirect("dashboard")

    if request.method == "POST":
        username = request.POST.get("username", "").strip()
        password = request.POST.get("password", "").strip()
        user = authenticate(request, username=username, password=password)
        if user is not None:
            login(request, user)
            return redirect("dashboard")
        messages.error(request, "Invalid username or password. Use demo accounts below.")

    return render(request, "predictor/login.html")


def register_view(request):
    _ensure_default_users()
    if request.user.is_authenticated:
        return redirect("dashboard")

    if request.method == "POST":
        username = request.POST.get("username", "").strip()
        email = request.POST.get("email", "").strip()
        password = request.POST.get("password", "").strip()
        if not username or not password:
            messages.error(request, "Username and password are required.")
        elif User.objects.filter(username=username).exists():
            messages.error(request, "Username already exists. Please choose another.")
        else:
            user = User.objects.create_user(username=username, email=email, password=password)
            login(request, user)
            return redirect("dashboard")

    return render(request, "predictor/register.html")


def logout_view(request):
    logout(request)
    return redirect("home")


@login_required
def dashboard(request):
    artifacts = get_trained_artifacts()

    form_data = {
        "property_mode": "Plot + New House Construction",
        "city": "Hubli-Dharwad",
        "custom_city": "",
        "custom_tier": "Tier-2 City",
        "locality_name": "Vidyanagar",
        "location": "Posh Residential Area",
        "area_sqft": 2000,
        "bedrooms": 3,
        "bathrooms": 2,
        "property_age": 0,
        "garage_cars": 1,
        "quality": "Good",
        "selected_model": artifacts["best_model_name"],
    }

    if request.method == "POST":
        form_data["property_mode"] = request.POST.get("property_mode", "Plot + New House Construction")
        form_data["city"] = request.POST.get("city", "Hubli-Dharwad")
        form_data["custom_city"] = request.POST.get("custom_city", "").strip()
        form_data["custom_tier"] = request.POST.get("custom_tier", "Tier-2 City")
        form_data["locality_name"] = request.POST.get("locality_name", "").strip()
        form_data["location"] = request.POST.get("location", "Posh Residential Area")
        form_data["area_sqft"] = float(request.POST.get("area_sqft", 2000))
        form_data["bedrooms"] = int(request.POST.get("bedrooms", 3))
        form_data["bathrooms"] = int(request.POST.get("bathrooms", 2))
        form_data["property_age"] = int(request.POST.get("property_age", 0))
        form_data["garage_cars"] = int(request.POST.get("garage_cars", 1))
        form_data["quality"] = request.POST.get("quality", "Good")
        form_data["selected_model"] = request.POST.get("selected_model", artifacts["best_model_name"])

    active_city = form_data["custom_city"] if (form_data["city"] == "Other" and form_data["custom_city"]) else form_data["city"]
    resolved_tier, _ = get_city_tier_and_mult(active_city, form_data["custom_tier"])
    city_label = f"{active_city} ({form_data['locality_name']})" if form_data["locality_name"] else active_city

    effective_age = 0 if form_data["property_mode"] != "Ready House Valuation" else form_data["property_age"]

    input_df = pd.DataFrame([{
        "City": active_city,
        "City_Tier": resolved_tier,
        "Location": form_data["location"],
        "Area_SqFt": form_data["area_sqft"],
        "Bedrooms": form_data["bedrooms"],
        "Bathrooms": form_data["bathrooms"],
        "Property_Age": effective_age,
        "Garage_Cars": form_data["garage_cars"],
        "Construction_Quality": form_data["quality"],
    }])

    selected_raw_price = 0.0
    all_model_predictions = []
    for model_name, pipe in artifacts["pipelines"].items():
        pred_val = float(pipe.predict(input_df)[0])
        if model_name == form_data["selected_model"]:
            selected_raw_price = pred_val
        all_model_predictions.append({
            "model": model_name,
            "price": format_inr(pred_val),
            "is_selected": model_name == form_data["selected_model"],
        })

    land_breakdown = calculate_land_and_construction(
        active_city, resolved_tier, form_data["location"], form_data["area_sqft"], form_data["quality"], selected_raw_price
    )

    if form_data["property_mode"] == "Vacant Plot Only":
        primary_headline = f"Estimated Vacant Plot Value — {city_label}"
        primary_price = land_breakdown["plot_value"]
    elif form_data["property_mode"] == "Plot + New House Construction":
        primary_headline = f"Estimated Value After Building House — {city_label}"
        primary_price = land_breakdown["ready_house_price"]
    else:
        primary_headline = f"Estimated Ready House Value ({form_data['selected_model']}) — {city_label}"
        primary_price = land_breakdown["ready_house_price"]

    if request.method == "POST":
        ValuationHistory.objects.create(
            user=request.user,
            property_mode=form_data["property_mode"],
            city_display=f"{city_label} [{resolved_tier}]",
            location=form_data["location"],
            area_sqft=form_data["area_sqft"],
            bedrooms=form_data["bedrooms"],
            bathrooms=form_data["bathrooms"],
            property_age=effective_age,
            quality=form_data["quality"],
            algorithm=form_data["selected_model"],
            estimated_price=primary_price,
        )

    history = ValuationHistory.objects.filter(user=request.user)[:6]

    context = {
        "artifacts": artifacts,
        "form_data": form_data,
        "city_label": city_label,
        "resolved_tier": resolved_tier,
        "primary_headline": primary_headline,
        "primary_price": primary_price,
        "land_breakdown": land_breakdown,
        "all_model_predictions": all_model_predictions,
        "history": history,
    }
    return render(request, "predictor/dashboard.html", context)
'''
with open("predictor/views.py", "w", encoding="utf-8") as f:
    f.write(views_code)

# 4. Update dashboard.html to include Custom City Tier selector + clean English labels
p_html = "predictor/templates/predictor/dashboard.html"
html = open(p_html, encoding="utf-8").read()

old_custom = '''                    <div class="mb-3" id="customCityBox" style="display: {% if form_data.city == 'Other' %}block{% else %}none{% endif %};">
                        <label class="form-label fw-semibold small text-primary">Enter Custom City Name</label>
                        <input type="text" name="custom_city" class="form-control border-primary" placeholder="e.g. Davanagere, Nashik, Jaipur" value="{{ form_data.custom_city }}">
                    </div>'''

new_custom = '''                    <div class="row g-2 mb-3" id="customCityBox" style="display: {% if form_data.city == 'Other' %}flex{% else %}none{% endif %};">
                        <div class="col-6">
                            <label class="form-label fw-semibold small text-primary">Custom City Name</label>
                            <input type="text" name="custom_city" class="form-control border-primary" placeholder="e.g. Tumakuru, Nashik" value="{{ form_data.custom_city }}">
                        </div>
                        <div class="col-6">
                            <label class="form-label fw-semibold small text-primary">City Market Tier</label>
                            <select name="custom_tier" class="form-select border-primary">
                                {% for t in artifacts.city_tiers %}
                                <option value="{{ t }}" {% if form_data.custom_tier == t %}selected{% endif %}>{{ t }}</option>
                                {% endfor %}
                            </select>
                        </div>
                    </div>'''

html = html.replace(old_custom, new_custom)
html = html.replace('box.style.display = (sel.value === "Other") ? "block" : "none";', 'box.style.display = (sel.value === "Other") ? "flex" : "none";')
html = html.replace('{{ city_label }} &bull;', '{{ city_label }} ({{ resolved_tier }}) &bull;')
open(p_html, "w", encoding="utf-8").write(html)

print("PAN-INDIA EXACT VALUATION ENGINE UPDATED!")
