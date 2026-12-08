import os
import numpy as np
import pandas as pd

# 1. Generate realistic Pan-India multi-city dataset (INR)
np.random.seed(42)
n_samples = 1500

cities = [
    "Bengaluru",
    "Mumbai",
    "Pune",
    "Hyderabad",
    "Hubli-Dharwad",
    "Mangaluru",
    "Mysuru",
    "Belagavi",
]
city_weights = [0.20, 0.16, 0.15, 0.15, 0.10, 0.09, 0.08, 0.07]

# City-level price multipliers (real Indian tier-1 vs tier-2 market ratios)
city_multiplier = {
    "Mumbai": 2.35,
    "Bengaluru": 1.65,
    "Pune": 1.35,
    "Hyderabad": 1.30,
    "Mangaluru": 0.95,
    "Mysuru": 0.90,
    "Hubli-Dharwad": 0.85,
    "Belagavi": 0.82,
}

zones = [
    "Prime City Center",
    "Posh Residential Area",
    "IT / Airport Corridor",
    "Developing Suburb",
    "Outskirts / Rural Land",
]
zone_weights = [0.20, 0.25, 0.22, 0.20, 0.13]
zone_base = {
    "Prime City Center": 3200000,
    "Posh Residential Area": 2600000,
    "IT / Airport Corridor": 2200000,
    "Developing Suburb": 1500000,
    "Outskirts / Rural Land": 900000,
}
zone_sqft_rate = {
    "Prime City Center": 7200,
    "Posh Residential Area": 6000,
    "IT / Airport Corridor": 5200,
    "Developing Suburb": 3800,
    "Outskirts / Rural Land": 2400,
}

qualities = ["Poor", "Average", "Good", "Excellent"]
quality_weights = [0.10, 0.40, 0.35, 0.15]
quality_mult = {"Poor": 0.80, "Average": 1.00, "Good": 1.18, "Excellent": 1.40}

city_col = np.random.choice(cities, size=n_samples, p=city_weights)
zone_col = np.random.choice(zones, size=n_samples, p=zone_weights)
qual_col = np.random.choice(qualities, size=n_samples, p=quality_weights)
area_col = np.random.normal(loc=1850, scale=550, size=n_samples).clip(600, 4800).round(0)
bedrooms_col = np.clip(np.round(area_col / 600) + np.random.choice([-1, 0, 0, 1], size=n_samples), 1, 6).astype(int)
bathrooms_col = np.clip(np.round(bedrooms_col * 0.75) + np.random.choice([0, 1], size=n_samples, p=[0.7, 0.3]), 1, 5).astype(int)
property_age_col = 2026 - np.random.randint(1968, 2026, size=n_samples)
garage_cars_col = np.random.choice([0, 1, 2, 3], size=n_samples, p=[0.12, 0.35, 0.43, 0.10])

prices = []
for i in range(n_samples):
    c_mult = city_multiplier[city_col[i]]
    base = zone_base[zone_col[i]]
    sqft_val = area_col[i] * zone_sqft_rate[zone_col[i]]
    room_val = bedrooms_col[i] * 350000 + bathrooms_col[i] * 250000 + garage_cars_col[i] * 200000
    age_penalty = property_age_col[i] * 30000
    raw_price = (base + sqft_val + room_val - age_penalty) * c_mult * quality_mult[qual_col[i]]
    noise = np.random.normal(0, 320000 * c_mult)
    prices.append(max(1200000, round(raw_price + noise, -3)))

df = pd.DataFrame({
    "City": city_col,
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
    missing_idx = np.random.choice(df.index, size=int(0.03 * n_samples), replace=False)
    df.loc[missing_idx, col] = np.nan

outlier_rows = pd.DataFrame({
    "City": ["Bengaluru", "Mumbai", "Hubli-Dharwad", "Pune", "Mangaluru", "Hyderabad"],
    "Location": ["Posh Residential Area", "Prime City Center", "Outskirts / Rural Land", "Developing Suburb", "Prime City Center", "IT / Airport Corridor"],
    "Area_SqFt": [4750, 4600, 620, 4550, 650, 4800],
    "Bedrooms": [5, 5, 1, 5, 1, 5],
    "Bathrooms": [4, 4, 1, 4, 1, 4],
    "Property_Age": [3, 2, 45, 4, 50, 2],
    "Garage_Cars": [3, 3, 0, 2, 0, 3],
    "Construction_Quality": ["Excellent", "Excellent", "Poor", "Good", "Poor", "Excellent"],
    "SalePrice": [1800000, 2200000, 65000000, 1700000, 52000000, 1900000]
})
df = pd.concat([df, outlier_rows], ignore_index=True)
os.makedirs("data", exist_ok=True)
df.to_csv(os.path.join("data", "housing_data.csv"), index=False)

# 2. settings.py
settings_code = '''from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SECRET_KEY = "django-insecure-pan-india-realty-ai-key"
DEBUG = True
ALLOWED_HOSTS = ["*"]

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "predictor",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "house_price_web.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "house_price_web.wsgi.application"

DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": BASE_DIR / "db.sqlite3",
    }
}

STATIC_URL = "static/"
LOGIN_URL = "/login/"
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
'''
with open(os.path.join("house_price_web", "settings.py"), "w", encoding="utf-8") as f:
    f.write(settings_code)

# 3. urls.py
urls_code = '''from django.urls import path
from predictor import views

urlpatterns = [
    path("", views.home, name="home"),
    path("login/", views.login_view, name="login"),
    path("register/", views.register_view, name="register"),
    path("logout/", views.logout_view, name="logout"),
    path("dashboard/", views.dashboard, name="dashboard"),
]
'''
with open(os.path.join("house_price_web", "urls.py"), "w", encoding="utf-8") as f:
    f.write(urls_code)

# 4. models.py
models_code = '''from django.db import models
from django.contrib.auth.models import User


class ValuationHistory(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name="valuations")
    property_mode = models.CharField(max_length=60)
    city_display = models.CharField(max_length=100)
    location = models.CharField(max_length=100)
    area_sqft = models.FloatField()
    bedrooms = models.IntegerField()
    bathrooms = models.IntegerField()
    property_age = models.IntegerField()
    quality = models.CharField(max_length=30)
    algorithm = models.CharField(max_length=50)
    estimated_price = models.CharField(max_length=80)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
'''
with open(os.path.join("predictor", "models.py"), "w", encoding="utf-8") as f:
    f.write(models_code)

# 5. ml_engine.py (Supports ANY city + custom city + vacant plot + house construction)
ml_engine_code = '''import os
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

CITY_MULTIPLIER = {
    "Mumbai": 2.35,
    "Bengaluru": 1.65,
    "Pune": 1.35,
    "Hyderabad": 1.30,
    "Mangaluru": 0.95,
    "Mysuru": 0.90,
    "Hubli-Dharwad": 0.85,
    "Belagavi": 0.82,
}

BASE_LAND_RATES = {
    "Prime City Center": 4800,
    "Posh Residential Area": 4000,
    "IT / Airport Corridor": 3500,
    "Developing Suburb": 2400,
    "Outskirts / Rural Land": 1500,
}

CONSTRUCTION_COST_RATES = {
    "Poor": 1450,
    "Average": 1900,
    "Good": 2400,
    "Excellent": 3150,
}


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


def calculate_land_and_construction(city: str, zone: str, area_sqft: float, quality: str, ready_house_price: float):
    c_mult = CITY_MULTIPLIER.get(city, 0.90)  # Default tier-2 multiplier for any custom city typed by user
    land_rate = round(BASE_LAND_RATES.get(zone, 2500) * c_mult)
    const_rate = CONSTRUCTION_COST_RATES.get(quality, 2400)

    plot_value = area_sqft * land_rate
    built_up_sqft = area_sqft * 0.75
    construction_cost = built_up_sqft * const_rate
    total_project_cost = plot_value + construction_cost
    projected_value_gain = ready_house_price - total_project_cost

    return {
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
    nominal_features = ["City", "Location"]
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
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=220, learning_rate=0.08, max_depth=4, random_state=42),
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
        "cities": sorted(df["City"].unique().tolist()),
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
with open(os.path.join("predictor", "ml_engine.py"), "w", encoding="utf-8") as f:
    f.write(ml_engine_code)

# 6. views.py
views_code = '''import pandas as pd
from django.shortcuts import render, redirect
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.models import User
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from .models import ValuationHistory
from .ml_engine import get_trained_artifacts, format_inr, calculate_land_and_construction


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
    city_label = f"{active_city} ({form_data['locality_name']})" if form_data["locality_name"] else active_city

    effective_age = 0 if form_data["property_mode"] != "Ready House Valuation" else form_data["property_age"]

    input_df = pd.DataFrame([{
        "City": active_city,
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
        active_city, form_data["location"], form_data["area_sqft"], form_data["quality"], selected_raw_price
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
            city_display=city_label,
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
        "primary_headline": primary_headline,
        "primary_price": primary_price,
        "land_breakdown": land_breakdown,
        "all_model_predictions": all_model_predictions,
        "history": history,
    }
    return render(request, "predictor/dashboard.html", context)
'''
with open(os.path.join("predictor", "views.py"), "w", encoding="utf-8") as f:
    f.write(views_code)

# 7. Templates: home.html, login.html, register.html, dashboard.html
tpl_dir = os.path.join("predictor", "templates", "predictor")
os.makedirs(tpl_dir, exist_ok=True)

home_html = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Smart Realty AI — Multi-City House & Plot Price Prediction</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        body { background-color: #f8fafc; color: #1e293b; font-family: 'Segoe UI', system-ui, sans-serif; }
        .navbar { background: #ffffff; border-bottom: 1px solid #e2e8f0; }
        .hero-card { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 16px; box-shadow: 0 4px 20px rgba(15,23,42,0.05); }
        .feature-card { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; height: 100%; }
    </style>
</head>
<body>
<nav class="navbar py-3">
    <div class="container d-flex justify-content-between align-items-center">
        <a class="navbar-brand fw-bold text-primary h4 mb-0" href="{% url 'home' %}">Smart Realty AI (INR ₹)</a>
        <div>
            {% if user.is_authenticated %}
                <span class="me-3 text-muted small">Welcome, <strong>{{ user.username }}</strong></span>
                <a href="{% url 'dashboard' %}" class="btn btn-primary btn-sm px-3">Open Dashboard</a>
                <a href="{% url 'logout' %}" class="btn btn-outline-secondary btn-sm ms-1">Logout</a>
            {% else %}
                <a href="{% url 'login' %}" class="btn btn-outline-primary btn-sm px-3">Login</a>
                <a href="{% url 'register' %}" class="btn btn-primary btn-sm px-3 ms-1">Register</a>
            {% endif %}
        </div>
    </div>
</nav>

<div class="container py-5">
    <div class="hero-card p-5 mb-5 text-center">
        <span class="badge bg-primary-subtle text-primary px-3 py-2 mb-3">Pan-India Supervised ML Property Valuer</span>
        <h1 class="display-5 fw-bold text-dark mb-3">House & Vacant Plot Price Prediction Across Indian Cities</h1>
        <p class="lead text-muted mx-auto mb-4" style="max-width: 760px;">
            Enter any city and locality—whether Bengaluru, Mumbai, Pune, Hubli-Dharwad, Mangaluru, or any custom city—to value a ready house, check vacant plot rates, or simulate building a new house on empty land.
        </p>
        <div class="d-flex justify-content-center gap-3">
            {% if user.is_authenticated %}
                <a href="{% url 'dashboard' %}" class="btn btn-primary btn-lg px-4 fw-semibold">Go to Live Valuation Dashboard</a>
            {% else %}
                <a href="{% url 'login' %}" class="btn btn-primary btn-lg px-4 fw-semibold">Login to Start Valuation</a>
                <a href="{% url 'register' %}" class="btn btn-outline-secondary btn-lg px-4">Create New Account</a>
            {% endif %}
        </div>
    </div>

    <div class="row g-4">
        <div class="col-md-4">
            <div class="feature-card p-4">
                <h5 class="fw-bold text-primary">1. Any City & Locality Input</h5>
                <p class="text-muted small mb-0">
                    Supports major metro and tier-2 cities plus custom city/area entry with realistic INR (Lakhs & Crores) valuation.
                </p>
            </div>
        </div>
        <div class="col-md-4">
            <div class="feature-card p-4">
                <h5 class="fw-bold text-primary">2. Vacant Plot + Construction Simulator</h5>
                <p class="text-muted small mb-0">
                    Have an empty plot? Calculate vacant land value, house construction cost by quality tier, and final resale market price.
                </p>
            </div>
        </div>
        <div class="col-md-4">
            <div class="feature-card p-4">
                <h5 class="fw-bold text-primary">3. Multi-User & 3 ML Algorithms</h5>
                <p class="text-muted small mb-0">
                    Compares Gradient Boosting ({{ artifacts.metrics.0.r2_pct }}% accuracy), Random Forest, and Linear Regression with user-specific saved history.
                </p>
            </div>
        </div>
    </div>
</div>
</body>
</html>
'''
with open(os.path.join(tpl_dir, "home.html"), "w", encoding="utf-8") as f:
    f.write(home_html)

login_html = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Login — Smart Realty AI</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        body { background-color: #f8fafc; font-family: 'Segoe UI', system-ui, sans-serif; }
        .auth-card { max-width: 440px; margin: 70px auto; background: #fff; border: 1px solid #e2e8f0; border-radius: 14px; box-shadow: 0 4px 16px rgba(15,23,42,0.05); }
    </style>
</head>
<body>
<div class="container">
    <div class="auth-card p-4 p-md-5">
        <div class="text-center mb-4">
            <a href="{% url 'home' %}" class="text-decoration-none fw-bold text-primary h4">Smart Realty AI</a>
            <p class="text-muted small mt-1">Sign in to access the Live Valuation Dashboard</p>
        </div>

        {% for message in messages %}
            <div class="alert alert-danger py-2 small">{{ message }}</div>
        {% endfor %}

        <form method="POST">
            {% csrf_token %}
            <div class="mb-3">
                <label class="form-label small fw-semibold">Username</label>
                <input type="text" name="username" class="form-control" placeholder="Enter username" required>
            </div>
            <div class="mb-4">
                <label class="form-label small fw-semibold">Password</label>
                <input type="password" name="password" class="form-control" placeholder="Enter password" required>
            </div>
            <button type="submit" class="btn btn-primary w-100 fw-semibold py-2">Login</button>
        </form>

        <div class="bg-light border rounded p-3 mt-4 small">
            <div class="fw-bold text-dark mb-1">Demo Accounts (2 Users Ready):</div>
            <div>User 1 (Admin): <code>admin</code> / <code>admin123</code></div>
            <div>User 2 (Valuer): <code>valuer1</code> / <code>valuer123</code></div>
        </div>

        <div class="text-center mt-3 small">
            New user? <a href="{% url 'register' %}">Create an account</a> &bull; <a href="{% url 'home' %}">Back to Home</a>
        </div>
    </div>
</div>
</body>
</html>
'''
with open(os.path.join(tpl_dir, "login.html"), "w", encoding="utf-8") as f:
    f.write(login_html)

register_html = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Register — Smart Realty AI</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        body { background-color: #f8fafc; font-family: 'Segoe UI', system-ui, sans-serif; }
        .auth-card { max-width: 440px; margin: 70px auto; background: #fff; border: 1px solid #e2e8f0; border-radius: 14px; box-shadow: 0 4px 16px rgba(15,23,42,0.05); }
    </style>
</head>
<body>
<div class="container">
    <div class="auth-card p-4 p-md-5">
        <div class="text-center mb-4">
            <a href="{% url 'home' %}" class="text-decoration-none fw-bold text-primary h4">Smart Realty AI</a>
            <p class="text-muted small mt-1">Create a new Valuer account</p>
        </div>

        {% for message in messages %}
            <div class="alert alert-danger py-2 small">{{ message }}</div>
        {% endfor %}

        <form method="POST">
            {% csrf_token %}
            <div class="mb-3">
                <label class="form-label small fw-semibold">Username</label>
                <input type="text" name="username" class="form-control" required>
            </div>
            <div class="mb-3">
                <label class="form-label small fw-semibold">Email (Optional)</label>
                <input type="email" name="email" class="form-control">
            </div>
            <div class="mb-4">
                <label class="form-label small fw-semibold">Password</label>
                <input type="password" name="password" class="form-control" required>
            </div>
            <button type="submit" class="btn btn-primary w-100 fw-semibold py-2">Register & Open Dashboard</button>
        </form>

        <div class="text-center mt-3 small">
            Already have an account? <a href="{% url 'login' %}">Login here</a>
        </div>
    </div>
</div>
</body>
</html>
'''
with open(os.path.join(tpl_dir, "register.html"), "w", encoding="utf-8") as f:
    f.write(register_html)

dashboard_html = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Smart Realty AI — Live Valuation Dashboard</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        body { background-color: #f8fafc; color: #1e293b; font-family: 'Segoe UI', system-ui, sans-serif; }
        .navbar { background-color: #ffffff; border-bottom: 1px solid #e2e8f0; }
        .card { background-color: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04); }
        .stat-box { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px 18px; }
        .price-banner { background: linear-gradient(135deg, #eff6ff 0%, #dbeafe 100%); border: 1px solid #bfdbfe; border-radius: 12px; padding: 20px; }
        .badge-best { background-color: #dcfce7; color: #166534; font-weight: 600; }
    </style>
</head>
<body>

<nav class="navbar navbar-expand-lg py-3 mb-4">
    <div class="container d-flex justify-content-between align-items-center">
        <div>
            <a class="navbar-brand fw-bold text-primary mb-0 h4" href="{% url 'home' %}">Smart Realty AI (INR ₹)</a>
            <span class="text-muted small d-none d-md-inline ms-2">Multi-City Plot & House Valuation System</span>
        </div>
        <div class="d-flex align-items-center gap-2">
            <span class="badge bg-light text-dark border px-3 py-2">Logged in: <strong>{{ user.username }}</strong></span>
            <a href="{% url 'home' %}" class="btn btn-outline-secondary btn-sm">Home</a>
            <a href="{% url 'logout' %}" class="btn btn-outline-danger btn-sm">Logout</a>
        </div>
    </div>
</nav>

<div class="container pb-5">

    <div class="row g-3 mb-4">
        <div class="col-md-3">
            <div class="stat-box">
                <div class="text-muted small">Multi-City Dataset</div>
                <div class="fs-5 fw-bold">{{ artifacts.stats.initial_rows }} Properties</div>
            </div>
        </div>
        <div class="col-md-3">
            <div class="stat-box">
                <div class="text-muted small">Data Preprocessing</div>
                <div class="fs-6 fw-semibold text-success">
                    {{ artifacts.stats.missing_fixed }} Missing | {{ artifacts.stats.outliers_removed }} Outliers Removed
                </div>
            </div>
        </div>
        <div class="col-md-3">
            <div class="stat-box">
                <div class="text-muted small">Clean Training/Test Pool</div>
                <div class="fs-5 fw-bold">{{ artifacts.stats.clean_rows }} Properties (80/20)</div>
            </div>
        </div>
        <div class="col-md-3">
            <div class="stat-box">
                <div class="text-muted small">Best ML Algorithm</div>
                <div class="fs-6 fw-bold text-primary">{{ artifacts.best_model_name }} ({{ artifacts.metrics.0.r2_pct }}%)</div>
            </div>
        </div>
    </div>

    <div class="row g-4 mb-4">
        <div class="col-lg-5">
            <div class="card p-4 h-100">
                <h5 class="fw-bold mb-1">Live Property & Plot Calculator</h5>
                <p class="text-muted small mb-3">Select any city or type a custom city & locality to estimate price.</p>

                <form method="POST">
                    {% csrf_token %}
                    <div class="mb-3">
                        <label class="form-label fw-semibold small">Valuation Scenario (Property Mode)</label>
                        <select name="property_mode" class="form-select border-primary">
                            <option value="Plot + New House Construction" {% if form_data.property_mode == "Plot + New House Construction" %}selected{% endif %}>Plot + New House Construction (Khali Jagah Par Ghar)</option>
                            <option value="Vacant Plot Only" {% if form_data.property_mode == "Vacant Plot Only" %}selected{% endif %}>Vacant Plot Only (Sirf Khali Zameen)</option>
                            <option value="Ready House Valuation" {% if form_data.property_mode == "Ready House Valuation" %}selected{% endif %}>Ready House Valuation (Bana Hua Ghar)</option>
                        </select>
                    </div>

                    <div class="row g-2 mb-3">
                        <div class="col-6">
                            <label class="form-label fw-semibold small">Select City</label>
                            <select name="city" id="citySelect" class="form-select" onchange="toggleCustomCity()">
                                {% for c in artifacts.cities %}
                                <option value="{{ c }}" {% if form_data.city == c %}selected{% endif %}>{{ c }}</option>
                                {% endfor %}
                                <option value="Other" {% if form_data.city == "Other" %}selected{% endif %}>Other (Type Any City)</option>
                            </select>
                        </div>
                        <div class="col-6">
                            <label class="form-label fw-semibold small">Area / Colony Name</label>
                            <input type="text" name="locality_name" class="form-control" placeholder="e.g. Vidyanagar, Indiranagar" value="{{ form_data.locality_name }}">
                        </div>
                    </div>

                    <div class="mb-3" id="customCityBox" style="display: {% if form_data.city == 'Other' %}block{% else %}none{% endif %};">
                        <label class="form-label fw-semibold small text-primary">Enter Custom City Name</label>
                        <input type="text" name="custom_city" class="form-control border-primary" placeholder="e.g. Davanagere, Nashik, Jaipur" value="{{ form_data.custom_city }}">
                    </div>

                    <div class="mb-3">
                        <label class="form-label fw-semibold small">Neighborhood Zone Tier</label>
                        <select name="location" class="form-select">
                            {% for loc in artifacts.locations %}
                            <option value="{{ loc }}" {% if form_data.location == loc %}selected{% endif %}>{{ loc }}</option>
                            {% endfor %}
                        </select>
                    </div>

                    <div class="row g-3 mb-3">
                        <div class="col-6">
                            <label class="form-label fw-semibold small">Plot / Living Area (Sq. Ft.)</label>
                            <input type="number" name="area_sqft" class="form-control" min="500" max="6000" step="50" value="{{ form_data.area_sqft|floatformat:0 }}" required>
                        </div>
                        <div class="col-6">
                            <label class="form-label fw-semibold small">Building Age (0 = New)</label>
                            <input type="number" name="property_age" class="form-control" min="0" max="100" value="{{ form_data.property_age }}" required>
                        </div>
                    </div>

                    <div class="row g-3 mb-3">
                        <div class="col-4">
                            <label class="form-label fw-semibold small">Bedrooms</label>
                            <input type="number" name="bedrooms" class="form-control" min="1" max="8" value="{{ form_data.bedrooms }}" required>
                        </div>
                        <div class="col-4">
                            <label class="form-label fw-semibold small">Bathrooms</label>
                            <input type="number" name="bathrooms" class="form-control" min="1" max="6" value="{{ form_data.bathrooms }}" required>
                        </div>
                        <div class="col-4">
                            <label class="form-label fw-semibold small">Garage Cars</label>
                            <input type="number" name="garage_cars" class="form-control" min="0" max="4" value="{{ form_data.garage_cars }}" required>
                        </div>
                    </div>

                    <div class="row g-3 mb-4">
                        <div class="col-6">
                            <label class="form-label fw-semibold small">Construction Quality</label>
                            <select name="quality" class="form-select">
                                {% for q in artifacts.qualities %}
                                <option value="{{ q }}" {% if form_data.quality == q %}selected{% endif %}>{{ q }}</option>
                                {% endfor %}
                            </select>
                        </div>
                        <div class="col-6">
                            <label class="form-label fw-semibold small">ML Algorithm</label>
                            <select name="selected_model" class="form-select">
                                {% for m in artifacts.metrics %}
                                <option value="{{ m.name }}" {% if form_data.selected_model == m.name %}selected{% endif %}>{{ m.name }}</option>
                                {% endfor %}
                            </select>
                        </div>
                    </div>

                    <button type="submit" class="btn btn-primary w-100 fw-semibold py-2">
                        Calculate Valuation (₹)
                    </button>
                </form>
            </div>
        </div>

        <div class="col-lg-7">
            <div class="card p-4 mb-4">
                <div class="price-banner mb-3">
                    <div class="text-primary fw-semibold small text-uppercase">{{ primary_headline }}</div>
                    <div class="h2 fw-bold text-dark mt-1 mb-1">{{ primary_price }}</div>
                    <div class="text-muted small">
                        {{ city_label }} &bull; {{ form_data.location }} &bull; {{ form_data.area_sqft|floatformat:0 }} sq.ft &bull; {{ form_data.bedrooms }} Bed, {{ form_data.bathrooms }} Bath &bull; {{ form_data.quality }} Quality
                    </div>
                </div>

                <h6 class="fw-bold mb-2">Vacant Land vs. New House Construction Breakdown</h6>
                <div class="row g-2 mb-3">
                    <div class="col-md-4">
                        <div class="p-3 rounded border bg-light">
                            <div class="small text-muted">1. Empty Plot Value</div>
                            <div class="fw-bold small mt-1">{{ land_breakdown.plot_value }}</div>
                            <div class="text-muted" style="font-size: 11px;">Rate: {{ land_breakdown.land_rate }}/sq.ft</div>
                        </div>
                    </div>
                    <div class="col-md-4">
                        <div class="p-3 rounded border bg-light">
                            <div class="small text-muted">2. Construction Cost</div>
                            <div class="fw-bold small mt-1">{{ land_breakdown.construction_cost }}</div>
                            <div class="text-muted" style="font-size: 11px;">{{ form_data.quality }} ({{ land_breakdown.const_rate }}/sq.ft)</div>
                        </div>
                    </div>
                    <div class="col-md-4">
                        <div class="p-3 rounded border bg-light">
                            <div class="small text-muted">3. Total Land + Build Cost</div>
                            <div class="fw-bold small mt-1">{{ land_breakdown.total_project_cost }}</div>
                            <div class="text-success fw-semibold" style="font-size: 11px;">Est. Value Gain: {{ land_breakdown.projected_gain }}</div>
                        </div>
                    </div>
                </div>

                <h6 class="fw-bold mb-2">All 3 ML Models Comparison (Ready House Value)</h6>
                <div class="row g-2">
                    {% for item in all_model_predictions %}
                    <div class="col-md-4">
                        <div class="p-2 px-3 rounded border {% if item.is_selected %}border-primary bg-light{% else %}bg-white{% endif %}">
                            <div class="small text-muted">{{ item.model }}</div>
                            <div class="fw-bold small">{{ item.price }}</div>
                        </div>
                    </div>
                    {% endfor %}
                </div>
            </div>

            <div class="card p-4">
                <h5 class="fw-bold mb-1">Model Evaluation Metrics (20% Test Set)</h5>
                <div class="table-responsive">
                    <table class="table table-hover align-middle mb-0">
                        <thead class="table-light">
                            <tr>
                                <th>Algorithm</th>
                                <th>MAE</th>
                                <th>RMSE</th>
                                <th>R² Score</th>
                                <th>Status</th>
                            </tr>
                        </thead>
                        <tbody>
                            {% for m in artifacts.metrics %}
                            <tr>
                                <td class="fw-semibold">{{ m.name }}</td>
                                <td class="small">{{ m.mae }}</td>
                                <td class="small">{{ m.rmse }}</td>
                                <td class="fw-bold text-primary">{{ m.r2 }} ({{ m.r2_pct }}%)</td>
                                <td>
                                    {% if forloop.first %}
                                    <span class="badge badge-best px-2 py-1">Best Model</span>
                                    {% else %}
                                    <span class="badge bg-light text-secondary border">Baseline / Alt</span>
                                    {% endif %}
                                </td>
                            </tr>
                            {% endfor %}
                        </tbody>
                    </table>
                </div>
            </div>
        </div>
    </div>

    <div class="card p-4 mb-4">
        <h5 class="fw-bold mb-1">Recent Valuations by {{ user.username }}</h5>
        <p class="text-muted small mb-3">Saved automatically in SQLite database for the logged-in user.</p>
        {% if history %}
        <div class="table-responsive">
            <table class="table table-sm table-hover align-middle mb-0">
                <thead class="table-light">
                    <tr>
                        <th>Scenario</th>
                        <th>City & Area</th>
                        <th>Zone</th>
                        <th>Size</th>
                        <th>Specs</th>
                        <th>Quality</th>
                        <th>Estimated Value</th>
                    </tr>
                </thead>
                <tbody>
                    {% for h in history %}
                    <tr>
                        <td class="small fw-semibold">{{ h.property_mode }}</td>
                        <td class="small fw-semibold">{{ h.city_display }}</td>
                        <td class="small">{{ h.location }}</td>
                        <td class="small">{{ h.area_sqft|floatformat:0 }} sq.ft</td>
                        <td class="small">{{ h.bedrooms }}B / {{ h.bathrooms }}B</td>
                        <td class="small">{{ h.quality }}</td>
                        <td class="small fw-bold text-primary">{{ h.estimated_price }}</td>
                    </tr>
                    {% endfor %}
                </tbody>
            </table>
        </div>
        {% else %}
        <p class="text-muted small mb-0">Submit a calculation above to save your first valuation record.</p>
        {% endif %}
    </div>

    <div class="row g-4">
        <div class="col-lg-7">
            <div class="card p-4 h-100">
                <h5 class="fw-bold mb-1">Actual vs. Predicted Prices (₹ Lakhs)</h5>
                <img src="data:image/png;base64,{{ artifacts.actual_vs_pred_b64 }}" class="img-fluid rounded mt-2" alt="Actual vs Predicted">
            </div>
        </div>
        <div class="col-lg-5">
            <div class="card p-4 h-100">
                <h5 class="fw-bold mb-1">Feature Importance Analysis</h5>
                <img src="data:image/png;base64,{{ artifacts.feature_imp_b64 }}" class="img-fluid rounded mt-2" alt="Feature Importance">
            </div>
        </div>
    </div>

</div>

<script>
function toggleCustomCity() {
    const sel = document.getElementById("citySelect");
    const box = document.getElementById("customCityBox");
    box.style.display = (sel.value === "Other") ? "block" : "none";
}
</script>
</body>
</html>
'''
with open(os.path.join(tpl_dir, "dashboard.html"), "w", encoding="utf-8") as f:
    f.write(dashboard_html)

print("MULTI-CITY PROJECT UPDATED SUCCESSFULLY!")
