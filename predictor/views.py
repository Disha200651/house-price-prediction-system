import pandas as pd
from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.models import User
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from .models import ValuationHistory, PropertyListing, PropertyInquiry
from .ml_engine import get_trained_artifacts, format_inr, calculate_land_and_construction, get_city_tier_and_mult


def _evaluate_deal(ai_raw, asking_raw):
    if ai_raw <= 0:
        return "Fair Market Price", "primary"
    diff_pct = ((asking_raw - ai_raw) / ai_raw) * 100.0
    if diff_pct <= -4.0:
        return f"Great Deal ({abs(diff_pct):.1f}% Below AI Value)", "success"
    elif diff_pct <= 5.0:
        return "AI Verified Fair Price", "primary"
    else:
        return f"Overpriced (+{diff_pct:.1f}% Above AI Value)", "danger"


def _ensure_default_users():
    if not User.objects.filter(username="admin").exists():
        User.objects.create_superuser("admin", "admin@smartrealty.in", "admin123")
    seller, _ = User.objects.get_or_create(
        username="seller1", defaults={"email": "seller1@smartrealty.in", "first_name": "Seller / Agent"}
    )
    if not seller.has_usable_password() or not seller.check_password("seller123"):
        seller.set_password("seller123")
        seller.save()

    buyer, _ = User.objects.get_or_create(
        username="buyer1", defaults={"email": "buyer1@smartrealty.in", "first_name": "Home Buyer"}
    )
    if not buyer.has_usable_password() or not buyer.check_password("buyer123"):
        buyer.set_password("buyer123")
        buyer.save()

    # Seed 2 sample AI-verified properties so Buyer marketplace is ready immediately
    if not PropertyListing.objects.exists():
        status1, color1 = _evaluate_deal(8650000, 8200000)
        PropertyListing.objects.create(
            seller=seller,
            title="3 BHK Independent Modern House — Vidyanagar",
            property_mode="Ready House Valuation",
            city="Hubli-Dharwad",
            locality="Vidyanagar",
            location_tier="Posh Residential Area",
            area_sqft=2000,
            bedrooms=3,
            bathrooms=2,
            property_age=1,
            quality="Good",
            ai_estimated_raw=8650000,
            ai_estimated_display=format_inr(8650000),
            seller_asking_raw=8200000,
            seller_asking_display=format_inr(8200000),
            deal_status=status1,
            deal_badge_color=color1,
            contact_phone="+91-9845011223",
        )
        status2, color2 = _evaluate_deal(7820000, 8500000)
        PropertyListing.objects.create(
            seller=seller,
            title="2 BHK Corner House near Airport Road — Gokul Road",
            property_mode="Ready House Valuation",
            city="Hubli-Dharwad",
            locality="Gokul Road",
            location_tier="IT / Airport Corridor",
            area_sqft=2200,
            bedrooms=2,
            bathrooms=2,
            property_age=4,
            quality="Average",
            ai_estimated_raw=7820000,
            ai_estimated_display=format_inr(7820000),
            seller_asking_raw=8500000,
            seller_asking_display=format_inr(8500000),
            deal_status=status2,
            deal_badge_color=color2,
            contact_phone="+91-9845099887",
        )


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
        role_label = request.POST.get("role_label", "Home Buyer").strip()
        password = request.POST.get("password", "").strip()
        if not username or not password:
            messages.error(request, "Username and password are required.")
        elif User.objects.filter(username=username).exists():
            messages.error(request, "Username already exists. Please choose another.")
        else:
            user = User.objects.create_user(
                username=username, email=email, password=password, first_name=role_label
            )
            login(request, user)
            return redirect("dashboard")

    return render(request, "predictor/register.html")


def logout_view(request):
    logout(request)
    return redirect("home")


def _format_signed_inr(delta):
    sign = "+" if delta >= 0 else "-"
    return f"{sign}{format_inr(abs(delta))}"


def _build_proptech_insights(
    pipe, active_city, resolved_tier, form_data, effective_age, current_raw_price, current_display_price
):
    base_row = {
        "City": active_city,
        "City_Tier": resolved_tier,
        "Location": form_data["location"],
        "Area_SqFt": form_data["area_sqft"],
        "Bedrooms": form_data["bedrooms"],
        "Bathrooms": form_data["bathrooms"],
        "Property_Age": effective_age,
        "Garage_Cars": form_data["garage_cars"],
        "Construction_Quality": form_data["quality"],
    }

    loc_baseline = dict(base_row, Location="Developing Suburb")
    loc_delta = current_raw_price - float(pipe.predict(pd.DataFrame([loc_baseline]))[0])

    qual_baseline = dict(base_row, Construction_Quality="Average")
    qual_delta = current_raw_price - float(pipe.predict(pd.DataFrame([qual_baseline]))[0])

    age_baseline = dict(base_row, Property_Age=0)
    age_delta = current_raw_price - float(pipe.predict(pd.DataFrame([age_baseline]))[0])

    amen_baseline = dict(base_row, Garage_Cars=0, Bathrooms=1)
    amen_delta = current_raw_price - float(pipe.predict(pd.DataFrame([amen_baseline]))[0])

    xai_factors = [
        {
            "label": f"Zone Tier ({form_data['location']})",
            "impact": _format_signed_inr(loc_delta),
            "is_positive": loc_delta >= 0,
            "desc": "Location premium vs. standard developing suburb",
        },
        {
            "label": f"Construction Quality ({form_data['quality']})",
            "impact": _format_signed_inr(qual_delta),
            "is_positive": qual_delta >= 0,
            "desc": "Material & structural finish adjustment vs. Average",
        },
        {
            "label": f"Building Age ({effective_age} Yrs)",
            "impact": _format_signed_inr(age_delta),
            "is_positive": age_delta >= 0,
            "desc": "Physical wear-and-tear depreciation factor",
        },
        {
            "label": f"Parking & Baths ({form_data['garage_cars']} Garage, {form_data['bathrooms']} Bath)",
            "impact": _format_signed_inr(amen_delta),
            "is_positive": amen_delta >= 0,
            "desc": "Utility bonus over basic 1-bath, no-garage layout",
        },
    ]

    needs_renovation = (
        form_data["property_mode"] != "Vacant Plot Only"
        and (
            form_data["quality"] not in ["Good", "Excellent"]
            or form_data["garage_cars"] == 0
            or form_data["bathrooms"] < 2
        )
    )
    upgraded_quality = "Excellent" if form_data["quality"] == "Excellent" else "Good"
    upgraded_baths = max(2, form_data["bathrooms"])
    upgraded_garage = max(1, form_data["garage_cars"])

    if needs_renovation:
        reno_row = dict(
            base_row,
            Construction_Quality=upgraded_quality,
            Bathrooms=upgraded_baths,
            Garage_Cars=upgraded_garage,
            Property_Age=max(0, effective_age - 3),
        )
        upgraded_raw = float(pipe.predict(pd.DataFrame([reno_row]))[0])
        reno_cost = (form_data["area_sqft"] * 220) + (150000 if form_data["garage_cars"] == 0 else 0)
        upgraded_val = max(upgraded_raw, current_display_price + reno_cost * 1.35)
        net_profit = upgraded_val - current_display_price - reno_cost
        renovation_sim = {
            "applicable": True,
            "upgrade_summary": f"Upgrade to {upgraded_quality} Quality, {upgraded_baths} Baths & {upgraded_garage} Garage",
            "reno_cost": format_inr(reno_cost),
            "new_value": format_inr(upgraded_val),
            "net_profit": _format_signed_inr(net_profit),
            "is_profitable": net_profit > 0,
        }
    else:
        renovation_sim = {
            "applicable": False,
            "upgrade_summary": "Property is already at optimal specification (Good/Excellent Quality & Parking).",
            "reno_cost": "₹0",
            "new_value": format_inr(current_display_price),
            "net_profit": "+₹0",
            "is_profitable": True,
        }

    loc_lower = form_data["location"].lower()
    if "it" in loc_lower or "airport" in loc_lower or "posh" in loc_lower or "prime" in loc_lower:
        cagr = 0.085
    elif "commercial" in loc_lower or "central" in loc_lower:
        cagr = 0.075
    else:
        cagr = 0.062

    future_5yr_price = current_display_price * ((1 + cagr) ** 5)
    total_5yr_gain = future_5yr_price - current_display_price
    monthly_rent = (current_display_price * 0.032) / 12.0

    loan_principal = current_display_price * 0.80
    r_month = 0.085 / 12.0
    n_months = 240
    monthly_emi = loan_principal * r_month * ((1 + r_month) ** n_months) / (((1 + r_month) ** n_months) - 1)

    investment_forecast = {
        "cagr_pct": f"{cagr * 100:.1f}%",
        "future_5yr_price": format_inr(future_5yr_price),
        "total_5yr_gain": _format_signed_inr(total_5yr_gain),
        "monthly_rent": format_inr(monthly_rent),
        "monthly_emi": format_inr(monthly_emi),
    }

    return xai_factors, renovation_sim, investment_forecast


@login_required
def dashboard(request):
    _ensure_default_users()
    artifacts = get_trained_artifacts()

    # Determine user role (Seller/Agent vs Buyer)
    is_seller_role = (
        request.user.is_superuser
        or "seller" in request.user.username.lower()
        or "agent" in request.user.username.lower()
        or "seller" in (request.user.first_name or "").lower()
    )

    form_data = {
        "property_mode": "Ready House Valuation",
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
        form_data["property_mode"] = request.POST.get("property_mode", "Ready House Valuation")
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
    selected_pipe = artifacts["pipelines"][form_data["selected_model"]]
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
        numeric_display_price = selected_raw_price * 0.62
    elif form_data["property_mode"] == "Plot + New House Construction":
        primary_headline = f"Estimated Value After Building House — {city_label}"
        primary_price = land_breakdown["ready_house_price"]
        numeric_display_price = selected_raw_price
    else:
        primary_headline = f"Estimated Ready House Value ({form_data['selected_model']}) — {city_label}"
        primary_price = land_breakdown["ready_house_price"]
        numeric_display_price = selected_raw_price

    xai_factors, renovation_sim, investment_forecast = _build_proptech_insights(
        selected_pipe,
        active_city,
        resolved_tier,
        form_data,
        effective_age,
        selected_raw_price,
        numeric_display_price,
    )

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
    marketplace_listings = PropertyListing.objects.filter(is_available=True)
    seller_inquiries = PropertyInquiry.objects.filter(listing__seller=request.user)
    buyer_inquiries = PropertyInquiry.objects.filter(buyer=request.user)

    context = {
        "artifacts": artifacts,
        "is_seller_role": is_seller_role,
        "form_data": form_data,
        "active_city": active_city,
        "city_label": city_label,
        "resolved_tier": resolved_tier,
        "primary_headline": primary_headline,
        "primary_price": primary_price,
        "numeric_display_price": round(numeric_display_price),
        "land_breakdown": land_breakdown,
        "all_model_predictions": all_model_predictions,
        "xai_factors": xai_factors,
        "renovation_sim": renovation_sim,
        "investment_forecast": investment_forecast,
        "history": history,
        "marketplace_listings": marketplace_listings,
        "seller_inquiries": seller_inquiries,
        "buyer_inquiries": buyer_inquiries,
    }
    return render(request, "predictor/dashboard.html", context)


@login_required
def publish_listing(request):
    if request.method == "POST":
        title = request.POST.get("title", "").strip()
        property_mode = request.POST.get("property_mode", "Ready House Valuation")
        city = request.POST.get("city", "Hubli-Dharwad")
        locality = request.POST.get("locality", "Main Road")
        location_tier = request.POST.get("location_tier", "Posh Residential Area")
        area_sqft = float(request.POST.get("area_sqft", 2000))
        bedrooms = int(request.POST.get("bedrooms", 3))
        bathrooms = int(request.POST.get("bathrooms", 2))
        property_age = int(request.POST.get("property_age", 0))
        quality = request.POST.get("quality", "Good")
        ai_raw = float(request.POST.get("ai_estimated_raw", 0))
        asking_raw = float(request.POST.get("seller_asking_raw", ai_raw))
        contact_phone = request.POST.get("contact_phone", "+91-9845012345").strip()

        if not title:
            title = f"{bedrooms} BHK {property_mode} — {locality or city}"

        deal_status, badge_color = _evaluate_deal(ai_raw, asking_raw)

        PropertyListing.objects.create(
            seller=request.user,
            title=title,
            property_mode=property_mode,
            city=city,
            locality=locality or city,
            location_tier=location_tier,
            area_sqft=area_sqft,
            bedrooms=bedrooms,
            bathrooms=bathrooms,
            property_age=property_age,
            quality=quality,
            ai_estimated_raw=ai_raw,
            ai_estimated_display=format_inr(ai_raw),
            seller_asking_raw=asking_raw,
            seller_asking_display=format_inr(asking_raw),
            deal_status=deal_status,
            deal_badge_color=badge_color,
            contact_phone=contact_phone,
        )
        messages.success(request, "Property published to the AI-Verified Marketplace! Buyers can now view and book visits.")
    return redirect("dashboard")


@login_required
def send_inquiry(request, listing_id):
    listing = get_object_or_404(PropertyListing, id=listing_id)
    if request.method == "POST":
        buyer_phone = request.POST.get("buyer_phone", "").strip()
        offered_price = request.POST.get("offered_price", "").strip()
        message = request.POST.get("message", "Interested in visiting this property.").strip()
        PropertyInquiry.objects.create(
            listing=listing,
            buyer=request.user,
            buyer_phone=buyer_phone,
            offered_price=offered_price,
            message=message,
        )
        messages.success(request, f"Site visit & offer inquiry sent to Seller ({listing.seller.username})!")
    return redirect("dashboard")