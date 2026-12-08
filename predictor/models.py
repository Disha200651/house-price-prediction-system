from django.db import models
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


class PropertyListing(models.Model):
    seller = models.ForeignKey(User, on_delete=models.CASCADE, related_name="listings")
    title = models.CharField(max_length=140)
    property_mode = models.CharField(max_length=60)
    city = models.CharField(max_length=80)
    locality = models.CharField(max_length=100)
    location_tier = models.CharField(max_length=100)
    area_sqft = models.FloatField()
    bedrooms = models.IntegerField(default=3)
    bathrooms = models.IntegerField(default=2)
    property_age = models.IntegerField(default=0)
    quality = models.CharField(max_length=30, default="Good")
    ai_estimated_raw = models.FloatField()
    ai_estimated_display = models.CharField(max_length=80)
    seller_asking_raw = models.FloatField()
    seller_asking_display = models.CharField(max_length=80)
    deal_status = models.CharField(max_length=50)  # e.g. Great Deal, Fair Price, Overpriced
    deal_badge_color = models.CharField(max_length=20, default="success")
    contact_phone = models.CharField(max_length=30, default="+91-9876543210")
    is_available = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]


class PropertyInquiry(models.Model):
    listing = models.ForeignKey(PropertyListing, on_delete=models.CASCADE, related_name="inquiries")
    buyer = models.ForeignKey(User, on_delete=models.CASCADE, related_name="sent_inquiries")
    buyer_phone = models.CharField(max_length=30)
    offered_price = models.CharField(max_length=60, blank=True)
    message = models.CharField(max_length=255)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]