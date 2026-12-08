from django.urls import path
from predictor import views

urlpatterns = [
    path("", views.home, name="home"),
    path("login/", views.login_view, name="login"),
    path("register/", views.register_view, name="register"),
    path("logout/", views.logout_view, name="logout"),
    path("dashboard/", views.dashboard, name="dashboard"),
    path("publish-listing/", views.publish_listing, name="publish_listing"),
    path("send-inquiry/<int:listing_id>/", views.send_inquiry, name="send_inquiry"),
]