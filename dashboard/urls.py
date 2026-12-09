from django.urls import path
from . import views

urlpatterns = [
    path("", views.index, name="index"),
    path("api/upload/", views.upload_csv, name="upload_csv"),
    path("api/ask/", views.ask_data, name="ask_data"),
    path("api/reset/", views.reset_data, name="reset_data"),
]
