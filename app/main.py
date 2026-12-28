"""Regret Radar web app. Run: uvicorn app.main:app --port 7860"""
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from embed import Encoder  # noqa: E402
from radar import Radar  # noqa: E402

app = FastAPI(title="Regret Radar")


@lru_cache(maxsize=1)
def radar():
    return Radar(Encoder(device=os.environ.get("RADAR_DEVICE", "cpu")))


@app.on_event("startup")
def warm_up():
    radar().after_trip("A lovely place.")


class Trip(BaseModel):
    place: str
    month: int = Field(ge=1, le=12)
    country: str = "Other"


class Review(BaseModel):
    text: str = Field(min_length=15, max_length=5000)
    place: str = ""


def check_place(name):
    if name not in radar().place_reviews:
        raise HTTPException(404, "That place is not in the data.")


@app.get("/api/options")
def options():
    r = radar()
    kinds = r.grid.drop_duplicates("place").sort_values("place").groupby("place_type").place.apply(list).to_dict()
    results = ROOT / "reports/summary.json"
    return {"places": kinds, "countries": r.countries, "average": r.average, "last": r.last,
            "reviews": sum(r.place_reviews.values()),
            "scores": json.loads(results.read_text()) if results.exists() else None}


@app.post("/api/before")
def before(trip: Trip):
    check_place(trip.place)
    return radar().before_trip(trip.place, trip.month, trip.country)


@app.post("/api/after")
def after(review: Review):
    if review.place:
        check_place(review.place)
    if len(review.text.split()) < 3:
        raise HTTPException(422, "Please write at least a few words.")
    return radar().after_trip(review.text.strip(), review.place or None)


@app.get("/")
def home():
    return FileResponse(ROOT / "app/static/index.html")


app.mount("/static", StaticFiles(directory=ROOT / "app/static"), name="static")
