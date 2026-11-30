"""Local, research-only screening API."""

import os
from contextlib import asynccontextmanager
from threading import Lock
from typing import Literal

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from .config import Environment
from .local import load_site
from .screening import risk_score


@asynccontextmanager
async def lifespan(app):
    env = Environment.load()
    threshold = float(os.getenv("ENGRAM_API_THRESHOLD", "0.5"))
    if not 0 <= threshold <= 1:
        raise ValueError("ENGRAM_API_THRESHOLD must be between 0 and 1")
    app.state.model, _ = load_site(
        env, os.getenv("ENGRAM_API_RUN", "pilot"), int(os.getenv("ENGRAM_API_SITE", "0"))
    )
    app.state.threshold = threshold
    app.state.lock = Lock()
    yield


class ScreeningRequest(BaseModel):
    transcript: str = Field(min_length=1, max_length=50_000, pattern=r"\S")


class ScreeningResult(BaseModel):
    risk: Literal["Elevated", "Not elevated"]
    score: float
    research_only: Literal[True] = True


app = FastAPI(title="Federated Engram Screening", lifespan=lifespan)


@app.post("/screen", response_model=ScreeningResult)
def screen(payload: ScreeningRequest, request: Request) -> ScreeningResult:
    state = request.app.state
    # Forward hooks are scoped to one request.
    with state.lock:
        score = risk_score(state.model, payload.transcript)
    return ScreeningResult(
        risk="Elevated" if score >= state.threshold else "Not elevated", score=score
    )
