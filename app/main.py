"""The REST API: uvicorn app.main:app"""

import json
import logging
import time
import uuid
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from app import config
from app.answer import answer
from app.guardrails import mask

app = FastAPI(title="Bank policy assistant (practice project)")

QUESTIONS = Counter("ask_requests_total", "Questions received")
REFUSALS = Counter("ask_refused_total", "Questions answered with I don't know")
ERRORS = Counter("ask_errors_total", "Questions that failed")
SECONDS = Histogram("ask_seconds", "Time to answer a question")

# One JSON line per question, to the terminal, where containers expect logs
log = logging.getLogger("assistant")
log.addHandler(logging.StreamHandler())
log.setLevel(logging.INFO)
log.propagate = False


def record(body: "Question", started: float, **result) -> None:
    line = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "request_id": uuid.uuid4().hex[:8],
        "role": mask(body.user_role),
        "question": mask(body.question),  # never log the raw text
        "prompt_version": config.PROMPT_VERSION,
        "seconds": round(time.monotonic() - started, 2),
        **result,
    }
    log.info(json.dumps(line))


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    # Trusted as sent: there is no login in this practice project
    user_role: str = Field(min_length=1, max_length=50)


class Source(BaseModel):
    file: str
    heading: str
    score: float


class Answer(BaseModel):
    answer: str
    sources: list[Source]
    refused: bool
    prompt_version: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/ask", response_model=Answer)
def ask(body: Question) -> dict:
    QUESTIONS.inc()
    started = time.monotonic()
    try:
        with SECONDS.time():
            result = answer(body.question, body.user_role)
    except RuntimeError as error:
        # no index yet, or the model is not reachable
        ERRORS.inc()
        record(body, started, refused=False, reason="error", sources=[])
        raise HTTPException(status_code=503, detail=str(error)) from error
    if result["refused"]:
        REFUSALS.inc()
    record(
        body,
        started,
        refused=result["refused"],
        reason=result["reason"],
        sources=[f"{s['file']} | {s['heading']}" for s in result["sources"]],
    )
    return result
