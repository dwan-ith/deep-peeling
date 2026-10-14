"""
FastAPI server for Neural Circuits — live training, not a static atlas.

  GET  /api/problems   -> builtin function metadata (chips)
  POST /api/train      -> train from scratch on demand, return discovered circuit
  /                    -> minimalist prototype UI
"""

import json as _json
import os
from typing import List, Optional
from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse

from neural_circuits.core.live import list_problems, prepare, stream_events, train_job

app = FastAPI(title="Neural Circuits")


@app.get("/api/problems")
def get_problems():
    return list_problems()


@app.post("/api/train")
def post_train(payload: dict):
    try:
        return train_job(payload)
    except KeyError as e:
        raise HTTPException(status_code=400, detail=f"unknown problem {e}")
    except (ValueError, TypeError) as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/train_stream")
def train_stream(
    problem: Optional[str] = None,
    n: Optional[int] = None,
    bits: List[str] = Query(default=[]),
    degree: Optional[int] = None,
    epochs: int = 400,
    l1: float = 0.02,
    lr: float = 0.05,
    seed: Optional[int] = None,
):
    """Server-sent live training: start/prog/out/done/error events as JSON."""
    if problem:
        payload: dict = {"problem": problem}
    elif n:
        payload = {"custom": {"n_inputs": n, "bitstrings": list(bits)}}
    else:
        raise HTTPException(status_code=400, detail="pass ?problem=key or ?n=N&bits=...")
    payload.update({"degree": degree, "epochs": epochs, "l1": l1, "lr": lr, "seed": seed})
    try:
        job = prepare(payload)
    except KeyError as e:
        raise HTTPException(status_code=400, detail=f"unknown problem {e}")
    except (ValueError, TypeError) as e:
        raise HTTPException(status_code=400, detail=str(e))

    def gen():
        for evt in stream_events(job):
            yield "data: " + _json.dumps(evt) + "\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/")
def read_root():
    index_file = os.path.join(static_dir, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return {"message": "Neural Circuits — static index.html missing."}
