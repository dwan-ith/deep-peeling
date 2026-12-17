"""
FastAPI server for Neural Circuits — live training, not a static atlas.

  GET  /api/problems        -> builtin function metadata (chips)
  POST /api/train           -> train from scratch on demand, return discovered circuit
  GET  /api/train_stream    -> server-sent live training events
  POST /api/compose         -> learn a COMPOSITIONAL circuit (neurons consuming neurons)
  GET  /api/minimal         -> the provably minimal threshold representation
  GET  /api/degree          -> the minimum degree a function needs
  GET  /                    -> the studio UI
"""

import json as _json
import os
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse

import threading as _threading
import uuid as _uuid
from neural_circuits.core.live import list_problems, prepare, stream_events, train_job

app = FastAPI(title="Neural Circuits")
_JOBS: dict[str, dict] = {}
_JOBS_LOCK = _threading.Lock()


@app.get("/api/wide/add")
def wide_add(width: int = Query(128, ge=1, le=128),
             rows: int = Query(128, ge=8, le=4096),
             seed: int = Query(0, ge=0, lt=2**32)):
    from web.wide import learn
    return learn(width, rows, seed)


class NoCacheStaticFiles(StaticFiles):
    """Static files without caching.

    The studio is a development tool: a stale ``app.js`` silently breaks
    the UI in ways that look like application bugs.  The server therefore
    asks the browser to revalidate every asset.
    """

    async def get_response(self, path, scope):  # type: ignore[override]
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
        return response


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


@app.post("/api/prepare")
def post_prepare(payload: dict):
    try:
        job = prepare(payload)
    except (KeyError, ValueError, TypeError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    jid = _uuid.uuid4().hex
    with _JOBS_LOCK:
        if len(_JOBS) >= 16:
            _JOBS.pop(next(iter(_JOBS)))
        _JOBS[jid] = job
    return {"job": jid}


@app.get("/api/train_stream")
async def train_stream(
    request: Request,
    job_id: Optional[str] = Query(default=None, alias="job"),
    problem: Optional[str] = None,
    n: Optional[int] = None,
    bits: List[str] = Query(default=[]),
    degree: Optional[int] = None,
    epochs: int = 400,
    l1: float = 0.02,
    lr: float = 0.05,
    seed: Optional[int] = None,
    examples: float = 50.0,
    queries: int = 1,
    names: Optional[str] = None,
    onames: Optional[str] = None,
    name: Optional[str] = None,
    desc: Optional[str] = None,
):
    """Server-sent live training: start/prog/out/done/error events as JSON."""
    if job_id:
        with _JOBS_LOCK:
            job = _JOBS.pop(job_id, None)
        if job is None:
            err_body = "data: " + _json.dumps({"t": "error", "message": "training job expired or unknown"}) + "\n\n"
            return Response(content=err_body, media_type="text/event-stream")
    else:
        if problem:
            payload: dict = {"problem": problem}
        elif n:
            payload = {"custom": {"n_inputs": n, "bitstrings": list(bits),
                                  "input_names": names.split(",") if names else None,
                                  "output_names": onames.split(",") if onames else None,
                                  "name": name, "description": desc}}
        else:
            err_body = "data: " + _json.dumps({"t": "error", "message": "pass ?problem=key or ?n=N&bits=..."}) + "\n\n"
            return Response(content=err_body, media_type="text/event-stream")
        payload.update({"degree": degree, "epochs": epochs, "l1": l1, "lr": lr, "seed": seed,
                        "examples": examples, "queries": bool(queries)})
        try:
            job = prepare(payload)
        except (KeyError, ValueError, TypeError) as e:
            err_body = "data: " + _json.dumps({"t": "error", "message": str(e)}) + "\n\n"
            return Response(content=err_body, media_type="text/event-stream")

    async def gen():
        cancel = _threading.Event()
        try:
            for evt in stream_events(job, cancel=cancel):
                if await request.is_disconnected():
                    cancel.set()
                    break
                yield "data: " + _json.dumps(evt) + "\n\n"
        finally:
            # the client opened the page and then navigated / re-clicked /
            # closed the tab: stop the worker so it does not keep burning
            cancel.set()

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.post("/api/benchmark")
def post_benchmark(payload: dict):
    """Multi-seed comparison across builtin benchmarks for the studio."""
    try:
        from neural_circuits.core.webbench import ALL_SUITES, run_web_benchmark
    except ImportError as e:  # pragma: no cover
        raise HTTPException(status_code=500, detail=str(e))
    problems = payload.get("problems")
    seeds = int(payload.get("seeds", 2))
    epochs = max(50, min(800, int(payload.get("epochs", 250))))
    return run_web_benchmark(problems, seeds=seeds, epochs=epochs)


@app.post("/api/compose")
def post_compose(payload: dict):
    """Learn a compositional circuit and return the verified result."""
    try:
        from neural_circuits.core.composition import compose_job
    except ImportError as e:  # pragma: no cover - defensive
        raise HTTPException(status_code=500, detail=str(e))
    try:
        return compose_job(payload)
    except KeyError as e:
        raise HTTPException(status_code=400, detail=f"unknown problem {e}")
    except (ValueError, TypeError) as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/minimal")
def get_minimal(problem: str, max_degree: Optional[int] = None):
    """The provably minimal threshold representation of a builtin problem."""
    from neural_circuits.core.benchmarks import SPEC_REGISTRY
    from neural_circuits.synthesis.minimality import minimal_degree_threshold

    if problem not in SPEC_REGISTRY:
        raise HTTPException(status_code=400, detail=f"unknown problem {problem}")
    result = minimal_degree_threshold(SPEC_REGISTRY[problem], max_degree=max_degree)
    return result.to_dict()


@app.get("/api/degree")
def get_degree(problem: str, epochs: int = 300, seeds: int = 1):
    """The minimum polynomial degree that reaches an exact circuit."""
    from neural_circuits.core.benchmarks import SPEC_REGISTRY
    from neural_circuits.training.architecture_learning import degree_sweep

    if problem not in SPEC_REGISTRY:
        raise HTTPException(status_code=400, detail=f"unknown problem {problem}")
    spec = SPEC_REGISTRY[problem]
    X, Y = spec.truth_table()
    sweep = degree_sweep(
        X,
        Y,
        spec.func,
        spec.n_inputs,
        max_degree=spec.min_poly_degree,
        epochs=epochs,
        seeds=tuple(range(seeds)),
        var_names=spec.input_names,
    )
    return sweep.to_dict()


static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/static", NoCacheStaticFiles(directory=static_dir), name="static")


@app.get("/")
def read_root():
    index_file = os.path.join(static_dir, "index.html")
    if os.path.exists(index_file):
        response = FileResponse(index_file)
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        return response
    return {"message": "Neural Circuits — static index.html missing."}
