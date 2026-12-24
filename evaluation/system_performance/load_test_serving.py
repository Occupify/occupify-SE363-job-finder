import asyncio
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
import httpx
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from services.embedder import JobEmbedder

OUT_DIR = ROOT / "evaluation" / "results"
OUT_JSON = OUT_DIR / "serving_load_test.json"
CANDS_CSV = ROOT.parent / "dataset" / "dataset" / "candidates.csv"
LOAD_SCENARIOS = [
    (20, 10),
    (50, 20),
    (100, 20),
    (200, 20),
]
PORTS = {"pytorch": 8091, "onnx_int8": 8092}


class SearchReq(BaseModel):
    query: str
    top_k: int = 10


def run_server(backend: str, port: int) -> None:
    embedder = JobEmbedder(backend=backend, device="cpu")
    job_matrix = np.load(OUT_DIR / f"j_{backend}.npy")
    infer_lock = threading.Lock()
    app = FastAPI()

    @app.get("/health")
    def health():
        return {"status": "ok", "backend": backend}

    @app.post("/api/v1/search")
    def search(req: SearchReq):
        with infer_lock:
            q = np.asarray(embedder.embed_query(req.query), dtype=np.float32)
        scores = job_matrix @ q
        top_idx = np.argsort(-scores)[: req.top_k]
        return {"top_ids": top_idx.tolist(), "top_scores": scores[top_idx].tolist()}

    uvicorn.run(app, host="127.0.0.1", port=port, log_level="error", timeout_keep_alive=60)


def load_queries(n: int) -> list[str]:
    df = pd.read_csv(CANDS_CSV, nrows=n).fillna("")
    return [
        f"Candidate: {r.job_category} | Area: {r.expertise_area} | Skills: {r.skills}"
        for r in df.itertuples()
    ]


async def wait_ready(client: httpx.AsyncClient, url: str) -> None:
    for _ in range(120):
        try:
            r = await client.get(f"{url}/health")
            if r.status_code == 200:
                return
        except Exception:
            await asyncio.sleep(0.5)
    raise RuntimeError(f"Server at {url} did not become ready")


async def fire_load(client: httpx.AsyncClient, url: str, queries: list[str], concurrency: int) -> dict:
    sem = asyncio.Semaphore(concurrency)

    async def one(q: str) -> float:
        async with sem:
            t0 = time.perf_counter()
            resp = await client.post(f"{url}/api/v1/search", json={"query": q})
            resp.raise_for_status()
            return (time.perf_counter() - t0) * 1000

    t_start = time.perf_counter()
    lats = np.asarray(await asyncio.gather(*(one(q) for q in queries)))
    elapsed = time.perf_counter() - t_start
    return {
        "requests": len(queries),
        "concurrency": concurrency,
        "total_s": round(elapsed, 2),
        "rps": round(len(queries) / elapsed, 2),
        "p50_ms": round(float(np.percentile(lats, 50)), 1),
        "p95_ms": round(float(np.percentile(lats, 95)), 1),
        "p99_ms": round(float(np.percentile(lats, 99)), 1),
    }


async def benchmark_backend(backend: str, queries: list[str]) -> list[dict]:
    port = PORTS[backend]
    url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen([sys.executable, __file__, "server", backend, str(port)])
    limits = httpx.Limits(max_connections=100, max_keepalive_connections=50)
    try:
        async with httpx.AsyncClient(timeout=180.0, limits=limits) as client:
            await wait_ready(client, url)
            await fire_load(client, url, queries[:3], concurrency=3)  # warmup
            return [await fire_load(client, url, queries[:n], c) for n, c in LOAD_SCENARIOS]
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def run_all() -> None:
    max_n = max(n for n, _ in LOAD_SCENARIOS)
    queries = load_queries(max_n)
    results = {b: asyncio.run(benchmark_backend(b, queries)) for b in PORTS}
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


COMMANDS = {
    "server": lambda argv: run_server(argv[2], int(argv[3])),
    "bench": lambda _: run_all(),
}

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "bench"
    COMMANDS[mode](sys.argv)
