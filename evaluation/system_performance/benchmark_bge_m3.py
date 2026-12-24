import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from services.embedder import JobEmbedder

JOBS_CSV = ROOT.parent / "dataset" / "dataset" / "jobs.csv"
CANDS_CSV = ROOT.parent / "dataset" / "dataset" / "candidates.csv"
OUT_DIR = ROOT / "evaluation" / "results"
OUT_JSON = OUT_DIR / "bge_m3_ablation.json"


def load_texts(n_jobs: int = 200, n_queries: int = 30) -> tuple[list[str], list[str]]:
    jobs_df = pd.read_csv(JOBS_CSV, nrows=n_jobs).fillna("")
    cands_df = pd.read_csv(CANDS_CSV, nrows=n_queries).fillna("")
    jobs = [
        f"Role: {r.job_category} | Area: {r.expertise_area} | Skills: {r.skills} | Exp: {r.years_experience}"
        for r in jobs_df.itertuples()
    ]
    queries = [
        f"Candidate: {r.job_category} | Area: {r.expertise_area} | Skills: {r.skills} | Exp: {r.years_experience}"
        for r in cands_df.itertuples()
    ]
    return jobs, queries


def run_worker(backend: str) -> None:
    jobs, queries = load_texts()
    proc = psutil.Process()

    t0 = time.perf_counter()
    embedder = JobEmbedder(backend=backend, device="cpu")
    load_s = time.perf_counter() - t0

    # Warmup
    for q in queries[:3]:
        embedder.embed_query(q)

    # Single-query latency
    latencies_ms = []
    q_vecs = []
    for q in queries:
        ts = time.perf_counter()
        q_vecs.append(embedder.embed_query(q))
        latencies_ms.append((time.perf_counter() - ts) * 1000)

    # Batch throughput
    tb = time.perf_counter()
    j_vecs = embedder.embed_texts(jobs, batch_size=32)
    batch_s = time.perf_counter() - tb

    rss_mb = proc.memory_info().rss / 1e6
    np.save(OUT_DIR / f"q_{backend}.npy", np.asarray(q_vecs, dtype=np.float32))
    np.save(OUT_DIR / f"j_{backend}.npy", np.asarray(j_vecs, dtype=np.float32))

    lat = np.asarray(latencies_ms)
    metrics = {
        "backend": backend,
        "load_s": round(load_s, 2),
        "rss_mb": round(rss_mb, 1),
        "single_p50_ms": round(float(np.percentile(lat, 50)), 2),
        "single_p95_ms": round(float(np.percentile(lat, 95)), 2),
        "single_p99_ms": round(float(np.percentile(lat, 99)), 2),
        "single_mean_ms": round(float(lat.mean()), 2),
        "batch_docs_per_sec": round(len(jobs) / batch_s, 2),
    }
    (OUT_DIR / f"worker_{backend}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def run_ablation() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    backends = ["pytorch", "onnx_int8"]
    for b in backends:
        subprocess.run([sys.executable, __file__, b], check=True)

    res = {b: json.loads((OUT_DIR / f"worker_{b}.json").read_text(encoding="utf-8")) for b in backends}
    q_fp32 = np.load(OUT_DIR / "q_pytorch.npy")
    q_int8 = np.load(OUT_DIR / "q_onnx_int8.npy")
    j_fp32 = np.load(OUT_DIR / "j_pytorch.npy")
    j_int8 = np.load(OUT_DIR / "j_onnx_int8.npy")

    cos_sim = float(np.sum(q_fp32 * q_int8, axis=1).mean())
    top10_fp32 = np.argsort(-(q_fp32 @ j_fp32.T), axis=1)[:, :10]
    top10_int8 = np.argsort(-(q_int8 @ j_int8.T), axis=1)[:, :10]
    recall_at_10 = float(np.mean([len(set(a) & set(b)) / 10.0 for a, b in zip(top10_fp32, top10_int8)]))

    fp32, int8 = res["pytorch"], res["onnx_int8"]
    summary = {
        "backends": res,
        "comparison": {
            "p95_speedup_x": round(fp32["single_p95_ms"] / int8["single_p95_ms"], 2),
            "p50_speedup_x": round(fp32["single_p50_ms"] / int8["single_p50_ms"], 2),
            "batch_speedup_x": round(int8["batch_docs_per_sec"] / fp32["batch_docs_per_sec"], 2),
            "ram_reduction_pct": round((1 - int8["rss_mb"] / fp32["rss_mb"]) * 100, 1),
            "mean_cosine_similarity": round(cos_sim, 4),
            "top10_recall_vs_fp32": round(recall_at_10, 4),
        },
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


ACTIONS = {1: lambda _: run_ablation(), 2: lambda argv: run_worker(argv[1])}

if __name__ == "__main__":
    ACTIONS[len(sys.argv)](sys.argv)
