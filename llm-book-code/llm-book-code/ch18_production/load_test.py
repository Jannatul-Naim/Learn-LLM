"""Chapter 18.4 — Load-test the API: latency percentiles and throughput under concurrency.

    uvicorn ch18_production.app:app --port 8080          (in another terminal)
    python ch18_production/load_test.py --concurrency 1 4 16 --requests 64
"""
import argparse
import asyncio
import json
import random
import time
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:8080/v1/ask")
ap.add_argument("--key", default="dev-key")
ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16])
ap.add_argument("--requests", type=int, default=64)
args = ap.parse_args()
questions = [json.loads(l)["question"] for l in open(ROOT / "data" / "novamart_rag_eval.jsonl") if l.strip()]


async def run(conc):
    sem, lat, errors = asyncio.Semaphore(conc), [], 0
    async with httpx.AsyncClient(timeout=300) as client:
        async def one(i):
            nonlocal errors
            async with sem:
                q = random.choice(questions) + f" (#{i})"            # suffix defeats the cache
                t = time.perf_counter()
                r = await client.post(args.url, json={"question": q}, headers={"X-API-Key": args.key})
                lat.append(time.perf_counter() - t)
                errors += r.status_code != 200
        t0 = time.perf_counter()
        await asyncio.gather(*(one(i) for i in range(args.requests)))
        wall = time.perf_counter() - t0
    lat = np.array(lat) * 1000
    print(f"concurrency {conc:3d}: p50 {np.percentile(lat, 50):8.1f} ms  p95 {np.percentile(lat, 95):8.1f} ms  "
          f"throughput {args.requests / wall:6.1f} req/s  errors {errors}")

for c in args.concurrency:
    asyncio.run(run(c))
