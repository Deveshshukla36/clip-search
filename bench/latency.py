"""Concurrent /search latency, cold then cached, plus the batch endpoint.

    python -m bench.latency --url http://localhost:8002 --n 100
"""
import argparse
import asyncio
import time

import httpx

WORDS = ["dog", "child", "man", "woman", "bike", "beach", "snow", "street", "ball", "boat", "horse", "guitar",
         "market", "mountain", "red", "running", "jumping", "sitting", "night", "rain"]


def pct(xs, p):
    xs = sorted(xs); return xs[min(len(xs) - 1, int(p * len(xs)))]


async def burst(url, qs):
    async with httpx.AsyncClient(base_url=url, timeout=60, limits=httpx.Limits(max_connections=len(qs))) as c:
        async def one(q):
            t = time.perf_counter()
            r = (await c.get("/search", params={"q": q, "k": 5})).json()
            return (time.perf_counter() - t) * 1000, r["ms"], r["cached"]
        return await asyncio.gather(*(one(q) for q in qs))


async def main(url, n):
    qs = [f"a {WORDS[i % 20]} and a {WORDS[(i * 7 + 3) % 20]}" for i in range(n)]  # n distinct queries
    for label in ("cold", "cached"):
        res = await burst(url, qs)
        cl, sv = [r[0] for r in res], [r[1] for r in res]
        print(f"{label:6s} n={n} client p50={pct(cl, .5):5.0f}ms p95={pct(cl, .95):5.0f}ms | "
              f"server p50={pct(sv, .5):6.1f}ms p95={pct(sv, .95):6.1f}ms | cached={sum(r[2] for r in res)}")
    async with httpx.AsyncClient(base_url=url, timeout=60) as c:
        t = time.perf_counter()
        r = (await c.post("/search/batch", json={"queries": qs, "k": 5})).json()
        print(f"batch  {n} queries in one request: {(time.perf_counter() - t) * 1000:.0f}ms client, {r['ms']}ms server")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8002")  # not "localhost": on Windows it tries ::1 first, +210 ms per connection
    ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    asyncio.run(main(a.url, a.n))
