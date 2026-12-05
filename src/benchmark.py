"""Speed measurements for the SUBMISSION.md. Run:  python -m src.benchmark"""
import platform
import time

import numpy as np

from src.data_gen import generate_bonds
from src.valuate import Valuator

if __name__ == "__main__":
    bonds = generate_bonds(n=5000, seed=42)
    t = time.perf_counter()
    v = Valuator(alpha=0.1).fit(bonds)
    fit_s = time.perf_counter() - t

    batch = generate_bonds(n=5000, seed=99).drop(columns=["spread_bps"])
    v.value(batch.head(100))  # warm-up
    t = time.perf_counter()
    for _ in range(5):
        v.value(batch)
    batch_s = (time.perf_counter() - t) / 5

    lat = []
    for i in range(200):
        row = batch.iloc[[i]].reset_index(drop=True)
        t = time.perf_counter()
        v.value(row)
        lat.append((time.perf_counter() - t) * 1000)

    print(f"Machine: {platform.platform()} | Python {platform.python_version()}")
    print(f"Training + calibration (5,000 bonds):  {fit_s:.2f} s")
    print(f"Batch valuation (5,000 bonds):         {batch_s:.2f} s  ->  {5000 / batch_s:,.0f} bonds/s")
    print(f"Single-bond latency:  p50 {np.percentile(lat, 50):.1f} ms | p95 {np.percentile(lat, 95):.1f} ms | p99 {np.percentile(lat, 99):.1f} ms")