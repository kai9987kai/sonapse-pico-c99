#!/usr/bin/env python3
"""Generate PTRC reference traces from upstream kai9987kai/SONAPSE-PICO.

Usage:
  python3 scripts/gen_traces.py /path/to/SONAPSE-PICO [n_episodes]
"""
import os, sys, struct, time, resource, json
import numpy as np


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 scripts/gen_traces.py /path/to/SONAPSE-PICO [n_episodes]", file=sys.stderr)
        sys.exit(1)

    repo = os.path.abspath(sys.argv[1])
    n_eps = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    sys.path.insert(0, os.path.join(repo, "src"))

    from sonapse_pico.runtime import PicoAgent
    from sonapse_pico.env import GridWorld, TEST0, obs_dim

    model_path = os.path.join(repo, "exports", "pico-1", "model.pico")
    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "fixtures", "pico1_ref_trace.bin")

    t0 = time.perf_counter()
    ag = PicoAgent(model_path)
    load_ms = (time.perf_counter() - t0) * 1000.0

    ag.reset(1)
    x = np.array([[0.01 * ((i % 7) + 1) for i in range(obs_dim())]], np.float32)
    for _ in range(200):
        ag.step(x)
    t0 = time.perf_counter()
    n_bench = 5000
    for _ in range(n_bench):
        ag.step(x)
    step_us = (time.perf_counter() - t0) * 1e6 / n_bench
    peak_rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    in_dim = obs_dim()
    out_dim = 4
    total_steps = 0
    successes = 0
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<4sIII", b"PTRC", n_eps, in_dim, out_dim))
        for i in range(n_eps):
            seed = TEST0 + i
            env = GridWorld(seed)
            ag.reset(1)
            steps = []
            while not env.done:
                obs = np.asarray(env.obs(), dtype=np.float32)
                act = int(ag.step(obs)[0])
                logits = np.asarray(ag.logits[0], dtype=np.float32)
                steps.append((obs, logits, act))
                env.step(act)
            if env.success:
                successes += 1
            total_steps += len(steps)
            f.write(struct.pack("<III", seed, len(steps), 1 if env.success else 0))
            for obs, logits, act in steps:
                f.write(obs.astype("<f4").tobytes())
                f.write(logits.astype("<f4").tobytes())
                f.write(struct.pack("<I", act))

    print(json.dumps({
        "model_path": model_path,
        "trace_path": out_path,
        "python_load_ms": round(load_ms, 3),
        "python_step_us_b1": round(step_us, 3),
        "python_peak_rss_kb": peak_rss_kb,
        "trace_episodes": n_eps,
        "trace_steps": total_steps,
        "trace_success_rate": round(successes / n_eps, 4),
    }, indent=2))


if __name__ == "__main__":
    main()
