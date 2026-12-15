"""Validate benchmark reports without assuming a particular CPU speed."""
import json
import math
from pathlib import Path
import statistics
import subprocess


def bench(model, *args):
    return subprocess.check_output(["./pico_cli", "bench", model, *args], text=True)


for model in (Path("fixtures/gru_quant_bias.pico"), Path("fixtures/connectome_mixed.pico")):
    for mode, flags in (("fp32", []), ("packed", ["--packed"]),
                        ("mmap_stream", ["--mmap"]), ("rom", ["--rom"])):
        for compact in (False, True):
            opts = flags + (["--compact"] if compact else []) + ["--iters", "50"]
            default = bench(model, *opts)
            assert "samples:" not in default
            for count in (1, 4, 21):
                report = json.loads(bench(model, *opts, "--samples", str(count), "--json"))
                assert report["mode"] == mode
                assert report["workspace"] == ("compact" if compact else "standard")
                assert report["model_sha256"] == model.read_bytes()[-32:].hex()
                assert report["warmup"] == 200 and report["iters"] == 50
                assert report["sink_checksum"] == int(default.split("sink_checksum:")[1])
                times = report["sorted_sample_us"]
                assert len(times) == report["samples"] == count
                assert times == sorted(times) and 0 < times[0] <= times[-1] < math.inf
                assert report["median_us"] == statistics.median(times)
                assert report["p95_us"] == times[math.ceil(count * 0.95) - 1]
                assert math.isclose(report["steps_per_sec"] * report["median_us"], 1e6)
print("[PASS] Benchmark JSON, sample statistics and action checksums")
