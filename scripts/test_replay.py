"""Exercise opt-in PST2 round trips against uninterrupted fixture inference."""
import json
import subprocess

cases = (
    ("gru_quant_bias", "gru_quant_bias_trace.bin", 8, 30),
    ("connectome_mixed", "connectome_ref_trace.bin", 10, 25),
)
for name, trace, episodes, length in cases:
    for mode in ([], ["--packed"], ["--mmap"], ["--rom"]):
        for workspace in ([], ["--compact"]):
            base = ["./pico_cli", "verify", f"fixtures/{name}.pico", f"fixtures/{trace}", "--json", *mode, *workspace]
            original = json.loads(subprocess.check_output(base))
            for interval in (1, 7, 1000):
                report = json.loads(subprocess.check_output([*base, "--resume-every", str(interval)]))
                assert report.pop("checkpoint_replay") == {
                    "interval": interval,
                    "round_trips": episodes * ((length - 1) // interval),
                    "bit_matches": episodes * length,
                }
                assert report == original
            assert "checkpoint_replay" not in original

base = ["./pico_cli", "verify", "fixtures/gru_quant_bias.pico", "fixtures/gru_quant_bias_trace.bin"]
for args in ([], ["0"], ["-1"], ["x"], ["4294967296"], ["1", "--resume-every", "2"]):
    result = subprocess.run([*base, "--resume-every", *args], capture_output=True)
    assert result.returncode == 1 and b"--resume-every" in result.stderr
print("[PASS] PST2 split-run bit parity and option validation")

# Each source/target pair uses separately loaded storage when modes differ.
targets = (([], "fp32"), (["--packed"], "packed"), (["--mmap"], "mmap"), (["--rom"], "rom"))
for name, trace, episodes, length in cases:
    for source, _ in targets:
        for workspace in ([], ["--compact"]):
            base = ["./pico_cli", "verify", f"fixtures/{name}.pico", f"fixtures/{trace}",
                    "--json", *source, *workspace]
            original = json.loads(subprocess.check_output(base))
            for _, mode in targets:
                report = json.loads(subprocess.check_output(
                    [*base, "--resume-every", "7", "--resume-mode", mode]))
                replay = report.pop("checkpoint_replay")
                assert replay["destination_mode"] == mode
                assert replay["round_trips"] == episodes * ((length - 1) // 7)
                assert replay["compared_steps"] == episodes * length
                assert 0 <= replay["bit_matches"] <= replay["compared_steps"]
                assert 0 <= replay["max_logit_err"] <= original["tolerance"]
                assert report == original

for args in (["--resume-mode", "rom"], ["--resume-every", "7", "--resume-mode"],
             ["--resume-mode", "invalid", "--resume-every", "7"],
             ["--resume-mode", "rom", "--resume-mode", "packed", "--resume-every", "7"],
             ["--resume-mode", "rom", "--resume-every", "1000"]):
    result = subprocess.run([*base, *args], capture_output=True)
    assert result.returncode == 1 and b"--resume-mode" in result.stderr
    assert not result.stdout
print("[PASS] PST2 checkpoint migration across all storage pairs")
