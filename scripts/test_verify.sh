#!/bin/sh
set -eu

model=fixtures/gru_quant_bias.pico
trace=fixtures/gru_quant_bias_trace.bin
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

expect_failure() {
    expected_status=$1
    diagnostic=$2
    shift 2
    status=0
    ./pico_cli verify "$model" "$@" > "$tmp/out" 2> "$tmp/err" || status=$?
    if [ "$status" -ne "$expected_status" ] ||
       ! grep -Fq -- "$diagnostic" "$tmp/err" ||
       grep -q 'status: *PASS' "$tmp/out"; then
        printf 'Unexpected verifier result (exit %s) for %s\n' "$status" "$*" >&2
        cat "$tmp/err" "$tmp/out" >&2
        exit 1
    fi
}

# PTRC has a 16-byte file header and a 12-byte episode header.
# The bundled GRU trace has seven inputs and four logits per step.
printf 'PTRC\000\000\000\000\007\000\000\000\004\000\000\000' > "$tmp/empty.bin"
dd if="$trace" of="$tmp/truncated.bin" bs=1 count=28 2>/dev/null
cp "$trace" "$tmp/trailing.bin"
printf '\000' >> "$tmp/trailing.bin"
cp "$trace" "$tmp/nonfinite-input.bin"
printf '\000\000\200\177' | dd of="$tmp/nonfinite-input.bin" bs=1 seek=28 conv=notrunc 2>/dev/null
cp "$trace" "$tmp/nonfinite-logit.bin"
printf '\000\000\300\177' | dd of="$tmp/nonfinite-logit.bin" bs=1 seek=56 conv=notrunc 2>/dev/null
cp "$trace" "$tmp/bad-action.bin"
printf '\004\000\000\000' | dd of="$tmp/bad-action.bin" bs=1 seek=72 conv=notrunc 2>/dev/null
cp "$trace" "$tmp/mismatch.bin"
printf '\000\000\200\104' | dd of="$tmp/mismatch.bin" bs=1 seek=56 conv=notrunc 2>/dev/null

expect_failure 1 'trace contains no steps' "$tmp/empty.bin"
expect_failure 1 'could not read trace episode 1 step 1' "$tmp/truncated.bin"
expect_failure 1 'trailing data' "$tmp/trailing.bin"
expect_failure 1 'non-finite observation 0' "$tmp/nonfinite-input.bin"
expect_failure 1 'non-finite reference logit 0' "$tmp/nonfinite-logit.bin" --packed
expect_failure 1 'reference action 4 out of range' "$tmp/bad-action.bin"
expect_failure 2 'mismatch at episode 1 step 1: logit 0' "$tmp/mismatch.bin"
grep -q 'status: *FAIL' "$tmp/out"

expect_failure 1 '--tol requires' "$trace" --tol
for tolerance in nan inf -1 1e-5junk ''; do
    expect_failure 1 '--tol requires' "$trace" --tol "$tolerance"
done
./pico_cli verify "$model" "$trace" --tol ' 1e-5 ' > "$tmp/out"
grep -q 'status: *PASS' "$tmp/out"
printf '%s\n' '[PASS] Verifier rejects invalid traces and reports numerical mismatches'

for family in gru connectome; do
    if [ "$family" = gru ]; then
        model=fixtures/gru_quant_bias.pico
        trace=fixtures/gru_quant_bias_trace.bin
        bytes=72
    else
        model=fixtures/connectome_mixed.pico
        trace=fixtures/connectome_ref_trace.bin
        bytes=360
    fi
    ./pico_cli info "$model" --compact > "$tmp/info"
    ./pico_cli bench "$model" --compact --iters 2 > "$tmp/bench"
    for report in "$tmp/info" "$tmp/bench"; do
        grep -q "^state_ram: *$bytes " "$report"
    done
    for flag in '' --packed --mmap --rom; do
        ./pico_cli verify "$model" "$trace" $flag > "$tmp/standard"
        ./pico_cli verify "$model" "$trace" $flag --compact > "$tmp/compact"
        grep -q '^workspace: *compact$' "$tmp/compact"
        sed '/^workspace:/d' "$tmp/compact" > "$tmp/metrics"
        cmp "$tmp/standard" "$tmp/metrics"
    done
done
printf '%s\n' '[PASS] Compact storage and identical trace metrics in all weight modes'

# Multiple errors in one step count once. The largest is in the second step.
model=fixtures/gru_quant_bias.pico
trace=fixtures/gru_quant_bias_trace.bin
./pico_cli verify "$model" "$trace" --rom --compact --json > "$tmp/out"
grep -Fq '"mode":"rom","workspace":"compact"' "$tmp/out"
grep -Fq '"steps":240,"action_matches":240,"failed_steps":0,"failed_logits":0' "$tmp/out"
grep -Fq '"status":"PASS"' "$tmp/out"
cp "$tmp/mismatch.bin" "$tmp/multiple.bin"
printf '\000\000\200\104' | dd of="$tmp/multiple.bin" bs=1 seek=60 conv=notrunc 2>/dev/null
printf '\000\000\200\105' | dd of="$tmp/multiple.bin" bs=1 seek=112 conv=notrunc 2>/dev/null
expect_failure 2 'mismatch at episode 1 step 1' "$tmp/multiple.bin" --json
grep -Fq '"failed_steps":2,"failed_logits":3' "$tmp/out"
grep -Fq '"worst_logit":{"episode":1,"step":2,"index":2},"status":"FAIL"' "$tmp/out"
expect_failure 1 'trailing data' "$tmp/trailing.bin" --json
test ! -s "$tmp/out"
printf '%s\n' '[PASS] JSON trace summaries, error counts and worst logit location'

./pico_cli bench "$model" --samples 3 --warmup 0 --iters 10 > "$tmp/bench"
grep -q '^warmup: *0 steps' "$tmp/bench"
grep -q '^samples: *3 ' "$tmp/bench"
grep -q '^sample_us: .*p95' "$tmp/bench"
for args in '--samples 0' '--samples 10001' '--warmup -1' '--warmup 1.5' '--iters 999999999999999999999' '--samples' '--warmup' '--iters'; do
    # Split each option and its optional argument into separate words.
    if ./pico_cli bench "$model" --json $args > "$tmp/out" 2> "$tmp/err"; then exit 1; fi
    test ! -s "$tmp/out"
    grep -q 'error:' "$tmp/err"
done
printf '%s\n' '[PASS] Repeated benchmarks and count validation'
