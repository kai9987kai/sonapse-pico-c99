#!/bin/sh
set -eu

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

plan() {
    expected=$1
    shift
    status=0
    ./pico_cli plan "$@" > "$tmp/report" 2> "$tmp/error" || status=$?
    if [ "$status" -ne "$expected" ]; then
        printf 'Unexpected plan exit %s for %s\n' "$status" "$*" >&2
        cat "$tmp/error" "$tmp/report" >&2
        exit 1
    fi
    if [ "$status" -eq 1 ]; then
        test ! -s "$tmp/report"
        test -s "$tmp/error"
    fi
}

number() {
    sed -n 's/.*"'"$1"'":\([0-9][0-9]*\).*/\1/p' "$tmp/report"
}

for model in fixtures/gru_quant_bias.pico fixtures/connectome_mixed.pico; do
    plan 0 "$model" --json
    grep -q '"budget_bytes":null' "$tmp/report"
    grep -q '"fit":"unconstrained"' "$tmp/report"
    test "$(number model_bytes)" -eq "$(wc -c < "$model")"
    test "$(number sessions)" -eq 1
    test "$(number workers)" -eq 1
    standard=$(number standard_bytes)
    compact=$(number compact_bytes)
    test "$compact" -lt "$standard"

    # Test exact thresholds without assuming a particular ABI's struct sizes.
    plan 0 "$model" --budget "$standard"
    grep -q '^fit: *both$' "$tmp/report"
    grep -q "^standard_ram: *$standard bytes$" "$tmp/report"
    grep -q "^compact_ram: *$compact bytes$" "$tmp/report"
    plan 0 "$model" --json --budget "$compact"
    grep -q '"fit":"compact"' "$tmp/report"
    test "$(number budget_bytes)" -eq "$compact"
    plan 2 "$model" --budget "$((compact - 1))" --json
    grep -q '"fit":"neither"' "$tmp/report"

    # Four extra sessions and two extra workers share the model storage.
    plan 0 "$model" --sessions 5 --workers 3 --json
    state=$(number state_floats)
    scratch=$(number scratch_floats)
    small=$(number compact_scratch_floats)
    test "$(number standard_bytes)" -eq "$((standard + 4 * (4 * state + 2 * scratch)))"
    test "$(number compact_bytes)" -eq "$((compact + 4 * (4 * state + 2 * small)))"

    # Each fixture's only single-row tensors are biases. Sharing one model
    # saves the vector storage once, independent of worker and session counts.
    saved=$((4 * $(number vector_floats)))
    test "$saved" -gt 0
    rom_standard=$(($(number standard_bytes) - saved))
    rom_compact=$(($(number compact_bytes) - saved))
    plan 0 "$model" --sessions 5 --rom --workers 3 --json --budget "$rom_compact"
    grep -q '"mode":"rom"' "$tmp/report"
    grep -q '"fit":"compact"' "$tmp/report"
    test "$(number vector_floats)" -eq 0
    test "$(number standard_bytes)" -eq "$rom_standard"
    test "$(number compact_bytes)" -eq "$rom_compact"
    plan 0 "$model" --capacity --rom --sessions 5 --workers 3 --budget "$rom_compact" --json
    grep -Fq '"compact_capacity":{"max_sessions":5,"max_workers":3,"spare_bytes":0,"shortfall_bytes":0}' "$tmp/report"
    plan 2 "$model" --rom --sessions 5 --workers 3 --budget "$((rom_compact - 1))" --capacity --json
    grep -Fq '"compact_capacity":{"max_sessions":4,"max_workers":2,"spare_bytes":0,"shortfall_bytes":1}' "$tmp/report"
    plan 0 "$model" --capacity --budget "$((standard + 1))"
    grep -q '^standard: 1 byte spare, max sessions at fixed worker count = 1, max workers at fixed session count = 1$' "$tmp/report"
    plan 2 "$model" --capacity --budget 0 --json
    grep -Fq '"standard_capacity":{"max_sessions":0,"max_workers":0,"spare_bytes":0,' "$tmp/report"
    # Capacity must scale checkpoints with sessions and I/O with workers.
    for mode in '' --rom; do
        plan 0 "$model" $mode --sessions 5 --workers 3 --json
        io=$((8 * 4 * ($(number input_floats) + $(number output_floats) + 1)))
        checkpoint=$(number checkpoint_bytes)
        extra=$((1024 + 3 * io + 5 * checkpoint))
        limit=$(($(number compact_bytes) + extra))
        set -- "$model" $mode --sessions 5 --workers 3 --reserve 1024 --io-steps 8 --checkpoint-per-session
        plan 0 "$@" --capacity --budget "$limit" --json
        test "$(number extra_bytes)" -eq "$extra"
        test "$(number compact_bytes)" -eq "$limit"
        grep -Fq '"compact_capacity":{"max_sessions":5,"max_workers":3,"spare_bytes":0,"shortfall_bytes":0}' "$tmp/report"
        plan 0 "$@" --capacity --budget "$((limit + checkpoint + 4 * state))" --json
        grep -Fq '"compact_capacity":{"max_sessions":6,' "$tmp/report"
        plan 2 "$@" --budget "$((limit - 1))"
        grep -q "^extra_ram: *$extra bytes" "$tmp/report"
    done
    plan 1 "$model" --reserve 18446744073709551615
    plan 1 "$model" --io-steps 18446744073709551615
    plan 1 "$model" --io-steps -1
    plan 1 "$model" --reserve
    plan 1 "$model" --capacity
    plan 2 "$model" --rom --budget "$((compact - saved - 1))"
    grep -q '^mode: *rom ' "$tmp/report"
    grep -q '^fit: *neither$' "$tmp/report"
done

plan 2 "$model" --budget 0
plan 1 "$model" --workers 0
plan 1 "$model" --sessions 0
plan 1 "$model" --workers 18446744073709551615
plan 1 "$model" --sessions
plan 1 "$model" --unknown
for invalid in '' '-1' '+1' ' 1' '1 ' '1.0' '1e2' '10B' '18446744073709551616'; do
    plan 1 "$model" --budget "$invalid"
done
plan 1 "$tmp/missing.pico"
cp "$model" "$tmp/bad.pico"
printf '\000' >> "$tmp/bad.pico"
plan 1 "$tmp/bad.pico" --json
grep -q 'checksum mismatch' "$tmp/error"
plan 1 "$tmp/bad.pico" --rom --json
grep -q 'checksum mismatch' "$tmp/error"
printf '%s\n' '[PASS] Static memory plans, budget boundaries and invalid arguments'
