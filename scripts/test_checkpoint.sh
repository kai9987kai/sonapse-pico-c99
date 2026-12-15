#!/bin/sh
set -eu

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

for model in fixtures/gru_quant_bias.pico fixtures/connectome_mixed.pico; do
    in_dim=$(./pico_cli info "$model" | sed -n 's/.*in_dim=\([0-9][0-9]*\).*/\1/p')
    test -n "$in_dim"
    awk -v n="$in_dim" 'BEGIN {
        for (s = 0; s < 3; s++) {
            for (i = 0; i < n; i++) printf "%.3f ", 0.01 * ((i + s) % 7 + 1)
            printf "\n"
        }
    }' > "$tmp/inputs"
    sed -n '1p' "$tmp/inputs" > "$tmp/prefix"
    sed -n '2,3p' "$tmp/inputs" > "$tmp/suffix"

    for mode in fp32 packed mmap rom; do
        set --
        if [ "$mode" = packed ]; then set -- --packed; fi
        if [ "$mode" = mmap ]; then set -- --mmap; fi
        if [ "$mode" = rom ]; then set -- --rom; fi
        ./pico_cli run "$model" "$@" < "$tmp/inputs" > "$tmp/full"
        sed -n '2,3p' "$tmp/full" > "$tmp/expected"
        ./pico_cli run "$model" "$@" --save-checkpoint "$tmp/checkpoint" < "$tmp/prefix" > /dev/null
        test "$(dd if="$tmp/checkpoint" bs=1 count=4 2>/dev/null)" = PST2
        ./pico_cli run "$model" "$@" --load-state "$tmp/checkpoint" < "$tmp/suffix" > "$tmp/resumed"
        cmp "$tmp/expected" "$tmp/resumed"

        # Switch workspace layouts at the checkpoint boundary in both directions.
        ./pico_cli run "$model" "$@" --compact --load-state "$tmp/checkpoint" < "$tmp/suffix" > "$tmp/resumed"
        cmp "$tmp/expected" "$tmp/resumed"
        ./pico_cli run "$model" --compact "$@" --save-checkpoint "$tmp/compact" < "$tmp/prefix" > /dev/null
        cmp "$tmp/checkpoint" "$tmp/compact"
        ./pico_cli run "$model" "$@" --load-state "$tmp/compact" < "$tmp/suffix" > "$tmp/resumed"
        cmp "$tmp/expected" "$tmp/resumed"

        ./pico_cli run "$model" "$@" --save-state "$tmp/legacy" < "$tmp/prefix" > /dev/null
        test "$(dd if="$tmp/legacy" bs=1 count=4 2>/dev/null)" = PSTA
        ./pico_cli run "$model" "$@" --load-state "$tmp/legacy" < "$tmp/suffix" > "$tmp/resumed"
        cmp "$tmp/expected" "$tmp/resumed"

        cp "$tmp/checkpoint" "$tmp/original"
        if printf 'bad-input\n' | ./pico_cli run "$model" "$@" --save-checkpoint "$tmp/checkpoint" > /dev/null 2> "$tmp/error"; then
            printf '%s\n' 'Malformed input should prevent checkpoint replacement' >&2
            exit 1
        fi
        cmp "$tmp/original" "$tmp/checkpoint"
        printf '\000' >> "$tmp/checkpoint"
        if ./pico_cli run "$model" "$@" --load-state "$tmp/checkpoint" < "$tmp/suffix" > "$tmp/resumed" 2> "$tmp/error"; then
            printf '%s\n' 'Trailing bytes should invalidate the checkpoint' >&2
            exit 1
        fi
        test ! -s "$tmp/resumed"
        grep -Fq 'invalid checkpoint format' "$tmp/error"
    done
done

mkdir "$tmp/destination"
if ./pico_cli run "$model" --save-checkpoint "$tmp/destination" < "$tmp/prefix" > /dev/null 2> "$tmp/error"; then
    printf '%s\n' 'A checkpoint should not replace a directory' >&2
    exit 1
fi
test -d "$tmp/destination"
test -z "$(find "$tmp" -name '*.tmp.*' -print)"
printf '%s\n' '[PASS] CLI checkpoint resume, legacy compatibility, and failed-write cleanup'
