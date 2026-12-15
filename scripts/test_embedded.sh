#!/bin/sh
set -eu
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# Instrument the runtime only, so test I/O and the reference model can still
# use libc. Let the shell split CC and flags just as in the Makefile.
$CC $CFLAGS -Dmalloc=test_malloc -Dcalloc=test_calloc -Drealloc=test_realloc \
    -Dfree=test_free -c src/pico_runtime.c -o "$tmp/runtime.o"
$CC $CFLAGS scripts/test_static.c "$tmp/runtime.o" -o "$tmp/test_static" $LDFLAGS
"$tmp/test_static"

for model in fixtures/gru_quant_bias.pico fixtures/connectome_mixed.pico; do
    for mode in '' --rom; do
        ./pico_cli embed "$model" $mode > "$tmp/model.h"
        ./pico_cli embed "$model" --sizes-only $mode > "$tmp/sizes.h"
        grep '^#define PICO_EMBED_' "$tmp/sizes.h" > "$tmp/sizes"
        grep '^#define PICO_EMBED_' "$tmp/model.h" > "$tmp/actual"
        cmp "$tmp/sizes" "$tmp/actual"
        if grep -q pico_embedded_data "$tmp/sizes.h"; then exit 1; fi
        if [ "$mode" = --rom ]; then
            ./pico_cli embed "$model" --rom --sizes-only > "$tmp/reversed.h"
            cmp "$tmp/sizes.h" "$tmp/reversed.h"
            grep -q '^#define PICO_EMBED_ROM 1$' "$tmp/sizes"
            grep -q '^#define PICO_EMBED_VECTOR_FLOATS 0u$' "$tmp/sizes"
        elif grep -q PICO_EMBED_ROM "$tmp/sizes"; then
            exit 1
        fi
        awk '/^#define PICO_EMBED_IN_DIM / {for (i=0; i<$3+0; i++) print 0}' "$tmp/sizes" > "$tmp/obs"
        ./pico_cli run "$model" --mmap < "$tmp/obs" > "$tmp/reference"
        for flag in '' -DPICO_USE_COMPACT; do
            $CC $CFLAGS $flag -Isrc -I"$tmp" examples/embedded.c pico_runtime.o -o "$tmp/embedded" $LDFLAGS
            "$tmp/embedded" > "$tmp/output"
            cmp "$tmp/reference" "$tmp/output"
        done
    done
    ./pico_cli run "$model" --rom --compact < "$tmp/obs" > "$tmp/output"
    cmp "$tmp/reference" "$tmp/output"
    ./pico_cli info "$model" --rom > "$tmp/info"
    ./pico_cli bench "$model" --compact --rom --iters 2 > "$tmp/bench"
    grep -q '^mode: *rom ' "$tmp/info"
    grep -q '^mode: *rom$' "$tmp/bench"
done

# A damaged model must never produce a usable header.
cp "$model" "$tmp/bad.pico"
printf '\000' >> "$tmp/bad.pico"
for mode in '' --rom; do
    if ./pico_cli embed "$tmp/bad.pico" $mode > "$tmp/model.h" 2> "$tmp/error"; then exit 1; fi
    test ! -s "$tmp/model.h"
    grep -q 'checksum mismatch' "$tmp/error"
done
printf '%s\n' '[PASS] Generated C99 headers compile and match streaming inference'
