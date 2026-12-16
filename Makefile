CC      ?= gcc
PYTHON  ?= python3
# Set PORTABLE=1 to build without -march=native
ifeq ($(PORTABLE),1)
ARCH_FLAGS :=
else
ARCH_FLAGS := -march=native
endif

# Enable SIMD FP reductions while preserving IEEE-754 Inf/NaN semantics
SIMD_MATH := -fassociative-math -fno-signed-zeros -fno-trapping-math
CFLAGS    ?= -std=c99 -O3 $(ARCH_FLAGS) $(SIMD_MATH) -Wall -Wextra -Werror -Wpedantic
LDFLAGS   ?= -lm

ifneq ($(filter shared test-shared,$(MAKECMDGOALS)),)
COMPILER_TARGET := $(shell $(CC) -dumpmachine)
endif
ifneq ($(or $(findstring mingw,$(COMPILER_TARGET)),$(findstring windows,$(COMPILER_TARGET))),)
SHARED_LIB := pico.dll
SHARED_FLAGS := -shared -Wl,--export-all-symbols
else ifneq ($(or $(findstring darwin,$(COMPILER_TARGET)),$(findstring macos,$(COMPILER_TARGET))),)
SHARED_LIB := libpico.dylib
SHARED_FLAGS := -fPIC -dynamiclib
else
SHARED_LIB := libpico.so
SHARED_FLAGS := -fPIC -shared
endif

.PHONY: all clean size test lib shared test-shared test-embedded sanitize

all: pico_cli

pico_runtime.o: src/pico_runtime.c src/pico_runtime.h
	$(CC) $(CFLAGS) -c src/pico_runtime.c -o pico_runtime.o

pico_cli.o: src/pico_cli.c src/pico_runtime.h
	$(CC) $(CFLAGS) -c src/pico_cli.c -o pico_cli.o

pico_cli: pico_runtime.o pico_cli.o
	$(CC) pico_runtime.o pico_cli.o -o pico_cli $(LDFLAGS)

lib: libpico.a

libpico.a: pico_runtime.o
	$(AR) rcs libpico.a pico_runtime.o

shared: $(SHARED_LIB)

$(SHARED_LIB): src/pico_runtime.c src/pico_runtime.h
	$(CC) $(CFLAGS) $(SHARED_FLAGS) -o $@ $< $(LDFLAGS)

test-shared: shared
	$(PYTHON) scripts/test_shared.py "$(SHARED_LIB)"

size: pico_cli
	cp pico_cli pico_cli_stripped
	strip pico_cli_stripped
	ls -lh pico_cli pico_cli_stripped
	size pico_runtime.o pico_cli_stripped

test-embedded: pico_cli
	CC="$(CC)" CFLAGS="$(CFLAGS)" LDFLAGS="$(LDFLAGS)" sh scripts/test_embedded.sh

test: pico_cli test-embedded
	./pico_cli selftest fixtures/connectome_mixed.pico
	./pico_cli verify fixtures/connectome_mixed.pico fixtures/connectome_ref_trace.bin
	./pico_cli verify fixtures/connectome_mixed.pico fixtures/connectome_ref_trace.bin --packed
	./pico_cli verify fixtures/connectome_mixed.pico fixtures/connectome_ref_trace.bin --mmap
	./pico_cli verify fixtures/connectome_mixed.pico fixtures/connectome_ref_trace.bin --rom
	./pico_cli selftest fixtures/gru_quant_bias.pico
	./pico_cli verify fixtures/gru_quant_bias.pico fixtures/gru_quant_bias_trace.bin
	./pico_cli verify fixtures/gru_quant_bias.pico fixtures/gru_quant_bias_trace.bin --packed
	./pico_cli verify fixtures/gru_quant_bias.pico fixtures/gru_quant_bias_trace.bin --mmap
	./pico_cli verify fixtures/gru_quant_bias.pico fixtures/gru_quant_bias_trace.bin --rom
	sh scripts/test_verify.sh
	python3 scripts/test_replay.py
	sh scripts/test_checkpoint.sh
	sh scripts/test_plan.sh

# Rebuild everything under AddressSanitizer + UndefinedBehaviorSanitizer and run the tests
sanitize:
	$(MAKE) clean
	@$(MAKE) test CFLAGS="-std=c99 -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all -Wall -Wextra -Werror -Wpedantic" LDFLAGS="-lm -fsanitize=address,undefined"; rc=$$?; $(MAKE) clean; exit $$rc

clean:
	rm -f pico_runtime.o pico_cli.o pico_cli pico_cli_stripped libpico.a
	rm -f libpico.so libpico.dylib pico.dll
