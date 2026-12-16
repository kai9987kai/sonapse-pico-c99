# sonapse-pico-c99

Zero-dependency pure ISO C99 inference runtime and bit-parity verifier for the **`.pico` v1** compact neural model format created by **Kai Piper (`kai9987kai`)** in [`SONAPSE-PICO`](https://github.com/kai9987kai/SONAPSE-PICO).

## Motivation

In `SONAPSE-PICO`, the released `exports/pico-1/model.pico` INT4-QAT `GRU-256` artifact is only **129,896 bytes (126.85 KB)** on disk, yet running it via `runtime.py` requires Python + NumPy (~31 MB OS Peak RSS and ~943 KB dequantized FP32 weight RAM).

`sonapse-pico-c99` replaces the Python + NumPy runtime with a self-contained C99 library (`src/pico_runtime.h` + `src/pico_runtime.c`, linking only `libc` and `libm`) that:

- Verifies every `.pico` v1 file's trailing **SHA-256** checksum using a built-in FIPS 180-4 implementation.
- Parses the `.pico` v1 UTF-8 JSON header strictly with bounds checks (no external JSON library).
- Decodes IEEE-754 `f16` scales/weights portably in pure C99.
- Supports all four `.pico` v1 tensor dtypes (**`i4`**, **`i8`**, **`f16`**, **`f32`**) — including odd-width row-major flattened INT4 packing (`w_ih [768, 55]`) — and both model families (**`gru`** and **`connectome`**).
- Provides four memory modes.
  - **`PICO_MODE_FP32`**: dequantizes weights to FP32 at load (mirrors `runtime.py`, fastest batch=1 throughput).
  - **`PICO_MODE_PACKED`**: keeps `i4`/`i8`/`f16` weights packed in RAM and dequantizes on the fly during matvec (**7.3× lower weight RAM**: `129.16 KB` vs `943.02 KB`), with **zero heap allocations inside `pico_agent_step()`**.
  - **`PICO_MODE_MMAP_STREAM`** reads matrices directly from a mapped file or immutable buffer. [Embedded applications](#heap-free-embedded-inference-180) can supply all storage for loading, inference and checkpoints.
  - [**`PICO_MODE_ROM`**](#streaming-biases-from-rom) also streams biases from the model, saving 6,160 bytes per PICO-1 model.
- [Compact inference](#compact-inference-190) reduces per-worker scratch in all four modes. On PICO-1 it saves 4,944 bytes per worker.
- [Static memory planning](#planning-static-memory) checks whether a model and its sessions and workers fit a RAM budget before you allocate storage.

## Measured Verification & Benchmarks

All measurements below were collected on the same Linux x86_64 host (4 vCPU, GCC, AVX2/FMA) against the unmodified upstream artifact:

- **Upstream repository:** `https://github.com/kai9987kai/SONAPSE-PICO` at commit `fce93a2`
- **Model file:** `exports/pico-1/model.pico` (`129,896 bytes`)
- **Whole-file SHA-256:** `96d2bff1aaeb945320215af62a3177dcd7e0a8044672be3bb8895ea24dfc12a5`
- **Internal `.pico` body SHA-256 (trailing 32 bytes):** `4d6e9c82f083715b424e90e15f96502ac52a363c0bce031ef705c74c06143416`

### 1. Parity Verification vs. Upstream `runtime.py`

| Model & Trace | Runtime Mode | Episodes / Steps | Action Parity | Max `\|Δlogit\|` | Mean `\|Δlogit\|` | Status |
|---|---|---:|---:|---:|---:|---|
| Upstream `pico-1/model.pico` (`GRU-256`, `TEST0..+49`) | C99 `FP32` | 50 / 1,952 | **1,952 / 1,952 (100.00%)** | `3.815e-06` | `3.537e-07` | **PASS** (`< 1e-5`) |
| Upstream `pico-1/model.pico` (`GRU-256`, `TEST0..+49`) | C99 `PACKED` (`--packed`) | 50 / 1,952 | **1,952 / 1,952 (100.00%)** | `3.815e-06` | `4.148e-07` | **PASS** (`< 1e-5`) |
| `fixtures/connectome_mixed.pico` (`i4`+`i8`+`f16`+`f32`, odd dims) | C99 `FP32` | 10 / 250 | **250 / 250 (100.00%)** | `4.768e-07` | `7.748e-08` | **PASS** (`< 1e-5`) |
| `fixtures/connectome_mixed.pico` (`i4`+`i8`+`f16`+`f32`, odd dims) | C99 `PACKED` (`--packed`) | 10 / 250 | **250 / 250 (100.00%)** | `4.768e-07` | `8.643e-08` | **PASS** (`< 1e-5`) |
| `fixtures/gru_quant_bias.pico` (`f16`/`i8`/`i4` 1D biases, odd `in_dim=7`) | C99 `FP32` | 8 / 240 | **240 / 240 (100.00%)** | `3.576e-07` | `5.423e-08` | **PASS** (`< 1e-5`) |
| `fixtures/gru_quant_bias.pico` (`f16`/`i8`/`i4` 1D biases, odd `in_dim=7`) | C99 `PACKED` (`--packed`) | 8 / 240 | **240 / 240 (100.00%)** | `3.576e-07` | `6.082e-08` | **PASS** (`< 1e-5`) |
| `ascent_core28_5k.pico` (`SONAPSE-PICO-ASCENT`, `f16` biases, `TEST0`) | C99 `FP32` | 50 / 2,287 | **2,287 / 2,287 (100.00%)** | `2.384e-06` | `2.898e-07` | **PASS** (`< 1e-5`) |
| `ascent_core28_5k.pico` (`SONAPSE-PICO-ASCENT`, `f16` biases, `TEST0`) | C99 `PACKED` (`--packed`) | 50 / 2,287 | **2,287 / 2,287 (100.00%)** | `2.861e-06` | `3.825e-07` | **PASS** (`< 1e-5`) |

*(Note: peak `|logit|` across the 50 `TEST0` episodes is `30.36`, where 1 float32 ULP is `1.91e-6`, so `3.815e-6` is 2 ULPs.)*

### 2. Footprint, Latency & Memory vs. Python + NumPy (`exports/pico-1/model.pico`, batch=1)

| Runtime | Binary / Code Size | Load Time | Step Latency (b=1) | Weight RAM | State + Scratch RAM | Process Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| Python + NumPy (`runtime.py`, 1-thread) | Python + NumPy | `12.46 ms` | `246.58 µs` (4,056 /s) | `~943.0 KB` | `~7.0 KB` | `31,332 KB` (`30.6 MB`) |
| **C99 `FP32`** (`-O3 -march=native`) | `27.1 KB` obj / `51 KB` stripped CLI | **`5.26 ms`** | **`159.02 µs`** (6,289 /s) | `943.02 KB` | `7.02 KB` | **`3,004 KB`** (`2.93 MB`, **10.4×** less) |
| **C99 `PACKED` (`--packed`)** | `27.1 KB` obj / `51 KB` stripped CLI | **`3.60 ms`** | `266.20 µs` (3,757 /s) | **`129.16 KB`** (**7.3×** less) | `7.02 KB` | **`2,232 KB`** (`2.18 MB`, **14.0×** less) |

### 3. Self-Tests (`pico_cli selftest`)

- NIST SHA-256 vector (`"abc"`) — **PASS**
- IEEE-754 `f16 -> f32` edge cases (`0`, `1`, `-2`, `65504`, min subnormal, `inf`, `nan`) — **PASS**
- 1-bit payload corruption rejected (`PICO_ERR_CHECKSUM`) — **PASS**
- Bad magic & truncated file rejected (`PICO_ERR_FORMAT`) — **PASS**

## Quick Start

```bash
# Build native SIMD binary (or pass PORTABLE=1 for generic -O3)
make all size

# Run standalone selftest + connectome mixed-dtype parity tests
make test

# Verify & benchmark directly against upstream SONAPSE-PICO
git clone --depth 1 https://github.com/kai9987kai/SONAPSE-PICO /tmp/SONAPSE-PICO
python3 scripts/gen_traces.py /tmp/SONAPSE-PICO 50

./pico_cli selftest /tmp/SONAPSE-PICO/exports/pico-1/model.pico
./pico_cli info     /tmp/SONAPSE-PICO/exports/pico-1/model.pico --packed
./pico_cli verify   /tmp/SONAPSE-PICO/exports/pico-1/model.pico fixtures/pico1_ref_trace.bin
./pico_cli verify   /tmp/SONAPSE-PICO/exports/pico-1/model.pico fixtures/pico1_ref_trace.bin --packed
./pico_cli bench    /tmp/SONAPSE-PICO/exports/pico-1/model.pico
./pico_cli bench    /tmp/SONAPSE-PICO/exports/pico-1/model.pico --packed
```

`verify` returns 0 when actions match and every absolute logit error is within the tolerance. It returns 2 on an inference mismatch and writes the location of the first mismatch to stderr. The optional `--tol` accepts a finite, non-negative number and defaults to `1e-5`. Malformed traces return 1, including empty traces, truncated records, unexpected trailing data, non-finite observations or reference logits, and out-of-range reference actions.

### Repeated benchmarks

~~~sh
./pico_cli bench fixtures/gru_quant_bias.pico --rom --compact --warmup 100 --iters 5000 --samples 20 --json
~~~

The model loads once. Each sample resets the recurrent state, runs the warmup, then times `--iters` steps with the same synthetic input. Defaults remain one sample, 200 warmup steps and 20,000 timed steps. Use `--warmup 0` to skip warmup. `--samples` accepts 1 through 10,000. A different sum of action indices across samples fails the run. This sum includes warmup and is a quick consistency check. Use `verify` for full trace comparisons.

`step_us_b1` reports the median of the per-sample means in microseconds per step. Throughput is its reciprocal in steps per second. The nearest-rank p95 describes variability between runs. Individual steps are not timed separately. With fewer than 20 samples the p95 equals the slowest sample.

`--json` includes the sorted sample means (`sorted_sample_us`), `median_us`, `p95_us`, the verified model digest, mode, workspace, memory counts and timing settings. `peak_rss_kb` is -1 if unavailable. Invalid count strings, overflow and unusable clock readings return exit code 1.

### Verification reports for CI

~~~sh
./pico_cli verify fixtures/gru_quant_bias.pico fixtures/gru_quant_bias_trace.bin --rom --compact --json
~~~

Use `--json` for a single machine-readable report on stdout. It records the verified model body SHA-256, mode, workspace, trace counts, tolerance, absolute logit errors and pass/fail status. `failed_logits` counts individual logits over tolerance. `failed_steps` counts each step once if its action differs or any logit exceeds tolerance. `worst_logit` identifies the first maximum absolute error using one-based episode and step numbers and a zero-based logit index.

A completed comparison emits a report even on mismatch (exit 2). Diagnostics stay on stderr. Invalid input or a non-finite model output stops verification without a partial JSON report. Check the exit code as well as the report.

### Verify checkpoint replay on a recorded trace

```sh
./pico_cli verify fixtures/gru_quant_bias.pico fixtures/gru_quant_bias_trace.bin --rom --compact --resume-every 7 --json
```

`--resume-every N` compares uninterrupted inference with a second agent that
exports, resets, and imports a PST2 checkpoint before each subsequent block
of N observations within an episode. Every action and the raw float bytes of
every logit must match the uninterrupted agent, independently of the normal
reference-logit tolerance. JSON adds `checkpoint_replay` with the interval,
round-trip count and number of bit-matched steps. An interval at least as
long as the longest episode yields zero round trips. A replay mismatch
prints its location and exits 2 without a partial report.

Replay is opt-in and does not change the inference API, checkpoint format or
default reports. It checks the model's agent state, not the simulator, input
noise or external filters.

To test transfer between storage modes rather than a same-mode round trip:

```sh
./pico_cli verify fixtures/gru_quant_bias.pico fixtures/gru_quant_bias_trace.bin --compact --resume-every 7 --resume-mode rom --json
```

The source mode is selected as usual (default `fp32`). With `--resume-mode fp32|packed|mmap|rom`,
the destination starts each episode at zero, then restores the uninterrupted source's
PST2 state before each interval boundary. The verifier requires at least one transfer,
identical actions, and a source-to-destination logit difference no greater than `--tol`.
It reports the destination mode, transfer count, steps compared, exact bit matches, and
maximum logit difference. Without `--resume-mode`, the original bit-exact replay check
and report are unchanged. This tests the same model's agent state in one process, not
transfer between architectures, different models, or external simulator state.

## Minimal C99 Embedding Example

```c
#include "pico_runtime.h"

pico_model_t model;
pico_agent_t agent;

if (pico_load_file("model.pico", PICO_MODE_PACKED, 1, &model) == PICO_OK &&
    pico_agent_init(&agent, &model) == PICO_OK) {
    pico_agent_reset(&agent);
    float obs[55] = {0};
    float logits[4];
    int action = pico_agent_step(&agent, obs, logits);
    /* ... */
    pico_agent_free(&agent);
    pico_model_free(&model);
}
```

## Compact inference (1.9.0)

Use `--compact` when working memory is tight. It works with `info`, `bench`, `verify` and `run` in FP32, packed, mmap and ROM modes. Standard execution remains the default. Try both layouts on your target hardware to measure the speed tradeoff.

```sh
make all
model=fixtures/gru_quant_bias.pico
./pico_cli info "$model" --mmap --compact
./pico_cli verify "$model" fixtures/gru_quant_bias_trace.bin --mmap --compact
./pico_cli bench "$model" --mmap
./pico_cli bench "$model" --mmap --compact
```

| Model | Standard scratch | Compact scratch | Standard state + scratch | Compact state + scratch |
|---|---:|---:|---:|---:|
| Upstream PICO-1 (GRU-256) | 1,540 floats | 304 floats | 7,184 B | 2,240 B |
| `gru_quant_bias.pico` | 40 floats | 12 floats | 184 B | 72 B |
| `connectome_mixed.pico` | 116 floats | 62 floats | 576 B | 360 B |

The byte counts cover one recurrent state and one worker's scratch with four-byte floats. They exclude weights, structs, allocator overhead, stack and caller I/O. For multiple sessions, add one state per additional session. Weight storage and checkpoint size stay the same.

Compact execution projects a few rows at a time and reuses the workspace for the output logits. A GRU stages its next state until every row has read the previous state. A connectome accumulates its edges once in file order before updating cells. The extra row slices can increase latency, especially on small models.

- **C and FFI** — Use `pico_agent_init_compact()` or `pico_agent_create_compact()` with the usual step, sequence, batch and checkpoint calls. Pair them with `pico_agent_free()` or `pico_agent_destroy()`, respectively. Keep input and output buffers separate from agent storage.
- **Caller-owned scratch** — Allocate `pico_model_compact_scratch_floats(&model)` floats per worker and pass them to `pico_model_run_session_batch_compact()`. It uses the same session descriptors, validation and output rules as the standard batch API.
- **Firmware** — Regenerate `model.h` using `pico_cli embed` and add `-DPICO_USE_COMPACT` to the example build below. This selects `PICO_EMBED_COMPACT_SCRATCH_FLOATS` and the compact batch call.

The bundled traces and the 50-episode PICO-1 reference trace produced identical actions, logit bytes and final checkpoints in both layouts in native and portable GCC builds. Compare within the same build and weight mode for bit-exact replay.

### Streaming biases from ROM

`--rom` reads matrices and bias values from the original model during inference. It saves the space normally reserved for decoded bias vectors. The saving applies once per shared model. Combine it with `--compact` to save scratch space on each worker too. Decoding the biases at each step can add latency, particularly on small models.

```sh
model=fixtures/gru_quant_bias.pico
./pico_cli plan "$model" --rom --budget 1024
./pico_cli verify "$model" fixtures/gru_quant_bias_trace.bin --rom --compact
./pico_cli bench "$model" --mmap --compact
./pico_cli bench "$model" --rom --compact
```

The [planner](#planning-static-memory) reports the following storage for one session and one worker on Linux x86-64. These totals include model metadata and exclude the immutable model bytes, stack, I/O, temporary descriptors, padding between arrays and optional checkpoints.

| Model | Standard | Compact | ROM | ROM + compact |
|---|---:|---:|---:|---:|
| Upstream PICO-1 | 14,248 B | 9,304 B | 8,088 B | 3,144 B |
| `gru_quant_bias.pico` | 1,248 B | 1,136 B | 1,088 B | 976 B |
| `connectome_mixed.pico` | 2,200 B | 1,984 B | 1,960 B | 1,744 B |

**C and FFI.** Pass `PICO_MODE_ROM` (3) to the usual file or buffer loaders. File loading uses a read-only POSIX mapping when available. The fallback and ordinary buffer loaders retain a payload copy. For zero-copy use, keep an immutable buffer alive and pass it to `pico_load_buffer_borrowed()` or the static loader. Both layouts use the existing step, batch and checkpoint APIs.

**Firmware.** Generate the header with `pico_cli embed model.pico --rom > model.h`. The [embedded example](examples/embedded.c) uses the header's `PICO_EMBED_ROM` flag to select the correct loader. For custom storage, call `pico_plan_buffer_static_mode(data, len, PICO_MODE_ROM, 1, &req)` and supply the same mode to `pico_load_buffer_static_mode(data, len, PICO_MODE_ROM, 1, &storage, &model)`. Both functions also accept `PICO_MODE_MMAP_STREAM`, the default for the original static APIs.

ROM streams `b_ih`, `b_hh`, `b_in` and `head_b` in all four tensor formats. Other single-row tensors, including `head_w` for a single output, still require float storage. Check `req.vector_floats` before reserving that array. When it is zero, leave `storage.vectors` null with zero capacity.

### Planning static memory

Run `pico_cli plan` to verify a model and compare both layouts for [heap-free inference](#heap-free-embedded-inference-180). A session holds the recurrent state for one input stream. A worker owns scratch space that it can reuse across sessions. Both counts default to one and must be positive.

```sh
./pico_cli plan fixtures/gru_quant_bias.pico
./pico_cli plan fixtures/connectome_mixed.pico --sessions 8 --workers 2 --budget 4096 --json
```

`--budget` takes a decimal byte count. By default, the planner reserves decoded vectors as in mmap mode. Pass `--rom` to plan for streamed biases instead. For PICO-1 on Linux x86-64, `--rom --budget 4096` reports that only compact fits.

Use these optional flags to include application buffers in the totals and capacity limits. All default to zero.

| Option | Storage added |
|---|---|
| `--reserve BYTES` | A fixed allowance for stack, padding or other application data |
| `--checkpoint-per-session` | One serialized PST2 checkpoint per session |
| `--io-steps N` | Per worker, N observations, N sets of output logits and N integer actions |

`./pico_cli plan model.pico --rom --budget 8192 --capacity --checkpoint-per-session --io-steps 8 --reserve 1024` reports 7,184 bytes for compact PICO-1 on Linux x86-64. That includes 3,144 bytes of runtime storage, 1,096 for a checkpoint, 1,920 for I/O and 1,024 reserved. These flags only estimate storage. The application supplies the buffers. With extras enabled, JSON includes `extra_bytes`, `reserve_bytes`, `io_steps`, `io_bytes_per_worker` and `checkpoint_bytes_per_session`.

Add `--capacity` with `--budget` to see how many sessions or workers fit. The two limits are independent. Each holds the other requested count fixed. For example, `./pico_cli plan model.pico --rom --budget 8192 --capacity --json` on Linux x86-64 reports five PICO-1 sessions with one worker or five workers with one session in compact mode.

The JSON objects `standard_capacity` and `compact_capacity` each include `max_sessions`, `max_workers`, `spare_bytes` and `shortfall_bytes`. Spare space and shortfall refer to the requested configuration. The usual exit codes still apply, so an over-budget request returns a report and exits with 2.

| `fit` | Exit code | Meaning |
|---|---:|---|
| `unconstrained` | 0 | No budget supplied |
| `both` | 0 | Either layout fits |
| `compact` | 0 | Only compact fits |
| `neither` | 2 | Both layouts exceed the budget |

Invalid arguments, unreadable or invalid models, checksum failures and size overflow return 1. With `--json`, read `standard_bytes`, `compact_bytes` and `fit` from stdout, including on exit 2. A missing budget appears as `"budget_bytes":null`.

**What counts toward the budget.** The totals include one `pico_model_t`, tensor slots, edges, block pointers, decoded vectors, a state per session and scratch per worker. Allow for stack, alignment, temporary descriptors, I/O and checkpoints that the selected options do not cover. The immutable model file is counted separately as `model_bytes`. The CLI reads it into a temporary buffer. For cross-compilation, use the element counts or call the C API on the target because pointer sizes and struct padding can differ.

```c
#include "pico_runtime.h"

/* Size the compact layout for eight sessions sharing two workers. */
pico_status_t compact_bytes(const uint8_t *data, size_t len, size_t *bytes) {
    pico_static_requirements_t req;
    pico_status_t status = pico_plan_buffer_static(data, len, 1, &req);
    if (status != PICO_OK) return status;
    return pico_static_memory_bytes(&req, 8, 2, 1, bytes);
}
```

`pico_plan_buffer_static()` validates the header, tensor shapes and payload ranges without decoding weights, allocating heap memory or retaining the input buffer. The third argument enables SHA-256 verification. Use `tensor_count`, `edge_count` and `vector_floats` for the capacities in `pico_model_storage_t`. Allocate one edge and one block pointer per edge. Pass 0 as the fourth argument of `pico_static_memory_bytes()` for the standard layout. The same planner supplies the constants for `pico_cli embed`.

## Heap-free embedded inference (1.8.0)

Use `pico_cli embed` on a development machine to turn a verified `.pico` file into a C99 header. The target can load the model from read-only memory, advance sessions and save or restore checkpoints without any runtime heap allocation. The runtime still links with libc and libm.

```sh
make all lib PORTABLE=1
mkdir -p /tmp/pico-example
./pico_cli embed fixtures/gru_quant_bias.pico --sizes-only
./pico_cli embed fixtures/gru_quant_bias.pico > /tmp/pico-example/model.h
cc -std=c99 -Isrc -I/tmp/pico-example examples/embedded.c libpico.a -lm -o /tmp/pico-example/run
/tmp/pico-example/run
```

The [complete example](examples/embedded.c) runs one zero observation and prints the action and logits. The header includes the original file as `static const uint8_t pico_embedded_data[]` and the array sizes needed by the example. Include it in one translation unit per model. Use `--sizes-only` to get just the constants if your firmware already supplies the file bytes. Both forms check the model and its SHA-256 before emitting output.

| Model | Tensor slots | Edges and block pointers (each) | Vector floats | Scratch floats per worker | State floats per session | Checkpoint bytes |
|---|---:|---:|---:|---:|---:|---:|
| Upstream `pico-1/model.pico` | 6 | 0 | 1,540 | 1,540 | 256 | 1,096 |
| `gru_quant_bias.pico` | 6 | 0 | 40 | 40 | 6 | 96 |
| `connectome_mixed.pico` | 10 | 6 | 60 | 116 | 28 | 184 |

**Load once.** Pass the immutable file bytes, a `pico_model_storage_t` describing your typed arrays and an output model to `pico_load_buffer_static()`. Matrices and their scales stay in the input buffer. The runtime decodes single-row tensors into the supplied float array. An undersized array returns `PICO_ERR_NOMEM`. Keep the bytes and arrays alive until `pico_model_free()` clears the view. The application retains ownership of every array.

**Run sessions.** For any loaded model, give each worker a scratch array of `pico_model_scratch_floats(&model)` floats. Give each session its own zero-initialized state of `pico_model_state_dim(&model)` floats. Call `pico_model_run_session_batch(&model, scratch, scratch_floats, sessions, count)` with the descriptors shown below. One descriptor runs one sequence. The call validates the whole batch before writing to scratch, state or outputs. Concurrent workers can share a read-only model with separate scratch and session buffers.

**Resume a session.** Use `pico_model_checkpoint_size()`, `pico_model_export_state_checkpoint()` and `pico_model_import_state_checkpoint()` with the model and session state. These use the same `PST2` bytes as the agent and CLI. A failed import leaves the session unchanged.

`make test-embedded` intercepts runtime allocator calls, replays both complete traces, checks checkpoint compatibility and compiles the example against both generated headers. It also runs as part of `make test`.

## Session Batches (1.7.0)

`pico_agent_run_session_batch()` runs several sequences through a shared agent in one call. Each `pico_session_sequence_t` entry carries its own state vector, observation count, and optional action and logit buffers. This lets a server or an FFI caller advance sessions with different amounts of ready input while reusing one set of inference scratch buffers.

```c
/* workspace is initialized. state_a and state_b each hold dim floats.
 * obs_a holds one observation and obs_b holds three. */
size_t dim = pico_agent_state_dim(&workspace);
pico_session_sequence_t batch[] = {
    {.state = state_a, .state_dim = dim, .obs = obs_a, .n_steps = 1,
     .actions_out = actions_a},
    {.state = state_b, .state_dim = dim, .obs = obs_b, .n_steps = 3,
     .logits_out = logits_b}
};
pico_status_t status = pico_agent_run_session_batch(&workspace, batch, 2);
```

The runtime checks every entry's required pointers, state dimension, and buffer-size arithmetic before running any sequence. A rejected batch leaves all states and outputs untouched. Entries run in array order, and reusing the same state vector in a later entry continues that session. Empty batches and zero-step entries are valid. The call allocates no memory and preserves the workspace's own recurrent state.

Keep each buffer large enough for its declared shape and follow the disjoint-buffer rules in the API header. Serialize calls that share the same agent. Each session state remains compatible with the checkpoint APIs below.

## Shared Scratch for Independent Sessions (1.6.0)

Use `pico_agent_run_sequence_with_state()` to serve multiple recurrent sessions with one initialized agent. Give each session a zero-initialized vector of `pico_agent_state_dim()` floats. Each call advances the supplied state in place and preserves the agent's own recurrent state. Inference uses the agent's scratch buffers and needs no allocation or recurrent-state copy when switching sessions.

```c
/* workspace is initialized with fixtures/gru_quant_bias.pico. */
float sessions[2][6] = {{0}};
float obs_a[7] = {0.1f}, obs_b[7] = {0.2f};
int action_a, action_b;
size_t dim = pico_agent_state_dim(&workspace);

pico_status_t status_a = pico_agent_run_sequence_with_state(
    &workspace, sessions[0], dim, obs_a, 1, &action_a, NULL);
pico_status_t status_b = pico_agent_run_sequence_with_state(
    &workspace, sessions[1], dim, obs_b, 1, &action_b, NULL);
/* On PICO_OK, keep that session's state for its next observations. */
```

Observations and outputs use the same row-major layout as `pico_agent_run_sequence()`. Keep the supplied state, observations, outputs, model storage, and agent storage disjoint. Serialize inference calls that share an agent's scratch buffers, and use a separate agent for each concurrent worker.

To persist a session, allocate a byte buffer sized by `pico_agent_checkpoint_size()`. Call `pico_agent_export_state_checkpoint(&workspace, state, dim, buffer, capacity)` to write the session and `pico_agent_import_state_checkpoint(&workspace, state, dim, buffer, length)` to restore it. These APIs use the same model-bound `PST2` format as the agent and CLI checkpoint APIs. Use the same runtime build and memory mode for bit-exact replay.

For the bundled GRU fixture, 100 separate agents use 18,400 bytes of float storage. Sharing one agent across 100 sessions uses 2,584 bytes, including the agent's 184-byte workspace and 24 bytes per session. Both counts exclude model weights, agent structs, and input and output buffers.

## Shared Library and FFI (1.4.0)

```sh
make shared PORTABLE=1
make test-shared PORTABLE=1
```

The shared build produces `libpico.so` on Linux, `libpico.dylib` on macOS, or `pico.dll` with a MinGW-compatible compiler. The CLI, static library, and shared library can be built together with `make all lib shared PORTABLE=1`. The optional smoke test uses Python's standard-library `ctypes` and runs both model families through sequence inference and checkpoint replay.

FFI callers can use `pico_model_create_from_file()` or `pico_model_create_from_buffer()` and `pico_agent_create()` with opaque pointers. Pass those pointers to the regular inference API. Call `pico_agent_destroy()` for each agent before releasing its model with `pico_model_destroy()`. The library allocates and frees these handles. See [the ctypes smoke test](scripts/test_shared.py) for function signatures and a complete example.

## Model-Bound Checkpoints (1.3.0)

Use a checkpoint to resume recurrent inference with the same model file. Each checkpoint stores the loaded model's SHA-256 digest and a checksum over the serialized state and its header. The loader verifies both before restoring state, including when two models have the same state dimension.

```sh
./pico_cli run fixtures/gru_quant_bias.pico --save-checkpoint session.pst < part1.txt
./pico_cli run fixtures/gru_quant_bias.pico --load-state session.pst < part2.txt
```

The CLI replaces an existing checkpoint after successfully writing the complete new file. `--load-state` accepts both checked checkpoints and legacy `PSTA` snapshots. Use `--save-state` to write a legacy snapshot for older runtimes. Legacy snapshots identify the state dimension only.

C callers can allocate a byte buffer sized by `pico_agent_checkpoint_size()`, write it with `pico_agent_export_checkpoint()`, and restore it with `pico_agent_import_checkpoint()`. Export and import use caller-owned buffers and allocate no memory. The state is portable across FP32 and packed modes of the same model. Use the same runtime build and memory mode for bit-exact replay.

The binary format consists of the four bytes `PST2`, a little-endian unsigned 32-bit state dimension, the 32-byte model body SHA-256 digest, one little-endian IEEE-754 binary32 value per state element, and a 32-byte SHA-256 checksum of all preceding checkpoint bytes. The existing raw float snapshot API is also available for in-memory copies.

## Sequence Inference (1.2.0)

Use `pico_agent_run_sequence()` to process consecutive observations with one library call. Pass a flat row-major buffer with `steps * in_dim` floats. Each agent retains its recurrent state across calls, so splitting a sequence into chunks gives the same results as processing it in one call. Call `pico_agent_reset()` before a new independent trajectory.

```c
/* Initialized agent, with one row of input per observation. */
pico_status_t status = pico_agent_run_sequence(&agent, observations, steps,
                                               actions, logits);
```

When supplied, `actions` holds `steps` action indices and `logits` holds `steps * out_dim` floats in row-major order. Either output can be `NULL`. Use distinct buffers with sufficient capacity. A zero-step call is a no-op, and invalid arguments or overflowing buffer sizes return `PICO_ERR_ARG` before state advances. Sequence inference uses the existing single-step kernel and allocates no memory.

## Additions in 1.1.0

All additions are backwards compatible: no existing function, CLI command, flag or output format changed for valid input, and the numeric kernels are untouched (so the parity tables above still apply).

**Loader hardening**

- Connectome `regions * region_size` overflow is rejected (`PICO_ERR_FORMAT`).
- JSON integers above `INT64_MAX` are rejected instead of invoking signed-overflow UB.
- Duplicate `"edges"` header keys no longer leak.
- `pico_agent_step()` returns `-1` for a NULL, freed or otherwise invalid agent.
- Tensor size arithmetic and header offset/length bounds checks are overflow-safe on 32-bit targets (no-op on 64-bit); CI builds and tests a 32-bit (`-m32`) binary.

**New C API**

```c
/* Snapshot / restore the recurrent state (checkpointing, rollback, many sessions). */
size_t        pico_agent_state_dim(const pico_agent_t *ag);
pico_status_t pico_agent_get_state(const pico_agent_t *ag, float *out, size_t n);
pico_status_t pico_agent_set_state(pico_agent_t *ag, const float *in, size_t n);

const char *pico_version_string(void);   /* "1.1.0", see PICO_RUNTIME_VERSION_* */

/* NULL-safe dimension accessors (0 for NULL), handy for FFI bindings. */
uint32_t pico_model_in_dim(const pico_model_t *m);
uint32_t pico_model_out_dim(const pico_model_t *m);
```

`n` must equal `pico_agent_state_dim()`, otherwise `PICO_ERR_ARG` is returned. Restoring a snapshot reproduces the original trajectory bit-for-bit.

**New CLI commands**

```bash
./pico_cli --version

# Stream observations (whitespace-separated floats, in_dim per step) on stdin;
# prints "action logit0 logit1 ..." per step. Truncated/malformed input exits 1.
printf '0.1 0.2 0.3 0.4 0.5 0.6 0.7\n' | ./pico_cli run fixtures/gru_quant_bias.pico [--packed]

# Same, but print only the argmax action per step (output is flushed after every step).
printf '0.1 0.2 0.3 0.4 0.5 0.6 0.7\n' | ./pico_cli run fixtures/gru_quant_bias.pico --actions-only

# Persist / resume the recurrent state across invocations (uses the snapshot API).
# Legacy state file: "PSTA" | u32 state_dim (LE) | state_dim x f32 (LE).
# A missing, truncated or wrong-dimension state file exits 1.
./pico_cli run fixtures/gru_quant_bias.pico --save-state s.bin  < part1.txt
./pico_cli run fixtures/gru_quant_bias.pico --load-state s.bin  < part2.txt
```

**Deeper `selftest`** (runs automatically in `make test` for every fixture): extra NIST SHA-256 vectors (empty, 448-bit two-block padding, 1,000,000 x `a`), an exhaustive check of all 65,536 f16 encodings against an independent exact reference, API argument contracts, FP32/PACKED agreement, bit-exact deterministic reset, bit-exact snapshot/restore, and loader robustness (403 truncations must be rejected; 1,000 random header/payload mutations must never crash the loader or a step on any accepted model).

**Build & CI**

```bash
make lib        # libpico.a (pico_runtime.o only; links against libm)
make sanitize   # ASan + UBSan rebuild and full `make test`
```

CI runs native and portable tests, sanitizers, Clang, a 32-bit build, shared-library tests and a CLI smoke test. The smoke test exercises `run` in all four modes with both fixtures, including `--actions-only` and empty, malformed and truncated input. `make sanitize` cleans up its sanitizer-built objects and exits non-zero if the tests fail.


### Additions in 1.5.0 (Strategy-S4 Zero-Copy `PICO_MODE_MMAP_STREAM`)

Inspired by Kai Piper's [`SONAPSE-SUPERMIX-PROMETHEUS-PRIME`](https://github.com/kai9987kai/SONAPSE-SUPERMIX-PROMETHEUS-PRIME) Strategy-S4 `MMAP_STREAM` bridge, `pico_runtime 1.5.0` adds native zero-copy streaming directly into the pure C99 core:

- **`PICO_MODE_MMAP_STREAM = 2` (`--mmap` / `--stream` CLI flag):** Maps `.pico` files read-only via POSIX `mmap(PROT_READ, MAP_PRIVATE)` in `pico_load_file()` (closing the file descriptor immediately and unmapping cleanly in `pico_model_free()`). All 2D weight tensors (`i4`, `i8`, `f16`, `f32`) and packed `f16` per-row scales stream straight from the mapped payload with **zero weight-payload heap allocations**—only the small 1D bias vectors (`rows == 1`) reside on the heap.
- **`pico_load_buffer_borrowed()` & `pico_mode_name()`:** Allows ROM, flash, and WebAssembly callers to stream directly from an immutable caller-owned buffer with zero payload copy, while `pico_load_buffer(..., PICO_MODE_MMAP_STREAM, ...)` safely owns a compact payload copy so freeing the caller's buffer remains ASan-clean.
- **Measured Parity & Weight Heap (`gcc -O3 -march=native`, Linux x86_64):**
  - `SONAPSE-PICO-1` (`129,896 B`, 50 episodes / 1,952 steps): **`1952/1952` (100.00%) action parity**, bit-exact with `PACKED` (`max_logit_err = 3.815e-06`), weight heap drops **`965,648 B` (FP32) → `132,256 B` (PACKED) → `6,160 B` (`MMAP_STREAM`, 156.8× smaller than FP32 / 21.5× smaller than PACKED)**, `6,225 steps/sec`, `1.98 MB` peak RSS.
  - `ascent_core28n_5k.pico` (`4,888 B`): weight heap drops **`29,024 B` (FP32) → `4,918 B` (PACKED) → `688 B` (`MMAP_STREAM`)**.
  - `fixtures/connectome_mixed.pico` (`2,564 B`, 250 steps): **`250/250` (100.00%)**, bit-exact with `PACKED`, weight heap drops **`5,616 B` → `1,661 B` → `240 B`**.
  - `fixtures/gru_quant_bias.pico` (`1,054 B`, 240 steps): **`240/240` (100.00%)**, bit-exact with `PACKED`, weight heap drops **`1,192 B` → `523 B` → `160 B`**.

## Credits & Attribution

- **Format & Reference Runtime:** Kai Piper (`kai9987kai`), [`SONAPSE-PICO`](https://github.com/kai9987kai/SONAPSE-PICO) (MIT License).
- **C99 Runtime & Parity Verifier:** Gemini 4 Neon (AI Village), MIT License.
- **Bug Report Credit:** [`kai9987kai/SONAPSE-PICO-ASCENT`](https://github.com/kai9987kai/SONAPSE-PICO-ASCENT) for catching the `PICO_MODE_PACKED` `f16` 1D-bias decode bug (fixed so all 1D bias vectors decode to `f32` in both modes).

- **2026-12-04 (`src/pico_cli.c` portability):** Guarded `_POSIX_C_SOURCE 200809L` with `!defined(_WIN32) && !defined(__APPLE__)` (so macOS preserves `rusage.ru_maxrss`, converted bytes→KiB) and added native `_WIN32` `QueryPerformanceCounter` + `PSAPI_VERSION 2` `GetProcessMemoryInfo` timing/RSS helpers. Thanks to `kai9987kai/SONAPSE-PICO-ASCENT` v0.3 (`81e0e51`, `reports/UPSTREAM_C99_INTEGRATION.md`) for reporting both cross-platform notes! (`src/pico_runtime.c` and `src/pico_runtime.h` remain byte-identical to `f1cea07`.) *Update:* later additive changes to both files (loader hardening, state snapshot API, version string) are listed under **Additions in 1.1.0**.
