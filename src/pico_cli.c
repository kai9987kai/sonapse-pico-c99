/*
 * pico_cli.c — Inspector, trace parity verifier, benchmark & self-test CLI
 *              for the zero-dependency C99 .pico v1 runtime.
 *
 * Usage:
 *   pico_cli info     <model.pico> [--packed | --mmap | --rom] [--compact]
 *   pico_cli plan     <model.pico> [--rom] [--sessions N] [--workers N] [--checkpoint-per-session] [--io-steps N] [--reserve BYTES] [--budget BYTES [--capacity]] [--json]
 *   pico_cli embed    <model.pico> [--rom] [--sizes-only]
 *   pico_cli verify   <model.pico> <trace.bin> [--packed | --mmap | --rom] [--compact] [--tol 1e-5] [--resume-every N [--resume-mode fp32|packed|mmap|rom]] [--json]
 *   pico_cli bench    <model.pico> [--packed | --mmap | --rom] [--compact] [--iters 20000] [--warmup 200] [--samples N] [--json]
 *   pico_cli selftest <model.pico>
 *   pico_cli run      <model.pico> [--packed | --mmap | --rom] [--compact] [--actions-only]
 *                     [--load-state f] [--save-state f | --save-checkpoint f]
 *   pico_cli --version
 *
 * SPDX-License-Identifier: MIT
 */

#if !defined(_WIN32) && !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
/* Expose clock_gettime/CLOCK_MONOTONIC under strict -std=c99 on glibc/musl.
 * Omitted on Apple because defining _POSIX_C_SOURCE hides rusage.ru_maxrss. */
#define _POSIX_C_SOURCE 200809L
#endif

#include "pico_runtime.h"

#include <ctype.h>
#include <math.h>
#include <limits.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#ifndef PSAPI_VERSION
#define PSAPI_VERSION 2
#endif
#include <psapi.h>

static double now_sec(void) {
    LARGE_INTEGER freq, counter;
    if (!QueryPerformanceFrequency(&freq) || freq.QuadPart == 0) return -1.0;
    if (!QueryPerformanceCounter(&counter)) return -1.0;
    return (double)counter.QuadPart / (double)freq.QuadPart;
}

static long peak_rss_kb(void) {
    PROCESS_MEMORY_COUNTERS pmc;
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) return -1;
    return (long)(pmc.PeakWorkingSetSize / 1024u);
}
#else
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

static double now_sec(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return -1.0;
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static long peak_rss_kb(void) {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) return -1;
#ifdef __APPLE__
    return (long)(ru.ru_maxrss / 1024L); /* macOS: bytes -> KiB */
#else
    return ru.ru_maxrss;                 /* Linux: KiB */
#endif
}
#endif

static uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static float read_f32_le(const uint8_t *p) {
    uint32_t u = read_u32_le(p);
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static void print_hex(const uint8_t *b, size_t n) {
    for (size_t i = 0; i < n; i++) printf("%02x", b[i]);
}

/* Read once so embed emits exactly the bytes that passed verification. */
static uint8_t *read_model_bytes(const char *path, size_t *len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    uint8_t *buf = NULL;
    if (fseek(fp, 0, SEEK_END) == 0) {
        long size = ftell(fp);
        if (size > 0 && (uint64_t)size <= SIZE_MAX && fseek(fp, 0, SEEK_SET) == 0) {
            *len = (size_t)size;
            buf = (uint8_t *)malloc(*len);
            if (buf && fread(buf, 1, *len, fp) != *len) {
                free(buf);
                buf = NULL;
            }
        }
    }
    fclose(fp);
    return buf;
}

static uint8_t *read_static_plan(const char *path, pico_mode_t mode, size_t *len,
                                 pico_static_requirements_t *req) {
    uint8_t *buf = read_model_bytes(path, len);
    if (!buf) {
        fprintf(stderr, "error: cannot read %s\n", path);
        return NULL;
    }
    pico_status_t st = pico_plan_buffer_static_mode(buf, *len, mode, 1, req);
    if (st != PICO_OK) {
        fprintf(stderr, "error: failed to load %s: %s\n", path, pico_strerror(st));
        free(buf);
        return NULL;
    }
    return buf;
}

/* Counts are unsigned decimal strings without signs, spaces or suffixes. */
static int parse_count(const char *s, size_t *out) {
    size_t n = 0;
    if (!*s) return 0;
    for (; *s; s++) {
        if (*s < '0' || *s > '9') return 0;
        size_t digit = (size_t)(*s - '0');
        if (n > (SIZE_MAX - digit) / 10u) return 0;
        n = n * 10u + digit;
    }
    *out = n;
    return 1;
}

/* The checked total includes count copies of this array. Removing them
 * first keeps the calculation safe even with a SIZE_MAX budget. */
static size_t max_count(size_t budget, size_t total, size_t count, size_t unit) {
    size_t fixed = total - count * unit;
    return budget > fixed ? (budget - fixed) / unit : 0;
}

/* Validate products before adding any optional storage to either layout. */
static int add_storage(size_t *total, size_t count, size_t unit) {
    if (unit && count > (SIZE_MAX - *total) / unit) return 0;
    *total += count * unit;
    return 1;
}

static int cmd_plan(int argc, char **argv) {
    pico_mode_t mode = PICO_MODE_MMAP_STREAM;
    size_t sessions = 1, workers = 1, budget = 0;
    size_t reserve = 0, steps = 0;
    int checkpoints = 0;
    int limited = 0, json = 0, capacity = 0;
    for (int i = 3; i < argc; i++) {
        const char *option = argv[i];
        size_t *count;
        if (strcmp(option, "--checkpoint-per-session") == 0) {
            checkpoints = 1;
            continue;
        }
        if (strcmp(option, "--capacity") == 0) {
            capacity = 1;
            continue;
        }
        if (strcmp(option, "--json") == 0) {
            json = 1;
            continue;
        } else if (strcmp(option, "--rom") == 0) {
            mode = PICO_MODE_ROM;
            continue;
        } else if (strcmp(option, "--sessions") == 0) {
            count = &sessions;
        } else if (strcmp(option, "--workers") == 0) {
            count = &workers;
        } else if (strcmp(option, "--reserve") == 0) {
            count = &reserve;
        } else if (strcmp(option, "--io-steps") == 0) {
            count = &steps;
        } else if (strcmp(option, "--budget") == 0) {
            count = &budget;
            limited = 1;
        } else {
            fprintf(stderr, "error: unknown plan option %s\n", option);
            return 1;
        }
        int positive = count == &sessions || count == &workers;
        if (++i == argc || !parse_count(argv[i], count) || (positive && *count == 0)) {
            fprintf(stderr, "error: %s requires a %s decimal integer\n",
                    option, positive ? "positive" : "non-negative");
            return 1;
        }
    }

    if (capacity && !limited) {
        fprintf(stderr, "error: --capacity requires --budget BYTES\n");
        return 1;
    }
    pico_static_requirements_t req;
    size_t len, standard, compact;
    uint8_t *buf = read_static_plan(argv[2], mode, &len, &req);
    if (!buf) return 1;
    free(buf);
    size_t checkpoint = checkpoints ? req.checkpoint_bytes : 0;
    size_t extra = reserve, io = 0;
    /* Both dimensions are bounded by PICO_MAX_DIM. Each step stores
     * one observation, its output logits and one action index. */
    size_t row = (req.input_floats + req.output_floats) * sizeof(float) + sizeof(int);
    if (!add_storage(&io, steps, row) ||
        !add_storage(&extra, workers, io) ||
        !add_storage(&extra, sessions, checkpoint) ||
        pico_static_memory_bytes(&req, sessions, workers, 0, &standard) != PICO_OK ||
        pico_static_memory_bytes(&req, sessions, workers, 1, &compact) != PICO_OK ||
        !add_storage(&standard, 1, extra) || !add_storage(&compact, 1, extra)) {
        fprintf(stderr, "error: static memory requirements exceed the size limit\n");
        return 1;
    }
    const char *fit = !limited ? "unconstrained" : standard <= budget ? "both" :
                      compact <= budget ? "compact" : "neither";
    if (json) {
        printf("{\"model_bytes\":%zu,\"input_floats\":%zu,\"output_floats\":%zu,"
               "\"tensor_count\":%zu,\"edge_count\":%zu,\"vector_floats\":%zu,"
               "\"state_floats\":%zu,\"scratch_floats\":%zu,\"compact_scratch_floats\":%zu,"
               "\"checkpoint_bytes\":%zu,\"sessions\":%zu,\"workers\":%zu,"
               "\"standard_bytes\":%zu,\"compact_bytes\":%zu,\"budget_bytes\":",
               len, req.input_floats, req.output_floats, req.tensor_count, req.edge_count,
               req.vector_floats, req.state_floats, req.scratch_floats, req.compact_scratch_floats,
               req.checkpoint_bytes, sessions, workers, standard, compact);
        if (limited) printf("%zu", budget);
        else printf("null");
        if (extra) {
            printf(",\"reserve_bytes\":%zu,\"io_steps\":%zu,\"io_bytes_per_worker\":%zu,"
                   "\"checkpoint_bytes_per_session\":%zu,\"extra_bytes\":%zu",
                   reserve, steps, io, checkpoint, extra);
        }
        if (mode == PICO_MODE_ROM) printf(",\"mode\":\"rom\"");
    } else {
        printf("model:        %zu bytes (verified), %zu inputs, %zu outputs\n",
               len, req.input_floats, req.output_floats);
        if (mode == PICO_MODE_ROM) puts("mode:         rom (streamed biases)");
        printf("storage:      %zu tensors, %zu edges and block pointers, %zu vector floats\n",
               req.tensor_count, req.edge_count, req.vector_floats);
        printf("sessions:     %zu x %zu state floats\n", sessions, req.state_floats);
        printf("workers:      %zu x %zu scratch floats (%zu compact)\n",
               workers, req.scratch_floats, req.compact_scratch_floats);
        printf("checkpoint:   %zu bytes per session\n", req.checkpoint_bytes);
        if (extra) {
            printf("extra_ram:    %zu bytes (%zu reserved, %zu per worker for %zu I/O steps,"
                   " %zu per session for checkpoints)\n", extra, reserve, io, steps, checkpoint);
        }
        printf("standard_ram: %zu bytes\ncompact_ram:  %zu bytes\n", standard, compact);
        if (limited) printf("budget:       %zu bytes\n", budget);
        printf("fit:          %s\n", fit);
    }
    if (capacity) {
        for (int small = 0; small <= 1; small++) {
            const char *layout = small ? "compact" : "standard";
            size_t total = small ? compact : standard;
            size_t scratch = small ? req.compact_scratch_floats : req.scratch_floats;
            size_t streams = max_count(budget, total, sessions, req.state_floats * sizeof(float) + checkpoint);
            size_t parallel = max_count(budget, total, workers, scratch * sizeof(float) + io);
            size_t delta = budget >= total ? budget - total : total - budget;
            if (json) {
                printf(",\"%s_capacity\":{\"max_sessions\":%zu,\"max_workers\":%zu,"
                       "\"spare_bytes\":%zu,\"shortfall_bytes\":%zu}", layout,
                       streams, parallel, budget >= total ? delta : 0, budget < total ? delta : 0);
            } else {
                printf("%s: %zu byte%s %s, max sessions at fixed worker count = %zu,"
                       " max workers at fixed session count = %zu\n",
                       layout, delta, delta == 1 ? "" : "s", budget >= total ? "spare" : "short", streams, parallel);
            }
        }
    }
    if (json) {
        printf(",\"fit\":\"%s\"}\n", fit);
    } else if (extra) {
        puts("Totals use this build's type sizes and include the listed extras."
             " Reserve separately for any other storage, including stack and alignment.");
    } else {
        puts("RAM totals use this build's type sizes and exclude file bytes, I/O, checkpoints,"
             " temporary descriptors, padding between arrays and stack.");
    }
    if (fflush(stdout) != 0 || ferror(stdout)) {
        fprintf(stderr, "error: failed to write memory plan\n");
        return 1;
    }
    return limited && compact > budget ? 2 : 0;
}

static int cmd_embed(const char *path, pico_mode_t mode, int sizes_only) {
    size_t len;
    pico_static_requirements_t req;
    uint8_t *buf = read_static_plan(path, mode, &len, &req);
    if (!buf) return 1;

    /* No user-controlled strings in generated source. Emit element counts so
     * the target compiler supplies pointer sizes, padding and alignment. */
    puts("/* Generated by pico_cli embed. */");
    puts("#ifndef PICO_EMBEDDED_MODEL_H\n#define PICO_EMBEDDED_MODEL_H");
    if (mode == PICO_MODE_ROM) puts("#define PICO_EMBED_ROM 1");
    printf("#define PICO_EMBED_MODEL_BYTES %zuu\n", len);
    printf("#define PICO_EMBED_IN_DIM %zuu\n", req.input_floats);
    printf("#define PICO_EMBED_OUT_DIM %zuu\n", req.output_floats);
    printf("#define PICO_EMBED_TENSORS %zuu\n", req.tensor_count);
    printf("#define PICO_EMBED_EDGES %zuu\n", req.edge_count);
    printf("#define PICO_EMBED_VECTOR_FLOATS %zuu\n", req.vector_floats);
    printf("#define PICO_EMBED_STATE_DIM %zuu\n", req.state_floats);
    printf("#define PICO_EMBED_SCRATCH_FLOATS %zuu\n", req.scratch_floats);
    printf("#define PICO_EMBED_COMPACT_SCRATCH_FLOATS %zuu\n", req.compact_scratch_floats);
    printf("#define PICO_EMBED_CHECKPOINT_BYTES %zuu\n", req.checkpoint_bytes);
    if (!sizes_only) {
        puts("#include <stdint.h>\nstatic const uint8_t pico_embedded_data[PICO_EMBED_MODEL_BYTES] = {");
        for (size_t i = 0; i < len; i++) {
            printf(" 0x%02x,", (unsigned)buf[i]);
            if (i % 12u == 11u || i == len - 1u) putchar('\n');
        }
        puts("};");
    }
    puts("#endif");
    free(buf);
    if (fflush(stdout) != 0 || ferror(stdout)) {
        fprintf(stderr, "error: failed to write embedded header\n");
        return 1;
    }
    return 0;
}

/* Compact scratch is independent of the model's weight storage mode. */
static pico_status_t init_cli_agent(pico_agent_t *ag, const pico_model_t *m, int compact) {
    return compact ? pico_agent_init_compact(ag, m) : pico_agent_init(ag, m);
}

static int cmd_info(const char *path, pico_mode_t mode, int compact) {
    pico_model_t m;
    pico_status_t st = pico_load_file(path, mode, 1, &m);
    if (st != PICO_OK) {
        fprintf(stderr, "error: failed to load %s: %s\n", path, pico_strerror(st));
        return 1;
    }

    pico_agent_t ag;
    st = init_cli_agent(&ag, &m, compact);
    if (st != PICO_OK) {
        fprintf(stderr, "error: failed to init agent: %s\n", pico_strerror(st));
        pico_model_free(&m);
        return 1;
    }

    printf("file:         %s (%zu bytes)\n", path, m.file_bytes);
    printf("sha256:       "); print_hex(m.sha256, 32); printf(" (verified)\n");
    printf("mode:         %s%s\n",
           mode == PICO_MODE_ROM         ? "rom (streamed biases)" :
           mode == PICO_MODE_MMAP_STREAM ? "mmap_stream (Strategy-S4 zero-copy)" :
           mode == PICO_MODE_PACKED      ? "packed (on-the-fly dequant)" :
                                           "fp32 (dequant at load)",
           m.backing_is_mmap ? " [POSIX mmap]" : "");
    if (compact) printf("workspace:    compact\n");
    if (m.kind == PICO_KIND_GRU) {
        printf("model:        gru (in_dim=%u, hidden=%u, out_dim=%u)\n",
               m.in_dim, m.hidden, m.out_dim);
    } else {
        printf("model:        connectome (in_dim=%u, regions=%u, region_size=%u, edges=%u, out_dim=%u)\n",
               m.in_dim, m.regions, m.region_size, m.n_edges, m.out_dim);
    }
    if (m.meta_name[0] || m.meta_tag[0]) {
        printf("meta:         name=%s tag=%s\n", m.meta_name, m.meta_tag);
    }
    printf("weight_ram:   %zu bytes (%.2f KB)\n",
           pico_model_weight_bytes(&m), (double)pico_model_weight_bytes(&m) / 1024.0);
    printf("state_ram:    %zu bytes (%.2f KB)\n",
           pico_agent_state_bytes(&ag), (double)pico_agent_state_bytes(&ag) / 1024.0);
    printf("tensors (%u):\n", m.n_tensors);
    for (uint32_t i = 0; i < m.n_tensors; i++) {
        const pico_tensor_t *t = &m.tensors[i];
        printf("  %-10s %-4s [%4u, %4u]  disk=%7zu B\n",
               t->name, pico_dtype_name(t->dtype), t->rows, t->cols, t->raw_nbytes);
    }

    pico_agent_free(&ag);
    pico_model_free(&m);
    return 0;
}

static int cmd_verify(const char *model_path, const char *trace_path,
                      pico_mode_t mode, int compact, double tol, int json, uint32_t resume_every,
                      int migrate, pico_mode_t resume_mode) {
    pico_model_t m;
    pico_status_t st = pico_load_file(model_path, mode, 1, &m);
    if (st != PICO_OK) {
        fprintf(stderr, "error: load model failed: %s\n", pico_strerror(st));
        return 1;
    }

    pico_agent_t ag;
    st = init_cli_agent(&ag, &m, compact);
    if (st != PICO_OK) {
        fprintf(stderr, "error: agent init failed: %s\n", pico_strerror(st));
        pico_model_free(&m);
        return 1;
    }

    FILE *fp = fopen(trace_path, "rb");
    if (!fp) {
        fprintf(stderr, "error: cannot open trace %s\n", trace_path);
        pico_agent_free(&ag);
        pico_model_free(&m);
        return 1;
    }

    int rc = 1;
    pico_agent_t replay;
    pico_model_t destination;
    int destination_ready = 0;
    uint64_t bit_matches = 0;
    double migration_max_err = 0.0;
    int replay_ready = 0;
    uint8_t *checkpoint = NULL;
    size_t checkpoint_size = 0;
    float *replay_logits = NULL;
    uint64_t round_trips = 0;
    uint8_t *sbuf = NULL;
    float *obs = NULL;
    float *logits = NULL;
    uint8_t hdr[16];
    if (fread(hdr, 1, 16, fp) != 16 || memcmp(hdr, "PTRC", 4) != 0) {
        fprintf(stderr, "error: invalid PTRC trace header\n");
        goto done;
    }

    uint32_t n_eps   = read_u32_le(hdr + 4);
    uint32_t in_dim  = read_u32_le(hdr + 8);
    uint32_t out_dim = read_u32_le(hdr + 12);
    if (in_dim != m.in_dim || out_dim != m.out_dim) {
        fprintf(stderr, "error: dim mismatch (trace %u->%u vs model %u->%u)\n",
                in_dim, out_dim, m.in_dim, m.out_dim);
        goto done;
    }

    size_t step_bytes = (size_t)(in_dim + out_dim) * 4u + 4u;
    sbuf = (uint8_t *)malloc(step_bytes);
    obs = (float *)malloc((size_t)in_dim * sizeof(float));
    logits = (float *)malloc((size_t)out_dim * sizeof(float));
    if (!sbuf || !obs || !logits) {
        fprintf(stderr, "error: out of memory\n");
        goto done;
    }

    if (resume_every) {
        if (migrate && mode != resume_mode) {
            st = pico_load_file(model_path, resume_mode, 1, &destination);
            if (st != PICO_OK) {
                fprintf(stderr, "error: destination model load failed: %s\n", pico_strerror(st));
                goto done;
            }
            destination_ready = 1;
            if (memcmp(m.sha256, destination.sha256, sizeof(m.sha256)) != 0) {
                fprintf(stderr, "error: destination model digest differs from source\n");
                goto done;
            }
        }
        st = init_cli_agent(&replay, destination_ready ? &destination : &m, compact);
        if (st != PICO_OK) {
            fprintf(stderr, "error: replay agent init failed: %s\n", pico_strerror(st));
            goto done;
        }
        replay_ready = 1;
        checkpoint_size = pico_agent_checkpoint_size(&replay);
        if (!checkpoint_size) {
            fprintf(stderr, "error: checkpoint size unavailable\n");
            goto done;
        }
        checkpoint = (uint8_t *)malloc(checkpoint_size);
        replay_logits = (float *)malloc((size_t)out_dim * sizeof(float));
        if (!checkpoint || !replay_logits) {
            fprintf(stderr, "error: could not allocate replay storage\n");
            goto done;
        }
    }

    uint64_t total_steps = 0;
    uint64_t action_matches = 0;
    double max_abs_err = 0.0;
    double sum_abs_err = 0.0;
    uint64_t failed_steps = 0, failed_logits = 0;
    uint32_t worst_episode = 0, worst_step = 0, worst_index = 0;
    int mismatch_reported = 0;

    for (uint32_t ep = 0; ep < n_eps; ep++) {
        uint8_t eh[12];
        if (fread(eh, 1, sizeof(eh), fp) != sizeof(eh)) {
            fprintf(stderr, "error: could not read trace episode %u header\n", ep + 1u);
            goto done;
        }
        uint32_t n_steps = read_u32_le(eh + 4);
        pico_agent_reset(&ag);
        if (replay_ready) pico_agent_reset(&replay);

        for (uint32_t s = 0; s < n_steps; s++) {
            if (fread(sbuf, 1, step_bytes, fp) != step_bytes) {
                fprintf(stderr, "error: could not read trace episode %u step %u\n",
                        ep + 1u, s + 1u);
                goto done;
            }
            for (uint32_t i = 0; i < in_dim; i++) {
                obs[i] = read_f32_le(sbuf + (size_t)i * 4u);
                if (!isfinite(obs[i])) {
                    fprintf(stderr, "error: non-finite observation %u at episode %u step %u\n",
                            i, ep + 1u, s + 1u);
                    goto done;
                }
            }
            uint32_t ref_act = read_u32_le(sbuf + (size_t)(in_dim + out_dim) * 4u);
            if (ref_act >= out_dim) {
                fprintf(stderr, "error: reference action %u out of range at episode %u step %u\n",
                        ref_act, ep + 1u, s + 1u);
                goto done;
            }

            if (replay_ready) {
                if (s && s % resume_every == 0) {
                    st = pico_agent_export_checkpoint(migrate ? &ag : &replay, checkpoint, checkpoint_size);
                    if (st == PICO_OK) {
                        pico_agent_reset(&replay);
                        st = pico_agent_import_checkpoint(&replay, checkpoint, checkpoint_size);
                    }
                    if (st != PICO_OK) {
                        fprintf(stderr, "error: checkpoint replay failed at episode %u step %u: %s\n",
                                ep + 1u, s + 1u, pico_strerror(st));
                        goto done;
                    }
                    round_trips++;
                }
            }
            int act = pico_agent_step(&ag, obs, logits);
            if (replay_ready) {
                int replay_act = pico_agent_step(&replay, obs, replay_logits);
                int exact = memcmp(replay_logits, logits, (size_t)out_dim * sizeof(float)) == 0;
                int mismatch = replay_act != act || (!migrate && !exact);
                if (migrate) {
                    for (uint32_t j = 0; j < out_dim; j++) {
                        if (!isfinite(replay_logits[j]) || !isfinite(logits[j])) {
                            mismatch = 1;
                            break;
                        }
                        double err = fabs((double)replay_logits[j] - (double)logits[j]);
                        if (err > migration_max_err) migration_max_err = err;
                        if (err > tol) mismatch = 1;
                    }
                }
                if (exact && replay_act == act) bit_matches++;
                if (mismatch) {
                    fprintf(stderr, "mismatch: checkpoint replay at episode %u step %u\n",
                            ep + 1u, s + 1u);
                    rc = 2;
                    goto done;
                }
            }
            int failed = (uint32_t)act != ref_act;
            if (!failed) {
                action_matches++;
            } else if (!mismatch_reported) {
                fprintf(stderr, "mismatch at episode %u step %u: action %d, expected %u\n",
                        ep + 1u, s + 1u, act, ref_act);
                mismatch_reported = 1;
            }
            for (uint32_t j = 0; j < out_dim; j++) {
                float ref_l = read_f32_le(sbuf + (size_t)(in_dim + j) * 4u);
                if (!isfinite(ref_l)) {
                    fprintf(stderr, "error: non-finite reference logit %u at episode %u step %u\n",
                            j, ep + 1u, s + 1u);
                    goto done;
                }
                if (!isfinite(logits[j])) {
                    fprintf(stderr, "error: non-finite model logit %u at episode %u step %u\n",
                            j, ep + 1u, s + 1u);
                    rc = 2;
                    goto done;
                }
                double err = fabs((double)logits[j] - (double)ref_l);
                if (!worst_episode || err > max_abs_err) {
                    max_abs_err = err;
                    worst_episode = ep + 1u;
                    worst_step = s + 1u;
                    worst_index = j;
                }
                if (err > tol) {
                    failed = 1;
                    failed_logits++;
                }
                if (err > tol && !mismatch_reported) {
                    fprintf(stderr, "mismatch at episode %u step %u: logit %u error %.3e exceeds %.3e\n",
                            ep + 1u, s + 1u, j, err, tol);
                    mismatch_reported = 1;
                }
                sum_abs_err += err;
            }
            failed_steps += failed;
            total_steps++;
        }
    }

    if (fgetc(fp) != EOF) {
        fprintf(stderr, "error: trailing data after last trace episode\n");
        goto done;
    }
    if (ferror(fp)) {
        fprintf(stderr, "error: could not read end of trace\n");
        goto done;
    }
    if (total_steps == 0) {
        fprintf(stderr, "error: trace contains no steps\n");
        goto done;
    }
    if (migrate && !round_trips) {
        fprintf(stderr, "error: --resume-mode requires at least one checkpoint transfer; use a shorter interval\n");
        goto done;
    }
    double mean_abs_err = sum_abs_err / ((double)total_steps * (double)out_dim);
    double act_pct = 100.0 * (double)action_matches / (double)total_steps;
    int pass = (action_matches == total_steps) && (max_abs_err <= tol);

    if (json) {
        printf("{\"model_sha256\":\"");
        print_hex(m.sha256, sizeof(m.sha256));
        printf("\",\"mode\":\"%s\",\"workspace\":\"%s\",\"episodes\":%u,"
               "\"steps\":%llu,\"action_matches\":%llu,\"failed_steps\":%llu,"
               "\"failed_logits\":%llu,\"tolerance\":%.17g,\"max_logit_err\":%.17g,"
               "\"mean_logit_err\":%.17g,\"worst_logit\":{\"episode\":%u,"
               "\"step\":%u,\"index\":%u},\"status\":\"%s\"",
               pico_mode_name(mode), compact ? "compact" : "standard", n_eps,
               (unsigned long long)total_steps, (unsigned long long)action_matches,
               (unsigned long long)failed_steps, (unsigned long long)failed_logits,
               tol, max_abs_err, mean_abs_err, worst_episode, worst_step, worst_index,
               pass ? "PASS" : "FAIL");
        if (migrate)
            printf(",\"checkpoint_replay\":{\"interval\":%u,\"round_trips\":%llu,"
                   "\"bit_matches\":%llu,\"compared_steps\":%llu,\"destination_mode\":\"%s\","
                   "\"max_logit_err\":%.17g}", resume_every, (unsigned long long)round_trips,
                   (unsigned long long)bit_matches, (unsigned long long)total_steps,
                   resume_mode == PICO_MODE_MMAP_STREAM ? "mmap" : pico_mode_name(resume_mode),
                   migration_max_err);
        else if (resume_every)
            printf(",\"checkpoint_replay\":{\"interval\":%u,\"round_trips\":%llu,"
                   "\"bit_matches\":%llu}", resume_every, (unsigned long long)round_trips,
                   (unsigned long long)total_steps);
        printf("}\n");
    } else {
        printf("mode:           %s\n", pico_mode_name(mode));
        if (compact) printf("workspace:      compact\n");
        printf("episodes:       %u\n", n_eps);
        printf("steps:          %llu\n", (unsigned long long)total_steps);
        printf("action_parity:  %llu/%llu (%.2f%%)\n",
               (unsigned long long)action_matches, (unsigned long long)total_steps, act_pct);
        printf("max_logit_err:  %.3e (tol %.1e)\n", max_abs_err, tol);
        printf("mean_logit_err: %.3e\n", mean_abs_err);
        if (migrate)
            printf("migration:     %s -> %s; %llu transfers; %llu/%llu bit matches; max logit delta %.3e\n",
                   pico_mode_name(mode), pico_mode_name(resume_mode), (unsigned long long)round_trips,
                   (unsigned long long)bit_matches, (unsigned long long)total_steps, migration_max_err);
        else if (resume_every)
            printf("replay:         %llu bit matches; %llu checkpoint round trips\n",
                   (unsigned long long)total_steps, (unsigned long long)round_trips);
        printf("status:         %s\n", pass ? "PASS" : "FAIL");
    }
    if (fflush(stdout) != 0 || ferror(stdout)) {
        fprintf(stderr, "error: failed to write verification report\n");
        goto done;
    }
    rc = pass ? 0 : 2;

done:
    free(checkpoint);
    free(replay_logits);
    if (replay_ready) pico_agent_free(&replay);
    if (destination_ready) pico_model_free(&destination);
    free(sbuf);
    free(obs);
    free(logits);
    fclose(fp);
    pico_agent_free(&ag);
    pico_model_free(&m);
    return rc;
}

static int compare_times(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static int cmd_bench(const char *path, pico_mode_t mode, int compact, int iters,
                     int warmup, int samples, int json) {
    pico_model_t m;
    double t0 = now_sec();
    pico_status_t st = pico_load_file(path, mode, 1, &m);
    double load_ms = (now_sec() - t0) * 1000.0;
    if (st != PICO_OK) {
        fprintf(stderr, "error: load failed: %s\n", pico_strerror(st));
        return 1;
    }

    pico_agent_t ag;
    st = init_cli_agent(&ag, &m, compact);
    if (st != PICO_OK) {
        fprintf(stderr, "error: init failed: %s\n", pico_strerror(st));
        pico_model_free(&m);
        return 1;
    }

    float *obs = (float *)calloc(m.in_dim, sizeof(float));
    if (!obs) {
        pico_agent_free(&ag);
        pico_model_free(&m);
        return 1;
    }
    for (uint32_t i = 0; i < m.in_dim; i++) {
        obs[i] = 0.01f * (float)((i % 7u) + 1u);
    }

    int rc = 1;
    double *times = malloc((size_t)samples * sizeof(*times));
    if (!times) {
        fprintf(stderr, "error: cannot allocate benchmark samples\n");
        goto done;
    }
    unsigned long long checksum = 0;
    for (int sample = 0; sample < samples; sample++) {
        pico_agent_reset(&ag);
        volatile unsigned long long sink = 0;
        for (int i = 0; i < warmup; i++) sink += pico_agent_step(&ag, obs, NULL);

        double start = now_sec();
        for (int i = 0; i < iters; i++) sink += pico_agent_step(&ag, obs, NULL);
        double elapsed = now_sec() - start;
        if (t0 < 0 || load_ms < 0 || start < 0 || !(elapsed > 0)) {
            fprintf(stderr, "error: invalid benchmark timing, check clock or increase --iters\n");
            goto done;
        }
        if (sample && sink != checksum) {
            fprintf(stderr, "error: inconsistent action checksum in sample %d\n", sample + 1);
            goto done;
        }
        checksum = sink;
        times[sample] = elapsed * 1e6 / iters;
    }
    long rss = peak_rss_kb();
    qsort(times, (size_t)samples, sizeof(*times), compare_times);
    double us_per_step = (times[(samples - 1) / 2] + times[samples / 2]) / 2.0;
    double steps_per_sec = 1e6 / us_per_step;
    /* Nearest rank over sample means, not individual step latencies. */
    double p95 = times[samples - 1 - samples / 20];

    if (json) {
        printf("{\"model_sha256\":\"");
        print_hex(m.sha256, sizeof(m.sha256));
        printf("\",\"mode\":\"%s\",\"workspace\":\"%s\",\"file_bytes\":%zu,"
               "\"weight_bytes\":%zu,\"state_bytes\":%zu,\"load_ms\":%.17g,"
               "\"iters\":%d,\"warmup\":%d,\"samples\":%d,\"median_us\":%.17g,"
               "\"p95_us\":%.17g,\"steps_per_sec\":%.17g,\"peak_rss_kb\":%ld,"
               "\"sink_checksum\":%llu,\"sorted_sample_us\":[",
               pico_mode_name(mode), compact ? "compact" : "standard", m.file_bytes,
               pico_model_weight_bytes(&m), pico_agent_state_bytes(&ag), load_ms,
               iters, warmup, samples, us_per_step, p95, steps_per_sec, rss, checksum);
        for (int i = 0; i < samples; i++) printf("%s%.17g", i ? "," : "", times[i]);
        puts("]}");
    } else {
        printf("mode:           %s\n", pico_mode_name(mode));
        if (compact) printf("workspace:      compact\n");
        printf("file_bytes:     %zu B (%.2f KB)\n", m.file_bytes, (double)m.file_bytes / 1024.0);
        printf("weight_ram:     %zu B (%.2f KB)\n",
               pico_model_weight_bytes(&m), (double)pico_model_weight_bytes(&m) / 1024.0);
        printf("state_ram:      %zu B (%.2f KB)\n",
               pico_agent_state_bytes(&ag), (double)pico_agent_state_bytes(&ag) / 1024.0);
        printf("load_ms:        %.3f ms\n", load_ms);
        printf("iters:          %d\n", iters);
        printf("step_us_b1:     %.3f us/step (%.0f steps/sec)\n", us_per_step, steps_per_sec);
        printf("peak_rss_kb:    %ld KB (%.2f MB)\n", rss, (double)rss / 1024.0);
        printf("sink_checksum:  %llu\n", checksum);
        if (samples > 1 || warmup != 200) {
            printf("warmup:         %d steps per sample\n", warmup);
            printf("samples:        %d (step_us_b1 is the median)\n", samples);
            printf("sample_us:      min %.3f, p95 %.3f, max %.3f us/step\n",
                   times[0], p95, times[samples - 1]);
        }
    }
    if (fflush(stdout) != 0 || ferror(stdout)) {
        fprintf(stderr, "error: failed to write benchmark report\n");
        goto done;
    }
    rc = 0;
done:
    free(times);
    free(obs);
    pico_agent_free(&ag);
    pico_model_free(&m);
    return rc;
}

/* ------------------------------------------------------------------------
 * run: stream observations from stdin (whitespace separated floats, in_dim per
 * step) and print "action logit0 logit1 ..." per step. Agent starts reset.
 * ------------------------------------------------------------------------ */

/* Agent state file: "PSTA" | u32 state_dim (LE) | state_dim x f32 (LE). */
static void write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static int save_agent_state(const pico_agent_t *ag, const char *path) {
    size_t dim = pico_agent_state_dim(ag);
    size_t nbytes = 8u + dim * 4u;
    uint8_t *buf = (uint8_t *)malloc(nbytes);
    float *sv = (float *)malloc(dim * sizeof(float));
    FILE *fp = NULL;
    int ok = 0;

    if (buf && sv && pico_agent_get_state(ag, sv, dim) == PICO_OK) {
        memcpy(buf, "PSTA", 4);
        write_u32_le(buf + 4, (uint32_t)dim);
        for (size_t i = 0; i < dim; i++) {
            uint32_t bits;
            memcpy(&bits, &sv[i], sizeof(bits));
            write_u32_le(buf + 8u + i * 4u, bits);
        }
        fp = fopen(path, "wb");
        if (fp) {
            ok = (fwrite(buf, 1, nbytes, fp) == nbytes);
            if (fclose(fp) != 0) ok = 0;
        }
    }
    free(buf);
    free(sv);
    if (!ok) fprintf(stderr, "error: failed to save state to %s\n", path);
    return ok ? 0 : 1;
}

/* Stage checked snapshots next to their destination so a failed write never
 * truncates an existing checkpoint and readers see only complete files. */
static int write_checkpoint_file(const char *path, const uint8_t *buf, size_t len) {
    size_t suffix_space = sizeof(".tmp.0000000000");
    size_t path_len = strlen(path);
    if (path_len > SIZE_MAX - suffix_space) return 0;
    size_t cap = path_len + suffix_space;
    char *staged = (char *)malloc(cap);
    if (!staged) return 0;
    int ok = 0;

#ifdef _WIN32
    snprintf(staged, cap, "%s.tmp.%lu", path, (unsigned long)GetCurrentProcessId());
    HANDLE file = CreateFileA(staged, GENERIC_WRITE, 0, NULL, CREATE_NEW,
                              FILE_ATTRIBUTE_NORMAL, NULL);
    if (file != INVALID_HANDLE_VALUE) {
        DWORD written = 0;
        ok = len <= MAXDWORD && WriteFile(file, buf, (DWORD)len, &written, NULL)
            && written == (DWORD)len;
        if (!CloseHandle(file)) ok = 0;
        if (ok) ok = MoveFileExA(staged, path, MOVEFILE_REPLACE_EXISTING) != 0;
        if (!ok) DeleteFileA(staged);
    }
#else
    snprintf(staged, cap, "%s.tmp.XXXXXX", path);
    int fd = mkstemp(staged);
    if (fd >= 0) {
        FILE *fp = fdopen(fd, "wb");
        if (fp) {
            ok = fwrite(buf, 1, len, fp) == len;
            if (fclose(fp) != 0) ok = 0;
        } else {
            close(fd);
        }
        if (ok) ok = rename(staged, path) == 0;
        if (!ok) remove(staged);
    }
#endif
    free(staged);
    return ok;
}

static int save_agent_checkpoint(const pico_agent_t *ag, const char *path) {
    size_t size = pico_agent_checkpoint_size(ag);
    uint8_t *buf = size ? (uint8_t *)malloc(size) : NULL;
    int ok = buf && pico_agent_export_checkpoint(ag, buf, size) == PICO_OK
        && write_checkpoint_file(path, buf, size);
    free(buf);
    if (!ok) fprintf(stderr, "error: failed to save checkpoint to %s\n", path);
    return ok ? 0 : 1;
}

static pico_status_t import_legacy_state(pico_agent_t *ag, const uint8_t *buf, size_t len) {
    size_t dim = pico_agent_state_dim(ag);
    if (len != 8u + dim * 4u || memcmp(buf, "PSTA", 4) != 0 ||
        read_u32_le(buf + 4u) != dim) {
        return PICO_ERR_CHECKPOINT_FORMAT;
    }
    float *sv = (float *)malloc(dim * sizeof(float));
    if (!sv) return PICO_ERR_NOMEM;
    for (size_t i = 0; i < dim; i++) {
        sv[i] = read_f32_le(buf + 8u + i * 4u);
    }
    pico_status_t st = pico_agent_set_state(ag, sv, dim);
    free(sv);
    return st;
}

static int load_agent_state(pico_agent_t *ag, const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "error: cannot open state file %s\n", path);
        return 1;
    }

    size_t max_size = pico_agent_checkpoint_size(ag);
    uint8_t *buf = (uint8_t *)malloc(max_size + 1u);
    pico_status_t st;
    if (!buf) {
        st = PICO_ERR_NOMEM;
    } else {
        size_t got = fread(buf, 1, max_size + 1u, fp);
        if (ferror(fp)) {
            st = PICO_ERR_IO;
        } else if (got > max_size) {
            st = PICO_ERR_CHECKPOINT_FORMAT;
        } else if (got >= 4u && memcmp(buf, "PST2", 4) == 0) {
            st = pico_agent_import_checkpoint(ag, buf, got);
        } else {
            st = import_legacy_state(ag, buf, got);
        }
    }
    fclose(fp);
    free(buf);
    if (st != PICO_OK) fprintf(stderr, "error: cannot load state file %s: %s\n", path, pico_strerror(st));
    return st == PICO_OK ? 0 : 1;
}

static int cmd_run(const char *model_path, pico_mode_t mode, int compact, int actions_only,
                   const char *load_state, const char *save_state, const char *save_checkpoint) {
    pico_model_t m;
    pico_agent_t ag;
    pico_status_t st = pico_load_file(model_path, mode, 1, &m);
    if (st != PICO_OK) {
        fprintf(stderr, "error: failed to load %s: %s\n", model_path, pico_strerror(st));
        return 1;
    }
    st = init_cli_agent(&ag, &m, compact);
    if (st != PICO_OK) {
        fprintf(stderr, "error: failed to init agent: %s\n", pico_strerror(st));
        pico_model_free(&m);
        return 1;
    }

    if (load_state && load_agent_state(&ag, load_state) != 0) {
        pico_agent_free(&ag);
        pico_model_free(&m);
        return 1;
    }

    float *obs = (float *)malloc((size_t)m.in_dim * sizeof(float));
    float *logits = (float *)malloc((size_t)m.out_dim * sizeof(float));
    int rc = 0;

    if (!obs || !logits) {
        fprintf(stderr, "error: out of memory\n");
        rc = 1;
    } else if (m.in_dim == 0u) {
        fprintf(stderr, "error: model has zero input dimension\n");
        rc = 1;
    } else {
        for (;;) {
            uint32_t i;
            int got = 1;
            for (i = 0; i < m.in_dim; i++) {
                got = scanf("%f", &obs[i]);
                if (got != 1) break;
            }
            if (i == m.in_dim) {
                int act = pico_agent_step(&ag, obs, logits);
                if (act < 0) {
                    fprintf(stderr, "error: agent step failed\n");
                    rc = 1;
                    break;
                }
                printf("%d", act);
                if (!actions_only) {
                    for (uint32_t j = 0; j < m.out_dim; j++) {
                        printf(" %.9g", (double)logits[j]);
                    }
                }
                putchar('\n');
                /* Flush per step so piped/streaming consumers get results immediately. */
                if (fflush(stdout) != 0 || ferror(stdout)) {
                    fprintf(stderr, "error: failed to write to stdout\n");
                    rc = 1;
                    break;
                }
                continue;
            }
            if (got == EOF && ferror(stdin)) {
                fprintf(stderr, "error: failed to read from stdin\n");
                rc = 1;
                break;
            }
            if (i == 0 && got == EOF) break; /* clean end of input */
            fprintf(stderr, "error: expected %u floats per step; malformed or truncated input\n",
                    m.in_dim);
            rc = 1;
            break;
        }
    }

    if (rc == 0) {
        if (save_state) rc = save_agent_state(&ag, save_state);
        if (save_checkpoint) rc = save_agent_checkpoint(&ag, save_checkpoint);
    }

    free(obs);
    free(logits);
    pico_agent_free(&ag);
    pico_model_free(&m);
    return rc;
}

/* ------------------------------------------------------------------------
 * selftest helpers
 * ------------------------------------------------------------------------ */

static uint32_t st_rng_next(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

/* Uniform float in [-1, 1) */
static float st_rng_unit(uint32_t *s) {
    return (float)(int32_t)(st_rng_next(s) >> 8) / 8388608.0f - 1.0f;
}

static int st_sha_check(const char *label, const uint8_t *msg, size_t len, const char *want_hex) {
    static const char hexd[] = "0123456789abcdef";
    uint8_t d[32];
    char got[65];
    pico_sha256(msg, len, d);
    for (int i = 0; i < 32; i++) {
        got[2 * i]     = hexd[d[i] >> 4];
        got[2 * i + 1] = hexd[d[i] & 0x0Fu];
    }
    got[64] = '\0';
    if (strcmp(got, want_hex) != 0) {
        fprintf(stderr, "FAIL: SHA-256 vector '%s': got %s\n", label, got);
        return 1;
    }
    return 0;
}

static int selftest_sha256_vectors(void) {
    static const char kTwoBlock[] = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    uint8_t *mil = (uint8_t *)malloc(1000000u);
    int rc = 0;
    if (!mil) {
        fprintf(stderr, "FAIL: out of memory (SHA-256 vectors)\n");
        return 1;
    }
    memset(mil, 'a', 1000000u);
    rc |= st_sha_check("empty", (const uint8_t *)"", 0u,
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    rc |= st_sha_check("448-bit", (const uint8_t *)kTwoBlock, sizeof(kTwoBlock) - 1u,
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    rc |= st_sha_check("1M x 'a'", mil, 1000000u,
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
    free(mil);
    if (rc) return 1;
    printf("[PASS] SHA-256 NIST vectors (empty, 448-bit two-block padding, 1,000,000 x 'a')\n");
    return 0;
}

/* Independent exact reference: value = (-1)^s * (e ? (1024+f) * 2^(e-25) : f * 2^-24) */
static int selftest_f16_exhaustive(void) {
    for (uint32_t h = 0; h <= 0xFFFFu; h++) {
        uint32_t s = h >> 15;
        uint32_t e = (h >> 10) & 0x1Fu;
        uint32_t f = h & 0x3FFu;
        float got = pico_f16_to_f32((uint16_t)h);
        uint32_t gb;
        int ok;
        memcpy(&gb, &got, sizeof(gb));
        if (e == 31u) {
            ok = (f == 0u) ? (gb == ((s << 31) | 0x7F800000u)) : (isnan(got) != 0);
        } else if (e == 0u && f == 0u) {
            ok = (gb == (s << 31)); /* +0 / -0 bit-exact */
        } else {
            float want = (e == 0u) ? ldexpf((float)f, -24)
                                   : ldexpf((float)(1024u + f), (int)e - 25);
            ok = (got == (s ? -want : want));
        }
        if (!ok) {
            fprintf(stderr, "FAIL: f16 decode mismatch for 0x%04x\n", (unsigned)h);
            return 1;
        }
    }
    printf("[PASS] IEEE-754 f16 -> f32 exhaustive check (all 65,536 encodings)\n");
    return 0;
}

static int selftest_api_contract(void) {
    pico_model_t m;
    pico_agent_t ag;
    uint8_t tiny[64];
    float f[1] = {0.0f};
    size_t n;

    memset(&m, 0, sizeof(m));
    memset(&ag, 0, sizeof(ag));
    memset(tiny, 0, sizeof(tiny));

    if (pico_load_buffer(NULL, 0u, PICO_MODE_FP32, 1, &m) != PICO_ERR_ARG ||
        pico_load_buffer(tiny, sizeof(tiny), PICO_MODE_FP32, 1, NULL) != PICO_ERR_ARG ||
        pico_load_file(NULL, PICO_MODE_FP32, 1, &m) != PICO_ERR_ARG ||
        pico_load_file("fixtures/__no_such_model__.pico", PICO_MODE_FP32, 1, &m) != PICO_ERR_IO ||
        pico_agent_init(NULL, &m) != PICO_ERR_ARG ||
        pico_agent_init(&ag, NULL) != PICO_ERR_ARG ||
        pico_agent_step(NULL, f, NULL) != -1 ||
        pico_agent_step(&ag, f, NULL) != -1 ||
        pico_agent_run_sequence(NULL, f, 1u, NULL, NULL) != PICO_ERR_ARG ||
        pico_agent_run_sequence(&ag, NULL, 0u, NULL, NULL) != PICO_ERR_ARG ||
        pico_agent_checkpoint_size(&ag) != 0u ||
        pico_agent_export_checkpoint(&ag, tiny, sizeof(tiny)) != PICO_ERR_ARG ||
        pico_agent_import_checkpoint(&ag, tiny, sizeof(tiny)) != PICO_ERR_ARG ||
        pico_agent_get_state(NULL, f, 1u) != PICO_ERR_ARG ||
        pico_agent_set_state(NULL, f, 1u) != PICO_ERR_ARG ||
        pico_agent_state_dim(NULL) != 0u ||
        pico_model_weight_bytes(NULL) != 0u ||
        pico_agent_state_bytes(NULL) != 0u ||
        pico_model_in_dim(NULL) != 0u ||
        pico_model_out_dim(NULL) != 0u ||
        pico_strerror(PICO_ERR_NOMEM) == NULL ||
        pico_version_string() == NULL) {
        fprintf(stderr, "FAIL: API argument-validation contract\n");
        return 1;
    }

    pico_model_free(NULL);
    pico_agent_free(NULL);
    pico_agent_reset(NULL);

    for (n = 0; n < sizeof(tiny); n++) {
        if (pico_load_buffer(tiny, n, PICO_MODE_FP32, 0, &m) == PICO_OK ||
            pico_load_buffer(tiny, n, PICO_MODE_PACKED, 1, &m) == PICO_OK) {
            fprintf(stderr, "FAIL: short buffer (%zu bytes) not rejected\n", n);
            return 1;
        }
    }

    memcpy(tiny, "PICO", 4);
    tiny[4] = 2u; /* unsupported format version */
    if (pico_load_buffer(tiny, sizeof(tiny), PICO_MODE_FP32, 0, &m) != PICO_ERR_UNSUPPORTED) {
        fprintf(stderr, "FAIL: unsupported version not reported\n");
        return 1;
    }
    tiny[4] = 1u;
    tiny[8] = tiny[9] = tiny[10] = tiny[11] = 0xFFu; /* absurd header length */
    if (pico_load_buffer(tiny, sizeof(tiny), PICO_MODE_FP32, 0, &m) != PICO_ERR_FORMAT) {
        fprintf(stderr, "FAIL: oversized header length not rejected\n");
        return 1;
    }

    printf("[PASS] API contract (NULL args, short buffers, bad version, bad header length)\n");
    return 0;
}

#define ST_STEPS 16u
#define ST_HALF   8u

static int selftest_sequence(pico_agent_t *ag, const float *obs,
                             const int *ref_actions, const float *ref_logits,
                             float *logits, float *final_state) {
    size_t nin = ag->model->in_dim;
    size_t nout = ag->model->out_dim;
    size_t state_bytes = pico_agent_state_dim(ag) * sizeof(float);
    int actions[ST_STEPS];

    memcpy(final_state, ag->h, state_bytes);
    for (size_t i = 0; i < ST_STEPS; i++) actions[i] = -1;
    for (size_t i = 0; i < ST_STEPS * nout; i++) logits[i] = 123.0f;
    if (pico_agent_run_sequence(ag, NULL, 0u, NULL, NULL) != PICO_OK ||
        pico_agent_run_sequence(ag, NULL, 1u, actions, logits) != PICO_ERR_ARG ||
        pico_agent_run_sequence(ag, obs, SIZE_MAX, actions, logits) != PICO_ERR_ARG ||
        actions[0] != -1 || logits[0] != 123.0f ||
        memcmp(ag->h, final_state, state_bytes) != 0) {
        fprintf(stderr, "FAIL: empty or invalid sequence changed state or outputs\n");
        return 1;
    }

    pico_agent_reset(ag);
    if (pico_agent_run_sequence(ag, obs, ST_STEPS, actions, logits) != PICO_OK ||
        memcmp(logits, ref_logits, ST_STEPS * nout * sizeof(float)) != 0 ||
        memcmp(ag->h, final_state, state_bytes) != 0) {
        fprintf(stderr, "FAIL: full sequence differs from single-step inference\n");
        return 1;
    }
    for (size_t i = 0; i < ST_STEPS; i++) {
        if (actions[i] != ref_actions[i]) {
            fprintf(stderr, "FAIL: full sequence produced a different action at step %zu\n", i);
            return 1;
        }
        actions[i] = -1;
    }

    pico_agent_reset(ag);
    if (pico_agent_run_sequence(ag, obs, ST_HALF, actions, NULL) != PICO_OK ||
        pico_agent_run_sequence(ag, obs + ST_HALF * nin, ST_STEPS - ST_HALF,
                                NULL, logits) != PICO_OK ||
        memcmp(logits, ref_logits + ST_HALF * nout,
               (ST_STEPS - ST_HALF) * nout * sizeof(float)) != 0 ||
        memcmp(ag->h, final_state, state_bytes) != 0) {
        fprintf(stderr, "FAIL: chunked sequence differs from single-step inference\n");
        return 1;
    }
    for (size_t i = 0; i < ST_HALF; i++) {
        if (actions[i] != ref_actions[i]) {
            fprintf(stderr, "FAIL: chunked sequence produced a different action at step %zu\n", i);
            return 1;
        }
    }

    pico_agent_reset(ag);
    if (pico_agent_run_sequence(ag, obs, ST_STEPS, NULL, NULL) != PICO_OK ||
        memcmp(ag->h, final_state, state_bytes) != 0) {
        fprintf(stderr, "FAIL: sequence without outputs produced a different final state\n");
        return 1;
    }

    pico_agent_t compact;
    if (pico_agent_init_compact(&compact, ag->model) != PICO_OK) {
        fprintf(stderr, "FAIL: compact agent initialization\n");
        return 1;
    }
    int match = pico_agent_run_sequence(&compact, obs, ST_STEPS, actions, logits) == PICO_OK &&
        memcmp(compact.h, final_state, state_bytes) == 0 &&
        memcmp(logits, ref_logits, ST_STEPS * nout * sizeof(float)) == 0;
    for (size_t i = 0; i < ST_STEPS; i++) {
        if (actions[i] != ref_actions[i]) match = 0;
    }
    pico_agent_free(&compact);
    if (!match) {
        fprintf(stderr, "FAIL: compact and standard inference differ\n");
        return 1;
    }
    return 0;
}

static int selftest_checkpoint(const pico_agent_t *source, pico_agent_t *target) {
    size_t size = pico_agent_checkpoint_size(source);
    uint8_t *buf = size ? (uint8_t *)calloc(size + 1u, 1) : NULL;
    if (!buf) {
        fprintf(stderr, "FAIL: could not allocate checkpoint buffer\n");
        return 1;
    }
    size_t state_bytes = pico_agent_state_dim(source) * sizeof(float);
    int rc = 1;
    buf[0] = 0xff;
    if (pico_agent_export_checkpoint(source, NULL, size) != PICO_ERR_ARG ||
        pico_agent_export_checkpoint(source, buf, size - 1u) != PICO_ERR_ARG ||
        buf[0] != 0xff ||
        pico_agent_export_checkpoint(source, buf, size + 1u) != PICO_OK ||
        buf[size] != 0u ||
        pico_agent_import_checkpoint(target, buf, size) != PICO_OK ||
        memcmp(target->h, source->h, state_bytes) != 0) {
        fprintf(stderr, "FAIL: checkpoint capacity or cross-mode round trip\n");
        goto done;
    }

    if (pico_agent_import_checkpoint(target, buf, size - 1u) != PICO_ERR_CHECKPOINT_FORMAT ||
        pico_agent_import_checkpoint(target, buf, size + 1u) != PICO_ERR_CHECKPOINT_FORMAT) {
        fprintf(stderr, "FAIL: checkpoint accepted invalid length\n");
        goto done;
    }
    buf[size - 33u] ^= 1u; /* Corrupt one state byte while retaining the checksum. */
    if (pico_agent_import_checkpoint(target, buf, size) != PICO_ERR_CHECKSUM) {
        fprintf(stderr, "FAIL: checkpoint accepted corrupted state\n");
        goto done;
    }

    buf[size - 33u] ^= 1u;
    buf[8] ^= 1u; /* Model digest differs while dimensions and checksum are valid. */
    pico_sha256(buf, size - 32u, buf + size - 32u);
    if (pico_agent_import_checkpoint(target, buf, size) != PICO_ERR_MODEL_MISMATCH ||
        memcmp(target->h, source->h, state_bytes) != 0) {
        fprintf(stderr, "FAIL: checkpoint accepted the wrong model or altered state on failure\n");
        goto done;
    }

    rc = 0;
done:
    free(buf);
    return rc;
}

static int selftest_session_checkpoint(const pico_agent_t *workspace, pico_agent_t *reference,
                                       float *state, size_t dim) {
    size_t size = pico_agent_checkpoint_size(workspace);
    size_t state_bytes = dim * sizeof(*state);
    uint8_t *buf = size ? (uint8_t *)malloc(size) : NULL;
    if (!buf) {
        fprintf(stderr, "FAIL: could not allocate session checkpoint buffer\n");
        return 1;
    }

    int rc = 1;
    buf[0] = 0xff;
    if (pico_agent_export_state_checkpoint(workspace, state, dim, buf, size - 1u) != PICO_ERR_ARG ||
        pico_agent_export_state_checkpoint(workspace, state, dim - 1u, buf, size) != PICO_ERR_ARG ||
        buf[0] != 0xff ||
        pico_agent_export_state_checkpoint(workspace, state, dim, buf, size) != PICO_OK) {
        fprintf(stderr, "FAIL: session checkpoint export or argument validation\n");
        goto done;
    }

    pico_agent_reset(reference);
    if (pico_agent_import_checkpoint(reference, buf, size) != PICO_OK ||
        memcmp(state, reference->h, state_bytes) != 0 ||
        pico_agent_export_checkpoint(reference, buf, size) != PICO_OK) {
        fprintf(stderr, "FAIL: session checkpoint could not restore ordinary agent\n");
        goto done;
    }
    memset(state, 0, state_bytes);
    if (pico_agent_import_state_checkpoint(workspace, state, dim, buf, size) != PICO_OK ||
        memcmp(state, reference->h, state_bytes) != 0) {
        fprintf(stderr, "FAIL: ordinary checkpoint could not restore session state\n");
        goto done;
    }

    for (size_t i = 0; i < dim; i++) state[i] = 123.0f;
    if (pico_agent_import_state_checkpoint(workspace, state, dim - 1u, buf, size) != PICO_ERR_ARG ||
        pico_agent_import_state_checkpoint(workspace, state, dim, buf, size - 1u) != PICO_ERR_CHECKPOINT_FORMAT) {
        fprintf(stderr, "FAIL: session checkpoint accepted wrong state dimension or length\n");
        goto done;
    }
    buf[size - 33u] ^= 1u;
    if (pico_agent_import_state_checkpoint(workspace, state, dim, buf, size) != PICO_ERR_CHECKSUM) {
        fprintf(stderr, "FAIL: session checkpoint accepted corrupted state\n");
        goto done;
    }
    buf[size - 33u] ^= 1u;
    buf[8] ^= 1u;
    pico_sha256(buf, size - 32u, buf + size - 32u);
    if (pico_agent_import_state_checkpoint(workspace, state, dim, buf, size) != PICO_ERR_MODEL_MISMATCH) {
        fprintf(stderr, "FAIL: session checkpoint accepted wrong model\n");
        goto done;
    }
    for (size_t i = 0; i < dim; i++) {
        if (state[i] != 123.0f) {
            fprintf(stderr, "FAIL: rejected session checkpoint changed state\n");
            goto done;
        }
    }
    rc = 0;
done:
    free(buf);
    return rc;
}

static int selftest_sessions(pico_agent_t *workspace, const float *obs) {
    pico_agent_t reference[2] = {{0}};
    size_t dim = pico_agent_state_dim(workspace);
    size_t nin = pico_model_in_dim(workspace->model);
    size_t nout = pico_model_out_dim(workspace->model);
    float *states = (float *)calloc(2u * dim, sizeof(float));
    float *logits = (float *)malloc(6u * nout * sizeof(float));
    float *internal_state = workspace->h;
    int rc = 1;

    if (!states || !logits || pico_agent_init(&reference[0], workspace->model) != PICO_OK ||
        pico_agent_init(&reference[1], workspace->model) != PICO_OK) {
        fprintf(stderr, "FAIL: could not allocate session test buffers or agents\n");
        goto done;
    }
    for (size_t i = 0; i < dim; i++) {
        internal_state[i] = -0.25f;
        states[dim + i] = reference[1].h[i] = 0.125f;
    }

    int actions[2] = {-1, -1};
    logits[0] = 123.0f;
    if (pico_agent_run_sequence_with_state(workspace, states, dim, NULL, 0u, NULL, NULL) != PICO_OK ||
        pico_agent_run_sequence_with_state(workspace, NULL, dim, obs, 1u, NULL, NULL) != PICO_ERR_ARG ||
        pico_agent_run_sequence_with_state(workspace, states, dim - 1u, obs, 1u, actions, logits) != PICO_ERR_ARG ||
        pico_agent_run_sequence_with_state(workspace, states, dim, NULL, 1u, actions, logits) != PICO_ERR_ARG ||
        pico_agent_run_sequence_with_state(workspace, states, dim, obs, SIZE_MAX, actions, logits) != PICO_ERR_ARG ||
        logits[0] != 123.0f || actions[0] != -1 ||
        memcmp(states, reference[0].h, dim * sizeof(float)) != 0) {
        fprintf(stderr, "FAIL: empty or invalid session sequence changed state or outputs\n");
        goto done;
    }

    float *expected = logits + 2u * nout;
    for (size_t step = 0; step < ST_STEPS; step += 2u) {
        size_t session = (step / 2u) % 2u;
        float *state = states + session * dim;
        pico_agent_t *agent = &reference[session];
        int expected_actions[2];
        if (pico_agent_run_sequence(agent, obs + step * nin, 2u, expected_actions, expected) != PICO_OK ||
            pico_agent_run_sequence_with_state(workspace, state, dim, obs + step * nin, 2u, actions, logits) != PICO_OK ||
            actions[0] != expected_actions[0] || actions[1] != expected_actions[1] ||
            memcmp(logits, expected, 2u * nout * sizeof(float)) != 0 ||
            memcmp(state, agent->h, dim * sizeof(float)) != 0) {
            fprintf(stderr, "FAIL: interleaved session %zu differs from ordinary agent\n", session);
            goto done;
        }
    }

    pico_session_sequence_t batch[] = {
        {states, dim, obs, 1u, actions, logits},
        {states + dim, dim, NULL, 0u, NULL, NULL},
        {states + dim, dim, obs + nin, SIZE_MAX, NULL, logits + nout},
        {states, dim, obs + 3u * nin, 1u, actions + 1, NULL}
    };
    size_t batch_count = sizeof(batch) / sizeof(batch[0]);
    actions[0] = -1;
    logits[0] = 123.0f;
    if (pico_agent_run_session_batch(workspace, NULL, 0u) != PICO_OK ||
        pico_agent_run_session_batch(NULL, NULL, 0u) != PICO_ERR_ARG ||
        pico_agent_run_session_batch(workspace, NULL, 1u) != PICO_ERR_ARG ||
        pico_agent_run_session_batch(workspace, batch, SIZE_MAX) != PICO_ERR_ARG ||
        pico_agent_run_session_batch(workspace, batch, batch_count) != PICO_ERR_ARG ||
        actions[0] != -1 || logits[0] != 123.0f ||
        memcmp(states, reference[0].h, dim * sizeof(float)) != 0 ||
        memcmp(states + dim, reference[1].h, dim * sizeof(float)) != 0) {
        fprintf(stderr, "FAIL: empty or invalid session batch changed state or outputs\n");
        goto done;
    }

    batch[2].n_steps = 2u;
    expected = logits + 3u * nout;
    int expected_actions[2];
    if (pico_agent_run_sequence(&reference[0], obs, 1u, expected_actions, expected) != PICO_OK ||
        pico_agent_run_sequence(&reference[1], obs + nin, 2u, NULL, expected + nout) != PICO_OK ||
        pico_agent_run_sequence(&reference[0], obs + 3u * nin, 1u, expected_actions + 1, NULL) != PICO_OK ||
        pico_agent_run_session_batch(workspace, batch, batch_count) != PICO_OK ||
        actions[0] != expected_actions[0] || actions[1] != expected_actions[1] ||
        memcmp(logits, expected, 3u * nout * sizeof(float)) != 0 ||
        memcmp(states, reference[0].h, dim * sizeof(float)) != 0 ||
        memcmp(states + dim, reference[1].h, dim * sizeof(float)) != 0) {
        fprintf(stderr, "FAIL: session batch differs from separate sequences\n");
        goto done;
    }

    if (selftest_session_checkpoint(workspace, &reference[0], states, dim)) goto done;

    for (size_t i = 0; i < dim; i++) {
        if (workspace->h != internal_state || internal_state[i] != -0.25f) {
            fprintf(stderr, "FAIL: session API changed agent-owned recurrent state\n");
            goto done;
        }
    }
    rc = 0;
done:
    workspace->h = internal_state;
    free(states);
    free(logits);
    pico_agent_free(&reference[0]);
    pico_agent_free(&reference[1]);
    return rc;
}

/* FP32 vs PACKED agreement, deterministic reset, state snapshot/restore. */
static int selftest_agent_behaviour(const uint8_t *buf, size_t len) {
    pico_model_t mf, mp;
    pico_agent_t af, ap;
    float *obs = NULL, *la = NULL, *lb = NULL, *lp = NULL, *snap = NULL;
    int af_actions[ST_STEPS], ap_actions[ST_STEPS];
    uint32_t rng = 0xC0FFEE01u;
    size_t nin, nout, sd, i, s;
    int rc = 1;

    memset(&mf, 0, sizeof(mf));
    memset(&mp, 0, sizeof(mp));
    memset(&af, 0, sizeof(af));
    memset(&ap, 0, sizeof(ap));

    if (pico_load_buffer(buf, len, PICO_MODE_FP32, 1, &mf) != PICO_OK ||
        pico_load_buffer(buf, len, PICO_MODE_PACKED, 1, &mp) != PICO_OK ||
        pico_agent_init(&af, &mf) != PICO_OK ||
        pico_agent_init(&ap, &mp) != PICO_OK) {
        fprintf(stderr, "FAIL: could not load model/agents in both modes\n");
        goto done;
    }

    if (pico_model_in_dim(&mf) != mf.in_dim || pico_model_out_dim(&mf) != mf.out_dim ||
        pico_agent_state_dim(&af) != (size_t)af.state_dim) {
        fprintf(stderr, "FAIL: dimension accessors disagree with model/agent fields\n");
        goto done;
    }

    nin = mf.in_dim;
    nout = mf.out_dim;
    sd = af.state_dim;
    obs  = (float *)malloc(ST_STEPS * nin * sizeof(float));
    la   = (float *)malloc(ST_STEPS * nout * sizeof(float));
    lb   = (float *)malloc(ST_STEPS * nout * sizeof(float));
    lp   = (float *)malloc(ST_STEPS * nout * sizeof(float));
    snap = (float *)malloc(sd * sizeof(float));
    if (!obs || !la || !lb || !lp || !snap) {
        fprintf(stderr, "FAIL: out of memory (agent behaviour test)\n");
        goto done;
    }
    for (i = 0; i < ST_STEPS * nin; i++) obs[i] = st_rng_unit(&rng);

    /* 1. FP32 and PACKED must agree (loose tolerance; exact parity is checked by `verify`) */
    pico_agent_reset(&af);
    pico_agent_reset(&ap);
    for (s = 0; s < ST_STEPS; s++) {
        af_actions[s] = pico_agent_step(&af, obs + s * nin, la + s * nout);
        ap_actions[s] = pico_agent_step(&ap, obs + s * nin, lp + s * nout);
    }
    for (i = 0; i < ST_STEPS * nout; i++) {
        double err = fabs((double)la[i] - (double)lp[i]);
        double tol = 1e-3 * (1.0 + fabs((double)la[i]));
        if (!(err <= tol)) {
            fprintf(stderr, "FAIL: fp32/packed logits diverge at %zu (%g vs %g)\n",
                    i, (double)la[i], (double)lp[i]);
            goto done;
        }
    }

    if (selftest_sequence(&af, obs, af_actions, la, lb, snap) ||
        selftest_sequence(&ap, obs, ap_actions, lp, lb, snap)) {
        goto done;
    }
    printf("[PASS] Sequence inference (bit-exact actions, logits and state in both modes)\n");
    printf("[PASS] Compact inference (bit-exact replay, scratch %zu -> %zu floats)\n",
           pico_model_scratch_floats(&mf), pico_model_compact_scratch_floats(&mf));

    /* 2. reset must restore a bit-exact deterministic trajectory */
    pico_agent_reset(&af);
    for (s = 0; s < ST_STEPS; s++) {
        (void)pico_agent_step(&af, obs + s * nin, lb + s * nout);
    }
    if (memcmp(la, lb, ST_STEPS * nout * sizeof(float)) != 0) {
        fprintf(stderr, "FAIL: trajectory not deterministic after reset\n");
        goto done;
    }

    /* 3. snapshot at step ST_HALF, continue, wipe, restore, replay: bit-exact tail */
    pico_agent_reset(&af);
    for (s = 0; s < ST_HALF; s++) {
        (void)pico_agent_step(&af, obs + s * nin, lb + s * nout);
    }
    if (pico_agent_get_state(&af, snap, sd) != PICO_OK) {
        fprintf(stderr, "FAIL: pico_agent_get_state\n");
        goto done;
    }
    for (s = ST_HALF; s < ST_STEPS; s++) {
        (void)pico_agent_step(&af, obs + s * nin, lb + s * nout);
    }
    pico_agent_reset(&af);
    if (pico_agent_set_state(&af, snap, sd) != PICO_OK) {
        fprintf(stderr, "FAIL: pico_agent_set_state\n");
        goto done;
    }
    for (s = ST_HALF; s < ST_STEPS; s++) {
        (void)pico_agent_step(&af, obs + s * nin, lp + s * nout);
    }
    if (memcmp(lb + ST_HALF * nout, lp + ST_HALF * nout, ST_HALF * nout * sizeof(float)) != 0 ||
        memcmp(la + ST_HALF * nout, lp + ST_HALF * nout, ST_HALF * nout * sizeof(float)) != 0) {
        fprintf(stderr, "FAIL: state snapshot/restore did not reproduce trajectory\n");
        goto done;
    }
    if (pico_agent_get_state(&af, snap, sd + 1u) != PICO_ERR_ARG ||
        pico_agent_set_state(&af, snap, sd - 1u) != PICO_ERR_ARG) {
        fprintf(stderr, "FAIL: wrong-sized state not rejected\n");
        goto done;
    }
    if (selftest_checkpoint(&af, &ap) || selftest_checkpoint(&ap, &af)) goto done;

    printf("[PASS] Checkpoints (cross-mode restore, corruption and model mismatch)\n");
    if (selftest_sessions(&af, obs) || selftest_sessions(&ap, obs)) goto done;
    printf("[PASS] Shared agent sessions (bit-exact interleaving, batches and checkpoint exchange)\n");
    printf("[PASS] Agent behaviour (FP32/PACKED agreement, deterministic reset, state snapshot/restore)\n");
    rc = 0;

done:
    free(obs);
    free(la);
    free(lb);
    free(lp);
    free(snap);
    pico_agent_free(&af);
    pico_agent_free(&ap);
    pico_model_free(&mf);
    pico_model_free(&mp);
    return rc;
}

/* Truncations must always be rejected; random header/payload mutations (checksum
 * check disabled) must never crash the loader, nor a step on any accepted model. */
static int selftest_loader_robustness(const uint8_t *buf, size_t len) {
    uint32_t rng = 0x2545F491u;
    uint8_t *tmp = NULL;
    size_t i, body, hend;
    pico_model_t m;
    pico_status_t st;
    int rc = 1;

    if (len < 44u) {
        fprintf(stderr, "FAIL: model too small for robustness test\n");
        return 1;
    }
    tmp = (uint8_t *)malloc(len);
    if (!tmp) {
        fprintf(stderr, "FAIL: out of memory (robustness test)\n");
        return 1;
    }
    memcpy(tmp, buf, len);
    body = len - 32u;
    hend = (size_t)12u + (size_t)read_u32_le(buf + 8);
    if (hend > body) hend = body;

    for (i = 0; i < 403u; i++) {
        size_t n;
        if (i < 100u)       n = i;
        else if (i < 400u)  n = ((len - 1u) / 300u) * (i - 100u);
        else if (i == 400u) n = len - 1u;
        else if (i == 401u) n = len - 32u;
        else                n = len - 33u;
        if (n >= len) n = len - 1u;
        st = pico_load_buffer(tmp, n, (i & 1u) ? PICO_MODE_PACKED : PICO_MODE_FP32, 1, &m);
        if (st == PICO_OK) {
            pico_model_free(&m);
            fprintf(stderr, "FAIL: truncated buffer (%zu of %zu bytes) accepted\n", n, len);
            goto done;
        }
    }

    for (i = 0; i < 1000u; i++) {
        uint32_t r = st_rng_next(&rng);
        size_t pos = ((r & 3u) != 0u)
            ? (size_t)(st_rng_next(&rng) % (uint32_t)hend)
            : (size_t)(st_rng_next(&rng) % (uint32_t)body);
        uint8_t old = tmp[pos];
        tmp[pos] = (uint8_t)(st_rng_next(&rng) >> 11);
        st = pico_load_buffer(tmp, len, (i & 1u) ? PICO_MODE_PACKED : PICO_MODE_FP32, 0, &m);
        if (st == PICO_OK) {
            pico_agent_t ag;
            if (pico_agent_init(&ag, &m) == PICO_OK) {
                float *o = (float *)calloc((size_t)m.in_dim, sizeof(float));
                if (o) {
                    (void)pico_agent_step(&ag, o, NULL);
                    free(o);
                }
                pico_agent_free(&ag);
            }
            pico_model_free(&m);
        }
        tmp[pos] = old;
    }

    printf("[PASS] Loader robustness (403 truncations rejected, 1000 mutated buffers handled safely)\n");
    rc = 0;
done:
    free(tmp);
    return rc;
}

static int cmd_selftest(const char *model_path) {
    /* 1. SHA-256 NIST vector: SHA-256("abc") */
    uint8_t digest[32];
    static const uint8_t kAbcRef[32] = {
        0xba,0x78,0x16,0xbf, 0x8f,0x01,0xcf,0xea, 0x41,0x41,0x40,0xde, 0x5d,0xae,0x22,0x23,
        0xb0,0x03,0x61,0xa3, 0x96,0x17,0x7a,0x9c, 0xb4,0x10,0xff,0x61, 0xf2,0x00,0x15,0xad
    };
    pico_sha256((const uint8_t *)"abc", 3, digest);
    if (memcmp(digest, kAbcRef, 32) != 0) {
        fprintf(stderr, "FAIL: SHA-256('abc') mismatch\n");
        return 1;
    }
    printf("[PASS] SHA-256 NIST vector ('abc')\n");

    /* 2. IEEE-754 f16 edge cases */
    if (pico_f16_to_f32(0x0000u) != 0.0f ||
        pico_f16_to_f32(0x3c00u) != 1.0f ||
        pico_f16_to_f32(0xc000u) != -2.0f ||
        pico_f16_to_f32(0x7bffu) != 65504.0f ||
        fabsf(pico_f16_to_f32(0x0001u) - 5.960464477539063e-8f) > 1e-12f ||
        !isinf(pico_f16_to_f32(0x7c00u)) ||
        !isnan(pico_f16_to_f32(0x7e00u))) {
        fprintf(stderr, "FAIL: f16 edge case decode\n");
        return 1;
    }
    printf("[PASS] IEEE-754 f16 edge cases (0, 1, -2, max, min-subnormal, inf, nan)\n");

    /* 2b. Extended primitives: more SHA-256 vectors, exhaustive f16, API contract */
    if (selftest_sha256_vectors() != 0 ||
        selftest_f16_exhaustive() != 0 ||
        selftest_api_contract() != 0) {
        return 1;
    }

    /* 3. Corruption & format rejection tests against real .pico buffer */
    size_t len;
    uint8_t *buf = read_model_bytes(model_path, &len);
    if (!buf) {
        fprintf(stderr, "FAIL: read %s\n", model_path);
        return 1;
    }

    pico_model_t m;
    /* 3-pre: behavioural + robustness suites on the pristine buffer */
    if (selftest_agent_behaviour(buf, len) != 0 ||
        selftest_loader_robustness(buf, len) != 0) {
        free(buf);
        return 1;
    }

    /* 3e: Strategy-S4 zero-copy MMAP_STREAM parity (file mmap + borrowed buffer) */
    {
        pico_model_t m_pack, m_mmap, m_borr;
        pico_agent_t a_pack, a_mmap, a_borr;
        memset(&m_pack, 0, sizeof(m_pack));
        memset(&m_mmap, 0, sizeof(m_mmap));
        memset(&m_borr, 0, sizeof(m_borr));
        memset(&a_pack, 0, sizeof(a_pack));
        memset(&a_mmap, 0, sizeof(a_mmap));
        memset(&a_borr, 0, sizeof(a_borr));

        if (pico_load_file(model_path, PICO_MODE_PACKED, 1, &m_pack) != PICO_OK ||
            pico_load_file(model_path, PICO_MODE_MMAP_STREAM, 1, &m_mmap) != PICO_OK ||
            pico_load_buffer_borrowed(buf, len, PICO_MODE_MMAP_STREAM, 1, &m_borr) != PICO_OK ||
            pico_agent_init(&a_pack, &m_pack) != PICO_OK ||
            pico_agent_init(&a_mmap, &m_mmap) != PICO_OK ||
            pico_agent_init(&a_borr, &m_borr) != PICO_OK) {
            fprintf(stderr, "FAIL: could not load MMAP_STREAM models/agents\n");
            pico_agent_free(&a_pack); pico_agent_free(&a_mmap); pico_agent_free(&a_borr);
            pico_model_free(&m_pack); pico_model_free(&m_mmap); pico_model_free(&m_borr);
            free(buf); return 1;
        }
        size_t wb_pack = pico_model_weight_bytes(&m_pack);
        size_t wb_mmap = pico_model_weight_bytes(&m_mmap);
        size_t wb_borr = pico_model_weight_bytes(&m_borr);
        if (wb_mmap >= wb_pack || wb_borr != wb_mmap) {
            fprintf(stderr, "FAIL: MMAP_STREAM weight heap not strictly lower than PACKED (%zu vs %zu)\n",
                    wb_mmap, wb_pack);
            pico_agent_free(&a_pack); pico_agent_free(&a_mmap); pico_agent_free(&a_borr);
            pico_model_free(&m_pack); pico_model_free(&m_mmap); pico_model_free(&m_borr);
            free(buf); return 1;
        }
        float *in_vec = (float *)malloc((size_t)m_pack.in_dim * sizeof(float));
        float *l_pack = (float *)malloc((size_t)m_pack.out_dim * sizeof(float));
        float *l_mmap = (float *)malloc((size_t)m_pack.out_dim * sizeof(float));
        float *l_borr = (float *)malloc((size_t)m_pack.out_dim * sizeof(float));
        if (!in_vec || !l_pack || !l_mmap || !l_borr) {
            fprintf(stderr, "FAIL: OOM in MMAP_STREAM parity check\n");
            free(in_vec); free(l_pack); free(l_mmap); free(l_borr);
            pico_agent_free(&a_pack); pico_agent_free(&a_mmap); pico_agent_free(&a_borr);
            pico_model_free(&m_pack); pico_model_free(&m_mmap); pico_model_free(&m_borr);
            free(buf); return 1;
        }
        uint32_t mrng = 0x51A7E404u;
        for (int step = 0; step < 16; step++) {
            for (uint32_t j = 0; j < m_pack.in_dim; j++) in_vec[j] = st_rng_unit(&mrng);
            int ap_act = pico_agent_step(&a_pack, in_vec, l_pack);
            int am_act = pico_agent_step(&a_mmap, in_vec, l_mmap);
            int ab_act = pico_agent_step(&a_borr, in_vec, l_borr);
            if (ap_act != am_act || ap_act != ab_act ||
                memcmp(l_pack, l_mmap, (size_t)m_pack.out_dim * sizeof(float)) != 0 ||
                memcmp(l_pack, l_borr, (size_t)m_pack.out_dim * sizeof(float)) != 0) {
                fprintf(stderr, "FAIL: MMAP_STREAM not bit-exact with PACKED at step %d\n", step);
                free(in_vec); free(l_pack); free(l_mmap); free(l_borr);
                pico_agent_free(&a_pack); pico_agent_free(&a_mmap); pico_agent_free(&a_borr);
                pico_model_free(&m_pack); pico_model_free(&m_mmap); pico_model_free(&m_borr);
                free(buf); return 1;
            }
        }
        free(in_vec); free(l_pack); free(l_mmap); free(l_borr);
        pico_agent_free(&a_pack); pico_agent_free(&a_mmap); pico_agent_free(&a_borr);
        pico_model_free(&m_pack); pico_model_free(&m_mmap); pico_model_free(&m_borr);
        printf("[PASS] Strategy-S4 MMAP_STREAM bit-exact with PACKED (weight heap %zu B vs %zu B packed)\n",
               wb_mmap, wb_pack);
    }

    /* 3a: Valid load */
    if (pico_load_buffer(buf, len, PICO_MODE_PACKED, 1, &m) != PICO_OK) {
        fprintf(stderr, "FAIL: valid model rejected\n");
        free(buf); return 1;
    }
    pico_model_free(&m);

    /* 3b: Single-bit payload flip must trigger PICO_ERR_CHECKSUM */
    buf[len / 2] ^= 0x01u;
    if (pico_load_buffer(buf, len, PICO_MODE_PACKED, 1, &m) != PICO_ERR_CHECKSUM) {
        fprintf(stderr, "FAIL: 1-bit payload flip not caught by SHA-256\n");
        free(buf); return 1;
    }
    buf[len / 2] ^= 0x01u;
    printf("[PASS] 1-bit payload corruption rejected (PICO_ERR_CHECKSUM)\n");

    /* 3c: Bad magic must trigger PICO_ERR_FORMAT */
    buf[0] = 'X';
    if (pico_load_buffer(buf, len, PICO_MODE_PACKED, 1, &m) != PICO_ERR_FORMAT) {
        fprintf(stderr, "FAIL: bad magic not rejected\n");
        free(buf); return 1;
    }
    buf[0] = 'P';
    printf("[PASS] Bad magic rejected (PICO_ERR_FORMAT)\n");

    /* 3d: Truncated buffer must trigger PICO_ERR_FORMAT */
    if (pico_load_buffer(buf, 20, PICO_MODE_PACKED, 1, &m) != PICO_ERR_FORMAT) {
        fprintf(stderr, "FAIL: truncated file not rejected\n");
        free(buf); return 1;
    }
    printf("[PASS] Truncated buffer rejected (PICO_ERR_FORMAT)\n");

    free(buf);
    printf("ALL SELFTESTS PASSED\n");
    return 0;
}

static void usage(const char *prog) {
    fprintf(stderr,
        "Usage:\n"
        "  %s info     <model.pico> [--packed | --mmap | --rom] [--compact]\n"
        "  %s plan     <model.pico> [--rom] [--sessions N] [--workers N] [--checkpoint-per-session] [--io-steps N] [--reserve BYTES] [--budget BYTES [--capacity]] [--json]\n"
        "  %s embed    <model.pico> [--rom] [--sizes-only]\n"
        "  %s verify   <model.pico> <trace.bin> [--packed | --mmap | --rom] [--compact] [--tol 1e-5] [--resume-every N [--resume-mode fp32|packed|mmap|rom]] [--json]\n"
        "  %s bench    <model.pico> [--packed | --mmap | --rom] [--compact] [--iters 20000] [--warmup 200] [--samples N] [--json]\n"
        "  %s selftest <model.pico>\n",
        prog, prog, prog, prog, prog, prog);
    fprintf(stderr,
        "  %s run      <model.pico> [--packed | --mmap | --rom] [--compact] [--actions-only]\n"
        "              [--load-state f] [--save-state f | --save-checkpoint f]\n"
        "              (observation floats on stdin)\n"
        "  %s --version\n",
        prog, prog);
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--version") == 0) {
        printf("pico_runtime %s\n", pico_version_string());
        return 0;
    }
    if (argc < 3) {
        usage(argv[0]);
        return 1;
    }
    const char *cmd = argv[1];
    if (strcmp(cmd, "plan") == 0) return cmd_plan(argc, argv);
    if (strcmp(cmd, "embed") == 0) {
        pico_mode_t mode = PICO_MODE_MMAP_STREAM;
        int sizes_only = 0;
        for (int i = 3; i < argc; i++) {
            if (!sizes_only && strcmp(argv[i], "--sizes-only") == 0) {
                sizes_only = 1;
            } else if (mode != PICO_MODE_ROM && strcmp(argv[i], "--rom") == 0) {
                mode = PICO_MODE_ROM;
            } else {
                usage(argv[0]);
                return 1;
            }
        }
        return cmd_embed(argv[2], mode, sizes_only);
    }
    pico_mode_t mode = PICO_MODE_FP32;
    int compact = 0;
    int json = 0;
    double tol = 1e-5;
    int iters = 20000, warmup = 200, samples = 1;
    int bench = strcmp(cmd, "bench") == 0;
    int actions_only = 0;
    const char *load_state = NULL;
    const char *save_state = NULL;
    const char *save_checkpoint = NULL;

    int verify = strcmp(cmd, "verify") == 0;
    uint32_t resume_every = 0;
    int migrate = 0;
    pico_mode_t resume_mode = PICO_MODE_FP32;
    for (int i = verify ? 4 : 3; i < argc; i++) {
        if (strcmp(argv[i], "--packed") == 0) {
            mode = PICO_MODE_PACKED;
        } else if (strcmp(argv[i], "--mmap") == 0 || strcmp(argv[i], "--stream") == 0) {
            mode = PICO_MODE_MMAP_STREAM;
        } else if (strcmp(argv[i], "--rom") == 0) {
            mode = PICO_MODE_ROM;
        } else if ((verify || bench) && strcmp(argv[i], "--json") == 0) {
            json = 1;
        } else if (strcmp(argv[i], "--compact") == 0) {
            compact = 1;
        } else if (verify && strcmp(argv[i], "--resume-every") == 0) {
            size_t value;
            if (resume_every || ++i == argc || !parse_count(argv[i], &value) ||
                !value || value > UINT32_MAX) {
                fprintf(stderr, "error: --resume-every requires one positive uint32 interval\n");
                return 1;
            }
            resume_every = (uint32_t)value;
        } else if (verify && strcmp(argv[i], "--resume-mode") == 0) {
            if (migrate || ++i == argc) {
                fprintf(stderr, "error: --resume-mode requires exactly one destination mode\n");
                return 1;
            }
            if (strcmp(argv[i], "fp32") == 0) resume_mode = PICO_MODE_FP32;
            else if (strcmp(argv[i], "packed") == 0) resume_mode = PICO_MODE_PACKED;
            else if (strcmp(argv[i], "mmap") == 0) resume_mode = PICO_MODE_MMAP_STREAM;
            else if (strcmp(argv[i], "rom") == 0) resume_mode = PICO_MODE_ROM;
            else {
                fprintf(stderr, "error: --resume-mode must be fp32, packed, mmap or rom\n");
                return 1;
            }
            migrate = 1;
        } else if (strcmp(argv[i], "--tol") == 0) {
            if (i + 1 < argc) {
                char *end;
                const char *value = argv[++i];
                tol = strtod(value, &end);
                int parsed = end != value;
                while (isspace((unsigned char)*end)) end++;
                if (!verify || (parsed && *end == '\0' && isfinite(tol) && tol >= 0.0)) {
                    continue;
                }
            }
            if (verify) {
                fprintf(stderr, "error: --tol requires a finite non-negative number\n");
                return 1;
            }
        } else if (bench && strcmp(argv[i], "--iters") == 0) {
            char *end;
            if (++i == argc) {
                fprintf(stderr, "error: --iters requires an integer\n");
                return 1;
            }
            errno = 0;
            long value = strtol(argv[i], &end, 10);
            if (errno == ERANGE || end == argv[i] || *end || value > INT_MAX || value < INT_MIN) {
                fprintf(stderr, "error: invalid --iters value\n");
                return 1;
            }
            /* Preserve the original minimum of one timed iteration. */
            iters = value < 1 ? 1 : (int)value;
        } else if (bench && (strcmp(argv[i], "--warmup") == 0 ||
                             strcmp(argv[i], "--samples") == 0)) {
            const char *option = argv[i];
            int sampling = strcmp(option, "--samples") == 0;
            int limit = sampling ? 10000 : INT_MAX;
            size_t value;
            if (++i == argc || !parse_count(argv[i], &value) || value > (size_t)limit ||
                (!value && sampling)) {
                fprintf(stderr, "error: %s requires an integer from %d to %d\n", option, sampling, limit);
                return 1;
            }
            if (sampling) samples = (int)value;
            else warmup = (int)value;
        } else if (strcmp(argv[i], "--actions-only") == 0) {
            actions_only = 1;
        } else if (strcmp(argv[i], "--load-state") == 0 && i + 1 < argc) {
            load_state = argv[++i];
        } else if (strcmp(argv[i], "--save-state") == 0 && i + 1 < argc) {
            save_state = argv[++i];
        } else if (strcmp(argv[i], "--save-checkpoint") == 0 && strcmp(cmd, "run") == 0) {
            if (i + 1 == argc) {
                fprintf(stderr, "error: --save-checkpoint requires a file path\n");
                return 1;
            }
            save_checkpoint = argv[++i];
        }
    }

    if (strcmp(cmd, "info") == 0) {
        return cmd_info(argv[2], mode, compact);
    } else if (verify) {
        if (argc < 4) { usage(argv[0]); return 1; }
        if (migrate && !resume_every) {
            fprintf(stderr, "error: --resume-mode also requires --resume-every\n");
            return 1;
        }
        return cmd_verify(argv[2], argv[3], mode, compact, tol, json, resume_every,
                          migrate, resume_mode);
    } else if (bench) {
        return cmd_bench(argv[2], mode, compact, iters, warmup, samples, json);
    } else if (strcmp(cmd, "run") == 0) {
        if (save_state && save_checkpoint) {
            fprintf(stderr, "error: choose either --save-state or --save-checkpoint\n");
            return 1;
        }
        return cmd_run(argv[2], mode, compact, actions_only, load_state, save_state, save_checkpoint);
    } else if (strcmp(cmd, "selftest") == 0) {
        return cmd_selftest(argv[2]);
    } else {
        usage(argv[0]);
        return 1;
    }
}
