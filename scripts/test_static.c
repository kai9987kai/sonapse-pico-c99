/* Only the runtime translation unit redirects its allocators to these hooks. */
#include "../src/pico_runtime.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "%s:%d: %s failed\n", __FILE__, __LINE__, #expr); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

static int forbid_heap, heap_seen;

static void check_heap(void) {
    CHECK(!forbid_heap);
    heap_seen = 1;
}

void *test_malloc(size_t n)            { check_heap(); return malloc(n); }
void *test_calloc(size_t n, size_t s)  { check_heap(); return calloc(n, s); }
void *test_realloc(void *p, size_t n)  { check_heap(); return realloc(p, n); }
void test_free(void *p)                { check_heap(); free(p); }

static uint32_t read_word(FILE *fp) {
    uint8_t b[4];
    CHECK(fread(b, 1, sizeof(b), fp) == sizeof(b));
    return b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
}

static void checkpoint(const pico_model_t *m, const pico_agent_t *reference, float *state, size_t dim) {
    size_t size = pico_model_checkpoint_size(m);
    CHECK(size && size == pico_agent_checkpoint_size(reference));
    uint8_t saved[size + 1], expected[size];
    saved[size] = 0xa5;
    CHECK(pico_agent_export_checkpoint(reference, expected, size) == PICO_OK);
    CHECK(pico_model_export_state_checkpoint(m, state, dim, saved, size - 1) == PICO_ERR_ARG);
    CHECK(pico_model_export_state_checkpoint(m, state, dim, saved, size) == PICO_OK);
    CHECK(memcmp(saved, expected, size) == 0 && saved[size] == 0xa5);

    memset(state, 0, dim * sizeof(float));
    saved[size - 1] ^= 1u;
    CHECK(pico_model_import_state_checkpoint(m, state, dim, saved, size) == PICO_ERR_CHECKSUM);
    for (size_t i = 0; i < dim; i++) CHECK(state[i] == 0.0f);
    CHECK(pico_model_import_state_checkpoint(m, state, dim, expected, size) == PICO_OK);
    CHECK(memcmp(state, reference->h, dim * sizeof(float)) == 0);
}

/* Replay each PTRC episode in one batch call, comparing to ordinary streaming
 * inference over the same bytes. The CLI separately verifies reference logits. */
static void replay(const char *path, const pico_model_t *m, pico_agent_t *reference, int compact) {
    FILE *fp = fopen(path, "rb");
    char magic[4];
    CHECK(fp && fread(magic, 1, 4, fp) == 4 && memcmp(magic, "PTRC", 4) == 0);
    uint32_t episodes = read_word(fp);
    CHECK(episodes && read_word(fp) == m->in_dim && read_word(fp) == m->out_dim);
    size_t dim = pico_model_state_dim(m), full = pico_model_scratch_floats(m);
    CHECK(dim == reference->state_dim && full + dim == pico_agent_state_bytes(reference) / sizeof(float));
    size_t n = compact ? pico_model_compact_scratch_floats(m) : full;
    if (compact) CHECK(n > 0 && n < full);
    float state[dim + 1], scratch[n + 1];
    state[dim] = scratch[n] = -123.0f;
    for (uint32_t ep = 0; ep < episodes; ep++) {
        (void)read_word(fp); /* seed */
        uint32_t steps = read_word(fp);
        (void)read_word(fp); /* success */
        CHECK(steps && steps <= 30);
        float obs[steps * m->in_dim], logits[steps * m->out_dim], expected[m->out_dim];
        int actions[steps];
        for (uint32_t s = 0; s < steps; s++) {
            for (uint32_t i = 0; i < m->in_dim; i++) {
                uint32_t bits = read_word(fp);
                memcpy(&obs[s * m->in_dim + i], &bits, sizeof(bits));
            }
            for (uint32_t i = 0; i <= m->out_dim; i++) (void)read_word(fp); /* logits + action */
        }
        memset(state, 0, dim * sizeof(float));
        pico_session_sequence_t job = {state, dim, obs, steps, actions, logits};
        pico_status_t st = compact
            ? pico_model_run_session_batch_compact(m, scratch, n, &job, 1)
            : pico_model_run_session_batch(m, scratch, n, &job, 1);
        CHECK(st == PICO_OK);
        pico_agent_reset(reference);
        for (uint32_t s = 0; s < steps; s++) {
            CHECK(actions[s] == pico_agent_step(reference, obs + s * m->in_dim, expected));
            CHECK(memcmp(logits + s * m->out_dim, expected, sizeof(expected)) == 0);
        }
        CHECK(memcmp(state, reference->h, dim * sizeof(float)) == 0);
        checkpoint(m, reference, state, dim);
        CHECK(state[dim] == -123.0f && scratch[n] == -123.0f);
    }
    CHECK(fgetc(fp) == EOF && !ferror(fp));
    CHECK(fclose(fp) == 0);
}

static void reject_plan(const uint8_t *buf, size_t len, pico_status_t expected) {
    for (int rom = 0; rom <= 1; rom++) {
        pico_static_requirements_t req;
        memset(&req, 0xff, sizeof(req));
        pico_status_t st = rom
            ? pico_plan_buffer_static_mode(buf, len, PICO_MODE_ROM, 1, &req)
            : pico_plan_buffer_static(buf, len, 1, &req);
        CHECK(st == expected);
        CHECK(!req.tensor_count && !req.edge_count && !req.vector_floats && !req.state_floats);
        CHECK(!req.scratch_floats && !req.compact_scratch_floats && !req.checkpoint_bytes);
        CHECK(!req.input_floats && !req.output_floats);
    }
}

static void reject_size(const pico_static_requirements_t *req, size_t sessions,
                        size_t workers, int compact) {
    size_t bytes = 123;
    CHECK(pico_static_memory_bytes(req, sessions, workers, compact, &bytes) == PICO_ERR_ARG);
    CHECK(bytes == 0);
}

static void check_plan(const pico_static_requirements_t *req, const pico_model_t *ref) {
    CHECK(req->tensor_count == ref->n_tensors && req->edge_count == ref->n_edges);
    CHECK(req->vector_floats == pico_model_weight_bytes(ref) / sizeof(float));
    CHECK(req->input_floats == ref->in_dim && req->output_floats == ref->out_dim);
    CHECK(req->state_floats == pico_model_state_dim(ref));
    CHECK(req->scratch_floats == pico_model_scratch_floats(ref));
    CHECK(req->compact_scratch_floats == pico_model_compact_scratch_floats(ref));
    CHECK(req->checkpoint_bytes == pico_model_checkpoint_size(ref));

    size_t fixed = sizeof(*ref) + ref->n_tensors * sizeof(*ref->tensors) +
        ref->n_edges * (sizeof(*ref->edges) + sizeof(*ref->blk)) + pico_model_weight_bytes(ref);
    size_t session = req->state_floats * sizeof(float);
    for (int compact = 0; compact <= 1; compact++) {
        size_t worker = (compact ? req->compact_scratch_floats : req->scratch_floats) * sizeof(float);
        size_t bytes;
        CHECK(pico_static_memory_bytes(req, 7, 2, compact, &bytes) == PICO_OK);
        CHECK(bytes == fixed + 7 * session + 2 * worker);
        /* One more session overflows the sum even though its product fits. */
        size_t limit = (SIZE_MAX - fixed - worker) / session;
        CHECK(pico_static_memory_bytes(req, limit, 1, compact, &bytes) == PICO_OK);
        CHECK(bytes == fixed + limit * session + worker);
        reject_size(req, limit + 1, 1, compact);
        reject_size(req, SIZE_MAX, 1, compact);
        reject_size(req, 1, SIZE_MAX, compact);
    }
    CHECK(pico_static_memory_bytes(req, 1, 1, 0, NULL) == PICO_ERR_ARG);
    reject_size(NULL, 1, 1, 0);
    reject_size(req, 0, 1, 0);
    reject_size(req, 1, 0, 0);
    reject_size(req, 1, 1, 2);
}

/* Change one header byte and repair the digest to exercise model validation. */
static void change_header(uint8_t *buf, size_t len, const char *key, char last) {
    size_t n = strlen(key), pos = 12;
    while (pos + n <= len - 32 && memcmp(buf + pos, key, n) != 0) pos++;
    CHECK(pos + n <= len - 32);
    buf[pos + n - 1] = (uint8_t)last;
    pico_sha256(buf, len - 32, buf + len - 32);
}

/* Compare addresses for equality so an unrelated pointer fails cleanly. */
static int in_buffer(const uint8_t *buf, size_t len, const uint8_t *view, size_t n) {
    if (!view || !n || n > len) return 0;
    for (size_t i = 0; i <= len - n; i++) {
        if (view == buf + i) return 1;
    }
    return 0;
}

/* The only single-row tensors in these fixtures are biases. Together they
 * cover all four dtypes and must point into the original immutable buffer. */
static void check_rom_views(const pico_model_t *m, const uint8_t *buf, size_t len) {
    CHECK(m->mode == PICO_MODE_ROM && pico_model_weight_bytes(m) == 0);
    for (size_t i = 0; i < m->n_tensors; i++) {
        const pico_tensor_t *t = &m->tensors[i];
        CHECK(!t->f32 && !t->raw && !t->scales);
        CHECK(in_buffer(buf, len - 32, t->raw_view, t->raw_nbytes));
        if (t->dtype == PICO_DTYPE_I4 || t->dtype == PICO_DTYPE_I8) {
            CHECK(in_buffer(buf, len - 32, t->scales_f16, t->rows * 2u));
        }
    }
}

static void test_rom(const uint8_t *buf, size_t len, pico_model_storage_t storage,
                     pico_agent_t *agent, const char *trace) {
    pico_model_t m;
    pico_static_requirements_t req;
    CHECK(pico_plan_buffer_static_mode(buf, len, PICO_MODE_MMAP_STREAM, 1, &req) == PICO_OK);
    check_plan(&req, agent->model);
    CHECK(pico_load_buffer_static_mode(buf, len, PICO_MODE_MMAP_STREAM, 1, &storage, &m) == PICO_OK);
    CHECK(m.mode == PICO_MODE_MMAP_STREAM && m.head_b->f32);
    pico_model_free(&m);

    const pico_mode_t invalid[] = {PICO_MODE_FP32, PICO_MODE_PACKED, (pico_mode_t)99};
    for (size_t i = 0; i < sizeof(invalid) / sizeof(invalid[0]); i++) {
        req.tensor_count = 1;
        m.tensors = storage.tensors;
        CHECK(pico_plan_buffer_static_mode(buf, len, invalid[i], 1, &req) == PICO_ERR_ARG);
        CHECK(pico_load_buffer_static_mode(buf, len, invalid[i], 1, &storage, &m) == PICO_ERR_ARG);
        CHECK(!req.tensor_count && !m.tensors);
    }

    storage.vectors = NULL;
    storage.vector_capacity = 0;
    CHECK(pico_load_buffer_static(buf, len, 1, &storage, &m) == PICO_ERR_NOMEM);
    CHECK(pico_plan_buffer_static_mode(buf, len, PICO_MODE_ROM, 1, &req) == PICO_OK);
    CHECK(req.vector_floats == 0 && req.tensor_count == storage.tensor_capacity);
    CHECK(req.edge_count == storage.edge_capacity);
    storage.tensor_capacity--;
    CHECK(pico_load_buffer_static_mode(buf, len, PICO_MODE_ROM, 1, &storage, &m) == PICO_ERR_NOMEM);
    CHECK(!m.tensors && !m.edges && !m.blk);
    storage.tensor_capacity++;
    CHECK(pico_load_buffer_static_mode(buf, len, PICO_MODE_ROM, 1, &storage, &m) == PICO_OK);
    CHECK(m.tensors == storage.tensors && m.edges == storage.edges && m.blk == storage.blocks);
    check_rom_views(&m, buf, len);
    check_plan(&req, &m);
    replay(trace, &m, agent, 0);
    replay(trace, &m, agent, 1);
    pico_model_free(&m);
    CHECK(!m.tensors && !m.edges && !m.blk);
}

static void test_fixture(const char *path, const char *trace) {
    uint8_t buf[4096];
    FILE *fp = fopen(path, "rb");
    CHECK(fp);
    size_t len = fread(buf, 1, sizeof(buf), fp);
    CHECK(len && feof(fp) && !ferror(fp));
    CHECK(fclose(fp) == 0);

    pico_model_t ref, m;
    pico_agent_t agent;
    CHECK(pico_load_buffer_borrowed(buf, len, PICO_MODE_MMAP_STREAM, 1, &ref) == PICO_OK);
    CHECK(pico_agent_init(&agent, &ref) == PICO_OK);
    CHECK(heap_seen); /* Prove allocator interception is active. */
    CHECK(pico_load_buffer_borrowed(buf, len, PICO_MODE_ROM, 1, &m) == PICO_OK);
    check_rom_views(&m, buf, len);
    pico_model_free(&m);
    forbid_heap = 1;

    pico_static_requirements_t req;
    CHECK(pico_plan_buffer_static(buf, len, 1, NULL) == PICO_ERR_ARG);
    reject_plan(NULL, len, PICO_ERR_ARG);
    reject_plan(buf, 11, PICO_ERR_FORMAT);
    CHECK(pico_plan_buffer_static(buf, len, 1, &req) == PICO_OK);
    check_plan(&req, &ref);
    size_t nt = req.tensor_count, ne = req.edge_count, nv = req.vector_floats;
    pico_tensor_t tensors[nt + 1];
    pico_edge_t edges[ne + 1];
    const pico_tensor_t *blocks[ne + 1];
    float vectors[nv + 1];
    pico_model_storage_t storage = {
        .tensors = tensors, .tensor_capacity = nt,
        .edges = ne ? edges : NULL, .blocks = ne ? blocks : NULL, .edge_capacity = ne,
        .vectors = vectors, .vector_capacity = nv
    };
    tensors[nt].rows = edges[ne].src = UINT32_MAX;
    blocks[ne] = tensors;
    vectors[nv] = -123.0f;

    CHECK(pico_load_buffer_static(buf, len, 1, NULL, &m) == PICO_ERR_ARG);
    CHECK(pico_load_buffer_static(buf, len, 1, &storage, NULL) == PICO_ERR_ARG);
    pico_model_storage_t bad = storage;
    bad.vectors = NULL;
    CHECK(pico_load_buffer_static(buf, len, 1, &bad, &m) == PICO_ERR_ARG);
    if (ne) {
        bad = storage;
        bad.blocks = NULL;
        CHECK(pico_load_buffer_static(buf, len, 1, &bad, &m) == PICO_ERR_ARG);
    }
    uint8_t corrupt[len];
    memcpy(corrupt, buf, len);
    corrupt[len - 1] ^= 1u;
    reject_plan(corrupt, len, PICO_ERR_CHECKSUM);
    CHECK(pico_plan_buffer_static(corrupt, len, 0, &req) == PICO_OK);
    CHECK(pico_plan_buffer_static_mode(corrupt, len, PICO_MODE_ROM, 0, &req) == PICO_OK);
    CHECK(pico_load_buffer_static_mode(corrupt, len, PICO_MODE_ROM, 1, &storage, &m) == PICO_ERR_CHECKSUM);
    CHECK(!m.tensors && !m.edges && !m.blk);
    CHECK(pico_load_buffer_static(corrupt, len, 1, &storage, &m) == PICO_ERR_CHECKSUM);
    CHECK(!m.tensors && !m.edges && !m.blk);

    /* Fail at tensor binding, after the arrays have already been populated.
     * Reuse those same arrays for every subsequent load. */
    change_header(corrupt, len, "head_b", 'x');
    reject_plan(corrupt, len, PICO_ERR_FORMAT);
    CHECK(pico_load_buffer_static(corrupt, len, 1, &storage, &m) == PICO_ERR_FORMAT);
    CHECK(!m.tensors && !m.edges && !m.blk);
    if (ne) {
        memcpy(corrupt, buf, len);
        change_header(corrupt, len, "blk5", '4'); /* Missing block and duplicate name. */
        reject_plan(corrupt, len, PICO_ERR_FORMAT);
        memcpy(corrupt, buf, len);
        change_header(corrupt, len, "[0,0", '9'); /* Source region out of range. */
        reject_plan(corrupt, len, PICO_ERR_FORMAT);
    }

    size_t *capacities[] = {&storage.tensor_capacity, &storage.edge_capacity, &storage.vector_capacity};
    for (size_t i = 0; i < sizeof(capacities) / sizeof(capacities[0]); i++) {
        if (!*capacities[i]) continue;
        --*capacities[i];
        size_t t = storage.tensor_capacity, e = storage.edge_capacity, v = storage.vector_capacity;
        tensors[t].rows = edges[e].src = UINT32_MAX;
        blocks[e] = tensors;
        vectors[v] = -123.0f;
        CHECK(pico_load_buffer_static(buf, len, 1, &storage, &m) == PICO_ERR_NOMEM);
        CHECK(!m.tensors && !m.edges && !m.blk);
        CHECK(tensors[t].rows == UINT32_MAX && edges[e].src == UINT32_MAX);
        CHECK(blocks[e] == tensors && vectors[v] == -123.0f);
        ++*capacities[i];
    }

    CHECK(pico_load_buffer_static(buf, len, 1, &storage, &m) == PICO_OK);
    CHECK(m.mode == PICO_MODE_MMAP_STREAM && m.tensors == tensors && m.n_tensors == nt);
    CHECK(m.n_edges == ne && (!ne || (m.edges == edges && m.blk == blocks)));
    CHECK(memcmp(m.sha256, ref.sha256, sizeof(m.sha256)) == 0);
    size_t used = 0;
    for (size_t i = 0; i < nt; i++) {
        CHECK(tensors[i].raw_view == ref.tensors[i].raw_view);
        CHECK(tensors[i].scales_f16 == ref.tensors[i].scales_f16);
        if (tensors[i].rows == 1) {
            CHECK(tensors[i].f32 == vectors + used);
            used += tensors[i].cols;
        }
    }
    CHECK(used == nv);
    replay(trace, &m, &agent, 0);
    replay(trace, &m, &agent, 1);
    pico_model_free(&m);
    CHECK(!m.tensors && !m.edges && !m.blk);
    pico_model_free(&m);
    test_rom(buf, len, storage, &agent, trace);
    CHECK(tensors[nt].rows == UINT32_MAX && edges[ne].src == UINT32_MAX);
    CHECK(blocks[ne] == tensors && vectors[nv] == -123.0f);
    forbid_heap = 0;
    pico_agent_free(&agent);
    pico_model_free(&ref);
    printf("[PASS] Heap-free mmap and ROM plans, loads, replay in both layouts and checkpoints for %s\n", path);
}

int main(void) {
    test_fixture("fixtures/connectome_mixed.pico", "fixtures/connectome_ref_trace.bin");
    test_fixture("fixtures/gru_quant_bias.pico", "fixtures/gru_quant_bias_trace.bin");
    return 0;
}
