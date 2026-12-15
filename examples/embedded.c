/* Generate model.h with "pico_cli embed model.pico > model.h" on the host.
 * This example runs one all-zero observation with no runtime heap allocation.
 * Add --rom to embed to stream biases from the model bytes.
 * Compile with -DPICO_USE_COMPACT to reduce the scratch buffer. */
#include "pico_runtime.h"
#include "model.h"
#include <stdio.h>

static pico_tensor_t tensors[PICO_EMBED_TENSORS];
#if PICO_EMBED_VECTOR_FLOATS
static float vectors[PICO_EMBED_VECTOR_FLOATS];
#endif
#if PICO_EMBED_EDGES
static pico_edge_t edges[PICO_EMBED_EDGES];
static const pico_tensor_t *blocks[PICO_EMBED_EDGES];
#endif

static const pico_model_storage_t storage = {
    .tensors = tensors, .tensor_capacity = PICO_EMBED_TENSORS,
#if PICO_EMBED_VECTOR_FLOATS
    .vectors = vectors, .vector_capacity = PICO_EMBED_VECTOR_FLOATS,
#endif
#if PICO_EMBED_EDGES
    .edges = edges, .blocks = blocks, .edge_capacity = PICO_EMBED_EDGES,
#endif
};

int main(void) {
    pico_model_t model;
#ifdef PICO_EMBED_ROM
    const pico_mode_t mode = PICO_MODE_ROM;
#else
    const pico_mode_t mode = PICO_MODE_MMAP_STREAM;
#endif
    pico_status_t st = pico_load_buffer_static_mode(pico_embedded_data, sizeof(pico_embedded_data),
                                                    mode, 1, &storage, &model);
    if (st != PICO_OK) {
        fprintf(stderr, "%s\n", pico_strerror(st));
        return 1;
    }

    static float state[PICO_EMBED_STATE_DIM]; /* starts at zero */
    static float obs[PICO_EMBED_IN_DIM];
    static float logits[PICO_EMBED_OUT_DIM];
    int action;
    pico_session_sequence_t job = {
        .state = state, .state_dim = PICO_EMBED_STATE_DIM,
        .obs = obs, .n_steps = 1, .actions_out = &action, .logits_out = logits
    };
#ifdef PICO_USE_COMPACT
    static float scratch[PICO_EMBED_COMPACT_SCRATCH_FLOATS];
    st = pico_model_run_session_batch_compact(&model, scratch, PICO_EMBED_COMPACT_SCRATCH_FLOATS,
                                              &job, 1);
#else
    static float scratch[PICO_EMBED_SCRATCH_FLOATS];
    st = pico_model_run_session_batch(&model, scratch, PICO_EMBED_SCRATCH_FLOATS, &job, 1);
#endif
    pico_model_free(&model);
    if (st != PICO_OK) {
        fprintf(stderr, "%s\n", pico_strerror(st));
        return 1;
    }
    printf("%d", action);
    for (size_t i = 0; i < PICO_EMBED_OUT_DIM; i++) printf(" %.9g", (double)logits[i]);
    putchar('\n');
    return 0;
}
