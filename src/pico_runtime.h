/*
 * pico_runtime.h — Zero-dependency pure C99 inference runtime for .pico v1 models.
 *
 * Compatible with SONAPSE-PICO (.pico v1) by Kai Piper (kai9987kai):
 *   https://github.com/kai9987kai/SONAPSE-PICO
 *
 * Supports:
 *   - Built-in FIPS 180-4 SHA-256 file integrity verification
 *   - Tensor storage dtypes: i4 (packed signed nibbles + f16 per-row scale),
 *     i8 (signed int8 + f16 per-row scale), f16, f32
 *   - Model architectures: "gru" and "connectome"
 *   - Four memory modes:
 *       PICO_MODE_FP32        : dequantizes weights to FP32 at load (mirrors runtime.py)
 *       PICO_MODE_PACKED      : keeps i4/i8/f16 weights packed in heap (~4x-8x lower weight RAM)
 *       PICO_MODE_MMAP_STREAM : Strategy-S4 zero-copy streaming of 2D weights & f16 scales
 *                               straight from POSIX mmap() or a borrowed buffer (only 1D biases on heap)
 *       PICO_MODE_ROM         : also reads bias vectors directly from the model
 *   - Optional heap-free model loading and session inference in caller storage
 *   - Optional compact execution with tiled gate projections in all memory modes
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PICO_RUNTIME_H
#define PICO_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PICO_MAGIC_0 'P'
#define PICO_MAGIC_1 'I'
#define PICO_MAGIC_2 'C'
#define PICO_MAGIC_3 'O'
#define PICO_VERSION 1u
#define PICO_MAX_HEADER 65536u
#define PICO_MAX_DIM 65536u

/* Runtime library version (distinct from the .pico file-format version above). */
#define PICO_RUNTIME_VERSION_MAJOR 1
#define PICO_RUNTIME_VERSION_MINOR 9
#define PICO_RUNTIME_VERSION_PATCH 0
#define PICO_RUNTIME_VERSION_STRING "1.9.0"

typedef enum {
    PICO_OK = 0,
    PICO_ERR_ARG = -1,
    PICO_ERR_IO = -2,
    PICO_ERR_FORMAT = -3,
    PICO_ERR_CHECKSUM = -4,
    PICO_ERR_UNSUPPORTED = -5,
    PICO_ERR_NOMEM = -6,
    PICO_ERR_CHECKPOINT_FORMAT = -7,
    PICO_ERR_MODEL_MISMATCH = -8
} pico_status_t;

typedef enum {
    PICO_DTYPE_F32 = 0,
    PICO_DTYPE_F16 = 1,
    PICO_DTYPE_I8  = 2,
    PICO_DTYPE_I4  = 3
} pico_dtype_t;

typedef enum {
    PICO_KIND_GRU = 0,
    PICO_KIND_CONNECTOME = 1
} pico_kind_t;

typedef enum {
    PICO_MODE_FP32        = 0, /* Dequantize all weights to FP32 at load */
    PICO_MODE_PACKED      = 1, /* Keep i4/i8/f16 packed in heap; dequantize on the fly */
    PICO_MODE_MMAP_STREAM = 2, /* Zero-copy stream 2D weights & f16 scales from mmap/buffer */
    PICO_MODE_ROM         = 3  /* Stream matrices, scales and biases from mmap/buffer */
} pico_mode_t;

typedef struct {
    char name[32];
    pico_dtype_t dtype;
    uint32_t rows;
    uint32_t cols;
    size_t raw_nbytes;
    /* Decoded tensors hold rows*cols floats, including all tensors in FP32 mode. */
    float *f32;
    /* In PICO_MODE_PACKED (for i4/i8/f16): raw holds exact packed payload bytes,
     * and scales (for i4/i8) holds `rows` decoded float32 per-row scales. */
    uint8_t *raw;
    float *scales;
    /* Non-owning views into the mapped file or borrowed/backing payload for
     * matrices in MMAP_STREAM and ROM modes and for biases in ROM mode. */
    const uint8_t *raw_view;
    const uint8_t *scales_f16;
} pico_tensor_t;

typedef struct {
    uint32_t dst;
    uint32_t src;
} pico_edge_t;

typedef struct {
    pico_kind_t kind;
    pico_mode_t mode;
    uint32_t in_dim;
    uint32_t out_dim;
    /* GRU fields */
    uint32_t hidden;
    /* Connectome fields */
    uint32_t regions;
    uint32_t region_size;
    uint32_t n_edges;
    pico_edge_t *edges;
    /* Metadata */
    char meta_name[64];
    char meta_tag[64];
    size_t file_bytes;
    uint8_t sha256[32];
    /* All loaded tensors */
    uint32_t n_tensors;
    pico_tensor_t *tensors;
    /* Fast direct pointers into `tensors` */
    const pico_tensor_t *w_ih;
    const pico_tensor_t *w_hh;
    const pico_tensor_t *b_ih;
    const pico_tensor_t *b_hh;
    const pico_tensor_t *w_in;
    const pico_tensor_t *b_in;
    const pico_tensor_t **blk; /* length n_edges for connectome */
    const pico_tensor_t *head_w;
    const pico_tensor_t *head_b;
    /* Backing storage for MMAP_STREAM and ROM. A nonzero length with both
     * pointers NULL denotes a model entirely in caller-provided storage. */
    void *backing_mmap;
    size_t backing_len;
    uint8_t *backing_buf;
    int backing_is_mmap;
} pico_model_t;

/* Typed storage for pico_load_buffer_static(). Capacities count elements,
 * not bytes. Each edge needs one edge and one block pointer. */
typedef struct {
    pico_tensor_t *tensors;
    size_t tensor_capacity;
    pico_edge_t *edges;
    const pico_tensor_t **blocks;
    size_t edge_capacity;
    float *vectors;
    size_t vector_capacity;
} pico_model_storage_t;

/* Element counts for static storage, except checkpoint_bytes which is in bytes.
 * One edge requires one pico_edge_t and one block pointer. */
typedef struct {
    size_t tensor_count;
    size_t edge_count;
    size_t vector_floats;
    size_t state_floats;
    size_t scratch_floats;
    size_t compact_scratch_floats;
    size_t checkpoint_bytes;
    size_t input_floats;
    size_t output_floats;
} pico_static_requirements_t;

typedef struct {
    const pico_model_t *model;
    uint32_t state_dim;
    float *h;
    /* Pre-allocated step scratch buffers (zero mallocs per step).
     * Compact agents leave buf_a and buf_b NULL and reuse logits for gates. */
    float *buf_a;
    float *buf_b;
    float *logits;
} pico_agent_t;

/* Utility functions */
const char *pico_strerror(pico_status_t st);
const char *pico_dtype_name(pico_dtype_t dt);
const char *pico_mode_name(pico_mode_t mode);
void pico_sha256(const uint8_t *data, size_t len, uint8_t out[32]);
float pico_f16_to_f32(uint16_t h);

/* Model lifecycle */
/* Validate a .pico buffer and size the arrays for pico_load_buffer_static().
 * Uses no heap, decodes no weights and retains no pointers into buf.
 * As with loading, a nonzero verify_sha256 checks the trailing digest.
 * On failure, out is cleared if supplied. */
pico_status_t pico_plan_buffer_static(const uint8_t *buf, size_t len, int verify_sha256,
                                     pico_static_requirements_t *out);
/* Select PICO_MODE_MMAP_STREAM (the default above) or PICO_MODE_ROM.
 * ROM omits b_ih, b_hh, b_in and head_b from vector_floats. Other
 * single-row tensors, including a one-output head_w, still use storage. */
pico_status_t pico_plan_buffer_static_mode(const uint8_t *buf, size_t len, pico_mode_t mode,
                                          int verify_sha256, pico_static_requirements_t *out);
/* Sum the model struct, typed arrays, one state per session and one scratch
 * array per worker on this target. Excludes file bytes, temporary descriptors,
 * stack, I/O buffers, alignment between arrays and optional checkpoints.
 * Use a successful plan, positive counts and compact = 0 or 1. Overflow or
 * invalid arguments return PICO_ERR_ARG and zero *bytes when supplied. */
pico_status_t pico_static_memory_bytes(const pico_static_requirements_t *req, size_t sessions,
                                       size_t workers, int compact, size_t *bytes);

pico_status_t pico_load_buffer(const uint8_t *buf, size_t len,
                               pico_mode_t mode, int verify_sha256,
                               pico_model_t *out);
/* Zero-copy load for PICO_MODE_MMAP_STREAM or PICO_MODE_ROM from an immutable
 * buffer (e.g., ROM, flash, or WebAssembly linear memory). Caller must keep
 * `buf` alive until pico_model_free(out). For FP32/PACKED, behaves like
 * pico_load_buffer(). */
pico_status_t pico_load_buffer_borrowed(const uint8_t *buf, size_t len,
                                        pico_mode_t mode, int verify_sha256,
                                        pico_model_t *out);
/* Load an immutable buffer in MMAP_STREAM mode without heap allocation.
 * Supply one tensor slot per descriptor and one float per element of every
 * single-row tensor. For models without edges, edges and blocks can be NULL.
 * "pico_cli embed model.pico --sizes-only" prints exact array dimensions.
 * Keep buf immutable and all arrays alive and disjoint from each other, buf
 * and out until pico_model_free(out), which only clears the model view.
 * The storage descriptor itself need not be retained. Short arrays return
 * PICO_ERR_NOMEM. On failure out is cleared and array contents are unspecified. */
pico_status_t pico_load_buffer_static(const uint8_t *buf, size_t len, int verify_sha256,
                                     const pico_model_storage_t *storage, pico_model_t *out);
/* Same ownership and error rules as above. Use the same mode as the plan.
 * For ROM models with vector_floats == 0, vectors may be NULL with zero
 * capacity. Projections decode biases directly into their output buffers. */
pico_status_t pico_load_buffer_static_mode(const uint8_t *buf, size_t len, pico_mode_t mode,
                                          int verify_sha256, const pico_model_storage_t *storage,
                                          pico_model_t *out);
pico_status_t pico_load_file(const char *path,
                             pico_mode_t mode, int verify_sha256,
                             pico_model_t *out);
void pico_model_free(pico_model_t *m);
size_t pico_model_weight_bytes(const pico_model_t *m);
/* NULL-safe dimension accessors (return 0 for NULL); convenient for FFI bindings. */
uint32_t pico_model_in_dim(const pico_model_t *m);
uint32_t pico_model_out_dim(const pico_model_t *m);

/* Heap-owned model handles for callers that treat pico_model_t as opaque.
 * On failure, *out is NULL when out is supplied. Release a successful result
 * with pico_model_destroy() after destroying all agents that borrow it.
 * The buffer can be released after creation returns, as with pico_load_buffer(). */
pico_status_t pico_model_create_from_buffer(const uint8_t *buf, size_t len,
                                            pico_mode_t mode, int verify_sha256,
                                            pico_model_t **out);
pico_status_t pico_model_create_from_file(const char *path, pico_mode_t mode,
                                          int verify_sha256, pico_model_t **out);
void pico_model_destroy(pico_model_t *m);

/* Agent lifecycle & streaming step */
pico_status_t pico_agent_init(pico_agent_t *ag, const pico_model_t *m);
/* Heap-owned agent handle. The model must outlive this agent. On failure,
 * *out is NULL when out is supplied. Release with pico_agent_destroy(). */
pico_status_t pico_agent_create(const pico_model_t *m, pico_agent_t **out);
/* Compact variants trade additional row slices for less scratch memory.
 * Use the same inference, checkpoint and cleanup calls as with ordinary
 * agents. As above, pair init with free and create with destroy. */
pico_status_t pico_agent_init_compact(pico_agent_t *ag, const pico_model_t *m);
pico_status_t pico_agent_create_compact(const pico_model_t *m, pico_agent_t **out);
void pico_agent_destroy(pico_agent_t *ag);
void pico_agent_reset(pico_agent_t *ag);
/* Returns the argmax action index, or -1 if the agent/obs arguments are invalid.
 * For compact agents, keep obs and logits_out disjoint from agent storage.
 * The state and projection scratch may change before the last input is read. */
int pico_agent_step(pico_agent_t *ag, const float *obs, float *logits_out);
/* Run n_steps consecutive observations from the agent's current state.
 * obs holds n_steps * in_dim floats in row-major order. Optional outputs hold
 * n_steps action indices and n_steps * out_dim row-major logits, respectively.
 * Buffers must have room for those elements and must not overlap each other or
 * the agent/model storage. Either output may be NULL, including both at once.
 * A zero-length call on an initialized agent succeeds with all buffers NULL.
 * Returns PICO_ERR_ARG for invalid arguments or overflowing buffer sizes before
 * advancing state or writing outputs. Like pico_agent_step(), allocates no memory. */
pico_status_t pico_agent_run_sequence(pico_agent_t *ag, const float *obs, size_t n_steps,
                                     int *actions_out, float *logits_out);
/* Run a sequence with a caller-owned recurrent state of exactly state_dim floats
 * (query pico_agent_state_dim()). Start from zeros or a restored state.
 * Reuses the agent's scratch buffers without modifying its own recurrent state.
 * The state must be disjoint from the model, agent storage, obs and outputs.
 * Serialize this call with other inference calls on the same agent.
 * Observation and output buffers follow pico_agent_run_sequence() semantics. */
pico_status_t pico_agent_run_sequence_with_state(pico_agent_t *ag, float *state, size_t state_dim,
                                                const float *obs, size_t n_steps,
                                                int *actions_out, float *logits_out);

typedef struct {
    float *state;
    size_t state_dim;
    const float *obs;
    size_t n_steps;
    int *actions_out;
    float *logits_out;
} pico_session_sequence_t;

/* Execute n_sessions entries in order using the same scratch buffers. Each
 * entry follows pico_agent_run_sequence_with_state() buffer rules, including
 * zero steps and optional outputs. An empty batch accepts sessions == NULL.
 * Returns PICO_ERR_ARG for invalid arguments or overflowing buffer sizes
 * before advancing any state or writing outputs. Allocates no memory.
 * Keep the descriptor array and observations disjoint from writable buffers.
 * The same state buffer can be reused across entries to continue a session. Other
 * writable buffers must be disjoint. Serialize inference calls on ag. */
pico_status_t pico_agent_run_session_batch(pico_agent_t *ag, const pico_session_sequence_t *sessions,
                                          size_t n_sessions);

/* Float counts for one session state and one worker's scratch array, excluding
 * session states. Both return zero for a NULL or uninitialized model. */
size_t pico_model_state_dim(const pico_model_t *m);
size_t pico_model_scratch_floats(const pico_model_t *m);
/* Run the same ordered, prevalidated session batch directly on a loaded model
 * in any mode. No agent or heap allocation is needed. Supply at least
 * pico_model_scratch_floats(m) floats, disjoint from the model and all session
 * buffers. Scratch need not be initialized and may be reused between calls.
 * An empty batch may pass NULL for both arrays. Invalid arguments, including
 * short scratch, return PICO_ERR_ARG without changing scratch or sessions. */
pico_status_t pico_model_run_session_batch(const pico_model_t *m, float *scratch,
                                          size_t scratch_floats,
                                          const pico_session_sequence_t *sessions,
                                          size_t n_sessions);

/* Compact execution has the same batch contract and uses the size reported
 * by pico_model_compact_scratch_floats(). This count excludes session states
 * and returns zero for a NULL or uninitialized model. */
size_t pico_model_compact_scratch_floats(const pico_model_t *m);
pico_status_t pico_model_run_session_batch_compact(const pico_model_t *m, float *scratch,
                                                  size_t scratch_floats,
                                                  const pico_session_sequence_t *sessions,
                                                  size_t n_sessions);

void pico_agent_free(pico_agent_t *ag);
/* Total bytes of recurrent state and scratch storage for this agent. */
size_t pico_agent_state_bytes(const pico_agent_t *ag);

/* Recurrent-state snapshot/restore (checkpointing, rollback, multi-session
 * hosting). `n` must equal pico_agent_state_dim(); otherwise PICO_ERR_ARG. */
size_t pico_agent_state_dim(const pico_agent_t *ag);
pico_status_t pico_agent_get_state(const pico_agent_t *ag, float *out, size_t n);
pico_status_t pico_agent_set_state(pico_agent_t *ag, const float *in, size_t n);

/* Model-bound binary checkpoint. Size returns 0 for an uninitialized agent.
 * Export writes exactly that many bytes when cap is at least that size;
 * import requires the exact checkpoint length. Buffers must not overlap the
 * agent or model. Use an agent initialized with a loaded .pico model.
 * Import checks format, checksum and model identity before changing state.
 * The checkpoint can be loaded in any memory mode for the same model.
 * Neither operation allocates memory. */
size_t pico_agent_checkpoint_size(const pico_agent_t *ag);
pico_status_t pico_agent_export_checkpoint(const pico_agent_t *ag, uint8_t *buf, size_t cap);
pico_status_t pico_agent_import_checkpoint(pico_agent_t *ag, const uint8_t *buf, size_t len);

/* Checkpoint an external recurrent state using the agent's model and dimension.
 * Uses the same format and size as an agent checkpoint. State and checkpoint
 * buffers must be disjoint from one another and from model/agent storage.
 * On import failure the destination state is unchanged. Both calls leave
 * the agent's own state unchanged and allocate no memory. */
pico_status_t pico_agent_export_state_checkpoint(const pico_agent_t *ag, const float *state,
                                                 size_t state_dim, uint8_t *buf, size_t cap);
pico_status_t pico_agent_import_state_checkpoint(const pico_agent_t *ag, float *state,
                                                 size_t state_dim, const uint8_t *buf, size_t len);

/* Same PST2 format, validation and buffer rules for sessions without an agent.
 * state_dim must equal pico_model_state_dim(m). The size is in bytes. */
size_t pico_model_checkpoint_size(const pico_model_t *m);
pico_status_t pico_model_export_state_checkpoint(const pico_model_t *m, const float *state,
                                                 size_t state_dim, uint8_t *buf, size_t cap);
pico_status_t pico_model_import_state_checkpoint(const pico_model_t *m, float *state,
                                                 size_t state_dim, const uint8_t *buf, size_t len);

/* Runtime library version string, e.g. "1.9.0". */
const char *pico_version_string(void);

#ifdef __cplusplus
}
#endif

#endif /* PICO_RUNTIME_H */
