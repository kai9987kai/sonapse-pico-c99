/*
 * pico_runtime.c — Zero-dependency pure C99 inference runtime for .pico v1 models.
 *
 * Compatible with SONAPSE-PICO (.pico v1) by Kai Piper (kai9987kai):
 *   https://github.com/kai9987kai/SONAPSE-PICO
 *
 * SPDX-License-Identifier: MIT
 */

#if !defined(_WIN32) && (defined(__unix__) || defined(__APPLE__))
#  if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#    define _POSIX_C_SOURCE 200809L
#  endif
#  define PICO_HAVE_POSIX_MMAP 1
#else
#  define PICO_HAVE_POSIX_MMAP 0
#endif

#include "pico_runtime.h"

#if PICO_HAVE_POSIX_MMAP
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * 1. Utilities & IEEE-754 f16 -> f32
 * ========================================================================= */

const char *pico_strerror(pico_status_t st) {
    switch (st) {
        case PICO_OK:              return "ok";
        case PICO_ERR_ARG:         return "invalid argument";
        case PICO_ERR_IO:          return "file I/O error";
        case PICO_ERR_FORMAT:      return "invalid .pico format";
        case PICO_ERR_CHECKSUM:    return "SHA-256 checksum mismatch";
        case PICO_ERR_UNSUPPORTED: return "unsupported .pico version or model";
        case PICO_ERR_NOMEM:       return "out of memory";
        case PICO_ERR_CHECKPOINT_FORMAT: return "invalid checkpoint format";
        case PICO_ERR_MODEL_MISMATCH: return "checkpoint belongs to a different model";
        default:                   return "unknown error";
    }
}

const char *pico_dtype_name(pico_dtype_t dt) {
    switch (dt) {
        case PICO_DTYPE_F32: return "f32";
        case PICO_DTYPE_F16: return "f16";
        case PICO_DTYPE_I8:  return "i8";
        case PICO_DTYPE_I4:  return "i4";
        default:             return "unknown";
    }
}

const char *pico_mode_name(pico_mode_t mode) {
    switch (mode) {
        case PICO_MODE_FP32:        return "fp32";
        case PICO_MODE_PACKED:      return "packed";
        case PICO_MODE_MMAP_STREAM: return "mmap_stream";
        case PICO_MODE_ROM:         return "rom";
        default:                    return "unknown";
    }
}

static uint16_t read_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static void write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}

static float read_f32_le(const uint8_t *p) {
    uint32_t bits = read_u32_le(p);
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

float pico_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h >> 15)) << 31;
    uint32_t exp  = (uint32_t)((h >> 10) & 0x1Fu);
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t bits;

    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t e = 127u - 14u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                e--;
            }
            mant &= 0x03FFu;
            bits = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }

    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

/* =========================================================================
 * 2. Built-in FIPS 180-4 SHA-256
 * ========================================================================= */

static const uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static uint32_t rotr32(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32u - n));
}

static void sha256_compress(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[4 * i] << 24)
             | ((uint32_t)block[4 * i + 1] << 16)
             | ((uint32_t)block[4 * i + 2] << 8)
             | ((uint32_t)block[4 * i + 3]);
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];

    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + kSha256K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;

        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }

    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

void pico_sha256(const uint8_t *data, size_t len, uint8_t out[32]) {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };

    size_t pos = 0;
    while (pos + 64u <= len) {
        sha256_compress(state, data + pos);
        pos += 64u;
    }

    uint8_t tail[128];
    memset(tail, 0, sizeof(tail));
    size_t rem = len - pos;
    if (rem > 0) {
        memcpy(tail, data + pos, rem);
    }
    tail[rem] = 0x80u;

    size_t pad_blocks = (rem + 1u + 8u <= 64u) ? 1u : 2u;
    size_t total_tail = pad_blocks * 64u;
    uint64_t bit_len = (uint64_t)len * 8u;
    for (int i = 0; i < 8; i++) {
        tail[total_tail - 1u - (size_t)i] = (uint8_t)((bit_len >> (8 * i)) & 0xFFu);
    }

    sha256_compress(state, tail);
    if (pad_blocks == 2u) {
        sha256_compress(state, tail + 64);
    }

    for (int i = 0; i < 8; i++) {
        out[4 * i]     = (uint8_t)((state[i] >> 24) & 0xFFu);
        out[4 * i + 1] = (uint8_t)((state[i] >> 16) & 0xFFu);
        out[4 * i + 2] = (uint8_t)((state[i] >> 8) & 0xFFu);
        out[4 * i + 3] = (uint8_t)(state[i] & 0xFFu);
    }
}

/* =========================================================================
 * 3. Minimal Strict JSON Parser for .pico v1 Headers
 * ========================================================================= */

typedef struct {
    const char *p;
    const char *end;
    int depth;
} js_cur_t;

static void js_ws(js_cur_t *c) {
    while (c->p < c->end) {
        unsigned char ch = (unsigned char)*c->p;
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
            c->p++;
        } else {
            break;
        }
    }
}

static int js_consume(js_cur_t *c, char expected) {
    js_ws(c);
    if (c->p < c->end && *c->p == expected) {
        c->p++;
        return 1;
    }
    return 0;
}

static int js_parse_string(js_cur_t *c, char *out, size_t cap) {
    js_ws(c);
    if (c->p >= c->end || *c->p != '"') return 0;
    c->p++;
    size_t n = 0;
    while (c->p < c->end) {
        char ch = *c->p++;
        if (ch == '"') {
            if (out && cap > 0) {
                out[(n < cap) ? n : (cap - 1)] = '\0';
            }
            return 1;
        }
        if (ch == '\\') {
            if (c->p >= c->end) return 0;
            char esc = *c->p++;
            switch (esc) {
                case '"':  ch = '"'; break;
                case '\\': ch = '\\'; break;
                case '/':  ch = '/'; break;
                case 'b':  ch = '\b'; break;
                case 'f':  ch = '\f'; break;
                case 'n':  ch = '\n'; break;
                case 'r':  ch = '\r'; break;
                case 't':  ch = '\t'; break;
                case 'u': {
                    if (c->end - c->p < 4) return 0;
                    unsigned val = 0;
                    for (int i = 0; i < 4; i++) {
                        char h = *c->p++;
                        val <<= 4;
                        if (h >= '0' && h <= '9') val |= (unsigned)(h - '0');
                        else if (h >= 'a' && h <= 'f') val |= (unsigned)(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') val |= (unsigned)(h - 'A' + 10);
                        else return 0;
                    }
                    ch = (val < 0x80u) ? (char)val : '?';
                    break;
                }
                default: return 0;
            }
        }
        if (out && n + 1 < cap) {
            out[n] = ch;
        }
        n++;
    }
    return 0;
}

static int js_parse_i64(js_cur_t *c, int64_t *out) {
    js_ws(c);
    if (c->p >= c->end) return 0;
    int neg = 0;
    if (*c->p == '-') {
        neg = 1;
        c->p++;
    }
    if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return 0;
    uint64_t val = 0;
    while (c->p < c->end && isdigit((unsigned char)*c->p)) {
        uint64_t d = (uint64_t)(*c->p - '0');
        if (val > (UINT64_MAX - d) / 10u) return 0;
        val = val * 10u + d;
        c->p++;
    }
    /* Reject fractional or scientific notation where an integer is required */
    if (c->p < c->end && (*c->p == '.' || *c->p == 'e' || *c->p == 'E')) {
        return 0;
    }
    if (val > (uint64_t)INT64_MAX) return 0; /* avoid signed-overflow UB on negate/cast */
    *out = neg ? -(int64_t)val : (int64_t)val;
    return 1;
}

static int js_skip_value(js_cur_t *c);

static int js_skip_number(js_cur_t *c) {
    js_ws(c);
    if (c->p >= c->end) return 0;
    if (*c->p == '-') c->p++;
    if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return 0;
    while (c->p < c->end && isdigit((unsigned char)*c->p)) c->p++;
    if (c->p < c->end && *c->p == '.') {
        c->p++;
        if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return 0;
        while (c->p < c->end && isdigit((unsigned char)*c->p)) c->p++;
    }
    if (c->p < c->end && (*c->p == 'e' || *c->p == 'E')) {
        c->p++;
        if (c->p < c->end && (*c->p == '+' || *c->p == '-')) c->p++;
        if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return 0;
        while (c->p < c->end && isdigit((unsigned char)*c->p)) c->p++;
    }
    return 1;
}

static int js_skip_value(js_cur_t *c) {
    js_ws(c);
    if (c->p >= c->end) return 0;
    if (++c->depth > 64) return 0;
    char ch = *c->p;
    int ok = 0;
    if (ch == '"') {
        ok = js_parse_string(c, NULL, 0);
    } else if (ch == '{') {
        c->p++;
        if (js_consume(c, '}')) {
            ok = 1;
        } else {
            for (;;) {
                if (!js_parse_string(c, NULL, 0)) break;
                if (!js_consume(c, ':')) break;
                if (!js_skip_value(c)) break;
                if (js_consume(c, ',')) continue;
                if (js_consume(c, '}')) { ok = 1; }
                break;
            }
        }
    } else if (ch == '[') {
        c->p++;
        if (js_consume(c, ']')) {
            ok = 1;
        } else {
            for (;;) {
                if (!js_skip_value(c)) break;
                if (js_consume(c, ',')) continue;
                if (js_consume(c, ']')) { ok = 1; }
                break;
            }
        }
    } else if (ch == '-' || isdigit((unsigned char)ch)) {
        ok = js_skip_number(c);
    } else if ((c->end - c->p >= 4) && memcmp(c->p, "true", 4) == 0) {
        c->p += 4; ok = 1;
    } else if ((c->end - c->p >= 5) && memcmp(c->p, "false", 5) == 0) {
        c->p += 5; ok = 1;
    } else if ((c->end - c->p >= 4) && memcmp(c->p, "null", 4) == 0) {
        c->p += 4; ok = 1;
    }
    c->depth--;
    return ok;
}

typedef struct {
    char name[32];
    pico_dtype_t dtype;
    int has_dtype;
    uint32_t rows;
    uint32_t cols;
    int has_shape;
    int64_t offset;
    int has_offset;
    int64_t nbytes;
    int has_nbytes;
    int has_scale;
    int64_t scale_offset;
    int64_t scale_nbytes;
} parsed_tensor_desc_t;

static int parse_scale_obj(js_cur_t *c, int64_t *off, int64_t *nb) {
    if (!js_consume(c, '{')) return 0;
    int got_o = 0, got_n = 0;
    if (!js_consume(c, '}')) {
        for (;;) {
            char key[32];
            if (!js_parse_string(c, key, sizeof(key))) return 0;
            if (!js_consume(c, ':')) return 0;
            if (strcmp(key, "offset") == 0) {
                if (!js_parse_i64(c, off)) return 0;
                got_o = 1;
            } else if (strcmp(key, "nbytes") == 0) {
                if (!js_parse_i64(c, nb)) return 0;
                got_n = 1;
            } else {
                if (!js_skip_value(c)) return 0;
            }
            if (js_consume(c, ',')) continue;
            if (js_consume(c, '}')) break;
            return 0;
        }
    }
    return got_o && got_n;
}

static int parse_tensor_desc(js_cur_t *c, parsed_tensor_desc_t *d) {
    memset(d, 0, sizeof(*d));
    if (!js_consume(c, '{')) return 0;
    if (js_consume(c, '}')) return 0;
    for (;;) {
        char key[32];
        if (!js_parse_string(c, key, sizeof(key))) return 0;
        if (!js_consume(c, ':')) return 0;
        if (strcmp(key, "name") == 0) {
            if (!js_parse_string(c, d->name, sizeof(d->name))) return 0;
        } else if (strcmp(key, "dtype") == 0) {
            char dt[16];
            if (!js_parse_string(c, dt, sizeof(dt))) return 0;
            if (strcmp(dt, "f32") == 0)      d->dtype = PICO_DTYPE_F32;
            else if (strcmp(dt, "f16") == 0) d->dtype = PICO_DTYPE_F16;
            else if (strcmp(dt, "i8") == 0)  d->dtype = PICO_DTYPE_I8;
            else if (strcmp(dt, "i4") == 0)  d->dtype = PICO_DTYPE_I4;
            else return 0;
            d->has_dtype = 1;
        } else if (strcmp(key, "shape") == 0) {
            int64_t r = 0, col = 0;
            if (!js_consume(c, '[')) return 0;
            if (!js_parse_i64(c, &r)) return 0;
            if (!js_consume(c, ',')) return 0;
            if (!js_parse_i64(c, &col)) return 0;
            if (!js_consume(c, ']')) return 0;
            if (r <= 0 || col <= 0 || r > (int64_t)PICO_MAX_DIM || col > (int64_t)PICO_MAX_DIM) {
                return 0;
            }
            d->rows = (uint32_t)r;
            d->cols = (uint32_t)col;
            d->has_shape = 1;
        } else if (strcmp(key, "offset") == 0) {
            if (!js_parse_i64(c, &d->offset)) return 0;
            d->has_offset = 1;
        } else if (strcmp(key, "nbytes") == 0) {
            if (!js_parse_i64(c, &d->nbytes)) return 0;
            d->has_nbytes = 1;
        } else if (strcmp(key, "scale") == 0) {
            if (!parse_scale_obj(c, &d->scale_offset, &d->scale_nbytes)) return 0;
            d->has_scale = 1;
        } else {
            if (!js_skip_value(c)) return 0;
        }
        if (js_consume(c, ',')) continue;
        if (js_consume(c, '}')) break;
        return 0;
    }
    return d->name[0] != '\0' && d->has_dtype && d->has_shape && d->has_offset && d->has_nbytes;
}

static pico_status_t parse_model_obj(js_cur_t *c, pico_model_t *m, int *has_kind,
                                     const pico_model_storage_t *storage, uint32_t *max_endpoint) {
    if (!js_consume(c, '{')) return PICO_ERR_FORMAT;
    if (js_consume(c, '}')) return PICO_ERR_FORMAT;
    for (;;) {
        char key[32];
        if (!js_parse_string(c, key, sizeof(key))) return PICO_ERR_FORMAT;
        if (!js_consume(c, ':')) return PICO_ERR_FORMAT;
        if (strcmp(key, "kind") == 0) {
            char kind[32];
            if (!js_parse_string(c, kind, sizeof(kind))) return PICO_ERR_FORMAT;
            if (strcmp(kind, "gru") == 0) {
                m->kind = PICO_KIND_GRU;
                *has_kind = 1;
            } else if (strcmp(kind, "connectome") == 0) {
                m->kind = PICO_KIND_CONNECTOME;
                *has_kind = 1;
            } else {
                return PICO_ERR_FORMAT;
            }
        } else if (strcmp(key, "in_dim") == 0) {
            int64_t v = 0;
            if (!js_parse_i64(c, &v) || v <= 0 || v > (int64_t)PICO_MAX_DIM) return PICO_ERR_FORMAT;
            m->in_dim = (uint32_t)v;
        } else if (strcmp(key, "hidden") == 0) {
            int64_t v = 0;
            if (!js_parse_i64(c, &v) || v <= 0 || v > (int64_t)PICO_MAX_DIM) return PICO_ERR_FORMAT;
            m->hidden = (uint32_t)v;
        } else if (strcmp(key, "regions") == 0) {
            int64_t v = 0;
            if (!js_parse_i64(c, &v) || v <= 0 || v > (int64_t)PICO_MAX_DIM) return PICO_ERR_FORMAT;
            m->regions = (uint32_t)v;
        } else if (strcmp(key, "region_size") == 0) {
            int64_t v = 0;
            if (!js_parse_i64(c, &v) || v <= 0 || v > (int64_t)PICO_MAX_DIM) return PICO_ERR_FORMAT;
            m->region_size = (uint32_t)v;
        } else if (strcmp(key, "edges") == 0) {
            if (!js_consume(c, '[')) return PICO_ERR_FORMAT;
            /* A repeated edges field replaces the preceding list. */
            size_t cap = storage ? storage->edge_capacity : 0u;
            if (!storage) free(m->edges);
            m->edges = storage ? storage->edges : NULL;
            m->n_edges = 0;
            *max_endpoint = 0;
            if (!js_consume(c, ']')) {
                for (;;) {
                    int64_t d = 0, s = 0;
                    if (!js_consume(c, '[')) return PICO_ERR_FORMAT;
                    if (!js_parse_i64(c, &d)) return PICO_ERR_FORMAT;
                    if (!js_consume(c, ',')) return PICO_ERR_FORMAT;
                    if (!js_parse_i64(c, &s)) return PICO_ERR_FORMAT;
                    if (!js_consume(c, ']')) return PICO_ERR_FORMAT;
                    if (d < 0 || s < 0 || d > (int64_t)PICO_MAX_DIM || s > (int64_t)PICO_MAX_DIM) return PICO_ERR_FORMAT;
                    if ((uint32_t)d > *max_endpoint) *max_endpoint = (uint32_t)d;
                    if ((uint32_t)s > *max_endpoint) *max_endpoint = (uint32_t)s;
                    if (!storage && m->n_edges == cap) {
                        cap = cap ? cap * 2u : 16u;
                        pico_edge_t *ne = (pico_edge_t *)realloc(m->edges, cap * sizeof(pico_edge_t));
                        if (!ne) return PICO_ERR_NOMEM;
                        m->edges = ne;
                    }
                    /* Only the last list counts toward the storage requirement. */
                    if (m->n_edges < cap) {
                        m->edges[m->n_edges].dst = (uint32_t)d;
                        m->edges[m->n_edges].src = (uint32_t)s;
                    }
                    m->n_edges++;
                    if (js_consume(c, ',')) continue;
                    if (js_consume(c, ']')) break;
                    return PICO_ERR_FORMAT;
                }
            }
        } else {
            if (!js_skip_value(c)) return PICO_ERR_FORMAT;
        }
        if (js_consume(c, ',')) continue;
        if (js_consume(c, '}')) break;
        return PICO_ERR_FORMAT;
    }
    return PICO_OK;
}

static int parse_meta_obj(js_cur_t *c, pico_model_t *m) {
    if (!js_consume(c, '{')) return 0;
    if (js_consume(c, '}')) return 1;
    for (;;) {
        char key[32];
        if (!js_parse_string(c, key, sizeof(key))) return 0;
        if (!js_consume(c, ':')) return 0;
        js_ws(c);
        if (strcmp(key, "name") == 0 && c->p < c->end && *c->p == '"') {
            if (!js_parse_string(c, m->meta_name, sizeof(m->meta_name))) return 0;
        } else if (strcmp(key, "tag") == 0 && c->p < c->end && *c->p == '"') {
            if (!js_parse_string(c, m->meta_tag, sizeof(m->meta_tag))) return 0;
        } else {
            if (!js_skip_value(c)) return 0;
        }
        if (js_consume(c, ',')) continue;
        if (js_consume(c, '}')) break;
        return 0;
    }
    return 1;
}

/* =========================================================================
 * 4. Model Loading & Validation
 * ========================================================================= */

static const pico_tensor_t *find_tensor(const pico_model_t *m, const char *name) {
    for (uint32_t i = 0; i < m->n_tensors; i++) {
        if (strcmp(m->tensors[i].name, name) == 0) {
            return &m->tensors[i];
        }
    }
    return NULL;
}

static size_t expected_nbytes(pico_dtype_t dt, uint32_t rows, uint32_t cols) {
    size_t n = (size_t)rows * (size_t)cols;
    switch (dt) {
        case PICO_DTYPE_F32: return n * 4u;
        case PICO_DTYPE_F16: return n * 2u;
        case PICO_DTYPE_I8:  return n;
        case PICO_DTYPE_I4:  return (n + 1u) / 2u;
        default:             return 0u;
    }
}

/* Branchless signed 4-bit nibble lookup table (two's complement [-8, 7]) */
static const float kI4Lut[16] = {
     0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,
    -8.0f, -7.0f, -6.0f, -5.0f, -4.0f, -3.0f, -2.0f, -1.0f
};

static pico_status_t validate_tensor(const parsed_tensor_desc_t *desc, size_t plen) {
    /* Keep every size_t computation below overflow-free on 32-bit targets
     * (rows*cols*4 bytes must fit in half the address space). No-op on 64-bit. */
    if ((uint64_t)desc->rows * (uint64_t)desc->cols * 4u > (uint64_t)(SIZE_MAX / 2u)) {
        return PICO_ERR_FORMAT;
    }
    size_t need = expected_nbytes(desc->dtype, desc->rows, desc->cols);
    /* Bounds checks are done in uint64_t so header values >= 2^32 cannot be
     * truncated by a (size_t) cast on 32-bit targets. */
    if (desc->offset < 0 || desc->nbytes < 0 || (uint64_t)desc->nbytes != (uint64_t)need) {
        return PICO_ERR_FORMAT;
    }
    if ((uint64_t)desc->offset > (uint64_t)plen ||
        (uint64_t)desc->nbytes > (uint64_t)plen - (uint64_t)desc->offset) {
        return PICO_ERR_FORMAT;
    }

    int needs_scale = (desc->dtype == PICO_DTYPE_I4 || desc->dtype == PICO_DTYPE_I8);
    if (needs_scale) {
        size_t snb = (size_t)desc->rows * 2u;
        if (!desc->has_scale || desc->scale_offset < 0 || desc->scale_nbytes < 0 ||
            (uint64_t)desc->scale_nbytes != (uint64_t)snb ||
            (uint64_t)desc->scale_offset > (uint64_t)plen ||
            (uint64_t)snb > (uint64_t)plen - (uint64_t)desc->scale_offset) {
            return PICO_ERR_FORMAT;
        }
    }

    return PICO_OK;
}

static int stream_mode(pico_mode_t mode) {
    return mode == PICO_MODE_MMAP_STREAM || mode == PICO_MODE_ROM;
}

/* Keep both loaders and the planner in sync. A single-row head_w still
 * needs the same decoded dot product as in MMAP_STREAM. */
static int needs_vector(const parsed_tensor_desc_t *desc, pico_mode_t mode) {
    if (desc->rows != 1u) return 0;
    if (mode != PICO_MODE_ROM) return 1;
    return strcmp(desc->name, "b_ih") && strcmp(desc->name, "b_hh") &&
           strcmp(desc->name, "b_in") && strcmp(desc->name, "head_b");
}

/* Shared by load-time conversion and ROM bias slices. start is an element
 * index into the flattened tensor, even for odd-width packed INT4 rows.
 * Quantized slices stay within a single row and use that row's scale. */
static void decode_slice(pico_dtype_t dtype, const uint8_t *raw, const uint8_t *scale,
                         size_t start, size_t count, float *out) {
    if (dtype == PICO_DTYPE_F32) {
        for (size_t i = 0; i < count; i++) out[i] = read_f32_le(raw + (start + i) * 4u);
    } else if (dtype == PICO_DTYPE_F16) {
        for (size_t i = 0; i < count; i++) {
            out[i] = pico_f16_to_f32(read_u16_le(raw + (start + i) * 2u));
        }
    } else {
        float sc = pico_f16_to_f32(read_u16_le(scale));
        if (dtype == PICO_DTYPE_I8) {
            for (size_t i = 0; i < count; i++) out[i] = (float)(int8_t)raw[start + i] * sc;
        } else {
            for (size_t i = 0; i < count; i++) {
                size_t idx = start + i;
                uint8_t byte = raw[idx >> 1];
                unsigned nib = (idx & 1u) ? (byte >> 4) : (byte & 0x0Fu);
                out[i] = kI4Lut[nib] * sc;
            }
        }
    }
}

static pico_status_t decode_tensor(const uint8_t *payload, size_t plen,
                                   const parsed_tensor_desc_t *desc,
                                   pico_mode_t mode, pico_tensor_t *t, float *vector) {
    pico_status_t st = validate_tensor(desc, plen);
    if (st != PICO_OK) return st;
    size_t need = (size_t)desc->nbytes;
    int needs_scale = desc->dtype == PICO_DTYPE_I4 || desc->dtype == PICO_DTYPE_I8;
    memcpy(t->name, desc->name, sizeof(t->name));
    t->dtype = desc->dtype;
    t->rows = desc->rows;
    t->cols = desc->cols;
    t->raw_nbytes = need;

    const uint8_t *raw = payload + (size_t)desc->offset;
    size_t n = (size_t)desc->rows * (size_t)desc->cols;

    /* Keep the original payload and scales for streamed tensors. */
    if (stream_mode(mode) && !needs_vector(desc, mode)) {
        t->raw_view = raw;
        if (needs_scale) {
            t->scales_f16 = payload + (size_t)desc->scale_offset;
        }
        return PICO_OK;
    }

    /* Keep 2D weight matrices packed in PICO_MODE_PACKED, but always decode 1D
     * bias/vector tensors (rows == 1) to float32 so step kernels reading ->f32
     * work identically for f32, f16, i8, and i4 biases.
     * Credit: f16-bias PACKED bug reported in kai9987kai/SONAPSE-PICO-ASCENT. */
    if (mode == PICO_MODE_PACKED && desc->rows > 1u && desc->dtype != PICO_DTYPE_F32) {
        t->raw = (uint8_t *)malloc(need);
        if (!t->raw) return PICO_ERR_NOMEM;
        memcpy(t->raw, raw, need);
        if (needs_scale) {
            const uint8_t *sraw = payload + (size_t)desc->scale_offset;
            t->scales = (float *)malloc((size_t)desc->rows * sizeof(float));
            if (!t->scales) return PICO_ERR_NOMEM;
            for (uint32_t r = 0; r < desc->rows; r++) {
                t->scales[r] = pico_f16_to_f32(read_u16_le(sraw + (size_t)r * 2u));
            }
        }
        return PICO_OK;
    }

    /* Static loads supply storage for any remaining decoded vectors. */
    t->f32 = vector ? vector : (float *)malloc(n * sizeof(float));
    if (!t->f32) return PICO_ERR_NOMEM;

    if (needs_scale) {
        const uint8_t *sraw = payload + (size_t)desc->scale_offset;
        for (uint32_t r = 0; r < desc->rows; r++) {
            size_t base = (size_t)r * desc->cols;
            decode_slice(desc->dtype, raw, sraw + (size_t)r * 2u, base, desc->cols, t->f32 + base);
        }
    } else {
        decode_slice(desc->dtype, raw, NULL, 0, n, t->f32);
    }
    return PICO_OK;
}

/* Consume a private copy of the caller's storage descriptor. Only one parsed
 * tensor ever lives on the stack, regardless of how many the header contains. */
static pico_status_t decode_static_tensor(const parsed_tensor_desc_t *desc, const uint8_t *payload,
                                          size_t plen, pico_mode_t mode, pico_model_storage_t *slots) {
    if (!slots->tensor_capacity) return PICO_ERR_NOMEM;
    float *vector = NULL;
    if (needs_vector(desc, mode)) {
        if (desc->cols > slots->vector_capacity) return PICO_ERR_NOMEM;
        vector = slots->vectors;
        slots->vectors += desc->cols;
        slots->vector_capacity -= desc->cols;
    }
    pico_tensor_t *t = slots->tensors++;
    slots->tensor_capacity--;
    memset(t, 0, sizeof(*t));
    return decode_tensor(payload, plen, desc, mode, t, vector);
}

static pico_status_t bind_core_tensors(pico_model_t *m) {
    m->head_w = find_tensor(m, "head_w");
    m->head_b = find_tensor(m, "head_b");
    if (!m->head_w || !m->head_b) return PICO_ERR_FORMAT;
    if (m->head_b->rows != 1u || m->head_b->cols != m->head_w->rows) return PICO_ERR_FORMAT;
    m->out_dim = m->head_w->rows;

    if (m->kind == PICO_KIND_GRU) {
        if (m->hidden == 0u || m->in_dim == 0u) return PICO_ERR_FORMAT;
        m->w_ih = find_tensor(m, "w_ih");
        m->w_hh = find_tensor(m, "w_hh");
        m->b_ih = find_tensor(m, "b_ih");
        m->b_hh = find_tensor(m, "b_hh");
        if (!m->w_ih || !m->w_hh || !m->b_ih || !m->b_hh) return PICO_ERR_FORMAT;
        uint32_t H = m->hidden;
        if (m->w_ih->rows != 3u * H || m->w_ih->cols != m->in_dim) return PICO_ERR_FORMAT;
        if (m->w_hh->rows != 3u * H || m->w_hh->cols != H)         return PICO_ERR_FORMAT;
        if (m->b_ih->rows != 1u     || m->b_ih->cols != 3u * H)    return PICO_ERR_FORMAT;
        if (m->b_hh->rows != 1u     || m->b_hh->cols != 3u * H)    return PICO_ERR_FORMAT;
        if (m->head_w->cols != H)                                  return PICO_ERR_FORMAT;
    } else if (m->kind == PICO_KIND_CONNECTOME) {
        if (m->regions == 0u || m->region_size == 0u || m->in_dim == 0u) return PICO_ERR_FORMAT;
        uint32_t R = m->regions, Hr = m->region_size;
        /* Reject overflowing region products. Valid models are unaffected: w_in has
         * 2*N rows and is itself capped at PICO_MAX_DIM rows by the shape parser. */
        if ((uint64_t)R * (uint64_t)Hr > (uint64_t)PICO_MAX_DIM) return PICO_ERR_FORMAT;
        uint32_t N = R * Hr;
        m->w_in = find_tensor(m, "w_in");
        m->b_in = find_tensor(m, "b_in");
        if (!m->w_in || !m->b_in) return PICO_ERR_FORMAT;
        if (m->w_in->rows != 2u * N || m->w_in->cols != m->in_dim) return PICO_ERR_FORMAT;
        if (m->b_in->rows != 1u     || m->b_in->cols != 2u * N)    return PICO_ERR_FORMAT;
        if (m->head_w->cols != Hr)                                 return PICO_ERR_FORMAT;
    } else {
        return PICO_ERR_UNSUPPORTED;
    }

    return PICO_OK;
}

static pico_status_t bind_model_tensors(pico_model_t *m, const pico_model_storage_t *storage) {
    pico_status_t st = bind_core_tensors(m);
    if (st != PICO_OK || m->kind != PICO_KIND_CONNECTOME || !m->n_edges) return st;
    m->blk = storage ? storage->blocks :
        (const pico_tensor_t **)calloc(m->n_edges, sizeof(pico_tensor_t *));
    if (!m->blk) return PICO_ERR_NOMEM;
    for (uint32_t k = 0; k < m->n_edges; k++) {
        char bname[32];
        snprintf(bname, sizeof(bname), "blk%u", k);
        const pico_tensor_t *bt = find_tensor(m, bname);
        if (!bt || bt->rows != 2u * m->region_size || bt->cols != m->region_size) return PICO_ERR_FORMAT;
        m->blk[k] = bt;
    }
    return PICO_OK;
}

/* Loading and planning share the file envelope and the entire header parser. */
typedef struct {
    js_cur_t header;
    const uint8_t *payload;
    size_t plen;
} model_file_t;

static pico_status_t inspect_file(const uint8_t *buf, size_t len, int verify_sha256,
                                  model_file_t *file) {
    if (len < 12u + 32u) return PICO_ERR_FORMAT;
    if (buf[0] != PICO_MAGIC_0 || buf[1] != PICO_MAGIC_1 ||
        buf[2] != PICO_MAGIC_2 || buf[3] != PICO_MAGIC_3) {
        return PICO_ERR_FORMAT;
    }

    uint16_t ver = read_u16_le(buf + 4);
    uint32_t hlen = read_u32_le(buf + 8);
    if (ver != PICO_VERSION) return PICO_ERR_UNSUPPORTED;
    if (hlen > PICO_MAX_HEADER || (size_t)12u + (size_t)hlen > len - 32u) {
        return PICO_ERR_FORMAT;
    }

    /* SHA-256 verification of all bytes preceding trailing 32-byte digest */
    uint8_t digest[32];
    if (verify_sha256) {
        pico_sha256(buf, len - 32u, digest);
        if (memcmp(digest, buf + len - 32u, 32u) != 0) return PICO_ERR_CHECKSUM;
    }

    size_t p0 = ((12u + (size_t)hlen + 7u) / 8u) * 8u;
    if (p0 > len - 32u) return PICO_ERR_FORMAT;
    file->header = (js_cur_t){(const char *)buf + 12u, (const char *)buf + 12u + hlen, 0};
    file->payload = buf + p0;
    file->plen = len - 32u - p0;
    return PICO_OK;
}

typedef pico_status_t (*tensor_visitor_t)(void *ctx, const parsed_tensor_desc_t *desc);

static pico_status_t parse_header(js_cur_t cur, pico_model_t *m, const pico_model_storage_t *storage,
                                  tensor_visitor_t visit, void *ctx) {
    uint32_t max_endpoint = 0;
    int has_kind = 0;
    m->n_tensors = 0;
    if (!js_consume(&cur, '{')) return PICO_ERR_FORMAT;
    for (;;) {
        char key[32];
        if (!js_parse_string(&cur, key, sizeof(key)) || !js_consume(&cur, ':')) return PICO_ERR_FORMAT;
        if (strcmp(key, "model") == 0) {
            pico_status_t st = parse_model_obj(&cur, m, &has_kind, storage, &max_endpoint);
            if (st != PICO_OK) return st;
        } else if (strcmp(key, "tensors") == 0) {
            if (!js_consume(&cur, '[')) return PICO_ERR_FORMAT;
            if (!js_consume(&cur, ']')) {
                do {
                    parsed_tensor_desc_t desc;
                    if (!parse_tensor_desc(&cur, &desc)) return PICO_ERR_FORMAT;
                    pico_status_t st = visit(ctx, &desc);
                    if (st != PICO_OK) return st;
                    m->n_tensors++;
                } while (js_consume(&cur, ','));
                if (!js_consume(&cur, ']')) return PICO_ERR_FORMAT;
            }
        } else if (strcmp(key, "meta") == 0) {
            if (!parse_meta_obj(&cur, m)) return PICO_ERR_FORMAT;
        } else if (!js_skip_value(&cur)) {
            return PICO_ERR_FORMAT;
        }
        if (js_consume(&cur, ',')) continue;
        if (js_consume(&cur, '}')) break;
        return PICO_ERR_FORMAT;
    }
    js_ws(&cur);
    if (cur.p != cur.end || !has_kind || !m->n_tensors) return PICO_ERR_FORMAT;
    if (m->kind == PICO_KIND_CONNECTOME && m->n_edges && max_endpoint >= m->regions) {
        return PICO_ERR_FORMAT;
    }
    return PICO_OK;
}

typedef struct {
    model_file_t file;
    pico_mode_t mode;
    pico_model_storage_t *storage;
    parsed_tensor_desc_t *descs;
    uint32_t count, capacity;
} tensor_loader_t;

static pico_status_t load_descriptor(void *ctx, const parsed_tensor_desc_t *desc) {
    tensor_loader_t *loader = ctx;
    if (loader->storage) {
        return decode_static_tensor(desc, loader->file.payload, loader->file.plen,
                                    loader->mode, loader->storage);
    }
    if (loader->count == loader->capacity) {
        uint32_t cap = loader->capacity ? loader->capacity * 2u : 16u;
        parsed_tensor_desc_t *nd = realloc(loader->descs, cap * sizeof(*nd));
        if (!nd) return PICO_ERR_NOMEM;
        loader->descs = nd;
        loader->capacity = cap;
    }
    loader->descs[loader->count++] = *desc;
    return PICO_OK;
}

static pico_status_t pico_load_buffer_impl(const uint8_t *buf, size_t len,
                                           pico_mode_t mode, int verify_sha256,
                                           int borrow_stream, pico_model_storage_t *storage,
                                           pico_model_t *out) {
    if (!buf || !out) return PICO_ERR_ARG;
    if (mode != PICO_MODE_FP32 && mode != PICO_MODE_PACKED && !stream_mode(mode)) {
        return PICO_ERR_ARG;
    }
    memset(out, 0, sizeof(*out));
    out->mode = mode;
    out->file_bytes = len;

    tensor_loader_t loader = {0};
    pico_status_t st = inspect_file(buf, len, verify_sha256, &loader.file);
    if (st != PICO_OK) return st;
    memcpy(out->sha256, buf + len - 32u, 32u);
    loader.mode = mode;
    loader.storage = storage;
    if (storage) {
        /* Establish caller ownership before parsing, including error cleanup. */
        out->backing_len = len;
        out->tensors = storage->tensors;
    }
    st = parse_header(loader.file.header, out, storage, load_descriptor, &loader);
    if (st != PICO_OK) goto fail;
    if (storage && out->n_edges > storage->edge_capacity) {
        st = PICO_ERR_NOMEM;
        goto fail;
    }

    const uint8_t *payload = loader.file.payload;
    size_t plen = loader.file.plen;
    if (stream_mode(mode) && !borrow_stream) {
        /* Copy only the payload slice so caller may free `buf` safely. */
        out->backing_buf = (uint8_t *)malloc(plen ? plen : 1u);
        if (!out->backing_buf) { st = PICO_ERR_NOMEM; goto fail; }
        if (plen > 0) memcpy(out->backing_buf, payload, plen);
        out->backing_len = plen;
        payload = out->backing_buf;
    }

    if (!storage) {
        out->tensors = (pico_tensor_t *)calloc(out->n_tensors, sizeof(pico_tensor_t));
        if (!out->tensors) { st = PICO_ERR_NOMEM; goto fail; }
        for (uint32_t i = 0; i < out->n_tensors; i++) {
            st = decode_tensor(payload, plen, &loader.descs[i], mode, &out->tensors[i], NULL);
            if (st != PICO_OK) goto fail;
        }
        free(loader.descs);
        loader.descs = NULL;
    }

    st = bind_model_tensors(out, storage);
    if (st != PICO_OK) goto fail;
    return PICO_OK;

fail:
    if (loader.descs) free(loader.descs);
    pico_model_free(out);
    return st;
}

/* Retain just the shapes needed by the same binding checks as a full load.
 * Extra tensors still consume storage, even if the kernels do not use them. */
static const char *const core_names[] = {
    "head_w", "head_b", "w_ih", "w_hh", "b_ih", "b_hh", "w_in", "b_in"
};

typedef struct {
    pico_tensor_t core[sizeof(core_names) / sizeof(core_names[0])];
    pico_mode_t mode;
    size_t plen, vectors;
} shape_plan_t;

static pico_status_t plan_shape(void *ctx, const parsed_tensor_desc_t *desc) {
    shape_plan_t *plan = ctx;
    pico_status_t st = validate_tensor(desc, plan->plen);
    if (st != PICO_OK) return st;
    if (needs_vector(desc, plan->mode)) {
        if (desc->cols > SIZE_MAX / sizeof(float) - plan->vectors) return PICO_ERR_FORMAT;
        plan->vectors += desc->cols;
    }
    for (size_t i = 0; i < sizeof(core_names) / sizeof(core_names[0]); i++) {
        pico_tensor_t *t = &plan->core[i];
        if (!t->rows && strcmp(desc->name, core_names[i]) == 0) {
            memcpy(t->name, desc->name, sizeof(t->name));
            t->rows = desc->rows;
            t->cols = desc->cols;
            break;
        }
    }
    return PICO_OK;
}

/* Each required tensor descriptor takes more than 32 header bytes just
 * for its mandatory keys. One bit per possible block bounds stack usage. */
typedef struct {
    uint32_t count, found, width;
    uint8_t seen[(PICO_MAX_HEADER / 32u + 7u) / 8u];
} block_plan_t;

static pico_status_t plan_block(void *ctx, const parsed_tensor_desc_t *desc) {
    block_plan_t *blocks = ctx;
    if (strncmp(desc->name, "blk", 3) != 0) return PICO_OK;
    const char *p = desc->name + 3;
    if (!*p || (*p == '0' && p[1])) return PICO_OK;
    uint32_t k = 0;
    for (; *p; p++) {
        if (*p < '0' || *p > '9') return PICO_OK;
        k = 10u * k + (unsigned)(*p - '0');
        if (k >= blocks->count) return PICO_OK;
    }
    /* Match find_tensor's first occurrence rule, including duplicate names. */
    uint8_t mask = (uint8_t)(1u << (k % 8u));
    if (blocks->seen[k / 8u] & mask) return PICO_OK;
    if (desc->rows != 2u * blocks->width || desc->cols != blocks->width) return PICO_ERR_FORMAT;
    blocks->seen[k / 8u] |= mask;
    blocks->found++;
    return PICO_OK;
}

pico_status_t pico_plan_buffer_static(const uint8_t *buf, size_t len, int verify_sha256,
                                     pico_static_requirements_t *out) {
    return pico_plan_buffer_static_mode(buf, len, PICO_MODE_MMAP_STREAM, verify_sha256, out);
}

pico_status_t pico_plan_buffer_static_mode(const uint8_t *buf, size_t len, pico_mode_t mode,
                                          int verify_sha256, pico_static_requirements_t *out) {
    if (!out) return PICO_ERR_ARG;
    memset(out, 0, sizeof(*out));
    if (!buf || !stream_mode(mode)) return PICO_ERR_ARG;
    model_file_t file;
    pico_status_t st = inspect_file(buf, len, verify_sha256, &file);
    if (st != PICO_OK) return st;

    /* Zero capacity counts edges without saving them or allocating arrays. */
    const pico_model_storage_t empty = {0};
    pico_model_t m = {0};
    shape_plan_t plan = {.mode = mode, .plen = file.plen};
    st = parse_header(file.header, &m, &empty, plan_shape, &plan);
    if (st != PICO_OK) return st;
    size_t tensor_count = m.n_tensors;
    if (m.kind == PICO_KIND_CONNECTOME && m.n_edges) {
        /* Tensors may precede the model. Revisit only the header once the
         * final edge count and region width are known. */
        block_plan_t blocks = {.count = m.n_edges, .width = m.region_size};
        if (blocks.count > tensor_count || blocks.count > sizeof(blocks.seen) * 8u) {
            return PICO_ERR_FORMAT;
        }
        st = parse_header(file.header, &m, &empty, plan_block, &blocks);
        if (st != PICO_OK) return st;
        if (blocks.found != blocks.count) return PICO_ERR_FORMAT;
    }
    m.tensors = plan.core;
    m.n_tensors = sizeof(plan.core) / sizeof(plan.core[0]);
    st = bind_core_tensors(&m);
    if (st != PICO_OK) return st;

    out->tensor_count = tensor_count;
    out->edge_count = m.n_edges;
    out->vector_floats = plan.vectors;
    out->input_floats = m.in_dim;
    out->output_floats = m.out_dim;
    out->state_floats = pico_model_state_dim(&m);
    out->scratch_floats = pico_model_scratch_floats(&m);
    out->compact_scratch_floats = pico_model_compact_scratch_floats(&m);
    out->checkpoint_bytes = pico_model_checkpoint_size(&m);
    return PICO_OK;
}

static int add_product(size_t *total, size_t count, size_t width) {
    if (width && count > (SIZE_MAX - *total) / width) return 0;
    *total += count * width;
    return 1;
}

pico_status_t pico_static_memory_bytes(const pico_static_requirements_t *req, size_t sessions,
                                       size_t workers, int compact, size_t *bytes) {
    if (!bytes) return PICO_ERR_ARG;
    *bytes = 0;
    if (!req || !sessions || !workers || (compact != 0 && compact != 1) ||
        !req->tensor_count || !req->state_floats) return PICO_ERR_ARG;
    size_t scratch = compact ? req->compact_scratch_floats : req->scratch_floats;
    size_t total = sizeof(pico_model_t);
    size_t floats = req->vector_floats;
    if (!scratch ||
        !add_product(&total, req->tensor_count, sizeof(pico_tensor_t)) ||
        !add_product(&total, req->edge_count, sizeof(pico_edge_t) + sizeof(const pico_tensor_t *)) ||
        !add_product(&floats, sessions, req->state_floats) ||
        !add_product(&floats, workers, scratch) ||
        !add_product(&total, floats, sizeof(float))) return PICO_ERR_ARG;
    *bytes = total;
    return PICO_OK;
}

pico_status_t pico_load_buffer(const uint8_t *buf, size_t len,
                               pico_mode_t mode, int verify_sha256,
                               pico_model_t *out) {
    return pico_load_buffer_impl(buf, len, mode, verify_sha256, 0, NULL, out);
}

pico_status_t pico_load_buffer_borrowed(const uint8_t *buf, size_t len,
                                        pico_mode_t mode, int verify_sha256,
                                        pico_model_t *out) {
    return pico_load_buffer_impl(buf, len, mode, verify_sha256, 1, NULL, out);
}

pico_status_t pico_load_buffer_static(const uint8_t *buf, size_t len, int verify_sha256,
                                     const pico_model_storage_t *storage, pico_model_t *out) {
    return pico_load_buffer_static_mode(buf, len, PICO_MODE_MMAP_STREAM, verify_sha256, storage, out);
}

pico_status_t pico_load_buffer_static_mode(const uint8_t *buf, size_t len, pico_mode_t mode,
                                          int verify_sha256, const pico_model_storage_t *storage,
                                          pico_model_t *out) {
    if (!out) return PICO_ERR_ARG;
    pico_status_t st = PICO_ERR_ARG;
    if (stream_mode(mode) && storage && (!storage->tensor_capacity || storage->tensors) &&
        (!storage->vector_capacity || storage->vectors) &&
        (!storage->edge_capacity || (storage->edges && storage->blocks))) {
        pico_model_storage_t slots = *storage;
        st = pico_load_buffer_impl(buf, len, mode, verify_sha256, 1, &slots, out);
    }
    if (st != PICO_OK) memset(out, 0, sizeof(*out));
    return st;
}

pico_status_t pico_load_file(const char *path,
                             pico_mode_t mode, int verify_sha256,
                             pico_model_t *out) {
    if (!path || !out) return PICO_ERR_ARG;
    if (mode != PICO_MODE_FP32 && mode != PICO_MODE_PACKED && !stream_mode(mode)) {
        return PICO_ERR_ARG;
    }

#if PICO_HAVE_POSIX_MMAP
    if (stream_mode(mode)) {
        int fd = open(path, O_RDONLY);
        if (fd < 0) return PICO_ERR_IO;
        struct stat st_info;
        if (fstat(fd, &st_info) != 0) {
            close(fd);
            return PICO_ERR_IO;
        }
        if (S_ISREG(st_info.st_mode)) {
            if (st_info.st_size < 0 ||
                (uint64_t)st_info.st_size > (uint64_t)SIZE_MAX) {
                close(fd);
                return PICO_ERR_FORMAT;
            }
            size_t len = (size_t)st_info.st_size;
            if (len < 12u + 32u) {
                close(fd);
                return PICO_ERR_FORMAT;
            }
            void *mapped = mmap(NULL, len, PROT_READ, MAP_PRIVATE, fd, 0);
            close(fd);
            if (mapped != MAP_FAILED) {
                pico_status_t st = pico_load_buffer_impl(
                    (const uint8_t *)mapped, len, mode, verify_sha256, 1, NULL, out);
                if (st == PICO_OK) {
                    out->backing_mmap = mapped;
                    out->backing_len = len;
                    out->backing_is_mmap = 1;
                    return PICO_OK;
                }
                munmap(mapped, len);
                return st;
            }
        } else {
            close(fd);
        }
    }
#endif

    FILE *fp = fopen(path, "rb");
    if (!fp) return PICO_ERR_IO;

    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return PICO_ERR_IO; }
    long sz = ftell(fp);
    if (sz < 0) { fclose(fp); return PICO_ERR_IO; }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return PICO_ERR_IO; }

    size_t len = (size_t)sz;
    uint8_t *buf = (uint8_t *)malloc(len ? len : 1u);
    if (!buf) { fclose(fp); return PICO_ERR_NOMEM; }

    if (len > 0 && fread(buf, 1, len, fp) != len) {
        free(buf);
        fclose(fp);
        return PICO_ERR_IO;
    }
    fclose(fp);

    pico_status_t st = pico_load_buffer(buf, len, mode, verify_sha256, out);
    free(buf);
    return st;
}

void pico_model_free(pico_model_t *m) {
    if (!m) return;
    if (m->backing_len && !m->backing_mmap && !m->backing_buf) {
        /* Static loader view. The caller owns all arrays and the file bytes. */
        memset(m, 0, sizeof(*m));
        return;
    }
    if (m->tensors) {
        for (uint32_t i = 0; i < m->n_tensors; i++) {
            free(m->tensors[i].f32);
            free(m->tensors[i].raw);
            free(m->tensors[i].scales);
        }
        free(m->tensors);
    }
    if (m->edges) free(m->edges);
    if (m->blk) free((void *)m->blk);
#if PICO_HAVE_POSIX_MMAP
    if (m->backing_mmap && m->backing_len > 0) {
        munmap(m->backing_mmap, m->backing_len);
    }
#endif
    if (m->backing_buf) free(m->backing_buf);
    memset(m, 0, sizeof(*m));
}

pico_status_t pico_model_create_from_buffer(const uint8_t *buf, size_t len,
                                            pico_mode_t mode, int verify_sha256,
                                            pico_model_t **out) {
    if (!out) return PICO_ERR_ARG;
    *out = NULL;
    if (!buf) return PICO_ERR_ARG;
    pico_model_t *m = (pico_model_t *)malloc(sizeof(*m));
    if (!m) return PICO_ERR_NOMEM;
    pico_status_t status = pico_load_buffer(buf, len, mode, verify_sha256, m);
    if (status == PICO_OK) *out = m;
    else free(m);
    return status;
}

pico_status_t pico_model_create_from_file(const char *path, pico_mode_t mode,
                                          int verify_sha256, pico_model_t **out) {
    if (!out) return PICO_ERR_ARG;
    *out = NULL;
    if (!path) return PICO_ERR_ARG;
    pico_model_t *m = (pico_model_t *)malloc(sizeof(*m));
    if (!m) return PICO_ERR_NOMEM;
    pico_status_t status = pico_load_file(path, mode, verify_sha256, m);
    if (status == PICO_OK) *out = m;
    else free(m);
    return status;
}

void pico_model_destroy(pico_model_t *m) {
    pico_model_free(m);
    free(m);
}

uint32_t pico_model_in_dim(const pico_model_t *m) {
    return m ? m->in_dim : 0u;
}

uint32_t pico_model_out_dim(const pico_model_t *m) {
    return m ? m->out_dim : 0u;
}

size_t pico_model_weight_bytes(const pico_model_t *m) {
    if (!m) return 0;
    size_t total = 0;
    for (uint32_t i = 0; i < m->n_tensors; i++) {
        const pico_tensor_t *t = &m->tensors[i];
        if (t->f32)    total += (size_t)t->rows * (size_t)t->cols * sizeof(float);
        if (t->raw)    total += t->raw_nbytes;
        if (t->scales) total += (size_t)t->rows * sizeof(float);
    }
    if (m->backing_buf) total += m->backing_len;
    return total;
}

/* =========================================================================
 * 5. Matvec Kernels (FP32 & On-the-Fly Packed i4/i8/f16)
 * ========================================================================= */

/* Branchless signed 4-bit nibble decode: [0..7]->[0..7], [8..15]->[-8..-1] */
static int8_t i4_to_i8(unsigned nib) {
    return (int8_t)(((int)(nib ^ 8u)) - 8);
}

static float dot_f32(const float * restrict wr, const float * restrict x, uint32_t cols) {
    float acc = 0.0f;
    for (uint32_t c = 0; c < cols; c++) {
        acc += wr[c] * x[c];
    }
    return acc;
}

static float dot_i8(const int8_t * restrict wr, const float * restrict x, uint32_t cols) {
    float acc = 0.0f;
    for (uint32_t c = 0; c < cols; c++) {
        acc += (float)wr[c] * x[c];
    }
    return acc;
}

/* Unpacks 32 packed bytes (64 INT4 weights) at a time into L1 stack buffer so
 * GCC/Clang auto-vectorizes the int8->f32 FMA reduction cleanly for any width. */
static float dot_i4_pairs(const uint8_t * restrict rp, const float * restrict x, uint32_t pairs) {
    int8_t tmp[64];
    float acc = 0.0f;
    uint32_t b = 0;
    while (b < pairs) {
        uint32_t chunk = pairs - b;
        if (chunk > 32u) chunk = 32u;
        for (uint32_t j = 0; j < chunk; j++) {
            uint8_t byte = rp[b + j];
            tmp[2u * j]      = i4_to_i8(byte & 0x0Fu);
            tmp[2u * j + 1u] = i4_to_i8(byte >> 4);
        }
        const float * restrict xp = x + ((size_t)b << 1);
        uint32_t n = chunk << 1;
        for (uint32_t c = 0; c < n; c++) {
            acc += (float)tmp[c] * xp[c];
        }
        b += chunk;
    }
    return acc;
}

static void matvec_slice(const pico_tensor_t *W, const float * restrict x,
                         const pico_tensor_t *bias_tensor, float * restrict y,
                         uint32_t row_start, uint32_t row_count) {
    uint32_t cols = W->cols;
    /* All biased projections overwrite y. In ROM mode decode each bias
     * into its output slot, then consume it before storing that row's result.
     * Edge projections accumulate into y and never have a bias. */
    const float *bias = NULL;
    if (bias_tensor) {
        if (bias_tensor->f32) {
            bias = bias_tensor->f32 + row_start;
        } else {
            decode_slice(bias_tensor->dtype, bias_tensor->raw_view, bias_tensor->scales_f16,
                         row_start, row_count, y);
            bias = y;
        }
    }

    const int accumulate = bias == NULL;
    if (W->f32 != NULL) {
        for (uint32_t i = 0; i < row_count; i++) {
            uint32_t r = row_start + i;
            float acc = dot_f32(W->f32 + (size_t)r * cols, x, cols)
                      + (bias ? bias[i] : 0.0f);
            if (accumulate) y[i] += acc;
            else            y[i] = acc;
        }
        return;
    }

    const uint8_t *raw_bytes = W->raw_view ? W->raw_view : W->raw;

    if (W->dtype == PICO_DTYPE_I4) {
        const uint8_t *raw = raw_bytes;
        const float *scales = W->scales;
        const uint8_t *scales_f16 = W->scales_f16;

        if ((cols & 1u) == 0u) {
            /* Fast path: even cols -> every row starts on a byte boundary */
            uint32_t half_cols = cols >> 1;
            for (uint32_t i = 0; i < row_count; i++) {
                uint32_t r = row_start + i;
                float sc = scales ? scales[r]
                                  : pico_f16_to_f32(read_u16_le(scales_f16 + (size_t)r * 2u));
                float acc = dot_i4_pairs(raw + (size_t)r * half_cols, x, half_cols);
                float val = acc * sc + (bias ? bias[i] : 0.0f);
                if (accumulate) y[i] += val;
                else            y[i] = val;
            }
        } else {
            /* Exact odd-col path matching row-major flattened pack_i4 */
            for (uint32_t i = 0; i < row_count; i++) {
                uint32_t r = row_start + i;
                float sc = scales ? scales[r]
                                  : pico_f16_to_f32(read_u16_le(scales_f16 + (size_t)r * 2u));
                size_t base = (size_t)r * cols;
                float acc = 0.0f;

                if (base & 1u) {
                    acc = (float)i4_to_i8(raw[base >> 1] >> 4) * x[0]
                        + dot_i4_pairs(raw + ((base + 1u) >> 1), x + 1u, (cols - 1u) >> 1);
                } else {
                    const uint8_t *rp = raw + (base >> 1);
                    uint32_t pairs = cols >> 1;
                    acc = dot_i4_pairs(rp, x, pairs)
                        + (float)i4_to_i8(rp[pairs] & 0x0Fu) * x[cols - 1u];
                }

                float val = acc * sc + (bias ? bias[i] : 0.0f);
                if (accumulate) y[i] += val;
                else            y[i] = val;
            }
        }
    } else if (W->dtype == PICO_DTYPE_I8) {
        const int8_t *raw = (const int8_t *)raw_bytes;
        const float *scales = W->scales;
        const uint8_t *scales_f16 = W->scales_f16;
        for (uint32_t i = 0; i < row_count; i++) {
            uint32_t r = row_start + i;
            float sc = scales ? scales[r]
                              : pico_f16_to_f32(read_u16_le(scales_f16 + (size_t)r * 2u));
            float acc = dot_i8(raw + (size_t)r * cols, x, cols);
            float val = acc * sc + (bias ? bias[i] : 0.0f);
            if (accumulate) y[i] += val;
            else            y[i] = val;
        }
    } else if (W->dtype == PICO_DTYPE_F16) {
        const uint8_t *raw = raw_bytes;
        for (uint32_t i = 0; i < row_count; i++) {
            uint32_t r = row_start + i;
            const uint8_t *rp = raw + (size_t)r * cols * 2u;
            float acc = bias ? bias[i] : 0.0f;
            for (uint32_t c = 0; c < cols; c++) {
                acc += pico_f16_to_f32(read_u16_le(rp + (size_t)c * 2u)) * x[c];
            }
            if (accumulate) y[i] += acc;
            else            y[i] = acc;
        }
    } else if (W->dtype == PICO_DTYPE_F32 && raw_bytes != NULL) {
        for (uint32_t i = 0; i < row_count; i++) {
            uint32_t r = row_start + i;
            const uint8_t *rp = raw_bytes + (size_t)r * cols * 4u;
            float acc = bias ? bias[i] : 0.0f;
            for (uint32_t c = 0; c < cols; c++) {
                acc += read_f32_le(rp + (size_t)c * 4u) * x[c];
            }
            if (accumulate) y[i] += acc;
            else            y[i] = acc;
        }
    }
}

static double sigmoid_d(double x) {
    return 1.0 / (1.0 + exp(-x));
}

/* =========================================================================
 * 6. Agent Lifecycle & Streaming Step
 * ========================================================================= */

typedef struct {
    uint32_t state_dim;
    size_t buffer_len;     /* floats in each of buf_a and buf_b, zero if compact */
    size_t scratch_floats; /* total, including logits */
} agent_layout_t;

/* Keep a tile small relative to the state on tiny models. The maximum
 * of eight rows bounds temporary GRU projections at 48 floats. */
static uint32_t compact_rows(uint32_t dim) {
    uint32_t rows = dim / 8u;
    if (!rows) return 1u;
    return rows > 8u ? 8u : rows;
}

static agent_layout_t agent_layout(const pico_model_t *m, int compact) {
    agent_layout_t layout = {0};
    if (!m || !m->in_dim || m->in_dim > PICO_MAX_DIM ||
        !m->out_dim || m->out_dim > PICO_MAX_DIM) return layout;

    uint64_t dim;
    uint32_t gates;
    if (m->kind == PICO_KIND_GRU) {
        dim = m->hidden;
        gates = 3u;
    } else if (m->kind == PICO_KIND_CONNECTOME) {
        dim = (uint64_t)m->regions * m->region_size;
        gates = 2u;
    } else {
        return layout;
    }
    /* Each gate buffer has one float per row of w_ih or w_in. */
    if (!dim || dim > PICO_MAX_DIM / gates) return layout;
    uint64_t scratch = 2u * gates * dim + m->out_dim;
    if (compact) {
        /* The output head runs after the state update, so the same space
         * holds the projection tiles and then the logits. */
        uint32_t rows = compact_rows((uint32_t)dim);
        scratch = m->kind == PICO_KIND_GRU ? dim + 6u * rows : 2u * dim + 2u * rows;
        if (scratch < m->out_dim) scratch = m->out_dim;
    }
    if (dim + scratch > SIZE_MAX / sizeof(float)) return layout;
    layout.state_dim = (uint32_t)dim;
    layout.buffer_len = compact ? 0u : (size_t)dim * gates;
    layout.scratch_floats = (size_t)scratch;
    return layout;
}

size_t pico_model_state_dim(const pico_model_t *m) {
    return agent_layout(m, 0).state_dim;
}

size_t pico_model_scratch_floats(const pico_model_t *m) {
    return agent_layout(m, 0).scratch_floats;
}

size_t pico_model_compact_scratch_floats(const pico_model_t *m) {
    return agent_layout(m, 1).scratch_floats;
}

static pico_status_t agent_init(pico_agent_t *ag, const pico_model_t *m, int compact) {
    if (!ag || !m) return PICO_ERR_ARG;
    memset(ag, 0, sizeof(*ag));
    agent_layout_t layout = agent_layout(m, compact);
    if (!layout.state_dim) return PICO_ERR_ARG;
    ag->model = m;
    ag->state_dim = layout.state_dim;

    ag->h = (float *)calloc(ag->state_dim, sizeof(float));
    if (!compact) {
        ag->buf_a = (float *)malloc(layout.buffer_len * sizeof(float));
        ag->buf_b = (float *)malloc(layout.buffer_len * sizeof(float));
    }
    ag->logits = (float *)calloc(compact ? layout.scratch_floats : m->out_dim, sizeof(float));

    if (!ag->h || !ag->logits || (!compact && (!ag->buf_a || !ag->buf_b))) {
        pico_agent_free(ag);
        return PICO_ERR_NOMEM;
    }
    return PICO_OK;
}

pico_status_t pico_agent_init(pico_agent_t *ag, const pico_model_t *m) {
    return agent_init(ag, m, 0);
}

pico_status_t pico_agent_init_compact(pico_agent_t *ag, const pico_model_t *m) {
    return agent_init(ag, m, 1);
}

static pico_status_t agent_create(const pico_model_t *m, pico_agent_t **out, int compact) {
    if (!out) return PICO_ERR_ARG;
    *out = NULL;
    if (!m) return PICO_ERR_ARG;
    pico_agent_t *ag = (pico_agent_t *)malloc(sizeof(*ag));
    if (!ag) return PICO_ERR_NOMEM;
    pico_status_t status = agent_init(ag, m, compact);
    if (status == PICO_OK) *out = ag;
    else free(ag);
    return status;
}

pico_status_t pico_agent_create(const pico_model_t *m, pico_agent_t **out) {
    return agent_create(m, out, 0);
}

pico_status_t pico_agent_create_compact(const pico_model_t *m, pico_agent_t **out) {
    return agent_create(m, out, 1);
}

void pico_agent_reset(pico_agent_t *ag) {
    if (!ag || !ag->h) return;
    memset(ag->h, 0, (size_t)ag->state_dim * sizeof(float));
}

/* The same gate arithmetic is used for full projections and compact tiles.
 * gi and gh each contain three consecutive vectors of length n. */
static void gru_update(const float *h, float *next, const float *gi, const float *gh, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        double r = sigmoid_d((double)gi[i] + (double)gh[i]);
        double z = sigmoid_d((double)gi[n + i] + (double)gh[n + i]);
        double candidate = tanh((double)gi[2u * n + i] + r * (double)gh[2u * n + i]);
        next[i] = (float)((1.0 - z) * candidate + z * (double)h[i]);
    }
}

/* Pack the same range of rows from each gate contiguously, including a
 * possibly shorter last tile. */
static void project_tile(const pico_tensor_t *weights, const float *x, const pico_tensor_t *bias,
                         float *out, uint32_t gates, uint32_t dim, uint32_t start, uint32_t n) {
    for (uint32_t g = 0; g < gates; g++) {
        uint32_t row = g * dim + start;
        matvec_slice(weights, x, bias, out + g * n, row, n);
    }
}

static void gru_step(pico_agent_t *ag, const float *obs) {
    const pico_model_t *m = ag->model;
    uint32_t H = m->hidden;
    if (ag->buf_a) {
        matvec_slice(m->w_ih, obs,   m->b_ih, ag->buf_a, 0, 3u * H);
        matvec_slice(m->w_hh, ag->h, m->b_hh, ag->buf_b, 0, 3u * H);
        gru_update(ag->h, ag->h, ag->buf_a, ag->buf_b, H);
        return;
    }

    /* Every recurrent row needs the full old state. Stage the next state
     * in the first H floats until the last tile has read the old one. */
    float *next = ag->logits;
    float *gi = next + H;
    uint32_t rows = compact_rows(H);
    for (uint32_t start = 0; start < H; start += rows) {
        uint32_t n = H - start < rows ? H - start : rows;
        float *gh = gi + 3u * n;
        project_tile(m->w_ih, obs, m->b_ih, gi, 3u, H, start, n);
        project_tile(m->w_hh, ag->h, m->b_hh, gh, 3u, H, start, n);
        gru_update(ag->h + start, next + start, gi, gh, n);
    }
    memcpy(ag->h, next, (size_t)H * sizeof(float));
}

static void connectome_update(float *h, const float *xi, const float *zc, const float *zg,
                              uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        double g = sigmoid_d((double)xi[n + i] + (double)zg[i]);
        h[i] = (float)((1.0 - g) * (double)h[i] + g * tanh((double)xi[i] + (double)zc[i]));
    }
}

static void connectome_step(pico_agent_t *ag, const float *obs) {
    const pico_model_t *m = ag->model;
    uint32_t Hr = m->region_size;
    uint32_t N = ag->state_dim;
    float *zc = ag->buf_b ? ag->buf_b : ag->logits;
    float *zg = zc + N;
    if (ag->buf_a) {
        matvec_slice(m->w_in, obs, m->b_in, ag->buf_a, 0, 2u * N);
    }

    /* Accumulate all edges once in file order before changing any state.
     * After this pass each cell can be updated independently in place. */
    memset(zc, 0, (size_t)(2u * N) * sizeof(float));
    for (uint32_t k = 0; k < m->n_edges; k++) {
        uint32_t d = m->edges[k].dst;
        uint32_t s = m->edges[k].src;
        const float *hs = ag->h + (size_t)s * Hr;
        matvec_slice(m->blk[k], hs, NULL, zc + (size_t)d * Hr, 0,  Hr);
        matvec_slice(m->blk[k], hs, NULL, zg + (size_t)d * Hr, Hr, Hr);
    }
    if (ag->buf_a) {
        connectome_update(ag->h, ag->buf_a, zc, zg, N);
        return;
    }

    float *xi = zg + N;
    uint32_t rows = compact_rows(N);
    for (uint32_t start = 0; start < N; start += rows) {
        uint32_t n = N - start < rows ? N - start : rows;
        project_tile(m->w_in, obs, m->b_in, xi, 2u, N, start, n);
        connectome_update(ag->h + start, xi, zc + start, zg + start, n);
    }
}

int pico_agent_step(pico_agent_t *ag, const float *obs, float *logits_out) {
    if (!ag || !ag->model || !ag->h || !obs || !ag->logits) return -1;
    const pico_model_t *m = ag->model;
    const float *out_vec;
    if (m->kind == PICO_KIND_GRU) {
        gru_step(ag, obs);
        out_vec = ag->h;
    } else {
        connectome_step(ag, obs);
        out_vec = ag->h + (size_t)(m->regions - 1u) * m->region_size;
    }

    matvec_slice(m->head_w, out_vec, m->head_b, ag->logits, 0, m->out_dim);

    int best = 0;
    float best_v = ag->logits[0];
    for (uint32_t i = 1; i < m->out_dim; i++) {
        if (ag->logits[i] > best_v) {
            best_v = ag->logits[i];
            best = (int)i;
        }
    }

    if (logits_out) {
        memcpy(logits_out, ag->logits, (size_t)m->out_dim * sizeof(float));
    }
    return best;
}

static int valid_sequence(const pico_model_t *model, const float *obs, size_t n_steps,
                          const int *actions_out, const float *logits_out) {
    if (n_steps == 0) return 1;

    size_t in_dim = model->in_dim;
    size_t out_dim = model->out_dim;
    return obs && in_dim != 0 && out_dim != 0 &&
        n_steps <= SIZE_MAX / sizeof(float) / in_dim &&
        (!logits_out || n_steps <= SIZE_MAX / sizeof(float) / out_dim) &&
        (!actions_out || n_steps <= SIZE_MAX / sizeof(*actions_out));
}

static void run_sequence(pico_agent_t *ag, const float *obs, size_t n_steps,
                         int *actions_out, float *logits_out) {
    if (n_steps == 0) return;
    size_t in_dim = ag->model->in_dim;
    size_t out_dim = ag->model->out_dim;
    for (size_t step = 0; step < n_steps; step++) {
        float *logits = logits_out ? logits_out + step * out_dim : NULL;
        int action = pico_agent_step(ag, obs + step * in_dim, logits);
        if (actions_out) actions_out[step] = action;
    }
}

pico_status_t pico_agent_run_sequence(pico_agent_t *ag, const float *obs, size_t n_steps,
                                     int *actions_out, float *logits_out) {
    if (!ag || !ag->model || !ag->h ||
        !valid_sequence(ag->model, obs, n_steps, actions_out, logits_out)) {
        return PICO_ERR_ARG;
    }
    run_sequence(ag, obs, n_steps, actions_out, logits_out);
    return PICO_OK;
}

static int valid_state_buffer(const pico_agent_t *ag, const float *state, size_t state_dim) {
    return ag && ag->model && state && state_dim != 0u && state_dim == ag->state_dim;
}

pico_status_t pico_agent_run_sequence_with_state(pico_agent_t *ag, float *state, size_t state_dim,
                                                const float *obs, size_t n_steps,
                                                int *actions_out, float *logits_out) {
    if (!valid_state_buffer(ag, state, state_dim) || !ag->h) return PICO_ERR_ARG;
    /* Borrow scratch through a local view. Ownership and the original state
     * pointer stay with ag. */
    pico_agent_t view = *ag;
    view.h = state;
    return pico_agent_run_sequence(&view, obs, n_steps, actions_out, logits_out);
}

/* Only the local view's state pointer changes. Validate the whole batch
 * before touching scratch, session state or outputs. */
static pico_status_t run_session_batch(pico_agent_t *view, const pico_session_sequence_t *sessions,
                                       size_t n_sessions) {
    if (n_sessions > SIZE_MAX / sizeof(*sessions) || (n_sessions != 0 && !sessions)) {
        return PICO_ERR_ARG;
    }

    for (size_t i = 0; i < n_sessions; i++) {
        const pico_session_sequence_t *s = &sessions[i];
        if (!valid_state_buffer(view, s->state, s->state_dim) ||
            !valid_sequence(view->model, s->obs, s->n_steps, s->actions_out, s->logits_out)) {
            return PICO_ERR_ARG;
        }
    }

    for (size_t i = 0; i < n_sessions; i++) {
        const pico_session_sequence_t *s = &sessions[i];
        view->h = s->state;
        run_sequence(view, s->obs, s->n_steps, s->actions_out, s->logits_out);
    }
    return PICO_OK;
}

pico_status_t pico_agent_run_session_batch(pico_agent_t *ag, const pico_session_sequence_t *sessions,
                                          size_t n_sessions) {
    if (!ag || !ag->model || !ag->h) return PICO_ERR_ARG;
    pico_agent_t view = *ag;
    return run_session_batch(&view, sessions, n_sessions);
}

static pico_status_t model_run_batch(const pico_model_t *m, float *scratch, size_t scratch_floats,
                                     const pico_session_sequence_t *sessions, size_t n_sessions,
                                     int compact) {
    agent_layout_t layout = agent_layout(m, compact);
    if (!layout.state_dim) return PICO_ERR_ARG;
    if (!n_sessions) return PICO_OK;
    if (!scratch || scratch_floats < layout.scratch_floats) return PICO_ERR_ARG;

    pico_agent_t view = {
        .model = m, .state_dim = layout.state_dim,
        .buf_a = compact ? NULL : scratch,
        .buf_b = compact ? NULL : scratch + layout.buffer_len,
        .logits = scratch + 2u * layout.buffer_len
    };
    return run_session_batch(&view, sessions, n_sessions);
}

pico_status_t pico_model_run_session_batch(const pico_model_t *m, float *scratch,
                                          size_t scratch_floats,
                                          const pico_session_sequence_t *sessions,
                                          size_t n_sessions) {
    return model_run_batch(m, scratch, scratch_floats, sessions, n_sessions, 0);
}

pico_status_t pico_model_run_session_batch_compact(const pico_model_t *m, float *scratch,
                                                  size_t scratch_floats,
                                                  const pico_session_sequence_t *sessions,
                                                  size_t n_sessions) {
    return model_run_batch(m, scratch, scratch_floats, sessions, n_sessions, 1);
}

void pico_agent_free(pico_agent_t *ag) {
    if (!ag) return;
    free(ag->h);
    free(ag->buf_a);
    free(ag->buf_b);
    free(ag->logits);
    memset(ag, 0, sizeof(*ag));
}

void pico_agent_destroy(pico_agent_t *ag) {
    pico_agent_free(ag);
    free(ag);
}

size_t pico_agent_state_bytes(const pico_agent_t *ag) {
    if (!ag || !ag->model) return 0;
    agent_layout_t layout = agent_layout(ag->model, ag->buf_a == NULL);
    return (layout.state_dim + layout.scratch_floats) * sizeof(float);
}

size_t pico_agent_state_dim(const pico_agent_t *ag) {
    return ag ? (size_t)ag->state_dim : 0u;
}

pico_status_t pico_agent_get_state(const pico_agent_t *ag, float *out, size_t n) {
    if (!ag || !ag->h || !out || n != (size_t)ag->state_dim) return PICO_ERR_ARG;
    memcpy(out, ag->h, n * sizeof(float));
    return PICO_OK;
}

pico_status_t pico_agent_set_state(pico_agent_t *ag, const float *in, size_t n) {
    if (!ag || !ag->h || !in || n != (size_t)ag->state_dim) return PICO_ERR_ARG;
    memcpy(ag->h, in, n * sizeof(float));
    return PICO_OK;
}

/* PST2: magic, u32 dimension, 32-byte model digest, f32 state, 32-byte checksum. */
#define CHECKPOINT_HEADER_SIZE 40u
#define CHECKPOINT_CHECKSUM_SIZE 32u
#define CHECKPOINT_OVERHEAD (CHECKPOINT_HEADER_SIZE + CHECKPOINT_CHECKSUM_SIZE)

size_t pico_model_checkpoint_size(const pico_model_t *m) {
    size_t dim = pico_model_state_dim(m);
    if (dim == 0u || dim > (SIZE_MAX - CHECKPOINT_OVERHEAD) / 4u) return 0;
    return CHECKPOINT_OVERHEAD + dim * 4u;
}

size_t pico_agent_checkpoint_size(const pico_agent_t *ag) {
    if (!ag || !ag->h || ag->state_dim != pico_model_state_dim(ag->model)) return 0;
    return pico_model_checkpoint_size(ag->model);
}

pico_status_t pico_model_export_state_checkpoint(const pico_model_t *m, const float *state,
                                                 size_t state_dim, uint8_t *buf, size_t cap) {
    if (!state || state_dim != pico_model_state_dim(m)) return PICO_ERR_ARG;
    size_t size = pico_model_checkpoint_size(m);
    if (!size || !buf || cap < size) return PICO_ERR_ARG;

    memcpy(buf, "PST2", 4);
    write_u32_le(buf + 4u, (uint32_t)state_dim);
    memcpy(buf + 8u, m->sha256, 32);
    for (size_t i = 0; i < state_dim; i++) {
        uint32_t bits;
        memcpy(&bits, &state[i], sizeof(bits));
        write_u32_le(buf + CHECKPOINT_HEADER_SIZE + i * 4u, bits);
    }
    size_t body_size = size - CHECKPOINT_CHECKSUM_SIZE;
    pico_sha256(buf, body_size, buf + body_size);
    return PICO_OK;
}

pico_status_t pico_model_import_state_checkpoint(const pico_model_t *m, float *state,
                                                 size_t state_dim, const uint8_t *buf, size_t len) {
    if (!state || !state_dim || state_dim != pico_model_state_dim(m) || !buf) {
        return PICO_ERR_ARG;
    }
    if (len < CHECKPOINT_OVERHEAD || memcmp(buf, "PST2", 4) != 0) {
        return PICO_ERR_CHECKPOINT_FORMAT;
    }

    uint32_t dim = read_u32_le(buf + 4u);
    size_t state_bytes = len - CHECKPOINT_OVERHEAD;
    if (dim == 0u || state_bytes % 4u != 0u || state_bytes / 4u != dim) {
        return PICO_ERR_CHECKPOINT_FORMAT;
    }

    uint8_t checksum[CHECKPOINT_CHECKSUM_SIZE];
    size_t body_size = len - CHECKPOINT_CHECKSUM_SIZE;
    pico_sha256(buf, body_size, checksum);
    if (memcmp(checksum, buf + body_size, sizeof(checksum)) != 0) return PICO_ERR_CHECKSUM;
    if (dim != state_dim || memcmp(buf + 8u, m->sha256, 32) != 0) {
        return PICO_ERR_MODEL_MISMATCH;
    }
    for (size_t i = 0; i < dim; i++) {
        uint32_t bits = read_u32_le(buf + CHECKPOINT_HEADER_SIZE + i * 4u);
        memcpy(&state[i], &bits, sizeof(bits));
    }
    return PICO_OK;
}

pico_status_t pico_agent_export_state_checkpoint(const pico_agent_t *ag, const float *state,
                                                 size_t state_dim, uint8_t *buf, size_t cap) {
    if (!ag || !ag->h || state_dim != ag->state_dim) return PICO_ERR_ARG;
    return pico_model_export_state_checkpoint(ag->model, state, state_dim, buf, cap);
}

pico_status_t pico_agent_import_state_checkpoint(const pico_agent_t *ag, float *state,
                                                 size_t state_dim, const uint8_t *buf, size_t len) {
    if (!ag || !ag->h || state_dim != ag->state_dim) return PICO_ERR_ARG;
    return pico_model_import_state_checkpoint(ag->model, state, state_dim, buf, len);
}

pico_status_t pico_agent_export_checkpoint(const pico_agent_t *ag, uint8_t *buf, size_t cap) {
    if (!ag) return PICO_ERR_ARG;
    return pico_agent_export_state_checkpoint(ag, ag->h, ag->state_dim, buf, cap);
}

pico_status_t pico_agent_import_checkpoint(pico_agent_t *ag, const uint8_t *buf, size_t len) {
    if (!ag) return PICO_ERR_ARG;
    return pico_agent_import_state_checkpoint(ag, ag->h, ag->state_dim, buf, len);
}

const char *pico_version_string(void) {
    return PICO_RUNTIME_VERSION_STRING;
}
