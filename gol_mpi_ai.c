/*
 * gol_mpi_ai.c - High-performance MPI implementation of Conway's Game of Life
 * Implementation made with Gemini 4 Neon High
 *
 * Key optimizations:
 *   1. Bit-packed representation (1 bit/cell in 64-bit uint64_t words):
 *      - 8x smaller memory footprint and 8x less MPI halo traffic vs uint8_t.
 *      - SWAR (SIMD Within A Register) bitwise full-adder kernel computing 64
 *        cells per word with zero branching, cleanly auto-vectorizable to
 *        AVX2 (256 cells/op) or AVX-512 (512 cells/op) under -O3 -march=native.
 *   2. Horizontal-sum reuse across consecutive rows + L1-resident chunking:
 *      - Each row's 3-cell horizontal sum (L + C + R) is computed once and
 *        reused as top/middle/bottom across adjacent rows (~26 bitwise ops per
 *        64 cells).
 *      - Fixed-size 64-byte-aligned stack scratch buffers (CHUNK_W = 128 words)
 *        keep the working set strictly inside L1d cache even for very large N.
 *   3. 1D row-block domain decomposition with arbitrary P support:
 *      - Contiguous top/bottom halo rows (zero packing/unpacking).
 *      - Only 2 neighbors per rank (2 messages/gen vs 4-8 in 2D), minimizing
 *        inter-node messages under standard block rank placement in Slurm.
 *      - Handles any N >= 1 and any P >= 1 (including non-powers of 2, primes,
 *        non-divisible N/P, and P > N via MPI_Comm_split).
 *   4. Persistent non-blocking communication overlapped with computation:
 *      - Pre-initialized persistent MPI_Send_init / MPI_Recv_init requests for
 *        both ping-pong buffers (buf[0] and buf[1]).
 *      - Interior rows [2 .. local_rows - 1] are computed while halo exchanges
 *        are in flight, hiding network latency.
 *   5. Exact deterministic equivalence with gol_seq.c:
 *      - Identical SplitMix64 coordinate-based initialization (random/glider).
 *      - Identical alive count (MPI_SUM) and order-independent 64-bit XOR
 *        checksum (MPI_BXOR), scanning only set bits via ctz64.
 */

#define _POSIX_C_SOURCE 200809L

#include <inttypes.h>
#include <mpi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Horizontal chunk size in uint64_t words (128 words = 8192 cells = 1 KB/array).
 * 10 scratch arrays * 1 KB = 10 KB, staying comfortably inside L1d cache.
 */
#define CHUNK_W 128u

/* Distinct MPI tags prevent ambiguity even when active_size == 2 (north == south). */
#define TAG_TO_NORTH 101
#define TAG_TO_SOUTH 102

/* Deterministic 64-bit mixing function (identical to gol_seq.c). */
static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

/* Count trailing zeros for non-zero 64-bit integers. */
static inline unsigned ctz64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (unsigned)__builtin_ctzll(x);
#else
    unsigned n = 0;
    while ((x & 1ULL) == 0ULL) {
        x >>= 1;
        ++n;
    }
    return n;
#endif
}

/*
 * Populate local rows [row_start .. row_start + local_rows - 1] using the exact
 * same coordinate-based SplitMix64 mapping as gol_seq.c.
 */
static void init_random(uint64_t *grid, size_t local_rows, size_t row_start,
                        size_t n, size_t num_words, size_t stride_words,
                        uint64_t seed, double density) {
    for (size_t i = 1; i <= local_rows; ++i) {
        uint64_t *row = grid + i * stride_words;
        uint64_t r = (uint64_t)(row_start + (i - 1));
        uint64_t row_seed = seed ^ (r * 0x9e3779b97f4a7c15ULL);

        for (size_t w = 0; w < num_words; ++w) {
            size_t c_base = w << 6;
            size_t bits = (n - c_base < 64u) ? (n - c_base) : 64u;
            uint64_t word = 0ULL;

            for (size_t b = 0; b < bits; ++b) {
                uint64_t c = (uint64_t)(c_base + b);
                uint64_t key = row_seed ^ (c * 0xbf58476d1ce4e5b9ULL);
                uint64_t h = splitmix64(key);
                double u = (double)(h >> 11) * (1.0 / 9007199254740992.0);
                if (u < density) {
                    word |= (1ULL << b);
                }
            }
            row[1 + w] = word;
        }
    }
}

/*
 * Populate the classic down-right glider at global 0-based coordinates
 * (0,1), (1,2), (2,0), (2,1), (2,2) when N >= 5 (identical to gol_seq.c).
 */
static void init_glider(uint64_t *grid, size_t local_rows, size_t row_start,
                        size_t n, size_t stride_words) {
    if (n < 5u) {
        return;
    }

    static const size_t coords[5][2] = {
        {0u, 1u},
        {1u, 2u},
        {2u, 0u},
        {2u, 1u},
        {2u, 2u}
    };

    for (size_t k = 0; k < 5u; ++k) {
        size_t gr = coords[k][0];
        size_t gc = coords[k][1];
        if (gr >= row_start && gr < row_start + local_rows) {
            size_t li = (gr - row_start) + 1u;
            grid[li * stride_words + 1u + (gc >> 6)] |= (1ULL << (gc & 63u));
        }
    }
}

/*
 * Enforce horizontal toroidal wrap-around for a single bit-packed row.
 *
 * Payload words are row[1 .. num_words]; row[0] and row[num_words + 1] are
 * left/right ghost words. When N is not a multiple of 64 (rem = N & 63 != 0),
 * bit 0 of row[1] (column 0) is placed into unused bit `rem` of row[num_words]
 * so shifting row[num_words] right by 1 delivers column 0 to column N - 1.
 */
static inline void wrap_row_horizontal(uint64_t *row, size_t num_words,
                                       unsigned rem, uint64_t last_mask) {
    if (rem == 0u) {
        row[0]             = row[num_words] & (1ULL << 63);
        row[num_words + 1] = row[1] & 1ULL;
    } else {
        uint64_t last_bit  = (row[num_words] >> (rem - 1u)) & 1ULL;
        row[0]             = last_bit << 63;
        row[num_words]     = (row[num_words] & last_mask) | ((row[1] & 1ULL) << rem);
        row[num_words + 1] = 0ULL;
    }
}

/*
 * Precompute per-row horizontal sums for a chunk of `len` words:
 *   lr0 + 2*lr1 = L + R        (2-cell horizontal neighbors, for middle row)
 *   h0  + 2*h1  = L + C + R    (3-cell horizontal sum, for top/bottom rows)
 * `row_base` points to &row[w0 - 1], avoiding any negative indexing.
 */
static inline void precompute_chunk(const uint64_t *restrict row_base,
                                    size_t len,
                                    uint64_t *restrict lr0,
                                    uint64_t *restrict lr1,
                                    uint64_t *restrict h0,
                                    uint64_t *restrict h1) {
    for (size_t k = 0; k < len; ++k) {
        uint64_t prev = row_base[k];
        uint64_t curr = row_base[k + 1u];
        uint64_t next = row_base[k + 2u];
        uint64_t l    = (curr << 1) | (prev >> 63);
        uint64_t r    = (curr >> 1) | (next << 63);
        uint64_t s0   = l ^ r;
        uint64_t s1   = l & r;
        lr0[k] = s0;
        lr1[k] = s1;
        h0[k]  = s0 ^ curr;
        h1[k]  = s1 | (s0 & curr);
    }
}

/*
 * Combine precomputed top, middle, and bottom horizontal sums into the next
 * generation under B3/S23:
 *   8-neighbor count N = b0 + 2 * K, where K = u_s1 + d_s1 + m_s1 + c1.
 *   Alive iff (N == 3) || (center && N == 2)  <=>  (K == 1) && (b0 || center).
 */
static inline void combine_chunk(const uint64_t *restrict u0,
                                 const uint64_t *restrict u1,
                                 const uint64_t *restrict m0,
                                 const uint64_t *restrict m1,
                                 const uint64_t *restrict mc,
                                 const uint64_t *restrict d0,
                                 const uint64_t *restrict d1,
                                 uint64_t *restrict out,
                                 size_t len) {
    for (size_t k = 0; k < len; ++k) {
        uint64_t us0 = u0[k], us1 = u1[k];
        uint64_t ms0 = m0[k], ms1 = m1[k];
        uint64_t ds0 = d0[k], ds1 = d1[k];

        /* Full adder on weight-1 bits (us0, ds0, ms0) -> (b0, c1). */
        uint64_t t2 = us0 ^ ds0;
        uint64_t b0 = t2 ^ ms0;
        uint64_t c1 = (us0 & ds0) | (t2 & ms0);

        /* Test K == 1 on weight-2 bits (us1, ds1, ms1, c1). */
        uint64_t p0 = us1 ^ ds1;
        uint64_t p1 = us1 & ds1;
        uint64_t q0 = ms1 ^ c1;
        uint64_t q1 = ms1 & c1;
        uint64_t k_is_1 = (p0 ^ q0) & ~(p1 | q1);

        out[k] = k_is_1 & (b0 | mc[k]);
    }
}

/*
 * Advance rows [i_start .. i_end] (inclusive, 1-based local indices) from `cur`
 * into `nxt`. Assumes rows [i_start - 1 .. i_end + 1] of `cur` are valid and
 * horizontally wrapped. Clears unused padding bits in nxt[i][num_words].
 */
static void step_rows(const uint64_t *restrict cur,
                      uint64_t *restrict nxt,
                      size_t i_start,
                      size_t i_end,
                      size_t num_words,
                      size_t stride_words,
                      uint64_t last_mask) {
    _Alignas(64) uint64_t h0_buf[3][CHUNK_W];
    _Alignas(64) uint64_t h1_buf[3][CHUNK_W];
    _Alignas(64) uint64_t lr0_buf[2][CHUNK_W];
    _Alignas(64) uint64_t lr1_buf[2][CHUNK_W];

    for (size_t w0 = 1u; w0 <= num_words; w0 += CHUNK_W) {
        size_t rem_words = num_words - w0 + 1u;
        size_t len = (rem_words < CHUNK_W) ? rem_words : CHUNK_W;
        int is_last_chunk = (w0 + len - 1u == num_words);

        uint64_t *h0_up  = h0_buf[0];
        uint64_t *h1_up  = h1_buf[0];
        uint64_t *h0_mid = h0_buf[1];
        uint64_t *h1_mid = h1_buf[1];
        uint64_t *h0_dn  = h0_buf[2];
        uint64_t *h1_dn  = h1_buf[2];
        uint64_t *lr0_mid = lr0_buf[0];
        uint64_t *lr1_mid = lr1_buf[0];
        uint64_t *lr0_dn  = lr0_buf[1];
        uint64_t *lr1_dn  = lr1_buf[1];

        /* Prime the 3-row sliding window with (i_start - 1) and i_start. */
        precompute_chunk(cur + (i_start - 1u) * stride_words + (w0 - 1u),
                         len, lr0_mid, lr1_mid, h0_up, h1_up);
        precompute_chunk(cur + i_start * stride_words + (w0 - 1u),
                         len, lr0_mid, lr1_mid, h0_mid, h1_mid);

        for (size_t i = i_start; i <= i_end; ++i) {
            precompute_chunk(cur + (i + 1u) * stride_words + (w0 - 1u),
                             len, lr0_dn, lr1_dn, h0_dn, h1_dn);

            uint64_t *out = nxt + i * stride_words + w0;
            combine_chunk(h0_up, h1_up,
                          lr0_mid, lr1_mid, cur + i * stride_words + w0,
                          h0_dn, h1_dn,
                          out, len);

            if (is_last_chunk) {
                out[len - 1u] &= last_mask;
            }

            /* Rotate ring buffer pointers in O(1). */
            uint64_t *tmp;
            tmp = h0_up;   h0_up   = h0_mid; h0_mid = h0_dn; h0_dn = tmp;
            tmp = h1_up;   h1_up   = h1_mid; h1_mid = h1_dn; h1_dn = tmp;
            tmp = lr0_mid; lr0_mid = lr0_dn; lr0_dn = tmp;
            tmp = lr1_mid; lr1_mid = lr1_dn; lr1_dn = tmp;
        }
    }
}

/*
 * Compute local alive cell count and order-independent 64-bit XOR checksum
 * over global coordinates, matching gol_seq.c bit-for-bit.
 */
static void compute_local_checksum(const uint64_t *grid, size_t local_rows,
                                   size_t row_start, size_t num_words,
                                   size_t stride_words, uint64_t last_mask,
                                   uint64_t *alive_count, uint64_t *state_hash) {
    uint64_t alive = 0ULL;
    uint64_t hash = 0ULL;

    for (size_t i = 1u; i <= local_rows; ++i) {
        const uint64_t *row = grid + i * stride_words;
        uint64_t r_shifted = ((uint64_t)(row_start + (i - 1u))) << 32;

        for (size_t w = 0; w < num_words; ++w) {
            uint64_t word = row[1u + w];
            if (w + 1u == num_words) {
                word &= last_mask;
            }
            uint64_t c_base = (uint64_t)w << 6;
            while (word != 0ULL) {
                unsigned bit = ctz64(word);
                alive++;
                hash ^= splitmix64(r_shifted | (c_base + (uint64_t)bit));
                word &= (word - 1ULL);
            }
        }
    }

    *alive_count = alive;
    *state_hash  = hash;
}

static void print_usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s [options]\n"
            "  -n, --size <N>           Grid dimension N x N (default: 4096)\n"
            "  -g, --gens <G>           Number of generations (default: 200)\n"
            "  -s, --seed <S>           RNG seed (default: 42)\n"
            "  -d, --density <D>        Initial alive probability in [0,1] (default: 0.30)\n"
            "  -p, --pattern <name>     Initial pattern: random | glider (default: random)\n"
            "  -h, --help               Show this help message\n",
            prog);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int world_rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    size_t n = 4096u;
    size_t gens = 200u;
    uint64_t seed = 42ULL;
    double density = 0.30;
    const char *pattern = "random";

    for (int i = 1; i < argc; ++i) {
        if ((strcmp(argv[i], "-n") == 0 || strcmp(argv[i], "--size") == 0) && i + 1 < argc) {
            n = (size_t)strtoull(argv[++i], NULL, 10);
        } else if ((strcmp(argv[i], "-g") == 0 || strcmp(argv[i], "--gens") == 0) && i + 1 < argc) {
            gens = (size_t)strtoull(argv[++i], NULL, 10);
        } else if ((strcmp(argv[i], "-s") == 0 || strcmp(argv[i], "--seed") == 0) && i + 1 < argc) {
            seed = strtoull(argv[++i], NULL, 10);
        } else if ((strcmp(argv[i], "-d") == 0 || strcmp(argv[i], "--density") == 0) && i + 1 < argc) {
            density = strtod(argv[++i], NULL);
        } else if ((strcmp(argv[i], "-p") == 0 || strcmp(argv[i], "--pattern") == 0) && i + 1 < argc) {
            pattern = argv[++i];
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            if (world_rank == 0) {
                print_usage(argv[0]);
            }
            MPI_Finalize();
            return EXIT_SUCCESS;
        } else {
            if (world_rank == 0) {
                fprintf(stderr, "Unknown or incomplete option: %s\n", argv[i]);
                print_usage(argv[0]);
            }
            MPI_Finalize();
            return EXIT_FAILURE;
        }
    }

    if (n == 0u) {
        if (world_rank == 0) {
            fprintf(stderr, "Error: grid size N must be > 0.\n");
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    int is_glider = (strcmp(pattern, "glider") == 0);
    int is_random = (strcmp(pattern, "random") == 0);
    if (!is_glider && !is_random) {
        if (world_rank == 0) {
            fprintf(stderr, "Error: unknown pattern '%s' (use 'random' or 'glider').\n", pattern);
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    /* 1D row-block decomposition across MPI ranks (handles arbitrary N and P). */
    size_t base_rows = n / (size_t)world_size;
    size_t extra     = n % (size_t)world_size;
    size_t local_rows = base_rows + ((size_t)world_rank < extra ? 1u : 0u);
    size_t row_start  = (size_t)world_rank * base_rows +
                        ((size_t)world_rank < extra ? (size_t)world_rank : extra);

    /* Sub-communicator of active ranks (handles P > N cleanly). */
    MPI_Comm active_comm = MPI_COMM_NULL;
    MPI_Comm_split(MPI_COMM_WORLD,
                   (local_rows > 0u) ? 1 : MPI_UNDEFINED,
                   world_rank,
                   &active_comm);

    const size_t num_words = (n + 63u) >> 6;
    const unsigned rem = (unsigned)(n & 63u);
    const uint64_t last_mask = (rem == 0u) ? ~0ULL : ((1ULL << rem) - 1ULL);
    /* Pad each row (1 left ghost + num_words payload + 1 right ghost) to 64 bytes. */
    const size_t stride_words = ((num_words + 2u) + 7u) & ~(size_t)7u;

    uint64_t *buf[2] = {NULL, NULL};
    int alloc_err = 0;

    if (local_rows > 0u) {
        size_t total_bytes = (local_rows + 2u) * stride_words * sizeof(uint64_t);
        void *p0 = NULL;
        void *p1 = NULL;
        if (posix_memalign(&p0, 64u, total_bytes) != 0 ||
            posix_memalign(&p1, 64u, total_bytes) != 0) {
            free(p0);
            free(p1);
            alloc_err = 1;
        } else {
            buf[0] = (uint64_t *)p0;
            buf[1] = (uint64_t *)p1;
            memset(buf[0], 0, total_bytes);
            memset(buf[1], 0, total_bytes);
        }
    }

    int any_alloc_err = 0;
    MPI_Allreduce(&alloc_err, &any_alloc_err, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (any_alloc_err) {
        if (world_rank == 0) {
            fprintf(stderr, "Error: failed to allocate memory for local grids.\n");
        }
        free(buf[0]);
        free(buf[1]);
        if (active_comm != MPI_COMM_NULL) {
            MPI_Comm_free(&active_comm);
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    /* Deterministic local initialization (no scatter from rank 0 needed). */
    if (local_rows > 0u) {
        if (is_glider) {
            init_glider(buf[0], local_rows, row_start, n, stride_words);
        } else {
            init_random(buf[0], local_rows, row_start, n, num_words, stride_words,
                        seed, density);
        }
    }

    /* Pre-create persistent MPI halo-exchange requests for both ping-pong buffers. */
    int active_rank = 0;
    int active_size = 0;
    MPI_Request reqs[2][4];
    int use_mpi_halo = 0;

    if (active_comm != MPI_COMM_NULL) {
        MPI_Comm_rank(active_comm, &active_rank);
        MPI_Comm_size(active_comm, &active_size);

        if (active_size > 1) {
            use_mpi_halo = 1;
            int north = (active_rank - 1 + active_size) % active_size;
            int south = (active_rank + 1) % active_size;
            int count = (int)num_words;

            for (int p = 0; p < 2; ++p) {
                uint64_t *g = buf[p];
                /* Receive bottom ghost row from south; top ghost row from north. */
                MPI_Recv_init(g + (local_rows + 1u) * stride_words + 1u, count,
                              MPI_UINT64_T, south, TAG_TO_NORTH, active_comm, &reqs[p][0]);
                MPI_Recv_init(g + 0u * stride_words + 1u, count,
                              MPI_UINT64_T, north, TAG_TO_SOUTH, active_comm, &reqs[p][1]);
                /* Send top boundary row to north; bottom boundary row to south. */
                MPI_Send_init(g + 1u * stride_words + 1u, count,
                              MPI_UINT64_T, north, TAG_TO_NORTH, active_comm, &reqs[p][2]);
                MPI_Send_init(g + local_rows * stride_words + 1u, count,
                              MPI_UINT64_T, south, TAG_TO_SOUTH, active_comm, &reqs[p][3]);
            }
        }
    }

    /* Timed simulation region: synchronized start to completion of all ranks. */
    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = MPI_Wtime();

    int parity = 0;
    if (local_rows > 0u) {
        if (!use_mpi_halo) {
            /* Single active rank: local periodic wrap with zero MPI overhead. */
            const size_t row_bytes = (num_words + 2u) * sizeof(uint64_t);
            for (size_t g = 0; g < gens; ++g) {
                uint64_t *cur = buf[parity];
                uint64_t *nxt = buf[parity ^ 1];

                for (size_t i = 1u; i <= local_rows; ++i) {
                    wrap_row_horizontal(cur + i * stride_words, num_words, rem, last_mask);
                }
                memcpy(cur + 0u * stride_words,
                       cur + local_rows * stride_words, row_bytes);
                memcpy(cur + (local_rows + 1u) * stride_words,
                       cur + 1u * stride_words, row_bytes);

                step_rows(cur, nxt, 1u, local_rows, num_words, stride_words, last_mask);
                parity ^= 1;
            }
        } else {
            /* Multi-rank: overlap persistent non-blocking halo exchange with interior. */
            for (size_t g = 0; g < gens; ++g) {
                uint64_t *cur = buf[parity];
                uint64_t *nxt = buf[parity ^ 1];

                /* Wrap boundary rows before posting non-blocking sends. */
                wrap_row_horizontal(cur + 1u * stride_words, num_words, rem, last_mask);
                if (local_rows > 1u) {
                    wrap_row_horizontal(cur + local_rows * stride_words, num_words, rem, last_mask);
                }

                /* Launch halo sends and receives. */
                MPI_Startall(4, reqs[parity]);

                /* Overlap: wrap and compute interior rows while halos are in flight. */
                if (local_rows >= 3u) {
                    for (size_t i = 2u; i < local_rows; ++i) {
                        wrap_row_horizontal(cur + i * stride_words, num_words, rem, last_mask);
                    }
                    step_rows(cur, nxt, 2u, local_rows - 1u, num_words, stride_words, last_mask);
                }

                /* Wait for north and south ghost rows to arrive. */
                MPI_Waitall(4, reqs[parity], MPI_STATUSES_IGNORE);

                /* Wrap newly received ghost rows and compute boundary rows. */
                wrap_row_horizontal(cur + 0u * stride_words, num_words, rem, last_mask);
                wrap_row_horizontal(cur + (local_rows + 1u) * stride_words, num_words, rem, last_mask);

                if (local_rows <= 2u) {
                    step_rows(cur, nxt, 1u, local_rows, num_words, stride_words, last_mask);
                } else {
                    step_rows(cur, nxt, 1u, 1u, num_words, stride_words, last_mask);
                    step_rows(cur, nxt, local_rows, local_rows, num_words, stride_words, last_mask);
                }

                parity ^= 1;
            }
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t_end = MPI_Wtime();
    double elapsed = t_end - t_start;

    /* Compute exact alive count and XOR checksum across all ranks. */
    uint64_t local_alive = 0ULL;
    uint64_t local_hash = 0ULL;
    if (local_rows > 0u) {
        compute_local_checksum(buf[parity], local_rows, row_start, num_words,
                               stride_words, last_mask, &local_alive, &local_hash);
    }

    uint64_t global_alive = 0ULL;
    uint64_t global_hash = 0ULL;
    MPI_Reduce(&local_alive, &global_alive, 1, MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_hash,  &global_hash,  1, MPI_UINT64_T, MPI_BXOR, 0, MPI_COMM_WORLD);

    if (world_rank == 0) {
        double gcells_per_sec = (elapsed > 0.0)
            ? (((double)n * (double)n * (double)gens) / (elapsed * 1e9))
            : 0.0;

        printf("version=mpi_ai procs=%d n=%zu gens=%zu seed=%" PRIu64 " pattern=%s "
               "time_s=%.6f gcells_s=%.3f alive=%" PRIu64 " hash=0x%016" PRIx64 "\n",
               world_size, n, gens, seed, pattern, elapsed, gcells_per_sec,
               global_alive, global_hash);
    }

    /* Release MPI and memory resources cleanly. */
    if (use_mpi_halo) {
        for (int p = 0; p < 2; ++p) {
            for (int k = 0; k < 4; ++k) {
                MPI_Request_free(&reqs[p][k]);
            }
        }
    }
    if (active_comm != MPI_COMM_NULL) {
        MPI_Comm_free(&active_comm);
    }
    free(buf[0]);
    free(buf[1]);

    MPI_Finalize();
    return EXIT_SUCCESS;
}