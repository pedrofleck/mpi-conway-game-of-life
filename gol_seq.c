/*
 * gol_seq.c - Sequential reference implementation of Conway's Game of Life
 *
 * Characteristics:
 *   - Rules: standard B3/S23 on an N x N toroidal (periodic) grid.
 *   - Storage: flat 1D row-major array of uint8_t (0 = dead, 1 = alive) with
 *     a 1-cell ghost halo on all four sides (stride = N + 2) to eliminate
 *     modulo/branching inside the update loop.
 *   - Initialization: deterministic coordinate-based hash (SplitMix64), allowing
 *     any MPI 1D or 2D domain decomposition to reproduce the exact same initial
 *     state locally without gathering/scattering the entire board from rank 0.
 *   - Validation: alive cell count + order-independent 64-bit XOR checksum,
 *     directly reducible in MPI via MPI_SUM and MPI_BXOR.
 *   - Visualization: optional binary PGM (P5) frame export (disabled by default
 *     so disk I/O never interferes with performance measurements).
 */

#define _POSIX_C_SOURCE 200809L

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Deterministic 64-bit mixing function (SplitMix64 finalizer). */
static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

/* Monotonic wall-clock time in seconds (analogous to MPI_Wtime). */
static double get_wall_time(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/*
 * Populate the interior cells [1..n][1..n] using a pure function of
 * (seed, global_row, global_col). Each cell is alive with probability `density`.
 */
static void init_random(uint8_t *grid, size_t n, uint64_t seed, double density) {
    const size_t stride = n + 2;

    for (size_t i = 1; i <= n; ++i) {
        uint8_t *row = grid + i * stride;
        uint64_t r = (uint64_t)(i - 1);
        for (size_t j = 1; j <= n; ++j) {
            uint64_t c = (uint64_t)(j - 1);
            uint64_t key = seed ^ (r * 0x9e3779b97f4a7c15ULL)
                                ^ (c * 0xbf58476d1ce4e5b9ULL);
            uint64_t h = splitmix64(key);
            /* Convert top 53 bits to a uniform double in [0, 1). */
            double u = (double)(h >> 11) * (1.0 / 9007199254740992.0);
            row[j] = (u < density) ? 1 : 0;
        }
    }
}

/*
 * Populate the grid with a single classic glider moving down-right.
 * Useful for visually verifying periodic boundaries and MPI halo exchanges.
 */
static void init_glider(uint8_t *grid, size_t n) {
    const size_t stride = n + 2;
    memset(grid, 0, stride * stride);

    if (n >= 5) {
        grid[1 * stride + 2] = 1;
        grid[2 * stride + 3] = 1;
        grid[3 * stride + 1] = 1;
        grid[3 * stride + 2] = 1;
        grid[3 * stride + 3] = 1;
    }
}

/*
 * Update the 1-cell ghost halo to enforce toroidal (wrap-around) boundaries.
 * Copying left/right columns first ensures that copying top/bottom rows
 * automatically populates all four diagonal ghost corners.
 */
static void apply_periodic_boundaries(uint8_t *grid, size_t n) {
    const size_t stride = n + 2;

    /* 1. Wrap left and right ghost columns for all interior rows. */
    for (size_t i = 1; i <= n; ++i) {
        size_t row = i * stride;
        grid[row + 0]     = grid[row + n];
        grid[row + n + 1] = grid[row + 1];
    }

    /* 2. Wrap top and bottom ghost rows (including the 4 corners). */
    memcpy(&grid[0],                &grid[n * stride], stride);
    memcpy(&grid[(n + 1) * stride], &grid[1 * stride], stride);
}

/*
 * Advance the simulation by one generation from `cur` into `nxt`.
 * Assumes periodic ghost cells in `cur` are already up to date.
 */
static void step_generation(const uint8_t *restrict cur,
                            uint8_t *restrict nxt,
                            size_t n) {
    const size_t stride = n + 2;

    for (size_t i = 1; i <= n; ++i) {
        const uint8_t *up   = cur + (i - 1) * stride;
        const uint8_t *row  = cur + i * stride;
        const uint8_t *down = cur + (i + 1) * stride;
        uint8_t       *out  = nxt + i * stride;

        for (size_t j = 1; j <= n; ++j) {
            uint8_t neighbors =
                up[j - 1]   + up[j]   + up[j + 1] +
                row[j - 1]            + row[j + 1] +
                down[j - 1] + down[j] + down[j + 1];

            /* B3/S23: born with 3 neighbors, survives with 2 or 3 neighbors. */
            out[j] = (uint8_t)((neighbors == 3) || (row[j] && neighbors == 2));
        }
    }
}

/*
 * Compute total alive cells and an order-independent 64-bit XOR checksum.
 * In parallel MPI versions, each rank computes these over its own global
 * coordinates and combines them using MPI_SUM and MPI_BXOR.
 */
static void compute_checksum(const uint8_t *grid, size_t n,
                             uint64_t *alive_count, uint64_t *state_hash) {
    const size_t stride = n + 2;
    uint64_t alive = 0;
    uint64_t hash = 0;

    for (size_t i = 1; i <= n; ++i) {
        const uint8_t *row = grid + i * stride;
        uint64_t r = (uint64_t)(i - 1);
        for (size_t j = 1; j <= n; ++j) {
            if (row[j]) {
                uint64_t c = (uint64_t)(j - 1);
                alive++;
                hash ^= splitmix64((r << 32) | c);
            }
        }
    }

    *alive_count = alive;
    *state_hash  = hash;
}

/* Export the interior grid as a binary PGM (P5) grayscale image. */
static void dump_pgm(const uint8_t *grid, size_t n,
                     const char *prefix, size_t gen) {
    char filename[512];
    snprintf(filename, sizeof(filename), "%s_%05zu.pgm", prefix, gen);

    FILE *fp = fopen(filename, "wb");
    if (!fp) {
        perror("fopen (PGM dump)");
        return;
    }

    uint8_t *line = (uint8_t *)malloc(n);
    if (!line) {
        fclose(fp);
        return;
    }

    fprintf(fp, "P5\n%zu %zu\n255\n", n, n);

    const size_t stride = n + 2;
    for (size_t i = 1; i <= n; ++i) {
        const uint8_t *row = grid + i * stride;
        for (size_t j = 1; j <= n; ++j) {
            line[j - 1] = row[j] ? 255 : 0;
        }
        fwrite(line, 1, n, fp);
    }

    free(line);
    fclose(fp);
}

static void print_usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s [options]\n"
            "  -n, --size <N>           Grid dimension N x N (default: 4096)\n"
            "  -g, --gens <G>           Number of generations (default: 200)\n"
            "  -s, --seed <S>           RNG seed (default: 42)\n"
            "  -d, --density <D>        Initial alive probability in [0,1] (default: 0.30)\n"
            "  -p, --pattern <name>     Initial pattern: random | glider (default: random)\n"
            "      --dump-prefix <str>  Output prefix for PGM frames (default: frame)\n"
            "      --dump-every <K>     Export a PGM frame every K gens (0 = disabled)\n"
            "  -h, --help               Show this help message\n",
            prog);
}

int main(int argc, char **argv) {
    size_t n = 4096;
    size_t gens = 200;
    uint64_t seed = 42;
    double density = 0.30;
    const char *pattern = "random";
    const char *dump_prefix = "frame";
    size_t dump_every = 0;

    for (int i = 1; i < argc; ++i) {
        if ((strcmp(argv[i], "-n") == 0 || strcmp(argv[i], "--size") == 0) && i + 1 < argc) {
            n = strtoull(argv[++i], NULL, 10);
        } else if ((strcmp(argv[i], "-g") == 0 || strcmp(argv[i], "--gens") == 0) && i + 1 < argc) {
            gens = strtoull(argv[++i], NULL, 10);
        } else if ((strcmp(argv[i], "-s") == 0 || strcmp(argv[i], "--seed") == 0) && i + 1 < argc) {
            seed = strtoull(argv[++i], NULL, 10);
        } else if ((strcmp(argv[i], "-d") == 0 || strcmp(argv[i], "--density") == 0) && i + 1 < argc) {
            density = strtod(argv[++i], NULL);
        } else if ((strcmp(argv[i], "-p") == 0 || strcmp(argv[i], "--pattern") == 0) && i + 1 < argc) {
            pattern = argv[++i];
        } else if (strcmp(argv[i], "--dump-prefix") == 0 && i + 1 < argc) {
            dump_prefix = argv[++i];
        } else if (strcmp(argv[i], "--dump-every") == 0 && i + 1 < argc) {
            dump_every = strtoull(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return EXIT_SUCCESS;
        } else {
            fprintf(stderr, "Unknown or incomplete option: %s\n", argv[i]);
            print_usage(argv[0]);
            return EXIT_FAILURE;
        }
    }

    if (n == 0) {
        fprintf(stderr, "Error: grid size N must be > 0.\n");
        return EXIT_FAILURE;
    }

    const size_t stride = n + 2;
    const size_t total_bytes = stride * stride * sizeof(uint8_t);

    uint8_t *cur = (uint8_t *)calloc(stride * stride, sizeof(uint8_t));
    uint8_t *nxt = (uint8_t *)calloc(stride * stride, sizeof(uint8_t));
    if (!cur || !nxt) {
        fprintf(stderr, "Error: failed to allocate %.2f MB for grids.\n",
                (2.0 * (double)total_bytes) / (1024.0 * 1024.0));
        free(cur);
        free(nxt);
        return EXIT_FAILURE;
    }

    if (strcmp(pattern, "glider") == 0) {
        init_glider(cur, n);
    } else if (strcmp(pattern, "random") == 0) {
        init_random(cur, n, seed, density);
    } else {
        fprintf(stderr, "Error: unknown pattern '%s' (use 'random' or 'glider').\n", pattern);
        free(cur);
        free(nxt);
        return EXIT_FAILURE;
    }

    if (dump_every > 0) {
        dump_pgm(cur, n, dump_prefix, 0);
    }

    /* Timed simulation region (excludes initialization and final checksum). */
    double t_start = get_wall_time();

    for (size_t g = 1; g <= gens; ++g) {
        apply_periodic_boundaries(cur, n);
        step_generation(cur, nxt, n);

        /* Swap buffers in O(1) without copying memory. */
        uint8_t *tmp = cur;
        cur = nxt;
        nxt = tmp;

        if (dump_every > 0 && (g % dump_every == 0)) {
            dump_pgm(cur, n, dump_prefix, g);
        }
    }

    double t_end = get_wall_time();
    double elapsed = t_end - t_start;

    uint64_t alive = 0;
    uint64_t hash = 0;
    compute_checksum(cur, n, &alive, &hash);

    /*
     * Throughput in billions of cell updates per second (GCells/s) and
     * machine-parseable summary for Slurm benchmark scripts.
     */
    double gcells_per_sec = ((double)n * (double)n * (double)gens) / (elapsed * 1e9);

    printf("version=seq n=%zu gens=%zu seed=%" PRIu64 " pattern=%s "
           "time_s=%.6f gcells_s=%.3f alive=%" PRIu64 " hash=0x%016" PRIx64 "\n",
           n, gens, seed, pattern, elapsed, gcells_per_sec, alive, hash);

    free(cur);
    free(nxt);
    return EXIT_SUCCESS;
}