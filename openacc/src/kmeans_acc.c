/* OpenACC k-means. SKELETON: this file starts as a copy of kmeans_seq.c
 * with the places marked where tasks B2 to B4 ask for changes.
 *
 * Work in this one file and improve it step by step (README, Section 15.3):
 * B2, B3, B4. After each step, change the string passed to report() to the
 * name of the step ("acc_b2", "acc_b3", "acc_b4_atomic" or "acc_b4_partial",
 * and "acc_final" for the version you submit), so that every JSON line says
 * which step it belongs to. Tag each step in git if you want to go back.
 *
 * The Makefile builds this file for the GPU (bin/kmeans_acc_gpu).
 *
 * Rules:
 *  - The result must agree with kmeans_seq (README, Section 17, X1).
 *  - Time the iteration loop with wtime() exactly as kmeans_seq does, and
 *    put any explicit transfers you add inside the timed region into
 *    t.t_transfer as well. Do not time asynchronous work without a wait.
 */
#include "common.h"

#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENACC
#include <openacc.h>
#endif

static void assign(int64_t n, int64_t d, int k,
                   const float *restrict x, const float *restrict c,
                   int *restrict label)
{
    /* B2: the points are independent, so their loop runs on the device.
     * B3: the data region in main() holds the arrays, so nothing is copied
     * here. present() stops the program if one of them is missing.
     * Optional, after B4 (README, Section 15.3): think about which loops map
     * to gangs, workers and vector lanes, about the memory layout of x and c,
     * and about where the k * d centroid values are read from. */
    #pragma acc parallel loop present(x[0:n*d], c[0:k*d], label[0:n])
    for (int64_t i = 0; i < n; i++) {
        float best = FLT_MAX;
        int   best_c = 0;
        for (int cc = 0; cc < k; cc++) {
            float dist = 0.0f;
            for (int64_t j = 0; j < d; j++) {
                const float diff = x[i * d + j] - c[(int64_t)cc * d + j];
                dist += diff * diff;
            }
            if (dist < best) {
                best = dist;
                best_c = cc;
            }
        }
        label[i] = best_c;
    }
}

static void update(int64_t n, int64_t d, int k,
                   const float *restrict x, const int *restrict label,
                   float *restrict c, double *restrict sum, int64_t *restrict count)
{
    /* TODO B4: move this step to the GPU. Several points add to the same
     * sum[l * d + j] concurrently: implement at least one of the two
     * strategies (atomic updates; per-gang partial sums followed by a
     * reduction). Both, selected with a macro, are welcome. */
    memset(sum, 0, (size_t)k * (size_t)d * sizeof(double));
    memset(count, 0, (size_t)k * sizeof(int64_t));

    for (int64_t i = 0; i < n; i++) {
        const int l = label[i];
        count[l]++;
        for (int64_t j = 0; j < d; j++)
            sum[(int64_t)l * d + j] += x[i * d + j];
    }
    for (int cc = 0; cc < k; cc++) {
        if (count[cc] == 0) continue;
        for (int64_t j = 0; j < d; j++)
            c[(int64_t)cc * d + j] = (float)(sum[(int64_t)cc * d + j] / (double)count[cc]);
    }
}

int main(int argc, char **argv)
{
    options_t opt;
    parse_options(argc, argv, &opt);

    timings_t t = {0};
    double t0 = wtime();
    dataset_t ds;
    read_dataset(opt.input, opt.n_max, &ds);
    t.t_read = wtime() - t0;

    const int64_t n = ds.n, d = ds.d;
    const int k = opt.k;
    float   *c     = malloc((size_t)k * (size_t)d * sizeof(float));
    double  *sum   = malloc((size_t)k * (size_t)d * sizeof(double));
    int64_t *count = malloc((size_t)k * sizeof(int64_t));
    int     *label = malloc((size_t)n * sizeof(int));
    if (!c || !sum || !count || !label) {
        fprintf(stderr, "error: out of memory\n");
        return EXIT_FAILURE;
    }
    init_centroids(&ds, k, c);

#ifdef _OPENACC
    /* Create the device context before timing, so that its start-up cost
     * (often hundreds of milliseconds) is not charged to the first
     * iteration. Report it separately if you measure it. */
    acc_init(acc_get_device_type());
#endif

    /* B3: the arrays stay on the device for the whole loop. x is copied once,
     * here, before the timer starts: like reading the file, it happens once
     * and not in every iteration. update() still runs on the host, so in each
     * iteration c goes to the device and label comes back. */
    const float *x = ds.x;
    #pragma acc data copyin(x[0:n*d]) create(c[0:k*d], label[0:n])
    {
        const double t_loop = wtime();
        for (int it = 0; it < opt.iters; it++) {
            double ta = wtime();
            #pragma acc update device(c[0:k*d])
            double tb = wtime();
            assign(n, d, k, x, c, label);
            double tc = wtime();
            #pragma acc update self(label[0:n])
            double td = wtime();
            update(n, d, k, x, label, c, sum, count);
            double te = wtime();
            t.t_transfer += (tb - ta) + (td - tc);
            t.t_assign += tc - tb;
            t.t_update += te - td;
            if (opt.verbose)  /* needs c and label on the host */
                fprintf(stderr, "iter %3d  inertia %.10e\n", it, inertia(&ds, k, c, label));
        }
        t.t_total = wtime() - t_loop;

        /* Labels of the final centroids, for checking (not timed). */
        #pragma acc update device(c[0:k*d])
        assign(n, d, k, x, c, label);
        #pragma acc update self(label[0:n])
    }
    const double J = inertia(&ds, k, c, label);
    report("acc_b3", &opt, &ds, &t, J);
    if (opt.output) write_results(opt.output, &ds, k, c, label);

    free(c); free(sum); free(count); free(label);
    free_dataset(&ds);
    return EXIT_SUCCESS;
}
