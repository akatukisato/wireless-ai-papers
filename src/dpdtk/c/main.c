/* Example: predistort a file of 16-bit I/Q pairs and report the speed.
 *     main in.i16 out.i16 [repeat]
 * Prints nanoseconds per sample and the state size in bytes. The files use the machine's byte order.
 *
 * 日本語: ためしに動かすためのプログラムです。ファイルの信号を全部直して、別のファイルに書きます。
 * 1点あたりの時間（ナノ秒）と、覚えておくのに使うメモリ（バイト）を表示します。
 */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "gmp_dpd.h"

int main(int argc, char **argv) {
    static dpd_state state;
    const long repeat = argc > 3 ? strtol(argv[3], NULL, 10) : 1;
    FILE *from, *to;
    dpd_iq *in, *out;
    long bytes, r;
    size_t n;
    clock_t start;
    double seconds;

    if (argc < 3 || repeat < 1) {
        fprintf(stderr, "usage: main in.i16 out.i16 [repeat]\n");
        return 2;
    }
    from = fopen(argv[1], "rb");
    if (!from || fseek(from, 0, SEEK_END) || (bytes = ftell(from)) <= 0) {
        fprintf(stderr, "cannot read %s\n", argv[1]);
        return 1;
    }
    rewind(from);
    n = (size_t)bytes / sizeof(dpd_iq);
    in = malloc((n + 1) * sizeof *in);
    out = malloc((n + 1) * sizeof *out);
    if (!in || !out || fread(in, sizeof *in, n, from) != n) {
        fprintf(stderr, "cannot load the samples\n");
        return 1;
    }
    fclose(from);
    start = clock();
    for (r = 0; r < repeat; r++) {
        dpd_reset(&state);
        dpd_run(&state, in, out, (uint32_t)n);
    }
    seconds = (double)(clock() - start) / CLOCKS_PER_SEC;
    to = fopen(argv[2], "wb");
    if (!to || fwrite(out, sizeof *out, n, to) != n || fclose(to)) {
        fprintf(stderr, "cannot write %s\n", argv[2]);
        return 1;
    }
    printf("%.3f %lu\n", seconds / (double)repeat / (double)n * 1e9, (unsigned long)sizeof(dpd_state));
    free(in);
    free(out);
    return 0;
}
