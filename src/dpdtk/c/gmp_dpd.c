/* See gmp_dpd.h. Gives the same bits as dpdtk.integer.IntegerGMP.run in Python.
 *
 * 日本語: 整数だけのDPDの本体です。Python版（dpdtk/integer.py）と、1つもちがわない答えを出します。
 */
#include <string.h>
#include "gmp_dpd.h"

#define HIGH ((int32_t)1 << (DPD_BITS - 1))
#define FULL (DPD_BITS - 1) /* an envelope of 1.0 is 2^FULL / 強さ1.0は2のFULL乗 */

/* Square root to nearest, one bit at a time and without branches; v < 2^(2 DPD_BITS).
 * 日本語: 整数の平方根。1けたずつ決める。 */
static int32_t root(int32_t v) {
    int32_t r = 0, bit = (int32_t)1 << (2 * DPD_BITS - 2);
    int i;
    for (i = 0; i < DPD_BITS; i++, bit >>= 2) {
        const int32_t yes = -(int32_t)(v >= r + bit);
        v -= (r + bit) & yes;
        r = (r >> 1) + (bit & yes);
    }
    return r + (v > r); /* v is now the remainder / ここでのvは余り */
}

/* Round v / 2^s to nearest (halves away from zero) and clip to DPD_BITS bits, n times.
 * 日本語: n個の値を丸める。 */
static void requantize(const dpd_wide *v, int16_t *y, uint32_t n, int s) {
    const dpd_wide half = ((dpd_wide)1 << s) >> 1;
    uint32_t t;
    for (t = 0; t < n; t++) {
        const dpd_wide minus = -(dpd_wide)(v[t] < 0);
        const dpd_wide w = ((((v[t] ^ minus) - minus + half) >> s) ^ minus) - minus;
        y[t] = (int16_t)(w < -HIGH ? -HIGH : (w > HIGH - 1 ? HIGH - 1 : w));
    }
}

void dpd_reset(dpd_state *state) {
    memset(state, 0, sizeof *state);
}

/* Keep the newest DPD_HISTORY values for the next block. / 新しい値だけを次のために残す */
static void keep(int16_t *v, uint32_t n) {
    memmove(v, v + n, DPD_HISTORY * sizeof *v);
}

static void run_block(dpd_state *state, const dpd_iq *in, dpd_iq *out, uint32_t n) {
    dpd_line *const signal = &state->line[DPD_PRODUCTS];
    dpd_wide re[DPD_BLOCK] = {0}, im[DPD_BLOCK] = {0};
    int16_t yr[DPD_BLOCK], yi[DPD_BLOCK];
    uint32_t t;
    int i;

    /* 1. Input to DPD_BITS bits. / 入力を丸める */
    for (t = 0; t < n; t++) {
        re[t] = in[t].re;
        im[t] = in[t].im;
    }
    requantize(re, signal->re + DPD_HISTORY, n, 16 - DPD_BITS);
    requantize(im, signal->im + DPD_HISTORY, n, 16 - DPD_BITS);

    /* 2. Envelope and its powers. / 強さと、その2乗、3乗… */
#if DPD_POWERS > 0
    for (t = 0; t < n; t++) {
        const int32_t xr = signal->re[DPD_HISTORY + t], xi = signal->im[DPD_HISTORY + t];
        const int32_t a = root(xr * xr + xi * xi);
        state->power[1][DPD_HISTORY + t] = (int16_t)(a > HIGH ? HIGH : a);
    }
    for (i = 2; i <= DPD_POWERS; i++) {
        const int16_t *const a = state->power[1] + DPD_HISTORY, *const before = state->power[i - 1] + DPD_HISTORY;
        int16_t *const p = state->power[i] + DPD_HISTORY;
        for (t = 0; t < n; t++) p[t] = (int16_t)((before[t] * a[t] + (1 << (FULL - 1))) >> FULL);
    }
#endif

    /* 3. Signal times envelope power; older products are only read later. / 信号×強さ */
    for (i = 0; i < DPD_PRODUCTS; i++) {
        const int gap = DPD_PRODUCT[i][1];
        const dpd_wide gain = (dpd_wide)1 << DPD_PRODUCT[i][2];
        const int from = DPD_HISTORY - (gap < 0 ? -gap : 0);
        const int16_t *const xr = signal->re + from, *const xi = signal->im + from;
        const int16_t *const p = state->power[DPD_PRODUCT[i][0]] + DPD_HISTORY - (gap > 0 ? gap : 0);
        for (t = 0; t < n; t++) {
            re[t] = (dpd_wide)xr[t] * p[t] * gain;
            im[t] = (dpd_wide)xi[t] * p[t] * gain;
        }
        requantize(re, state->line[i].re + DPD_HISTORY, n, FULL);
        requantize(im, state->line[i].im + DPD_HISTORY, n, FULL);
    }

    /* 4. Coefficient times product, summed without rounding. / 係数を掛けて全部足す */
    memset(re, 0, sizeof re);
    memset(im, 0, sizeof im);
    for (i = 0; i < DPD_TERMS; i++) {
        const dpd_line *const line = &state->line[DPD_TERM[i][0]];
        const int16_t *const vr = line->re + DPD_HISTORY - DPD_TERM[i][1];
        const int16_t *const vi = line->im + DPD_HISTORY - DPD_TERM[i][1];
        const int32_t cr = DPD_WEIGHT[i][0], ci = DPD_WEIGHT[i][1];
        for (t = 0; t < n; t++) {
            re[t] += cr * vr[t] - ci * vi[t];
            im[t] += cr * vi[t] + ci * vr[t];
        }
    }

    /* 5. Round once and limit the level. / 1回だけ丸めて、強すぎたら弱める */
    requantize(re, yr, n, DPD_SHIFT);
    requantize(im, yi, n, DPD_SHIFT);
    for (t = 0; t < n; t++) {
        const int32_t power = yr[t] * yr[t] + yi[t] * yi[t];
        if (power > DPD_PEAK * DPD_PEAK + DPD_PEAK) { /* the rounded root exceeds the peak / 強すぎる */
            const int32_t size = root(power);
            yr[t] = (int16_t)(yr[t] * DPD_PEAK / size); /* drops the fraction / 端数は切り捨て */
            yi[t] = (int16_t)(yi[t] * DPD_PEAK / size);
        }
        out[t].re = yr[t];
        out[t].im = yi[t];
    }

    for (i = 0; i <= DPD_PRODUCTS; i++) {
        keep(state->line[i].re, n);
        keep(state->line[i].im, n);
    }
    for (i = 1; i <= DPD_POWERS; i++) keep(state->power[i], n);
}

void dpd_run(dpd_state *state, const dpd_iq *in, dpd_iq *out, uint32_t n) {
    while (n) {
        const uint32_t now = n < DPD_BLOCK ? n : DPD_BLOCK;
        run_block(state, in, out, now);
        in += now;
        out += now;
        n -= now;
    }
}
