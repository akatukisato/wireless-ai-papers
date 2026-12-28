/* The predistorter as a shared library for complex floating-point streams, as GNU Radio uses them.
 * 1.0 is full scale. Rounding matches dpdtk.integer.to_input, so the integers are the same.
 *
 * 日本語: GNU Radioなどの、小数の信号を使うプログラムから呼ぶための入口です。
 * 小数を16ビットの整数に直し、gmp_dpd.c で計算して、また小数に戻します。
 */
#include <math.h>
#include "gmp_dpd.h"

#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

EXPORT uint32_t dpdtk_state_bytes(void);
EXPORT void dpdtk_reset(void *state);
EXPORT void dpdtk_run(void *state, const float *in, float *out, uint32_t n);

static int16_t to_input(float v) {
    const float w = v * 32768.0f;
    /* The first test also catches "not a number". / 数でない値（NaN）は0にする */
    return (int16_t)(!(w == w) ? 0 : w <= -32768.0f ? -32768 : w >= 32767.0f ? 32767 : lrintf(w));
}

uint32_t dpdtk_state_bytes(void) { return (uint32_t)sizeof(dpd_state); }

void dpdtk_reset(void *state) { dpd_reset(state); }

/* in and out hold n pairs (I, Q) and may be the same array. / nは点の数 */
void dpdtk_run(void *state, const float *in, float *out, uint32_t n) {
    const float step = 1.0f / (float)((int32_t)1 << (DPD_BITS - 1));
    dpd_iq part[DPD_BLOCK];
    while (n) {
        const uint32_t now = n < DPD_BLOCK ? n : DPD_BLOCK;
        uint32_t t;
        for (t = 0; t < now; t++) {
            part[t].re = to_input(in[2 * t]);
            part[t].im = to_input(in[2 * t + 1]);
        }
        dpd_run(state, part, part, now);
        for (t = 0; t < now; t++) {
            out[2 * t] = (float)part[t].re * step;
            out[2 * t + 1] = (float)part[t].im * step;
        }
        in += 2 * now;
        out += 2 * now;
        n -= now;
    }
}
