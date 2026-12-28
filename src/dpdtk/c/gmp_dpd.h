/* Sparse GMP digital predistortion with integers only (C99, no floating point, no malloc).
 *
 * 日本語: アンプのゆがみを先回りして直す「DPD」を、整数だけで計算するプログラムです。
 * 使い方: dpd_reset で始めて、信号が届くたびに dpd_run を呼びます。
 */
#ifndef GMP_DPD_H
#define GMP_DPD_H
#include <stdint.h>
#include "gmp_design.h"

/* Samples worked on at once. The output does not depend on it. 64 lets a PC use its vector units;
 * 1 needs the least memory. / 一度に計算する点の数。答えは変わらない。1ならメモリがいちばん少ない */
#ifndef DPD_BLOCK
#define DPD_BLOCK 64
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct { int16_t re, im; } dpd_iq;

/* A signal line: DPD_HISTORY old values, then the current block. / 古い値と、今の値の列 */
typedef struct { int16_t re[DPD_HISTORY + DPD_BLOCK], im[DPD_HISTORY + DPD_BLOCK]; } dpd_line;

/* Everything that is remembered between calls. / 次に呼ばれるまで覚えておくもの全部 */
typedef struct {
    dpd_line line[DPD_PRODUCTS + 1];                          /* products, then the signal / 材料と信号 */
    int16_t power[DPD_POWERS + 1][DPD_HISTORY + DPD_BLOCK];   /* envelope^k; index 0 unused / 強さのk乗 */
} dpd_state;

void dpd_reset(dpd_state *s);

/* n samples of 16 bits in (32768 = 1.0), n samples of DPD_BITS bits out (2^(DPD_BITS-1) = 1.0).
 * Long signals may be split anywhere; in and out may be the same array.
 * 日本語: 16ビットの信号をn点入れると、直した信号がn点出る。長い信号は、どこで区切ってもよい。 */
void dpd_run(dpd_state *s, const dpd_iq *in, dpd_iq *out, uint32_t n);

#ifdef __cplusplus
}
#endif
#endif
