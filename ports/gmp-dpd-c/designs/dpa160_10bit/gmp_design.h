/* Written by dpdtk.integer; do not edit. / 自動で作ったファイルです。手で直さないでください。 */
#ifndef GMP_DESIGN_H
#define GMP_DESIGN_H
#include <stdint.h>

#define DPD_BITS 10
#define DPD_SHIFT 9
#define DPD_PEAK 511
#define DPD_POWERS 6
#define DPD_HISTORY 19
#define DPD_PRODUCTS 5
#define DPD_TERMS 12

/* The worst sum needs 22 bits, the worst product 21. / 足し算と掛け算に要るビット数 */
typedef int32_t dpd_wide;

/* power, gap, gain / 何乗か、ずれ、何回2倍するか */
static const int8_t DPD_PRODUCT[DPD_PRODUCTS][3] = {
    {4, 0, 0},
    {2, 0, 0},
    {6, -19, 1},
    {5, -19, 1},
    {1, 0, 0}};
/* product (DPD_PRODUCTS: the signal itself), delay / 材料の番号（最後は信号そのもの）、何点前か */
static const int8_t DPD_TERM[DPD_TERMS][2] = {
    {5, 0},
    {5, 1},
    {5, 2},
    {0, 0},
    {5, 7},
    {1, 1},
    {5, 4},
    {5, 8},
    {5, 11},
    {2, 0},
    {3, 0},
    {4, 0}};
/* coefficient: real, imaginary / 係数 */
static const int16_t DPD_WEIGHT[DPD_TERMS][2] = {
    {438, 80},
    {76, -39},
    {7, -52},
    {254, -83},
    {38, -6},
    {-12, -30},
    {-41, 7},
    {-24, 3},
    {2, -1},
    {168, 106},
    {-98, -60},
    {2, -4}};

#endif
