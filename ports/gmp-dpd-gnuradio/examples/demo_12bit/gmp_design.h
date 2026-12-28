/* Written by dpdtk.integer; do not edit. / 自動で作ったファイルです。手で直さないでください。 */
#ifndef GMP_DESIGN_H
#define GMP_DESIGN_H
#include <stdint.h>

#define DPD_BITS 12
#define DPD_SHIFT 11
#define DPD_PEAK 2047
#define DPD_POWERS 12
#define DPD_HISTORY 1
#define DPD_PRODUCTS 6
#define DPD_TERMS 7

/* The worst sum needs 26 bits, the worst product 24. / 足し算と掛け算に要るビット数 */
typedef int32_t dpd_wide;

/* power, gap, gain / 何乗か、ずれ、何回2倍するか */
static const int8_t DPD_PRODUCT[DPD_PRODUCTS][3] = {
    {2, 0, 0},
    {4, 0, 0},
    {6, 0, 0},
    {8, 0, 0},
    {10, 0, 0},
    {12, 0, 0}};
/* product (DPD_PRODUCTS: the signal itself), delay / 材料の番号（最後は信号そのもの）、何点前か */
static const int8_t DPD_TERM[DPD_TERMS][2] = {
    {6, 0},
    {0, 0},
    {1, 0},
    {2, 0},
    {3, 0},
    {4, 0},
    {5, 0}};
/* coefficient: real, imaginary / 係数 */
static const int16_t DPD_WEIGHT[DPD_TERMS][2] = {
    {1530, 0},
    {337, 0},
    {-594, 0},
    {1363, 0},
    {-199, 0},
    {-1639, 0},
    {1246, 0}};

#endif
