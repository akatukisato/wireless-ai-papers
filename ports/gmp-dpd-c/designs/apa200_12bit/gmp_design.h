/* Written by dpdtk.integer; do not edit. / 自動で作ったファイルです。手で直さないでください。 */
#ifndef GMP_DESIGN_H
#define GMP_DESIGN_H
#include <stdint.h>

#define DPD_BITS 12
#define DPD_SHIFT 11
#define DPD_PEAK 2047
#define DPD_POWERS 6
#define DPD_HISTORY 19
#define DPD_PRODUCTS 17
#define DPD_TERMS 30

/* The worst sum needs 27 bits, the worst product 24. / 足し算と掛け算に要るビット数 */
typedef int32_t dpd_wide;

/* power, gap, gain / 何乗か、ずれ、何回2倍するか */
static const int8_t DPD_PRODUCT[DPD_PRODUCTS][3] = {
    {2, 0, 0},
    {1, 0, 0},
    {1, -4, 0},
    {4, 0, 0},
    {3, 1, 0},
    {6, -1, 0},
    {1, -5, 0},
    {1, -10, 0},
    {2, 2, 0},
    {5, -2, 0},
    {2, -1, 0},
    {2, 1, 0},
    {3, 6, 0},
    {2, -6, 0},
    {3, 0, 0},
    {1, -13, 0},
    {3, 2, 0}};
/* product (DPD_PRODUCTS: the signal itself), delay / 材料の番号（最後は信号そのもの）、何点前か */
static const int8_t DPD_TERM[DPD_TERMS][2] = {
    {17, 0},
    {0, 0},
    {17, 4},
    {17, 14},
    {1, 2},
    {2, 0},
    {3, 0},
    {17, 7},
    {4, 0},
    {5, 0},
    {0, 5},
    {1, 15},
    {6, 0},
    {17, 2},
    {7, 0},
    {8, 0},
    {9, 0},
    {17, 19},
    {17, 16},
    {10, 7},
    {11, 2},
    {17, 11},
    {12, 0},
    {1, 11},
    {13, 0},
    {14, 2},
    {15, 1},
    {0, 6},
    {16, 2},
    {10, 14}};
/* coefficient: real, imaginary / 係数 */
static const int16_t DPD_WEIGHT[DPD_TERMS][2] = {
    {1744, -142},
    {-371, 941},
    {-29, -1},
    {-45, -24},
    {41, 159},
    {-255, 171},
    {662, -728},
    {-16, -94},
    {-10, 66},
    {-393, 685},
    {-31, -21},
    {-3, -6},
    {193, -126},
    {58, -202},
    {-13, 15},
    {127, 27},
    {176, -250},
    {-1, 6},
    {-7, 7},
    {30, -11},
    {18, -164},
    {-2, 54},
    {-25, 14},
    {-22, -11},
    {-57, 42},
    {18, 63},
    {9, -5},
    {29, 19},
    {4, 56},
    {11, -15}};

#endif
