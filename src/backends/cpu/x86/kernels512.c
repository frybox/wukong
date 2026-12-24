/*
 * kernels512.c — AVX-512 VNNI dot-product kernels.
 *
 * This is a SEPARATE compilation unit compiled with
 *   -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512vnni
 * so the AVX2 units (kernels32.c / kernels256.c / iq_kernels.c) are NOT
 * recompiled with AVX-512 flags (that would change their codegen). The public
 * entry point is wired from kernels32.c, which dispatches
 *   q8_0_q8_0:  avx512vnni ? k512_q8_0_q8_0_vnni : (avx2 ? avx2 : scalar).
 *
 * Contract / bit-identity (matches kernels32.c scalar + AVX2 EXACTLY):
 *   n is a multiple of 32; each block is
 *     vx: f16 d @0, 32 x int8 qs @2   (block stride 34)
 *     vy: f16 d @0, 32 x int8 qs @2   (block stride 34)
 *   sum over blocks of  dx*dy*(sum_j x_j*y_j),  dx/dy decoded by the exact f16
 *   routine identical to kernels32.c. The integer sum is computed by widening
 *   each i8 to i16 and running VPDPWSSD (signed i16 pair products -> i32
 *   lanes). No saturation (|i8*i8| <= 16256 fits i16 pair sums, and 32
 *   products fit i32), so the integer part is bit-identical to the scalar loop.
 *   Verified by a 200000-trial simulation on the build host: dpwssd(signed,
 *   widened i8) == scalar i8*i8 dot, 0 mismatches.
 *
 * Every internal symbol is static and prefixed k512_.
 */

#include <stdint.h>
#include <string.h>
#include <immintrin.h>
#include "cpu_caps.h"
#include "iq_tables.h"

/* Exact f16 -> f32, byte-identical to kernels32.c k32_f16_to_f32. */
static inline float k512_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (uint32_t)(h >> 10) & 0x1Fu;
    const uint32_t mant = (uint32_t)(h & 0x3FFu);
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) return 0.0f;
        uint32_t m = mant;
        uint32_t lz = 0;
        while (m < 0x200u) { m <<= 1; lz++; }
        out = sign | ((112u - lz) << 23) | ((m & 0x1FFu) << 14);
    } else if (exp == 31) {
        out = sign | 0x7F800000u | ((mant << 14) & 0x7FFFFFu);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return *(const float *)&out;
}

#ifdef __AVX512VNNI__

float k512_q8_0_q8_0_vnni(int n, const void* vx, const void* vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 32;

    __m512i accv = _mm512_setzero_si512();
    float sumf = 0.0f;

    for (int ib = 0; ib < nb; ib++) {
        const uint8_t* xb = x + ib * 34;
        const uint8_t* yb = y + ib * 34;
        const float dx = k512_f16_to_f32((uint16_t)(xb[0] | ((uint32_t)xb[1] << 8)));
        const float dy = k512_f16_to_f32((uint16_t)(yb[0] | ((uint32_t)yb[1] << 8)));

        /* 32 i8 -> 32 i16, then VPDPWSSD: adjacent i16 pairs multiply and
         * accumulate into i32 lanes. Signed, no saturation. */
        const __m512i xw = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)(xb + 2)));
        const __m512i yw = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)(yb + 2)));
        accv = _mm512_dpwssd_epi32(accv, xw, yw);

        /* Reduce the block's integer sum, then apply dx*dy in EXACTLY the
         * scalar/AVX2 order: per-block float accumulator, one scalar add per
         * block. (Accumulating into all 16 lanes of a __m512 would multiply
         * the total by 16 at reduce time.) */
        const int sumi = _mm512_reduce_add_epi32(accv);
        accv = _mm512_setzero_si512();
        sumf += dx * dy * (float)sumi;
    }
    return sumf;
}


/* ------------------------------------------------------------------ */
/* AVX-512BW/VNNI + BMI2 IQ1 系列（Q8_K 激活）                          */
/* ------------------------------------------------------------------ */

typedef struct {
    uint16_t d;
    uint8_t  qs[32];
    uint16_t qh[8];
} k512_block_iq1_s;

typedef struct {
    uint8_t qs[32];
    uint8_t qh[16];
    uint8_t scales[8];
} k512_block_iq1_m;

static inline uint32_t k512_ld_u32(const void* p) {
    uint32_t v;
    memcpy(&v, p, sizeof v);
    return v;
}
static inline uint16_t k512_ld_u16(const void* p) {
    uint16_t v;
    memcpy(&v, p, sizeof v);
    return v;
}
static inline int16_t k512_ld_i16(const void* p) {
    int16_t v;
    memcpy(&v, p, sizeof v);
    return v;
}
static inline float k512_ld_f32(const void* p) {
    float v;
    memcpy(&v, p, sizeof v);
    return v;
}

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((aligned(64)))
static const uint16_t k512_iq1m_scale_idx[32] = {
    0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3, 3, 3,
};

__attribute__((target("bmi2")))
float iq1_m_q8_k_avx512(int n, const void* vx, const void* vy) {
    const k512_block_iq1_m* x = (const k512_block_iq1_m*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 256;
    const __m512i ones8 = _mm512_set1_epi8(1);
    const __m512i scale_idx = _mm512_load_si512((const void*)k512_iq1m_scale_idx);
    __m512 accf1 = _mm512_setzero_ps();
    __m512 accf2 = _mm512_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = (const uint8_t*)&x[i];
        const uint8_t* q8b = y + (size_t)i * 292 + 4;
        const uint8_t* qs = xb;
        const uint8_t* qh = xb + 32;
        const uint8_t* scales = xb + 48;
        __m512i acc1 = _mm512_setzero_si512();
        __m512i acc2 = _mm512_setzero_si512();
        for (int ci = 0; ci < 4; ++ci) {
            const uint64_t p0 = _pdep_u64(k512_ld_u32(qs + 8 * ci), 0x00ff00ff00ff00ffULL)
                              | _pdep_u64(k512_ld_u16(qh + 4 * ci) & 0x7777, 0x0f000f000f000f00ULL);
            const uint64_t p1 = _pdep_u64(k512_ld_u32(qs + 8 * ci + 4), 0x00ff00ff00ff00ffULL)
                              | _pdep_u64(k512_ld_u16(qh + 4 * ci + 2) & 0x7777, 0x0f000f000f000f00ULL);
            const __m512i q1b = _mm512_set_epi64(
                (long long)iq1s_grid[(uint16_t)(p1 >> 48)],
                (long long)iq1s_grid[(uint16_t)(p1 >> 32)],
                (long long)iq1s_grid[(uint16_t)(p1 >> 16)],
                (long long)iq1s_grid[(uint16_t)p1],
                (long long)iq1s_grid[(uint16_t)(p0 >> 48)],
                (long long)iq1s_grid[(uint16_t)(p0 >> 32)],
                (long long)iq1s_grid[(uint16_t)(p0 >> 16)],
                (long long)iq1s_grid[(uint16_t)p0]);
            const __m512i q8v = _mm512_loadu_si512((const void*)(q8b + 64 * ci));
            const __m512i absq = _mm512_and_si512(q1b, ones8);
            const __mmask64 neg = _mm512_movepi8_mask(q1b);
            const __m512i sy = _mm512_mask_sub_epi8(q8v, neg, _mm512_setzero_si512(), q8v);
            const __m512i dot16 = _mm512_maddubs_epi16(absq, sy);

            const uint16_t sc = k512_ld_u16(scales + 2 * ci);
            const uint64_t lp = (_pdep_u64(sc & 0x0fff, 0x0007000700070007ULL) << 1)
                              + 0x0001000100010001ULL;
            const __m512i sraw = _mm512_castsi128_si512(_mm_cvtsi64_si128((long long)lp));
            const __m512i scalev = _mm512_permutexvar_epi16(scale_idx, sraw);

            acc1 = _mm512_add_epi32(acc1, _mm512_madd_epi16(dot16, scalev));

            const uint8_t s8 = (uint8_t)_pext_u32(k512_ld_u32(qh + 4 * ci), 0x88888888u);
            const uint64_t dmask = _pdep_u64(s8, 0x0101010101010101ULL) * 0xffULL;
            const __m512i zero = _mm512_setzero_si512();
            const __m512i dprod = _mm512_mask_sub_epi8(q8v, (__mmask64)dmask, zero, q8v);
            const __m512i ddot16 = _mm512_maddubs_epi16(ones8, dprod);
            acc2 = _mm512_add_epi32(acc2, _mm512_madd_epi16(ddot16, scalev));
        }
        uint16_t sc[4];
        for (int j = 0; j < 4; ++j) sc[j] = k512_ld_u16(scales + 2 * j);
        const uint16_t scale_u16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) |
                                              ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
        const float d = k512_ld_f32(y + (size_t)i * 292) * k512_f16_to_f32(scale_u16);
        const __m512 dv = _mm512_set1_ps(d);
        accf1 = _mm512_fmadd_ps(dv, _mm512_cvtepi32_ps(acc1), accf1);
        accf2 = _mm512_fmadd_ps(dv, _mm512_cvtepi32_ps(acc2), accf2);
    }
    return _mm512_reduce_add_ps(accf1) + 0.125f * _mm512_reduce_add_ps(accf2);
}

/* IQ2_XXS：AVX-512 单指令 gather 一次取 8 个网格/符号 qword，替代 AVX2
 * 路径里每个 64 权重块的 16 次标量表载入与拼装。整数和与 AVX2 逐位一致，
 * 乘 0.125 并入块缩放。 */
__attribute__((target("bmi2")))
float iq2_xxs_q8_k_avx512(int n, const void* vx, const void* vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 256;
    const __m512i zero = _mm512_setzero_si512();
    const __m128i shuf = _mm_set_epi8(-1, -1, -1, -1, -1, -1, -1, -1,
                                      11, 10, 9, 8, 3, 2, 1, 0);
    __m512 acc = _mm512_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = x + (size_t)i * 66;
        const uint8_t* q8 = y + (size_t)i * 292 + 4;
        __m512i sumi = _mm512_setzero_si512();
        for (int ib = 0; ib < 4; ++ib) {
            const uint8_t* rawp = xb + 2 + 16 * ib;
            __m128i raw = _mm_loadu_si128((const __m128i*)rawp);
            __m128i idx8 = _mm_shuffle_epi8(raw, shuf);
            __m512i idx64 = _mm512_cvtepu8_epi64(idx8);
            uint32_t a1 = k512_ld_u32(rawp + 4);
            uint32_t a3 = k512_ld_u32(rawp + 12);
            uint64_t a13 = (uint64_t)a1 | ((uint64_t)a3 << 32);
            uint64_t bits = _pext_u64(a13, 0x0fffffff0fffffffULL);
            uint64_t sbytes = _pdep_u64(bits, 0x7f7f7f7f7f7f7f7fULL);
            __m128i sidx8 = _mm_cvtsi64_si128((long long)sbytes);
            __m512i sidx64 = _mm512_cvtepu8_epi64(sidx8);
            __m512i g = _mm512_i64gather_epi64(idx64, (const void*)iq2xxs_grid, 8);
            __m512i sg = _mm512_i64gather_epi64(sidx64, (const void*)keven_signs_q2xs, 8);
            __m512i a = _mm512_loadu_si512((const void*)(q8 + 64 * ib));
            __mmask64 neg = _mm512_movepi8_mask(sg);
            __m512i sy = _mm512_mask_sub_epi8(a, neg, zero, a);
            __m512i dot16 = _mm512_maddubs_epi16(g, sy);
            const int ls0 = (int)(a1 >> 28);
            const int ls1 = (int)(a3 >> 28);
            __m512i sc = _mm512_mask_set1_epi16(_mm512_set1_epi16((short)(2 * ls0 + 1)),
                                                0xffff0000u, (short)(2 * ls1 + 1));
            sumi = _mm512_add_epi32(sumi, _mm512_madd_epi16(dot16, sc));
        }
        const float d = 0.125f * k512_ld_f32(y + (size_t)i * 292) *
                        k512_f16_to_f32(k512_ld_u16(x + (size_t)i * 66));
        acc = _mm512_fmadd_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(sumi), acc);
    }
    return _mm512_reduce_add_ps(acc);
}
#endif

#else
/* This file is supposed to be compiled with AVX-512 VNNI enabled. Reaching
 * this branch means the build is misconfigured (that happened for real: a
 * stray `-mcpu x86_64` overrode the -mavx512* flags, this unit became a stub
 * returning 0.0f, and since cpu_caps.c still reported VNNI the dispatcher
 * called it -> every dot product silently became 0 -> garbage tokens).
 *
 * Do NOT return a plausible-looking number here: a silent 0 disguises "this
 * code was never really compiled" as "the math is wrong", which is far harder
 * to diagnose. Fail loudly instead. Dispatch guards on cpu_has_avx512_vnni(),
 * so on a non-AVX-512 machine this function is never reached. */
#include <stdio.h>
#include <stdlib.h>

float k512_q8_0_q8_0_vnni(int n, const void* vx, const void* vy) {
    (void)n; (void)vx; (void)vy;
    fputs("qwen35: FATAL: the AVX-512 VNNI kernels were compiled without "
          "-mavx512vnni (build misconfiguration), but the CPU reports VNNI "
          "support and dispatch selected them. Refusing to return a bogus "
          "result.\n", stderr);
    abort();
}

#if defined(__x86_64__) || defined(_M_X64)
float iq1_m_q8_k_avx512(int n, const void* vx, const void* vy) {
    (void)n; (void)vx; (void)vy;
    fputs("qwen35: FATAL: IQ1 AVX-512 kernel built without AVX-512 VNNI\n", stderr);
    abort();
}
float iq2_xxs_q8_k_avx512(int n, const void* vx, const void* vy) {
    (void)n; (void)vx; (void)vy;
    fputs("qwen35: FATAL: IQ2 AVX-512 kernel built without AVX-512 VNNI\n", stderr);
    abort();
}
#endif

#endif
