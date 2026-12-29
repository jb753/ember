/* The AVX2 that implicit.c is written in, on 64-bit ARM: what it uses and no more, by the names and with the results that
   <immintrin.h> gives. Eight numbers are two registers of four. Rounding of half precision and shuffles take only the
   constants that are used. */
#ifndef AVX2_ON_ARM_H
#define AVX2_ON_ARM_H
#include <arm_neon.h>
#include <stdint.h>
#include <string.h>
#define OP static inline __attribute__((always_inline))
typedef float32x4_t __m128;
typedef int32x4_t __m128i;
typedef struct{float32x4_t a,b;}__m256;
typedef struct{int32x4_t a,b;}__m256i;
#define U4(x) vreinterpretq_u32_f32(x)
#define F4(x) vreinterpretq_f32_u32(x)
#define TWO(name,fn) OP __m256 name(__m256 x,__m256 y){ return (__m256){fn(x.a,y.a),fn(x.b,y.b)}; }

/* Four at once */
OP __m128 _mm_setzero_ps(void){ return vdupq_n_f32(0); }
OP __m128 _mm_set1_ps(float x){ return vdupq_n_f32(x); }
OP __m128 _mm_load_ps(const float*p){ return vld1q_f32(p); }
OP __m128 _mm_loadu_ps(const float*p){ return vld1q_f32(p); }
OP void _mm_storeu_ps(float*p,__m128 x){ vst1q_f32(p,x); }
OP __m128 _mm_add_ps(__m128 x,__m128 y){ return vaddq_f32(x,y); }
OP __m128 _mm_mul_ps(__m128 x,__m128 y){ return vmulq_f32(x,y); }
OP __m128i _mm_loadu_si128(const __m128i*p){ __m128i x; memcpy(&x,p,16); return x; }
OP __m128i _mm_load_si128(const __m128i*p){ return _mm_loadu_si128(p); }
OP void _mm_storeu_si128(__m128i*p,__m128i x){ memcpy(p,&x,16); }
OP void _mm_store_si128(__m128i*p,__m128i x){ _mm_storeu_si128(p,x); }
OP __m128i _mm_loadl_epi64(const __m128i*p){ int32x2_t x; memcpy(&x,p,8); return vcombine_s32(x,vdup_n_s32(0)); }
OP void _mm_storel_epi64(__m128i*p,__m128i x){ const int32x2_t y=vget_low_s32(x); memcpy(p,&y,8); }
OP __m128i _mm_packs_epi32(__m128i x,__m128i y){ return vreinterpretq_s32_s16(vcombine_s16(vqmovn_s32(x),vqmovn_s32(y))); }
OP __m128i _mm_packs_epi16(__m128i x,__m128i y){ return vreinterpretq_s32_s8(vcombine_s8(vqmovn_s16(vreinterpretq_s16_s32(x)),vqmovn_s16(vreinterpretq_s16_s32(y)))); }
OP __m128i _mm_packus_epi16(__m128i x,__m128i y){ return vreinterpretq_s32_u8(vcombine_u8(vqmovun_s16(vreinterpretq_s16_s32(x)),vqmovun_s16(vreinterpretq_s16_s32(y)))); }
#define _MM_HINT_T0 3
#define _MM_HINT_T1 2
#define _mm_prefetch(p,hint) __builtin_prefetch(p,0,hint)
OP void _mm_pause(void){ __asm__ __volatile__("isb"); } /* yield does nothing on most */

/* Moving eight */
OP __m256 _mm256_setzero_ps(void){ return (__m256){vdupq_n_f32(0),vdupq_n_f32(0)}; }
OP __m256 _mm256_set1_ps(float x){ return (__m256){vdupq_n_f32(x),vdupq_n_f32(x)}; }
OP __m256 _mm256_broadcast_ss(const float*p){ const float32x4_t x=vld1q_dup_f32(p); return (__m256){x,x}; }
OP __m256 _mm256_loadu_ps(const float*p){ return (__m256){vld1q_f32(p),vld1q_f32(p+4)}; }
OP __m256 _mm256_load_ps(const float*p){ return _mm256_loadu_ps(p); }
OP void _mm256_storeu_ps(float*p,__m256 x){ vst1q_f32(p,x.a);vst1q_f32(p+4,x.b); }
OP void _mm256_store_ps(float*p,__m256 x){ _mm256_storeu_ps(p,x); }
OP __m256i _mm256_loadu_si256(const __m256i*p){ __m256i x; memcpy(&x,p,32); return x; }
OP __m256i _mm256_set1_epi32(int x){ return (__m256i){vdupq_n_s32(x),vdupq_n_s32(x)}; }
OP __m256i _mm256_setr_epi32(int a,int b,int c,int d,int e,int f,int g,int h){ return (__m256i){{a,b,c,d},{e,f,g,h}}; }
/* What a mask leaves out is not to be touched, as another thread may be writing it or it may not be there */
OP __m256 _mm256_maskload_ps(const float*p,__m256i k){ int32_t m[8]; float x[8]={0}; vst1q_s32(m,k.a);vst1q_s32(m+4,k.b); for(int i=0;i<8;i++)if(m[i]<0)x[i]=p[i]; return _mm256_loadu_ps(x); }
OP void _mm256_maskstore_ps(float*p,__m256i k,__m256 x){ if(vmaxvq_s32(vmaxq_s32(k.a,k.b))<0){_mm256_storeu_ps(p,x);return;} int32_t m[8]; float y[8]; vst1q_s32(m,k.a);vst1q_s32(m+4,k.b);_mm256_storeu_ps(y,x); for(int i=0;i<8;i++)if(m[i]<0)p[i]=y[i]; }
OP float32x4_t gather4(const float*p,int32x4_t k){ float32x4_t x=vld1q_dup_f32(p+vgetq_lane_s32(k,0)); x=vld1q_lane_f32(p+vgetq_lane_s32(k,1),x,1); x=vld1q_lane_f32(p+vgetq_lane_s32(k,2),x,2); return vld1q_lane_f32(p+vgetq_lane_s32(k,3),x,3); }
#define _mm256_i32gather_ps(p,k,bytes) gather8(p,k) /* of four bytes each */
OP __m256 gather8(const float*p,__m256i k){ return (__m256){gather4(p,k.a),gather4(p,k.b)}; }
OP __m256 _mm256_castps128_ps256(__m128 x){ return (__m256){x,vdupq_n_f32(0)}; }
OP __m256i _mm256_castps_si256(__m256 x){ return (__m256i){vreinterpretq_s32_f32(x.a),vreinterpretq_s32_f32(x.b)}; }
OP __m256 _mm256_castsi256_ps(__m256i x){ return (__m256){vreinterpretq_f32_s32(x.a),vreinterpretq_f32_s32(x.b)}; }
OP __m128i _mm256_castsi256_si128(__m256i x){ return x.a; }
#define _mm256_extracti128_si256(x,n) ((n)?(x).b:(x).a)
OP __m256 _mm256_insertf128_ps(__m256 x,__m128 y,int n){ if(n)x.b=y;else x.a=y; return x; }

/* Shuffles */
TWO(_mm256_unpacklo_ps,vzip1q_f32)
TWO(_mm256_unpackhi_ps,vzip2q_f32)
OP float32x4_t lows(float32x4_t x,float32x4_t y){ return vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(x),vreinterpretq_f64_f32(y))); }
OP float32x4_t highs(float32x4_t x,float32x4_t y){ return vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(x),vreinterpretq_f64_f32(y))); }
TWO(shuffle_0x44,lows)
TWO(shuffle_0xEE,highs)
#define _mm256_shuffle_ps(x,y,how) shuffle_##how(x,y)
OP __m256 permute_0x20(__m256 x,__m256 y){ return (__m256){x.a,y.a}; }
OP __m256 permute_0x31(__m256 x,__m256 y){ return (__m256){x.b,y.b}; }
#define _mm256_permute2f128_ps(x,y,how) permute_##how(x,y)
OP __m256 _mm256_permutevar8x32_ps(__m256 x,__m256i k){ const uint8x16x2_t t={{vreinterpretq_u8_f32(x.a),vreinterpretq_u8_f32(x.b)}}; const int32x4_t by=vdupq_n_s32(0x04040404),at=vdupq_n_s32(0x03020100);
  return (__m256){vreinterpretq_f32_u8(vqtbl2q_u8(t,vreinterpretq_u8_s32(vmlaq_s32(at,k.a,by)))),vreinterpretq_f32_u8(vqtbl2q_u8(t,vreinterpretq_u8_s32(vmlaq_s32(at,k.b,by))))}; }

/* Arithmetic. The second of two is the least or most if either is not a number, as on x86 */
TWO(_mm256_add_ps,vaddq_f32)
TWO(_mm256_sub_ps,vsubq_f32)
TWO(_mm256_mul_ps,vmulq_f32)
TWO(_mm256_div_ps,vdivq_f32)
OP float32x4_t least4(float32x4_t x,float32x4_t y){ return vbslq_f32(vcltq_f32(x,y),x,y); }
OP float32x4_t most4(float32x4_t x,float32x4_t y){ return vbslq_f32(vcgtq_f32(x,y),x,y); }
TWO(_mm256_min_ps,least4)
TWO(_mm256_max_ps,most4)
OP __m256 _mm256_sqrt_ps(__m256 x){ return (__m256){vsqrtq_f32(x.a),vsqrtq_f32(x.b)}; }
OP __m256 _mm256_fmadd_ps(__m256 x,__m256 y,__m256 z){ return (__m256){vfmaq_f32(z.a,x.a,y.a),vfmaq_f32(z.b,x.b,y.b)}; }
OP __m256 _mm256_fnmadd_ps(__m256 x,__m256 y,__m256 z){ return (__m256){vfmsq_f32(z.a,x.a,y.a),vfmsq_f32(z.b,x.b,y.b)}; }
OP __m256 _mm256_fmsub_ps(__m256 x,__m256 y,__m256 z){ return (__m256){vfmaq_f32(vnegq_f32(z.a),x.a,y.a),vfmaq_f32(vnegq_f32(z.b),x.b,y.b)}; }

/* Bits and masks */
OP float32x4_t and4(float32x4_t x,float32x4_t y){ return F4(vandq_u32(U4(x),U4(y))); }
OP float32x4_t andnot4(float32x4_t x,float32x4_t y){ return F4(vbicq_u32(U4(y),U4(x))); }
OP float32x4_t above4(float32x4_t x,float32x4_t y){ return F4(vcgtq_f32(x,y)); }
TWO(_mm256_and_ps,and4)
TWO(_mm256_andnot_ps,andnot4)
TWO(compare__CMP_GT_OQ,above4)
#define _mm256_cmp_ps(x,y,how) compare_##how(x,y)
OP float32x4_t blend4(float32x4_t x,float32x4_t y,float32x4_t k){ return vbslq_f32(vreinterpretq_u32_s32(vshrq_n_s32(vreinterpretq_s32_f32(k),31)),y,x); }
OP __m256 _mm256_blendv_ps(__m256 x,__m256 y,__m256 k){ return (__m256){blend4(x.a,y.a,k.a),blend4(x.b,y.b,k.b)}; }
OP __m256i _mm256_and_si256(__m256i x,__m256i y){ return (__m256i){vandq_s32(x.a,y.a),vandq_s32(x.b,y.b)}; }
OP __m256i _mm256_cmpeq_epi32(__m256i x,__m256i y){ return (__m256i){vreinterpretq_s32_u32(vceqq_s32(x.a,y.a)),vreinterpretq_s32_u32(vceqq_s32(x.b,y.b))}; }

/* Other kinds of number. To the nearest, ties to even */
OP __m256 _mm256_cvtepi32_ps(__m256i x){ return (__m256){vcvtq_f32_s32(x.a),vcvtq_f32_s32(x.b)}; }
OP __m256i _mm256_cvtps_epi32(__m256 x){ return (__m256i){vcvtnq_s32_f32(x.a),vcvtnq_s32_f32(x.b)}; }
OP __m256i _mm256_cvtepi8_epi32(__m128i x){ const int16x8_t y=vmovl_s8(vget_low_s8(vreinterpretq_s8_s32(x))); return (__m256i){vmovl_s16(vget_low_s16(y)),vmovl_high_s16(y)}; }
OP __m256i _mm256_cvtepu8_epi32(__m128i x){ const uint16x8_t y=vmovl_u8(vget_low_u8(vreinterpretq_u8_s32(x))); return (__m256i){vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(y))),vreinterpretq_s32_u32(vmovl_high_u16(y))}; }
OP __m256 _mm256_cvtph_ps(__m128i x){ const float16x8_t y=vreinterpretq_f16_s32(x); return (__m256){vcvt_f32_f16(vget_low_f16(y)),vcvt_high_f32_f16(y)}; }
#define _mm256_cvtps_ph(x,rounding) halves(x)
OP __m128i halves(__m256 x){ return vreinterpretq_s32_f16(vcvt_high_f16_f32(vcvt_f16_f32(x.a),x.b)); }
#define _cvtss_sh(x,rounding) half_of(x)
OP unsigned short half_of(float x){ return vget_lane_u16(vreinterpret_u16_f16(vcvt_f16_f32(vdupq_n_f32(x))),0); }
OP float _cvtsh_ss(unsigned short x){ return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(x))),0); }
#undef TWO
#undef OP
#undef U4
#undef F4
#endif
