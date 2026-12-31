/* The AVX2 that implicit.c is written in, on WebAssembly with vectors of 128 bits: what it uses and no more, by the names that
   <immintrin.h> gives. Eight numbers are two vectors of four. Results are those of x86, but that a product is rounded before it
   is added to, and that whole numbers out of range are held to it. There is no half precision, so it is made of whole numbers.
   Rounding of half precision and shuffles take only the constants that are used. */
#ifndef AVX2_ON_WASM_H
#define AVX2_ON_WASM_H
#include <wasm_simd128.h>
#include <stdint.h>
#define OP static inline __attribute__((always_inline))
typedef v128_t __m128;
typedef v128_t __m128i;
typedef struct{v128_t a,b;}__m256;
typedef struct{v128_t a,b;}__m256i;
#define ONE(name,fn) OP __m256 name(__m256 x){ return (__m256){fn(x.a),fn(x.b)}; }
#define TWO(name,fn) OP __m256 name(__m256 x,__m256 y){ return (__m256){fn(x.a,y.a),fn(x.b,y.b)}; }

/* Four at once */
OP __m128 _mm_setzero_ps(void){ return wasm_f32x4_const_splat(0); }
OP __m128 _mm_set1_ps(float x){ return wasm_f32x4_splat(x); }
OP __m128 _mm_load_ps(const float*p){ return wasm_v128_load(p); }
OP __m128 _mm_loadu_ps(const float*p){ return wasm_v128_load(p); }
OP void _mm_storeu_ps(float*p,__m128 x){ wasm_v128_store(p,x); }
OP __m128 _mm_add_ps(__m128 x,__m128 y){ return wasm_f32x4_add(x,y); }
OP __m128 _mm_mul_ps(__m128 x,__m128 y){ return wasm_f32x4_mul(x,y); }
OP __m128i _mm_loadu_si128(const __m128i*p){ return wasm_v128_load(p); }
OP __m128i _mm_load_si128(const __m128i*p){ return wasm_v128_load(p); }
OP void _mm_storeu_si128(__m128i*p,__m128i x){ wasm_v128_store(p,x); }
OP void _mm_store_si128(__m128i*p,__m128i x){ wasm_v128_store(p,x); }
OP __m128i _mm_loadl_epi64(const __m128i*p){ return wasm_v128_load64_zero(p); }
OP void _mm_storel_epi64(__m128i*p,__m128i x){ wasm_v128_store64_lane(p,x,0); }
OP __m128i _mm_packs_epi32(__m128i x,__m128i y){ return wasm_i16x8_narrow_i32x4(x,y); }
OP __m128i _mm_packs_epi16(__m128i x,__m128i y){ return wasm_i8x16_narrow_i16x8(x,y); }
OP __m128i _mm_packus_epi16(__m128i x,__m128i y){ return wasm_u8x16_narrow_i16x8(x,y); }
#define _MM_HINT_T0 3
#define _MM_HINT_T1 2
#define _mm_prefetch(p,hint) ((void)(p)) /* there is none */
OP void _mm_pause(void){}

/* Moving eight */
OP __m256 _mm256_setzero_ps(void){ return (__m256){wasm_f32x4_const_splat(0),wasm_f32x4_const_splat(0)}; }
OP __m256 _mm256_set1_ps(float x){ const v128_t y=wasm_f32x4_splat(x); return (__m256){y,y}; }
OP __m256 _mm256_broadcast_ss(const float*p){ const v128_t y=wasm_v128_load32_splat(p); return (__m256){y,y}; }
OP __m256 _mm256_loadu_ps(const float*p){ return (__m256){wasm_v128_load(p),wasm_v128_load(p+4)}; }
OP __m256 _mm256_load_ps(const float*p){ return _mm256_loadu_ps(p); }
OP void _mm256_storeu_ps(float*p,__m256 x){ wasm_v128_store(p,x.a);wasm_v128_store(p+4,x.b); }
OP void _mm256_store_ps(float*p,__m256 x){ _mm256_storeu_ps(p,x); }
OP __m256i _mm256_loadu_si256(const __m256i*p){ const char*q=(const char*)p; return (__m256i){wasm_v128_load(q),wasm_v128_load(q+16)}; }
OP __m256i _mm256_set1_epi32(int x){ const v128_t y=wasm_i32x4_splat(x); return (__m256i){y,y}; }
OP __m256i _mm256_setr_epi32(int a,int b,int c,int d,int e,int f,int g,int h){ return (__m256i){wasm_i32x4_make(a,b,c,d),wasm_i32x4_make(e,f,g,h)}; }
/* What a mask leaves out is not to be touched, as it may not be there */
OP __m256 _mm256_maskload_ps(const float*p,__m256i k){ int32_t m[8]; float x[8]={0}; wasm_v128_store(m,k.a);wasm_v128_store(m+4,k.b); for(int i=0;i<8;i++)if(m[i]<0)x[i]=p[i]; return _mm256_loadu_ps(x); }
OP void _mm256_maskstore_ps(float*p,__m256i k,__m256 x){ if((wasm_i32x4_bitmask(k.a)&wasm_i32x4_bitmask(k.b))==15){_mm256_storeu_ps(p,x);return;} int32_t m[8]; float y[8]; wasm_v128_store(m,k.a);wasm_v128_store(m+4,k.b);_mm256_storeu_ps(y,x); for(int i=0;i<8;i++)if(m[i]<0)p[i]=y[i]; }
#define EACH(from,k) wasm_f32x4_make(from(wasm_i32x4_extract_lane(k,0)),from(wasm_i32x4_extract_lane(k,1)),from(wasm_i32x4_extract_lane(k,2)),from(wasm_i32x4_extract_lane(k,3)))
#define _mm256_i32gather_ps(p,k,bytes) gather8(p,k) /* of four bytes each */
#define AT(i) p[i]
OP __m256 gather8(const float*p,__m256i k){ return (__m256){EACH(AT,k.a),EACH(AT,k.b)}; }
#undef AT
OP __m256 _mm256_castps128_ps256(__m128 x){ return (__m256){x,wasm_f32x4_const_splat(0)}; }
OP __m256i _mm256_castps_si256(__m256 x){ return (__m256i){x.a,x.b}; }
OP __m256 _mm256_castsi256_ps(__m256i x){ return (__m256){x.a,x.b}; }
OP __m128i _mm256_castsi256_si128(__m256i x){ return x.a; }
#define _mm256_extracti128_si256(x,n) ((n)?(x).b:(x).a)
OP __m256 _mm256_insertf128_ps(__m256 x,__m128 y,int n){ if(n)x.b=y;else x.a=y; return x; }

/* Shuffles */
#define SHUFFLE(name,i,j,k,l) OP v128_t name(v128_t x,v128_t y){ return wasm_i32x4_shuffle(x,y,i,j,k,l); }
SHUFFLE(zip_low,0,4,1,5)
SHUFFLE(zip_high,2,6,3,7)
SHUFFLE(lows,0,1,4,5)
SHUFFLE(highs,2,3,6,7)
#undef SHUFFLE
TWO(_mm256_unpacklo_ps,zip_low)
TWO(_mm256_unpackhi_ps,zip_high)
TWO(shuffle_0x44,lows)
TWO(shuffle_0xEE,highs)
#define _mm256_shuffle_ps(x,y,how) shuffle_##how(x,y)
OP __m256 permute_0x20(__m256 x,__m256 y){ return (__m256){x.a,y.a}; }
OP __m256 permute_0x31(__m256 x,__m256 y){ return (__m256){x.b,y.b}; }
#define _mm256_permute2f128_ps(x,y,how) permute_##how(x,y)
/* By numbers, of which the compiler makes a shuffle if k is constant, as it is wherever this is used */
#define AT(i) y[(i)&7]
OP __m256 _mm256_permutevar8x32_ps(__m256 x,__m256i k){ float y[8]; _mm256_storeu_ps(y,x); return (__m256){EACH(AT,k.a),EACH(AT,k.b)}; }
#undef AT
#undef EACH

/* Arithmetic. The second of two is the least or most if either is not a number, as on x86 */
TWO(_mm256_add_ps,wasm_f32x4_add)
TWO(_mm256_sub_ps,wasm_f32x4_sub)
TWO(_mm256_mul_ps,wasm_f32x4_mul)
TWO(_mm256_div_ps,wasm_f32x4_div)
OP v128_t least4(v128_t x,v128_t y){ return wasm_f32x4_pmin(y,x); }
OP v128_t most4(v128_t x,v128_t y){ return wasm_f32x4_pmax(y,x); }
TWO(_mm256_min_ps,least4)
TWO(_mm256_max_ps,most4)
ONE(_mm256_sqrt_ps,wasm_f32x4_sqrt)
OP __m256 _mm256_fmadd_ps(__m256 x,__m256 y,__m256 z){ return _mm256_add_ps(_mm256_mul_ps(x,y),z); }
OP __m256 _mm256_fnmadd_ps(__m256 x,__m256 y,__m256 z){ return _mm256_sub_ps(z,_mm256_mul_ps(x,y)); }
OP __m256 _mm256_fmsub_ps(__m256 x,__m256 y,__m256 z){ return _mm256_sub_ps(_mm256_mul_ps(x,y),z); }

/* Bits and masks */
OP v128_t andnot4(v128_t x,v128_t y){ return wasm_v128_andnot(y,x); }
TWO(_mm256_and_ps,wasm_v128_and)
TWO(_mm256_andnot_ps,andnot4)
TWO(compare__CMP_GT_OQ,wasm_f32x4_gt)
#define _mm256_cmp_ps(x,y,how) compare_##how(x,y)
OP v128_t blend4(v128_t x,v128_t y,v128_t k){ return wasm_v128_bitselect(y,x,wasm_i32x4_shr(k,31)); }
OP __m256 _mm256_blendv_ps(__m256 x,__m256 y,__m256 k){ return (__m256){blend4(x.a,y.a,k.a),blend4(x.b,y.b,k.b)}; }
OP __m256i _mm256_and_si256(__m256i x,__m256i y){ return (__m256i){wasm_v128_and(x.a,y.a),wasm_v128_and(x.b,y.b)}; }
OP __m256i _mm256_cmpeq_epi32(__m256i x,__m256i y){ return (__m256i){wasm_i32x4_eq(x.a,y.a),wasm_i32x4_eq(x.b,y.b)}; }

/* Other kinds of number. To the nearest, ties to even */
OP __m256 _mm256_cvtepi32_ps(__m256i x){ return (__m256){wasm_f32x4_convert_i32x4(x.a),wasm_f32x4_convert_i32x4(x.b)}; }
OP __m256i _mm256_cvtps_epi32(__m256 x){ return (__m256i){wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(x.a)),wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(x.b))}; }
OP __m256i _mm256_cvtepi8_epi32(__m128i x){ const v128_t y=wasm_i16x8_extend_low_i8x16(x); return (__m256i){wasm_i32x4_extend_low_i16x8(y),wasm_i32x4_extend_high_i16x8(y)}; }
OP __m256i _mm256_cvtepu8_epi32(__m128i x){ const v128_t y=wasm_u16x8_extend_low_u8x16(x); return (__m256i){wasm_u32x4_extend_low_u16x8(y),wasm_u32x4_extend_high_u16x8(y)}; }
/* Half precision, in the low bits of each of four. Its exponent is 112 below that of single precision */
#define ALL(x) wasm_i32x4_const_splat(x)
OP v128_t from_half(v128_t h){ const v128_t m=wasm_i32x4_shl(wasm_v128_and(h,ALL(0x7fff)),13);
  const v128_t x=wasm_f32x4_mul(m,wasm_f32x4_const_splat(0x1p112f)),big=wasm_i32x4_gt(m,ALL(0x0f7fffff)); /* big: infinite or no number */
  return wasm_v128_or(wasm_v128_or(x,wasm_v128_and(big,ALL(0x7f800000))),wasm_i32x4_shl(wasm_v128_and(h,ALL(0x8000)),16)); }
OP v128_t to_half(v128_t x){ const v128_t m=wasm_v128_and(x,ALL(0x7fffffff)),e=wasm_i32x4_sub(m,ALL(112<<23));
  const v128_t odd=wasm_v128_and(wasm_u32x4_shr(e,13),ALL(1)),usual=wasm_i32x4_shr(wasm_i32x4_add(wasm_i32x4_add(e,ALL(0xfff)),odd),13);
  const v128_t tiny=wasm_i32x4_sub(wasm_f32x4_add(m,wasm_f32x4_const_splat(.5f)),ALL(0x3f000000)); /* the sum rounds to the 2^-24 that these are counted in */
  const v128_t none=wasm_v128_or(ALL(0x7e00),wasm_v128_and(wasm_u32x4_shr(m,13),ALL(0x3ff))),big=wasm_v128_bitselect(none,ALL(0x7c00),wasm_i32x4_gt(m,ALL(0x7f800000)));
  const v128_t y=wasm_v128_bitselect(tiny,wasm_v128_bitselect(big,usual,wasm_i32x4_gt(m,ALL(0x477fefff))),wasm_i32x4_lt(m,ALL(113<<23)));
  return wasm_v128_or(y,wasm_v128_and(wasm_u32x4_shr(x,16),ALL(0x8000))); }
#undef ALL
OP __m256 _mm256_cvtph_ps(__m128i x){ return (__m256){from_half(wasm_u32x4_extend_low_u16x8(x)),from_half(wasm_u32x4_extend_high_u16x8(x))}; }
#define _mm256_cvtps_ph(x,rounding) halves(x)
OP __m128i halves(__m256 x){ return wasm_u16x8_narrow_i32x4(to_half(x.a),to_half(x.b)); }
#define _cvtss_sh(x,rounding) half_of(x)
OP unsigned short half_of(float x){ return (unsigned short)wasm_i32x4_extract_lane(to_half(wasm_f32x4_splat(x)),0); }
OP float _cvtsh_ss(unsigned short x){ return wasm_f32x4_extract_lane(from_half(wasm_i32x4_splat(x)),0); }
#undef ONE
#undef TWO
#undef OP
#endif
