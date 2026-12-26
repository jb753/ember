/* Viscous terms on hexahedra as the structured solver has them: stress and heat flux once a cell, their mean of two cells on each face, the net flow
   through the faces of a cell, and that added to its eight nodes, as the residual is a sum over whole cells.
   N, eight per node: Vx Vr Vt(relative) T rho r wdist -.  Corners of a cell are numbered by bits, one for each of its directions. G, per eight cells: areas out
   of the cell over four volumes, near then far face of each direction, by xyz. S, sixteen per cell: rows x, r, t of the stress, each with the conduction. */
#include <math.h>
#include <string.h>
#include <immintrin.h>
#define F float
#define V __m256
#define S1(x) _mm256_set1_ps(x)
#define A_(a,b) _mm256_add_ps(a,b)
#define M_(a,b) _mm256_mul_ps(a,b)
#define FA(a,b,c) _mm256_fmadd_ps(a,b,c)
static inline __attribute__((always_inline)) void tr8(V*r){ /* transpose of eight by eight */
  V a0=_mm256_unpacklo_ps(r[0],r[1]),a1=_mm256_unpackhi_ps(r[0],r[1]),a2=_mm256_unpacklo_ps(r[2],r[3]),a3=_mm256_unpackhi_ps(r[2],r[3]),a4=_mm256_unpacklo_ps(r[4],r[5]),a5=_mm256_unpackhi_ps(r[4],r[5]),a6=_mm256_unpacklo_ps(r[6],r[7]),a7=_mm256_unpackhi_ps(r[6],r[7]);
  V b0=_mm256_shuffle_ps(a0,a2,0x44),b1=_mm256_shuffle_ps(a0,a2,0xEE),b2=_mm256_shuffle_ps(a1,a3,0x44),b3=_mm256_shuffle_ps(a1,a3,0xEE),b4=_mm256_shuffle_ps(a4,a6,0x44),b5=_mm256_shuffle_ps(a4,a6,0xEE),b6=_mm256_shuffle_ps(a5,a7,0x44),b7=_mm256_shuffle_ps(a5,a7,0xEE);
  r[0]=_mm256_permute2f128_ps(b0,b4,0x20);r[1]=_mm256_permute2f128_ps(b1,b5,0x20);r[2]=_mm256_permute2f128_ps(b2,b6,0x20);r[3]=_mm256_permute2f128_ps(b3,b7,0x20);r[4]=_mm256_permute2f128_ps(b0,b4,0x31);r[5]=_mm256_permute2f128_ps(b1,b5,0x31);r[6]=_mm256_permute2f128_ps(b2,b6,0x31);r[7]=_mm256_permute2f128_ps(b3,b7,0x31);}
/* Stress of every cell; those past the last whole eight are padded by the caller with cells of no area at node 0 */
void stress(long nc,const int*restrict cn,const F*restrict G,const F*restrict N,F mu,F cp,F ka,F Prt,F*restrict S,F*restrict mt){
  const V e8=S1(.125f),vmu=S1(mu),lim=S1(3000*mu),k2=S1(.41f*.41f/64),vka=S1(ka),cpr=S1(cp/Prt);
  for(long c0=0;c0<nc;c0+=8){ const int*n=cn+8*c0; const F*g=G+18*c0; V q[8][8],D[4][3],sum[4];
    for(int a=0;a<8;a++){for(int z=0;z<8;z++){q[a][z]=_mm256_load_ps(N+8L*n[8*z+a]);_mm_prefetch((const char*)(N+8L*n[8*z+a+128]),_MM_HINT_T0);}tr8(q[a]);}
    #pragma GCC unroll 4
    for(int v=0;v<4;v++){ V p01=A_(q[0][v],q[1][v]),p23=A_(q[2][v],q[3][v]),p45=A_(q[4][v],q[5][v]),p67=A_(q[6][v],q[7][v]),p02=A_(q[0][v],q[2][v]),p46=A_(q[4][v],q[6][v]),p13=A_(q[1][v],q[3][v]),p57=A_(q[5][v],q[7][v]);
      const V f0=A_(p02,p46),f1=A_(p13,p57),f2=A_(p01,p45),f3=A_(p23,p67),f4=A_(p01,p23),f5=A_(p45,p67); sum[v]=A_(f0,f1);
      #pragma GCC unroll 3
      for(int x=0;x<3;x++)D[v][x]=FA(f0,_mm256_load_ps(g+8*x),FA(f1,_mm256_load_ps(g+24+8*x),FA(f2,_mm256_load_ps(g+48+8*x),FA(f3,_mm256_load_ps(g+72+8*x),FA(f4,_mm256_load_ps(g+96+8*x),M_(f5,_mm256_load_ps(g+120+8*x))))))); }
    #define SUM(k) A_(A_(A_(q[0][k],q[1][k]),A_(q[2][k],q[3][k])),A_(A_(q[4][k],q[5][k]),A_(q[6][k],q[7][k])))
    const V rho=M_(e8,SUM(4)),w=SUM(6),ir=_mm256_div_ps(S1(1),M_(e8,SUM(5))); for(int v=0;v<4;v++)D[v][1]=_mm256_fnmadd_ps(M_(e8,sum[v]),ir,D[v][1]); /* radial areas do not sum to zero */
    const V s=M_(M_(e8,sum[2]),ir),t4=A_(D[0][1],D[1][0]),t5=A_(D[0][2],D[2][0]),t6=_mm256_sub_ps(A_(D[1][2],D[2][1]),s),w1=A_(_mm256_sub_ps(D[2][1],D[1][2]),s),w2=_mm256_sub_ps(D[0][2],D[2][0]),w3=_mm256_sub_ps(D[1][0],D[0][1]);
    const V m=_mm256_min_ps(M_(M_(rho,k2),M_(M_(w,w),_mm256_sqrt_ps(FA(w1,w1,FA(w2,w2,M_(w3,w3)))))),lim),e=A_(vmu,m),l=FA(m,cpr,vka); _mm256_store_ps(mt+c0,m);
    V a[8],b[8]; const V z0=S1(0); a[0]=M_(e,D[0][0]);a[1]=a[4]=M_(e,t4);a[2]=b[0]=M_(e,t5);a[3]=M_(l,D[3][0]);a[5]=M_(e,D[1][1]);a[6]=b[1]=M_(e,t6);a[7]=M_(l,D[3][1]);b[2]=M_(e,D[2][2]);b[3]=M_(l,D[3][2]);b[4]=b[5]=b[6]=b[7]=z0; tr8(a);tr8(b);
    for(int z=0;z<8;z++){_mm256_store_ps(S+16*(c0+z),a[z]);_mm256_store_ps(S+16*(c0+z)+8,b[z]);} } }
/* Viscous flow along the area of each face: x, r, r times t, energy. fc holds the cells on it, the same twice on the boundary */
void faces(long nf,const int*restrict fn,const int*restrict fc,const F*restrict dA,const F*restrict N,const F*restrict S,F Om,F*restrict W){ const V h=S1(.5f);
  for(long f=0;f<nf;f++){ const int*n=fn+4*f; const F*a=S+16L*fc[2*f],*b=S+16L*fc[2*f+1],*A=dA+3*f; _mm_prefetch((const char*)(S+16L*fc[2*f+33]),_MM_HINT_T0);
    const V u=M_(h,A_(_mm256_load_ps(a),_mm256_load_ps(b))); const __m128 u3=_mm_mul_ps(_mm_set1_ps(.5f),_mm_add_ps(_mm_load_ps(a+8),_mm_load_ps(b+8)));
    __m128 t=_mm_fmadd_ps(_mm_broadcast_ss(A),_mm256_castps256_ps128(u),_mm_fmadd_ps(_mm_broadcast_ss(A+1),_mm256_extractf128_ps(u,1),_mm_mul_ps(_mm_broadcast_ss(A+2),u3)));
    const V v=M_(S1(.25f),A_(A_(_mm256_load_ps(N+8L*n[0]),_mm256_load_ps(N+8L*n[1])),A_(_mm256_load_ps(N+8L*n[2]),_mm256_load_ps(N+8L*n[3]))));
    F o[4] __attribute__((aligned(16))),q[8] __attribute__((aligned(32))); _mm_store_ps(o,t);_mm256_store_ps(q,v); const F r=q[5];
    o[3]+=q[0]*o[0]+q[1]*o[1]+(q[2]+Om*r)*o[2]; o[2]*=r; _mm_store_ps(W+4*f,_mm_load_ps(o)); } }
/* The cf(Re) fit of wall_cf_fit */
static F cfit(F Re){ if(Re<127.53373025f)return 2/Re; F l=1/logf(Re); return fmaxf(-1.767e-3f+3.177e-2f*l+2.5614e-1f*l*l,0); }
/* Drag in place of the flow through wall faces wf: wn = four nodes on the wall and the four off it; A = area, height, and 1 if the area points into the cell or else -1.
   D gets rho V cf/2 times area at all eight, T the stress */
void wall(long nw,const int*restrict wf,const int*restrict wn,const F*restrict A,const F*restrict N,F Om,F Omw,F mu,F*restrict W,F*restrict D,F*restrict T,F*restrict yp){
  for(long f=0;f<nw;f++){ const int*n=wn+8*f; F q[6]={0},r=0; for(int c=0;c<4;c++){r+=.25f*N[8L*n[c]+5];for(int k=0;k<5;k++)q[k]+=.25f*N[8L*n[4+c]+k];}
    F x=q[0],y=q[1],t=q[2]-(Omw-Om)*r,U=sqrtf(x*x+y*y+t*t+1e-9f),Re=q[4]*U*A[3*f+1]/mu,cf=cfit(Re),k=.5f*cf*q[4]*U,b=k*A[3*f],s=b*A[3*f+2];
    T[f]=k*U;yp[f]=Re*sqrtf(.5f*cf); F*o=W+4L*wf[f];o[0]=s*x;o[1]=s*y;o[2]=s*r*t;o[3]=s*Omw*r*t; for(int c=0;c<8;c++)D[n[c]]+=b; } }
/* Net flow into each cell, onto its nodes. cf counts from one, and is positive if the area points into the cell */
void nodes(long nc,const int*restrict cn,const int*restrict cf,const F*restrict W,F*restrict R){
  for(long c=0;c<nc;c++){ __m128 t=_mm_setzero_ps(); for(int k=0;k<6;k++){int f=cf[6*c+k];if(f>0)t=_mm_sub_ps(t,_mm_loadu_ps(W+4L*(f-1)));else t=_mm_add_ps(t,_mm_loadu_ps(W+4L*(-f-1)));}
    for(int a=0;a<8;a++){F*w=R+8L*cn[8*c+a]+1;_mm_storeu_ps(w,_mm_add_ps(_mm_loadu_ps(w),t));} } }
/* Strength of the viscous link along each edge, both ways; at = its place, 24 a cell: compact, where the force above reaches two cells, so no less than it for any wave.
   g = square of the area over volume for each direction of a cell, times two, as an edge has four cells and the residual is of whole cells */
void links(long nc,const int*restrict at,const F*restrict g,const F*restrict mt,F mu,F slope,long ne,F*restrict kv){ memset(kv,0,4*ne);
  for(long c=0;c<nc;c++)for(int d=0;d<3;d++){F k=(mu+slope*mt[c])*g[3*c+d];for(int e=0;e<8;e++)kv[at[24*c+8*d+e]]+=k;} }
