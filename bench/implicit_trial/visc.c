/* Viscous terms on tetrahedra: linear elements, mixing length, wall function. Adds to a residual that is a sum over whole cells.
   N, eight per node: Vx Vr Vt(relative) T rho r wdist -.  G, per eight cells: areas opposite the corners less their mean, corner by xyz, then 1/(3 vol). */
#include <math.h>
#include <string.h>
#define F float
#define NB 8
#include <immintrin.h>
#define V __m256
#define S1(x) _mm256_set1_ps(x)
#define A_(a,b) _mm256_add_ps(a,b)
#define M_(a,b) _mm256_mul_ps(a,b)
#define FA(a,b,c) _mm256_fmadd_ps(a,b,c)
static inline __attribute__((always_inline)) void tr8(V*r){ /* transpose of eight by eight */
  V a0=_mm256_unpacklo_ps(r[0],r[1]),a1=_mm256_unpackhi_ps(r[0],r[1]),a2=_mm256_unpacklo_ps(r[2],r[3]),a3=_mm256_unpackhi_ps(r[2],r[3]),a4=_mm256_unpacklo_ps(r[4],r[5]),a5=_mm256_unpackhi_ps(r[4],r[5]),a6=_mm256_unpacklo_ps(r[6],r[7]),a7=_mm256_unpackhi_ps(r[6],r[7]);
  V b0=_mm256_shuffle_ps(a0,a2,0x44),b1=_mm256_shuffle_ps(a0,a2,0xEE),b2=_mm256_shuffle_ps(a1,a3,0x44),b3=_mm256_shuffle_ps(a1,a3,0xEE),b4=_mm256_shuffle_ps(a4,a6,0x44),b5=_mm256_shuffle_ps(a4,a6,0xEE),b6=_mm256_shuffle_ps(a5,a7,0x44),b7=_mm256_shuffle_ps(a5,a7,0xEE);
  r[0]=_mm256_permute2f128_ps(b0,b4,0x20);r[1]=_mm256_permute2f128_ps(b1,b5,0x20);r[2]=_mm256_permute2f128_ps(b2,b6,0x20);r[3]=_mm256_permute2f128_ps(b3,b7,0x20);r[4]=_mm256_permute2f128_ps(b0,b4,0x31);r[5]=_mm256_permute2f128_ps(b1,b5,0x31);r[6]=_mm256_permute2f128_ps(b2,b6,0x31);r[7]=_mm256_permute2f128_ps(b3,b7,0x31);}
/* Cells past the last whole eight are padded by the caller with cells of no area at node 0 */
void visc(long nc,const int*restrict cn,const F*restrict G,const F*restrict N,F Om,F mu,F cp,F ka,F Prt,F*restrict R,F*restrict mt){
  const V q4=S1(.25f),f43=S1(4.f/3),vmu=S1(mu),lim=S1(3000*mu),k2=S1(.41f*.41f/16),vka=S1(ka),cpr=S1(cp/Prt),vOm=S1(Om);
  for(long c0=0;c0<nc;c0+=8){ const int*n=cn+4*c0; const F*g=G+13*c0; V q[4][8],d[4][3],D[4][3]; const V iv=_mm256_load_ps(g+96);
    for(int a=0;a<4;a++){for(int z=0;z<8;z++){q[a][z]=_mm256_load_ps(N+8L*n[4*z+a]);_mm_prefetch((const char*)(N+8L*n[4*z+a+96]),_MM_HINT_T0);}tr8(q[a]);for(int x=0;x<3;x++)d[a][x]=_mm256_load_ps(g+8*(3*a+x));}
    #pragma GCC unroll 4
    for(int v=0;v<4;v++)
    #pragma GCC unroll 3
    for(int x=0;x<3;x++)D[v][x]=M_(iv,FA(q[0][v],d[0][x],FA(q[1][v],d[1][x],FA(q[2][v],d[2][x],M_(q[3][v],d[3][x])))));
    #define SUM(k) A_(A_(q[0][k],q[1][k]),A_(q[2][k],q[3][k]))
    /* D is less the gradient, taken back in e and l */
    const V ux=M_(q4,SUM(0)),ur=M_(q4,SUM(1)),ut=M_(q4,SUM(2)),rho=M_(q4,SUM(4)),r=M_(q4,SUM(5)),w=SUM(6),ri=_mm256_rcp_ps(r),s=M_(ut,M_(ri,_mm256_fnmadd_ps(r,ri,S1(2))));
    const V t4=A_(D[0][1],D[1][0]),t5=A_(D[0][2],D[2][0]),t6=A_(A_(D[1][2],D[2][1]),s),w1=_mm256_sub_ps(_mm256_sub_ps(D[2][1],D[1][2]),s),w2=_mm256_sub_ps(D[0][2],D[2][0]),w3=_mm256_sub_ps(D[1][0],D[0][1]);
    const V mut=_mm256_min_ps(M_(M_(rho,k2),M_(M_(w,w),_mm256_sqrt_ps(FA(w1,w1,FA(w2,w2,M_(w3,w3)))))),lim); _mm256_store_ps(mt+c0,mut);
    const V e=_mm256_xor_ps(M_(f43,A_(vmu,mut)),S1(-0.f)),l=_mm256_xor_ps(M_(f43,FA(mut,cpr,vka)),S1(-0.f)),U=FA(vOm,r,ut);
    const V xx=M_(e,D[0][0]),rr=M_(e,D[1][1]),tt=M_(e,D[2][2]),xr=M_(e,t4),xt=M_(e,t5),rt=M_(e,t6);
    const V ex=FA(ux,xx,FA(ur,xr,FA(U,xt,M_(l,D[3][0])))),er=FA(ux,xr,FA(ur,rr,FA(U,rt,M_(l,D[3][1])))),et=FA(ux,xt,FA(ur,rt,FA(U,tt,M_(l,D[3][2]))));
    for(int a=0;a<4;a++){const V X=d[a][0],Y=d[a][1],Z=d[a][2]; V o[8]; const V z0=_mm256_setzero_ps(); o[0]=z0;o[1]=FA(xx,X,FA(xr,Y,M_(xt,Z)));o[2]=FA(xr,X,FA(rr,Y,M_(rt,Z)));o[3]=M_(r,FA(xt,X,FA(rt,Y,M_(tt,Z))));o[4]=FA(ex,X,FA(er,Y,M_(et,Z)));o[5]=o[6]=o[7]=z0; tr8(o);
      for(int z=0;z<8;z++){F*w=R+8L*n[4*z+a];_mm256_store_ps(w,A_(_mm256_load_ps(w),o[z]));}} } }
/* The state as `visc` takes it, for a perfect gas: T = u/cv + T0, and R set to nothing */
void load(long n,const F*restrict U,const F*restrict u,const F*restrict r,F Om,F icv,F T0,F*restrict N,F*restrict R){ memset(R,0,32*n);
  for(long i=0;i<n;i++){const F*c=U+8*i;F*q=N+8*i,k=1/c[0];q[0]=c[1]*k;q[1]=c[2]*k;q[2]=c[3]*k/r[i]-Om*r[i];q[3]=u[i]*icv+T0;q[4]=c[0];} }
/* The cf(Re) fit of wall_cf_fit */
static F cfit(F Re){ if(Re<127.53373025f)return 2/Re; F l=1/logf(Re); return fmaxf(-1.767e-3f+3.177e-2f*l+2.5614e-1f*l*l,0); }
/* Drag of wall faces: wn = three nodes on the wall and the one off it; A = area, height. D gets rho V cf/2 times area at the wall nodes, T the stress. */
void wall(long nw,const int*restrict wn,const F*restrict A,const F*restrict N,F Om,F Omw,F mu,F*restrict R,F*restrict D,F*restrict T,F*restrict yp){
  for(long f=0;f<nw;f++){ const int*n=wn+4*f; const F*p=N+8L*n[3]; F r=(N[8L*n[0]+5]+N[8L*n[1]+5]+N[8L*n[2]+5])/3,x=p[0],y=p[1],t=p[2]-(Omw-Om)*r,V=sqrtf(x*x+y*y+t*t+1e-9f),Re=p[4]*V*A[2*f+1]/mu,cf=cfit(Re),k=.5f*cf*p[4]*V,b=-k*A[2*f]*(4.f/3);
    T[f]=k*V;yp[f]=Re*sqrtf(.5f*cf); for(int c=0;c<3;c++){F*w=R+8L*n[c];w[1]+=b*x;w[2]+=b*y;w[3]+=b*r*t;w[4]+=b*Omw*r*t;D[n[c]]-=b;} } }
/* Strength of the viscous link on each directed edge; at = its place, twelve per cell. The stress goes as the square of the shear, so its slope is twice mu_t: slope=2 for the matrix */
void links(long nc,const int*restrict at,const F*restrict G,const F*restrict mt,F mu,F slope,long ne,F*restrict kv){ static const int E[6][2]={{0,1},{0,2},{0,3},{1,2},{1,3},{2,3}};
  memset(kv,0,4*ne);
  for(long c=0;c<nc;c++){const F*g=G+13*(c-c%NB)+c%NB; F h=-(mu+slope*mt[c])*g[12*NB]*(4.f/3);
    for(int e=0;e<6;e++){int a=3*E[e][0],b=3*E[e][1];F k=h*(g[a*NB]*g[b*NB]+g[(a+1)*NB]*g[(b+1)*NB]+g[(a+2)*NB]*g[(b+2)*NB]);kv[at[12*c+2*e]]+=k;kv[at[12*c+2*e+1]]+=k;}}
  for(long e=0;e<ne;e++)kv[e]=fmaxf(kv[e],0); }
