/* The linear equations of ember.implicit: their set-up, their matrix, and a multigrid cycle on them.
   Called by _implicit.py through ctypes. Written in the AVX2, FMA and F16C of x86-64, which avx2_on_arm.h and avx2_on_wasm.h give in the terms of 64-bit ARM and of WebAssembly.
   Every whole number that Python passes is of 64 bits: a long is not on Windows, and ARM Macs pack arguments by size.
   docs/dev/unstructured_implicit.md has the method and what was tried. */
/* The implicit step on the blocks of a Grid, whose flow stays in the blocks. Nodes on joins are merged for the linear equations alone.
   A place is a node of a block, counted through one block after another. The state st that the matrix is of and the unknown x are kept by place, the same in every
   copy of a node, so that any node off a join has its neighbours at the offsets of its block. Nodes go in chunks of up to eight, and what belongs to a node alone
   (b, Di, dt, ...) by its lane, eight times the chunk plus where it is in it.
   - Regular chunks: up to eight nodes in a row along i, off the joins. One index a column of links, for all eight, from the place of the first. Few lists of them differ, and each is kept once
   - Others: any eight nodes on joins, or on a cusp, of which no two are neighbours. An index a link
   The order of the Gauss-Seidel sweep is by chunk, and in a regular one lanes 0 2 4 6 and then 1 3 5 7.
   A link into node i has the unit normal n = (x, r, r theta) of its area, the area A, and if along the mesh a viscous strength K. For the state of the source j, with
   vn the speed through it relative to the frame and un the absolute,
     M_ij = K I + A ((l1 + vn) I + X (e u + g1 p) + Y (e p + g2 u)),  u.d = n.(d1, d2, d3/r^2) - un d0,  p.d = dP,  X = (1, Vx, Vr, r Vt, ho),  Y = (0, n, un)
     e = 1 + vn/a held to 0 to 2,  l1 = max(|vn|, ef (|vn| + a)),  g2 = max(|vn|, a) - l1,  g1 = g2/a^2.
   Columns: those to i-1 and i+1 of a regular chunk, then lower along the mesh, lower across, upper along, upper across. */
#ifndef FULL_AREAS /* defined to check what half precision costs */
#define HALFS
#endif
#if defined(__aarch64__)
#include "avx2_on_arm.h"
#elif defined(__wasm__)
#include "avx2_on_wasm.h"
#else
#include <immintrin.h>
#endif
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sched.h>
#ifdef _OPENMP
#include <omp.h>
#else /* EMBER_OPENMP=0 */
static int omp_get_max_threads(void){return 1;}
static int omp_get_num_threads(void){return 1;}
static int omp_get_thread_num(void){return 0;}
#endif
typedef int64_t i64; /* long is 32 bits on Windows */
typedef uint64_t u64;
#define F float
#define V __m256
#define I8 __m256i
#define AI static inline __attribute__((always_inline))
#define NOINL __attribute__((noinline)) static
#define S1(x) _mm256_set1_ps(x)
#define ADD(a,b) _mm256_add_ps(a,b)
#define SUB(a,b) _mm256_sub_ps(a,b)
#define MUL(a,b) _mm256_mul_ps(a,b)
#define FMA(a,b,c) _mm256_fmadd_ps(a,b,c)
typedef struct{int n;const int*st,*nb;F*M,*D,*Di;const int*g;F*x,*b,*r;const int*em;}Lev; /* A level of the coarse equations (D - M) x = b, blocks by column. g: group of each node or -1; em: coarse block of each link, -1-group inside one, INT_MIN if dropped */
typedef unsigned short H;
typedef struct{const int*sl,*nl,*su,*nu;H*Ml,*Mu;F*unit;}Half; /* blocks to lower nodes and to upper, by row, over the unit of the row and in half precision */
typedef struct{int reg,m,pl,n[4],off,kl;F unit,ur,ue,ug;int flag,up1,up2;i64 e,eu;}Ch; /* pl: first place, or for the others the first chunk of their kind; n: columns of each kind after the first two; off, kl: first index, list of cells; unit, ur, ue, ug: what its coefficients are over, see RS; e, eu: first column, and that of the upper kinds, which are apart as a pass over the links one way should read no others; flag 1: has a wall node, 2: a hidden one, 4: link to i-1 of lane 0 is lower; up1, up2: lanes whose link to i-1, i+1 is upper */
#define RS 48 /* numbers in S of a column of links: the unit normal, and al, Ae, Ag2 of `apply` of the state that the matrix is of. Whole numbers of eight bits: the normal over 1/NN, but its third over ur, al over unit, and Ae and Ag2 over ue and ug of that. The coarse blocks do not bear so few bits. A: areas over unitA in half precision, for the matrix alone */
#ifdef HALFS
typedef unsigned short SF;
typedef signed char SN;
#define NN 127.f /* most of a number with a sign, and of one without */
#define NP 255.f
#define LS(p) _mm256_cvtph_ps(_mm_load_si128((const __m128i*)(p)))
#define LN(p) _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(p))))
#define LP(p) _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(p))))
AI __m128i sixteens(V v){ const I8 k=_mm256_cvtps_epi32(v); return _mm_packs_epi32(_mm256_castsi256_si128(k),_mm256_extracti128_si256(k,1)); }
#define SS(p,v) _mm_store_si128((__m128i*)(p),_mm256_cvtps_ph(v,0))
#define SN_(p,v) {const __m128i k_=sixteens(v);_mm_storel_epi64((__m128i*)(p),_mm_packs_epi16(k_,k_));}
#define SP_(p,v) {const __m128i k_=sixteens(v);_mm_storel_epi64((__m128i*)(p),_mm_packus_epi16(k_,k_));}
#else
typedef F SF;
typedef F SN;
#define NN 1.f
#define NP 1.f
#define LS(p) _mm256_load_ps(p)
#define LN(p) _mm256_load_ps(p)
#define LP(p) _mm256_load_ps(p)
#define SS(p,v) _mm256_store_ps(p,v)
#define SN_(p,v) _mm256_store_ps(p,v);
#define SP_(p,v) _mm256_store_ps(p,v);
#endif
typedef struct{int nc;i64 N;Half*h;const Ch*c;const int*off,*kl;SN*S;const SF*A;const unsigned char*slot;const int*g,*iw,*hide,*ts,*te,*tw,*cs,*cp;const F*proj;F*st,*x,*b,*Di,*wd;const F*r,*Om;F ef,unitA;int nu,njc,nrt,ntn;const int*ul,*ls,*uf,*jc,*sec,*ro,*rp,*jo,*jp;const int*const*cc;const int*ncc;i64*prog;i64 ep;const int*jid,*jpl,*cpl,*cid;i64 nj,joff,ncpl;F*xj,*sj,*wk,*wb;}G; /* wk: of each wall node its block of the diagonal, by row, and the inverse of the part of it through the wall, or null to hold the flow along walls; wb: room for b; jpl: the nodes that join chunks read, nj of them, each once, by a place: first their own, by lane; jid: which of those each index from joff on is; cpl, cid: the ncpl places of their own, in order, and which node each is; xj, sj: change and state there, eight numbers a node. For threads. ul: the first line of each plane, ls: the first chunk of each line, uf: 1 if a plane is the first of its block; jc: the first join chunk of each colour; sec: runs of regular chunks, and ro, rp: those by turns; jo, jp: the join chunks by turns; cc, ncc: the first row of each colour of the coarse levels, and how many, 0 for one thread; prog, ep: lines done of each plane */ /* g, iw, hide, r, Om by lane; slot: which target of its lane each link adds to, or 255; ts, te, tw: the targets of each lane, blocks of the coarse matrix or -1-group on its diagonal, and the place of the wall node if apart for one, or -1; cs, cp: places of the nodes of other chunks */
int half_areas(void){return sizeof(SF)==2;}
enum{VX,VR,W_,RVT,HO,IA2,GM,SA,IRHO,IR2,P0}; /* IA2: 1/a^2; GM: dP/du at constant density, over density, gamma - 1 of a perfect gas; P0: dP/drho at constant momentum and energy. The sweeps read the first six, and rows of joins hold GM as well */ enum{D0,D1,D2,D3,D4,DP,D3R};
/* Inverse of a block, by columns */
static void inv5(const F*A,F*B){double M[5][10]={{0}};for(int m=0;m<5;m++){for(int c=0;c<5;c++)M[m][c]=A[5*c+m];M[m][5+m]=1;}
  for(int c=0;c<5;c++){int b=c;for(int m=c+1;m<5;m++)if(fabs(M[m][c])>fabs(M[b][c]))b=m;if(b!=c)for(int k=0;k<10;k++){double t=M[c][k];M[c][k]=M[b][k];M[b][k]=t;}double v=1/M[c][c];for(int k=0;k<10;k++)M[c][k]*=v;for(int m=0;m<5;m++)if(m!=c){double g=M[m][c];for(int k=0;k<10;k++)M[m][k]-=g*M[c][k];}}
  for(int m=0;m<5;m++)for(int c=0;c<5;c++)B[5*c+m]=M[m][5+c];}
AI void tr8(V*r){ V a0=_mm256_unpacklo_ps(r[0],r[1]),a1=_mm256_unpackhi_ps(r[0],r[1]),a2=_mm256_unpacklo_ps(r[2],r[3]),a3=_mm256_unpackhi_ps(r[2],r[3]),a4=_mm256_unpacklo_ps(r[4],r[5]),a5=_mm256_unpackhi_ps(r[4],r[5]),a6=_mm256_unpacklo_ps(r[6],r[7]),a7=_mm256_unpackhi_ps(r[6],r[7]);
  V b0=_mm256_shuffle_ps(a0,a2,0x44),b1=_mm256_shuffle_ps(a0,a2,0xEE),b2=_mm256_shuffle_ps(a1,a3,0x44),b3=_mm256_shuffle_ps(a1,a3,0xEE),b4=_mm256_shuffle_ps(a4,a6,0x44),b5=_mm256_shuffle_ps(a4,a6,0xEE),b6=_mm256_shuffle_ps(a5,a7,0x44),b7=_mm256_shuffle_ps(a5,a7,0xEE);
  r[0]=_mm256_permute2f128_ps(b0,b4,0x20);r[1]=_mm256_permute2f128_ps(b1,b5,0x20);r[2]=_mm256_permute2f128_ps(b2,b6,0x20);r[3]=_mm256_permute2f128_ps(b3,b7,0x20);r[4]=_mm256_permute2f128_ps(b0,b4,0x31);r[5]=_mm256_permute2f128_ps(b1,b5,0x31);r[6]=_mm256_permute2f128_ps(b2,b6,0x31);r[7]=_mm256_permute2f128_ps(b3,b7,0x31);}
AI V lanes(int bits){ const I8 b=_mm256_setr_epi32(1,2,4,8,16,32,64,128); return _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(bits),b),b)); }
AI V Abs(V a){return _mm256_andnot_ps(S1(-0.f),a);}
AI F most8(V a){ F y[8],m=0;_mm256_storeu_ps(y,a);for(int z=0;z<8;z++)m=y[z]>m?y[z]:m; return m; }
AI void Pi(const F*p,F r,F Om,F*o){F mw=Om*o[0]*r,x=o[1],y=o[2],z=o[3]/r-mw;o[1]=p[0]*x+p[1]*y+p[2]*z;o[2]=p[3]*x+p[4]*y+p[5]*z;o[3]=r*(mw+p[6]*x+p[7]*y+p[8]*z);}
AI void PiT(const F*p,F r,F Om,F*v){ F a=v[1]*p[0]+v[2]*p[3]+v[3]*r*p[6],b=v[1]*p[1]+v[2]*p[4]+v[3]*r*p[7],c=v[1]*p[2]+v[2]*p[5]+v[3]*r*p[8]; v[0]+=Om*r*(v[3]*r-c);v[1]=a;v[2]=b;v[3]=c/r; } /* row times projection */

/* ---- setting up ---- */
/* Place of each edge's other direction. at is scratch, n long */
void reverse(i64 n,const int*restrict st,const int*restrict nb,int*restrict at,int*restrict rev){
  memcpy(at,st,4*n);
  for(int i=0;i<n;i++)for(int k=st[i];k<st[i+1];k++){int j=nb[k];if(j>i){int q=at[j]++;rev[k]=q;rev[q]=k;}} }
#define MT 40 /* most targets of a node */
#define NA 6 /* most cells round an edge */
#define NL 64 /* most links of a node on a join; one off them has 26 */
typedef struct{int pl,at;F S[3];}Ln; /* pl: place of the other node, as seen from the first copy; at: where its cells are in the list of those, if it is along the mesh, or -1 */
/* Nodes, numbered as first met. u, v: pairs of places that are one. ids: node of each place; first: first place of each; cst, cpy: all its places. Returns how many */
i64 merge(i64 np,i64 npair,const int*restrict u,const int*restrict v,int*restrict ids,int*restrict first,int*restrict many,i64*restrict cst,int*restrict cpy){ i64 n=0;
  for(i64 p=0;p<np;p++)ids[p]=(int)p;
  for(i64 h=0;h<npair;h++){int a=u[h],b=v[h];while(ids[a]!=a)a=ids[a]=ids[ids[a]];while(ids[b]!=b)b=ids[b]=ids[ids[b]];if(a<b)ids[b]=a;else ids[a]=b;}
  for(i64 p=0;p<np;p++){if(ids[p]==p){ids[p]=(int)n;first[n]=(int)p;many[n++]=1;}else{ids[p]=ids[ids[p]];many[ids[p]]++;}} /* what it points to comes before it, so already has its number */
  cst[0]=0;for(i64 i=0;i<n;i++)cst[i+1]=cst[i]+many[i]; for(i64 p=0;p<np;p++)cpy[cst[ids[p]]++]=(int)p; for(i64 i=n;i>0;i--)cst[i]=cst[i-1];cst[0]=0; return n; }
/* B: sum of the two areas across each cell of a block, by direction; g: squares of them over twice the volume; nround: cells round each node */
void cells(const int*s,const F*restrict Ai,const F*restrict Aj,const F*restrict Ak,const F*restrict vol,const int*restrict ids,F*restrict B,F*restrict g,int*restrict nround){ const i64 ni=s[0],nj=s[1],nk=s[2],mi=ni-1,mj=nj-1; const F*A[3]={Ai,Aj,Ak};
  for(i64 k=0;k<nk-1;k++)for(i64 j=0;j<mj;j++)for(i64 i=0;i<mi;i++){ const i64 c=i+mi*(j+mj*k),a[3]={3*(i+ni*(j+mj*k)),3*(i+mi*(j+nj*k)),3*c},up[3]={3,3*mi,3*mi*mj};
    for(int d=0;d<3;d++){F q=0;for(int x=0;x<3;x++){F y=A[d][a[d]+up[d]+x]+A[d][a[d]+x];B[9*c+3*d+x]=y;q+=y*y;}g[3*c+d]=q/(2*vol[c]);} }
  for(i64 k=0;k<nk;k++)for(i64 j=0;j<nj;j++){int e=(1+(k>0&&k<nk-1))*(1+(j>0&&j<mj));for(i64 i=0;i<ni;i++)nround[ids[i+ni*(j+nj*k)]]+=e*(1+(i>0&&i<mi));} }
/* One face of a block, side = 2 axis + 1 at the far end: areas of walls onto their nodes, which are numbered as met from nw, and cells for the drag, by a corner and what is behind it. slip, stick: 0 where there is a wall. Returns the wall cells so far */
i64 face(const int*s,i64 side,const F*dA,const F*vol,const int*restrict ids,const F*slip,const F*stick,const F*spin,F Om,int*restrict iwn,i64*nw,double*restrict N6,i64 q,int*restrict wn,F*restrict A){
  const int ax=side/2,e=side&1,a=ax==0,b=ax==2?1:2; const i64 sn[3]={1,s[0],(i64)s[0]*s[1]},sc[3]={1,s[0]-1,(s[0]-1LL)*(s[1]-1)},sf[3]={1,s[0]-(ax!=0),(i64)(s[0]-(ax!=0))*(s[1]-(ax!=1))},p0=e?(s[ax]-1)*sn[ax]:0,in=e?-sn[ax]:sn[ax],ma=s[a]-1;
  for(i64 y=0;y<ma;y++)for(i64 z=0;z<s[b]-1;z++){ const i64 f=y+ma*z; if(slip[f]!=0&&stick[f]!=0)continue; const i64 p=p0+y*sn[a]+z*sn[b],c[4]={p,p+sn[a],p+sn[a]+sn[b],p+sn[b]}; const F*d=dA+3*(y*sf[a]+z*sf[b]+(e?(s[ax]-1)*sf[ax]:0)),w=e?1:-1;
    if(slip[f]==0)for(int h=0;h<4;h++){int i=ids[c[h]];if(iwn[i]<0)iwn[i]=(int)(*nw)++;for(int x=0;x<3;x++)N6[18LL*iwn[i]+3*side+x]+=w*d[x];}
    if(stick[f]==0){const F t=sqrtf(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]);for(int h=0;h<4;h++){wn[8*q+h]=ids[c[h]];wn[8*q+4+h]=ids[c[h]+in];}A[4*q]=t;A[4*q+1]=vol[y*sc[a]+z*sc[b]+(e?(s[ax]-2)*sc[ax]:0)]/t;A[4*q+2]=spin[f]-Om;A[4*q+3]=Om;q++;} } return q; }
/* What takes the normals of each wall node off in turn, and the wall nodes in order. Returns how many */
i64 project(i64 n,i64 on,const double*restrict N6,int*restrict iwn,int*restrict wi,F*restrict proj){ i64 q=0;
  for(i64 i=0;i<n;i++){ const int k=iwn[i]; iwn[i]=-1; if(k<0||!on)continue; double P[3][3]={{1,0,0},{0,1,0},{0,0,1}}; int any=0;
    for(int s=0;s<6;s++){ const double*m=N6+18LL*k+3*s; double z=sqrt(m[0]*m[0]+m[1]*m[1]+m[2]*m[2]),v[3]; if(!(z>0))continue; any=1; for(int x=0;x<3;x++)v[x]=(P[x][0]*m[0]+P[x][1]*m[1]+P[x][2]*m[2])/z;
      z=sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]); if(z>.3){for(int x=0;x<3;x++)v[x]/=z;for(int x=0;x<3;x++)for(int y=0;y<3;y++)P[x][y]-=v[x]*v[y];} }
    if(any){iwn[i]=(int)q;wi[q]=(int)i;for(int x=0;x<9;x++)proj[9*q+x]=(F)P[x/3][x%3];q++;} } return q; }
/* Links of every node, lower first and ascending. ids: node of each place in the blocks, one block after another; cst, cpy: places of each node; bl: block of each place. L and nb, the other node of each, have room for 26 a node off the joins and NL on them.
   twin: a place of the node across a cusp from each, or -1, whose link has area Sc, into the node: its share of the faces of the cusp, as if the two were neighbours in the mesh.
   ax: cells round each link along the mesh, NA of them, or -1; along: how many such links; most: greatest area. Returns how many links */
static i64 rowpart(i64 m0,i64 m1,const int*restrict ids,const int*restrict shp,const i64*restrict n0,const i64*restrict c0,const F*restrict B,const F*restrict r,const F*restrict ir2,const i64*restrict cst,const int*restrict cpy,const unsigned short*restrict bl,i64 ncell,const int*restrict twin,const F*restrict Sc,int*restrict st,Ln*restrict L,int*restrict nb,int*restrict ax,i64*along,F*most){
  struct{int h,dir,nw,d[3];double w[3];}tb[8][8]; i64 q=0,nx_=0; F top=*most; /* tb: from corner z of a cell to y, the place among the 27 round a node, direction if along the mesh or -1, and parts of the area */
  for(int z=0;z<8;z++)for(int y=0;y<8;y++){int h=0,k=0,dd=0;for(int d=0,m=1;d<3;d++,m*=3){int w=(z>>d&1)-(y>>d&1);h+=(1-w)*m;if(w){tb[z][y].d[k]=3*d;tb[z][y].w[k++]=.125*w;dd=d;}}tb[z][y].h=h;tb[z][y].nw=k;tb[z][y].dir=k==1?dd:-1;}
  for(i64 m=m0;m<m1;m++){ int k=0,plain=cst[m+1]-cst[m]==1&&twin[m]<0; Ln*l=L+q;
    if(plain){ const i64 at0=cpy[cst[m]]; const int b=bl[at0],*s=shp+3*b; const i64 at=at0-n0[b],sx=s[0],sy=sx*s[1],cx=sx-1,cy=cx*(s[1]-1); const int p[3]={(int)(at%sx),(int)(at/sx%s[1]),(int)(at/sy)}; const i64 ic0=c0[b]+p[0]+cx*p[1]+cy*p[2];
      __m128 S[27]; int nx[27]={0},cl[27][NA],seen=0,to[26]; for(int h=0;h<27;h++)S[h]=_mm_setzero_ps(); signed char o[26];
      for(int z=0;z<8;z++){ int ok=1; for(int d=0;d<3;d++){int c=p[d]-(z>>d&1);ok&=c>=0&&c<s[d]-1;} if(!ok)continue; const i64 ic=ic0-(z&1)-cx*(z>>1&1)-cy*(z>>2); const F*Bc=B+9*ic; __m128 e[8]; e[0]=_mm_setzero_ps(); /* parts of the area to the corner that differs from z in the directions of the bits of y */
        for(int d=0;d<3;d++){const __m128 w=_mm_mul_ps(_mm_set1_ps(z>>d&1?.125f:-.125f),_mm_loadu_ps(Bc+3*d));for(int y=0;y<1<<d;y++)e[y|1<<d]=_mm_add_ps(e[y],w);}
        for(int c=1;c<8;c++){const int h=tb[z][z^c].h;seen|=1<<h;S[h]=_mm_add_ps(S[h],e[c]);} for(int d=0;d<3;d++){const int h=tb[z][z^1<<d].h;cl[h][nx[h]++]=(int)(d*ncell+ic);} }
      for(int h=0;h<27;h++)if(seen>>h&1){int j=ids[at0+h%3-1+sx*(h/3%3-1)+sy*(h/9-1)],u=k++;while(u&&to[u-1]>j){to[u]=to[u-1];o[u]=o[u-1];u--;}to[u]=j;o[u]=h;}
      for(int a=1;a<k;a++)plain&=to[a]!=to[a-1]; /* two places round it may be one node, if a passage is that narrow */
      if(plain)for(int a=0;a<k;a++){ const int h=o[a],j=to[a]; nb[q+a]=j;l[a].pl=(int)(at0+h%3-1+sx*(h/3%3-1)+sy*(h/9-1));l[a].at=-1;if(nx[h]){l[a].at=(int)nx_;for(int x=0;x<NA;x++)ax[NA*nx_+x]=x<nx[h]?cl[h][x]:-1;nx_++;}F o4[4];_mm_storeu_ps(o4,S[h]);l[a].S[0]=o4[0];l[a].S[1]=o4[1];l[a].S[2]=o4[2]*.5f*(r[m]+r[j]); } }
    if(!plain){ int t[NL],pl[NL],cl[NL][NA]; double S[NL][3]; int nx[NL]; k=0;
      for(i64 c=cst[m];c<cst[m+1];c++){ const int b=bl[cpy[c]],*s=shp+3*b; i64 at=cpy[c]-n0[b]; int p[3]={(int)(at%s[0]),(int)(at/s[0]%s[1]),(int)(at/s[0]/s[1])};
        for(int z=0;z<8;z++){ int o[3]={z&1,z>>1&1,z>>2},cc[3],ok=1; for(int d=0;d<3;d++){cc[d]=p[d]-o[d];ok&=cc[d]>=0&&cc[d]<s[d]-1;} if(!ok)continue;
          i64 ic=c0[b]+cc[0]+(s[0]-1LL)*(cc[1]+(s[1]-1LL)*cc[2]); const F*Bc=B+9*ic;
          for(int y=0;y<8;y++){ if(y==z)continue; int e[3]={y&1,y>>1&1,y>>2}; const i64 pj=n0[b]+cc[0]+e[0]+(i64)s[0]*(cc[1]+e[1]+(i64)s[1]*(cc[2]+e[2]));int j=ids[pj]; if(j==m)continue; int h=0;while(h<k&&t[h]!=j)h++;
            if(h==k){if(k==NL)return -1;k++;t[h]=j;pl[h]=(int)pj;S[h][0]=S[h][1]=S[h][2]=0;nx[h]=0;}
            for(int a=0;a<tb[z][y].nw;a++)for(int x=0;x<3;x++)S[h][x]+=tb[z][y].w[a]*Bc[tb[z][y].d[a]+x];
            if(tb[z][y].dir>=0){if(nx[h]==NA)return -2;cl[h][nx[h]++]=(int)(tb[z][y].dir*ncell+ic);} } } }
      if(twin[m]>=0&&ids[twin[m]]!=m){ const int j=ids[twin[m]]; int h=0;while(h<k&&t[h]!=j)h++; if(h==k){if(k==NL)return -1;k++;t[h]=j;pl[h]=twin[m];S[h][0]=S[h][1]=S[h][2]=0;nx[h]=0;} for(int x=0;x<3;x++)S[h][x]+=Sc[3*m+x]; }
      for(int a=0;a<k;a++){ int u=0;for(int h=0;h<k;h++)u+=t[h]<t[a]; nb[q+u]=t[a];l[u].pl=pl[a];l[u].at=-1;if(nx[a]){l[u].at=(int)nx_;for(int x=0;x<NA;x++)ax[NA*nx_+x]=x<nx[a]?cl[a][x]:-1;nx_++;}l[u].S[0]=S[a][0];l[u].S[1]=S[a][1];l[u].S[2]=S[a][2]*.5*(r[m]+r[t[a]]); } }
    for(int a=0;a<k;a++){const F*S=l[a].S,A=S[0]*S[0]+S[1]*S[1]+S[2]*S[2]*ir2[nb[q+a]];top=A>top?A:top;}
    q+=k; st[m+1-m0]=(int)q; } *most=top; *along=nx_; return q; }
/* Parts of a list by all threads, put one after another in order. Each part is made apart from its place, which is known once those before it are counted */
#define BATCH 1024
i64 rows(i64 n,const int*ids,const int*shp,const i64*n0,const i64*c0,const F*B,const F*r,const F*ir2,const i64*cst,const int*cpy,const unsigned short*bl,i64 ncell,const int*twin,const F*Sc,int*st,Ln*L,int*nb,int*ax,i64*along,F*most){ i64 q=0,nx=0; F top=0; int bad=0; st[0]=0;
  #pragma omp parallel reduction(max:top) reduction(|:bad)
  { Ln*l=malloc(sizeof(Ln)*BATCH*NL); int*b=malloc(4LL*BATCH*NL),*x=malloc(4LL*NA*BATCH*NL),s1[BATCH+1];
    #pragma omp for ordered schedule(static,1)
    for(i64 m0=0;m0<n;m0+=BATCH){ const i64 m1=m0+BATCH<n?m0+BATCH:n; i64 a=0,q0,x0,k=rowpart(m0,m1,ids,shp,n0,c0,B,r,ir2,cst,cpy,bl,ncell,twin,Sc,s1,l,b,x,&a,&top); if(k<0){bad=1;k=a=0;}
      #pragma omp ordered
      { q0=q;q+=k;x0=nx;nx+=a; }
      if(!bad){ for(i64 h=0;h<k;h++)if(l[h].at>=0)l[h].at+=(int)x0; memcpy(L+q0,l,sizeof(Ln)*k);memcpy(nb+q0,b,4*k);memcpy(ax+NA*x0,x,4LL*NA*a);for(i64 m=m0;m<m1;m++)st[m+1]=(int)(q0+s1[m+1-m0]); } }
    free(l);free(b);free(x); } *most=sqrtf(top);*along=nx;return bad?-1:q; }
/* `collapse` of setup.c by all threads. first, member: m+1 and n of scratch */
i64 collect(i64 n,const int*restrict st,const int*restrict nb,const F*restrict w,const int*restrict g,i64 m,i64 DROP,int*restrict first,int*restrict member,int*restrict pos,int*S1,int*N1,F*W1,int*em){ i64 e=0; S1[0]=0;
  memset(first,0,4*(m+1)); for(i64 i=0;i<n;i++)if(g[i]>=0)first[g[i]+1]++; for(i64 G=0;G<m;G++)first[G+1]+=first[G]; memcpy(pos,first,4*m); for(i64 i=0;i<n;i++)if(g[i]>=0)member[pos[g[i]]++]=(int)i;
  #pragma omp parallel
  { int*at=malloc(4*m); memset(at,-1,4*m); i64 room=1<<16,base=0; int*N=malloc(4*room); F*W=malloc(4*room); /* at: place in the row in hand, over base, which rises from part to part */
    #pragma omp for schedule(static)
    for(i64 i=0;i<n;i++)if(g[i]<0)for(int k=st[i];k<st[i+1];k++)em[k]=DROP;
    #pragma omp for ordered schedule(static,1)
    for(i64 G0=0;G0<m;G0+=BATCH){ const i64 G1=G0+BATCH<m?G0+BATCH:m; i64 c=0,most=0,e00; for(i64 l=first[G0];l<first[G1];l++)most+=st[member[l]+1]-st[member[l]]; if(most>room){room=most;free(N);free(W);N=malloc(4*room);W=malloc(4*room);}
      if(base>1500000000LL){memset(at,-1,4*m);base=0;}
      for(i64 G=G0;G<G1;G++){ const i64 c0=c; for(int l=first[G];l<first[G+1];l++){int i=member[l];for(int k=st[i];k<st[i+1];k++){int H=g[nb[k]];if(H<0||H==G||at[H]>=base+c0)continue;at[H]=(int)(base+c0);i64 q=c++;while(q>c0&&N[q-1]>H){N[q]=N[q-1];q--;}N[q]=H;}}
        for(i64 q=c0;q<c;q++){at[N[q]]=(int)(base+q);W[q]=0;}
        for(int l=first[G];l<first[G+1];l++){int i=member[l];for(int k=st[i];k<st[i+1];k++){int H=g[nb[k]];if(H<0)em[k]=DROP;else if(H==G)em[k]=(int)(-1-G);else{i64 q=at[H]-base;em[k]=(int)q;W[q]+=w[k];}}} S1[G+1]=(int)c; }
      #pragma omp ordered
      { e00=e;e+=c; }
      base+=c; memcpy(N1+e00,N,4*c);memcpy(W1+e00,W,4*c); for(i64 G=G0;G<G1;G++)S1[G+1]+=(int)e00; for(i64 l=first[G0];l<first[G1];l++){int i=member[l];for(int k=st[i];k<st[i+1];k++)if(em[k]>=0)em[k]+=(int)e00;} }
    free(at);free(N);free(W); } return e; }
/* Links with neither end hidden */
void open_links(i64 n,const int*restrict st,const int*restrict nb,const int*restrict hide,int*restrict S,int*restrict N){ int q=0; S[0]=0; for(i64 i=0;i<n;i++){if(!hide[i])for(int k=st[i];k<st[i+1];k++){N[q]=nb[k];q+=!hide[nb[k]];}S[i+1]=q;} }
/* Groups from 0 without gaps, and -1 for hidden nodes. Returns how many */
i64 number(i64 n,const int*restrict hide,int*restrict g){ int*w=calloc(n,sizeof*w); int m=0; for(i64 i=0;i<n;i++)if(!hide||!hide[i])w[g[i]]=1; for(i64 i=0;i<n;i++)w[i]=w[i]?m++:-1; for(i64 i=0;i<n;i++)g[i]=hide&&hide[i]?-1:w[g[i]]; free(w); return m; }
/* Place in the row of its group of the way back of each link: 254 if in one group, 255 if one end is in none. em: the entry of the coarse matrix of each; st, nb, rev: rows of that, and the way back of its entries. Returns the longest way along a row */
int wayback(i64 nl,const int*restrict em,i64 ne,const int*restrict st,const int*restrict nb,const int*restrict rev,unsigned char*restrict slot){ unsigned char*w=malloc(ne+1); int most=0; for(i64 e=0;e<ne;e++){int y=rev[e]-st[nb[e]];most=y>most?y:most;w[e]=y;} for(i64 k=0;k<nl;k++)slot[k]=em[k]>=0?w[em[k]]:em[k]==-2147483647-1?255:254; free(w); return most; }
/* Rows cut into lower and upper */
void split(i64 n,const int*restrict st,const int*restrict nb,int*restrict sl,int*restrict nl,int*restrict su,int*restrict nu){ int a=0,b=0; sl[0]=su[0]=0; for(i64 i=0;i<n;i++){for(int k=st[i];k<st[i+1];k++)if(nb[k]<i)nl[a++]=nb[k];else nu[b++]=nb[k];sl[i+1]=a;su[i+1]=b;} }
/* Chunks of up to eight nodes in a row along i off the joins. off: 1 for nodes on them. sn: node of each lane, or -1. Returns how many */
i64 lines(i64 nb,const int*restrict shp,const int*restrict ids,const unsigned char*restrict off,int*restrict sn,int*restrict ls){ i64 c=-1,p=0,h=0; for(i64 b=0;b<nb;b++)for(i64 l=0;l<(i64)shp[3*b+1]*shp[3*b+2];l++){int at=0;ls[h++]=(int)(c+1); /* ls: the first chunk of each line */for(int i=0;i<shp[3*b];i++,p++){if(off[ids[p]]){at=0;continue;}if(at%8==0){c++;for(int z=0;z<8;z++)sn[8*c+z]=-1;}sn[8*c+at++%8]=ids[p];}} ls[h]=(int)(c+1); return c+1; }
/* Colours, of which no two neighbours have the same: each node the first that is free, in order. on: which nodes to do, or none for all; the others get -1. Returns how many */
int colour(i64 n,const int*restrict st,const int*restrict nb,const unsigned char*on,int*restrict c){ int most=0; for(i64 i=0;i<n;i++)c[i]=-1;
  for(i64 i=0;i<n;i++){ if(on&&!on[i])continue; u64 seen[2]={0,0}; for(int k=st[i];k<st[i+1];k++){int h=c[nb[k]];if(h>=0)seen[h>>6]|=1ULL<<(h&63);} int h=~seen[0]?__builtin_ctzll(~seen[0]):64+__builtin_ctzll(~seen[1]); if(h>126)return -1; c[i]=h; most=h>=most?h+1:most; } return most; }
/* Chunks of the nodes on joins, eight of one colour to each, so that all the chunks of a colour can go at once. jc: the first chunk of each colour. Returns how many */
i64 apart(i64 n,i64 nc,const int*restrict c,int*restrict sn,int*restrict jc){ i64 q=0; for(int h=0;h<nc;h++){int m=8;jc[h]=(int)q;for(i64 i=0;i<n;i++)if(c[i]==h){if(m==8){m=0;for(int z=0;z<8;z++)sn[8*q+z]=-1;q++;}sn[8*(q-1)+m++]=(int)i;}} jc[nc]=(int)q; return q; }
/* Rows of a coarse level in another order: P, the new number of each, Q the old. pm: where each entry goes */
void relabel(i64 m,const int*restrict S,const int*restrict N,const int*restrict P,const int*restrict Q,int*restrict S2,int*restrict N2,int*restrict pm){ int e=0; S2[0]=0; int from[512];
  for(i64 I=0;I<m;I++){ const int o=Q[I],e0=e; for(int k=S[o];k<S[o+1];k++){int J=P[N[k]],q=e++;while(q>e0&&N2[q-1]>J){N2[q]=N2[q-1];from[q-e0]=from[q-e0-1];q--;}N2[q]=J;from[q-e0]=k;} for(int q=e0;q<e;q++)pm[from[q-e0]]=q; S2[I+1]=e; } }
/* The entries a finer level goes to, by those new numbers; pf: where its own went, or none */
void remap(i64 ne,const int*restrict em,const int*restrict pf,const int*restrict pm,const int*restrict P,int*restrict out){
  #pragma omp parallel for schedule(static)
  for(i64 k=0;k<ne;k++){const int v=em[k];out[pf?pf[k]:k]=v>=0?pm[v]:v>-2000000000?-1-P[-1-v]:v;} }
/* Regular chunks cut evenly into ns runs, up to 256, in an order by turns, in none of which two runs have a group in common. sec: the first chunk of each run; ro: the runs in order; rp: the first of each turn. Returns how many turns, or -1 */
int runs(i64 nreg,i64 ns,i64 ng,const int*restrict gi,int*restrict sec,int*restrict ro,int*restrict rp){ if(ns>256)return -1; typedef u64 U; U*w=calloc(4*ng,8),no[256][4]={{0}}; int t[256],n=0;
  for(int h=0;h<=ns;h++)sec[h]=(int)(nreg*h/ns); for(int h=0;h<ns;h++)for(i64 z=8LL*sec[h];z<8LL*sec[h+1];z++)if(gi[z]>=0)w[4LL*gi[z]+(h>>6)]|=1ULL<<(h&63);
  for(i64 I=0;I<ng;I++)for(int y=0;y<4;y++)for(U v=w[4*I+y];v;v&=v-1)for(int x=0;x<4;x++)no[64*y+__builtin_ctzll(v)][x]|=w[4*I+x]; free(w);
  for(int h=0;h<ns;h++){U seen=0;for(int k=0;k<h;k++)if(no[h][k>>6]>>(k&63)&1)seen|=1ULL<<t[k];if(!~seen)return -1;t[h]=__builtin_ctzll(~seen);n=t[h]>=n?t[h]+1:n;}
  int q=0;for(int k=0;k<n;k++){rp[k]=q;for(int h=0;h<ns;h++)if(t[h]==k)ro[q++]=h;} rp[n]=q; return n; }
/* An order of the chunks on joins, by turns, in none of which two chunks have a group in common. gi from the first of them. jp: the first of each turn. Returns how many turns */
int turns(i64 nj,i64 ng,const int*restrict gi,int*restrict jo,int*restrict jp){ u64*w=calloc(2*ng,8); int*t=malloc(4*nj+4),n=0; for(i64 q=0;q<nj;q++){u64 a[2]={0,0};for(int z=0;z<8;z++){int I=gi[8*q+z];if(I>=0){a[0]|=w[2LL*I];a[1]|=w[2LL*I+1];}}
    int h=~a[0]?__builtin_ctzll(~a[0]):~a[1]?64+__builtin_ctzll(~a[1]):-1; if(h<0){free(w);free(t);return -1;} t[q]=h;n=h>=n?h+1:n;for(int z=0;z<8;z++){int I=gi[8*q+z];if(I>=0)w[2LL*I+(h>>6)]|=1ULL<<(h&63);}}
  int q=0;for(int h=0;h<n;h++){jp[h]=q;for(i64 i=0;i<nj;i++)if(t[i]==h)jo[q++]=(int)i;} jp[n]=q; free(w);free(t); return n; }
/* All places of the nodes of some lanes, and where those of each start */
void copies(i64 nl,const int*restrict sn,const i64*restrict cst,const int*restrict cpy,int*restrict cs,int*restrict cp){ int q=0; cs[0]=0; for(i64 z=0;z<nl;z++){if(sn[z]>=0)for(i64 c=cst[sn[z]];c<cst[sn[z]+1];c++)cp[q++]=cpy[c];cs[z+1]=q;} }
/* Stretches of a block with places and lanes both in a row: place, lane and length of each, and -1 at the end. Returns how many */
i64 stretches(i64 np,i64 ni,const int*restrict ids,const int*restrict lane,int*restrict seg){ i64 q=-1; int was=-9; for(i64 p=0;p<np;p++){int I=lane[ids[p]];if(I!=was+1||p%ni==0){q++;seg[3*q]=(int)p;seg[3*q+1]=I;seg[3*q+2]=0;}seg[3*q+2]++;was=I;} q++;seg[3*q]=-1;seg[3*q+1]=seg[3*q+2]=0; return q; }
/* Columns of the chunks, whose nodes are sn. First without S, which finds the column of each link, col, and counts: out = columns, indices, lists of cells, lower columns. home: a place of each node; slot0: place in the row of its group of the way back of each link; zero: a place in the strengths of cells that is always 0; areas are over unit */
NOINL void packpart(i64 qa,i64 qb,i64 nreg,const int*restrict sn,const int*restrict rank,const int*restrict home,const int*restrict st,const int*restrict nb,const Ln*restrict L,const int*restrict ax,const unsigned char*restrict slot0,int zero,const int*restrict iwn,const int*restrict hide,const F*restrict ir2,F unit,unsigned char*restrict col,Ch*restrict c,SN*restrict S,SF*restrict SA_,int*restrict off,int*restrict kl,unsigned char*restrict slot){ F buf[4*NL*32] __attribute__((aligned(32)));
  for(i64 q=qa;q<qb;q++){ const int*nd=sn+8*q,reg=q<nreg,f=reg?2:0; int*ct=c[q].n;
    if(!S){ int m=0,of[4][NL],fl=0,up[2]={0,0}; ct[0]=ct[1]=ct[2]=ct[3]=0; while(m<8&&nd[m]>=0)m++;
      for(int z=0;z<m;z++){int k[4]={0},i=nd[z];fl|=(iwn[i]>=0)|(hide[i]>0)<<1; for(int h=st[i];h<st[i+1];h++){const Ln*l=L+h;int low=rank[nb[h]]<rank[i],o=l->pl-home[i],w=2*!low+(l->at<0),p;
          if(reg&&(o==1||o==-1)){p=o==1;if(low){if(!z&&!p)fl|=4;else if(p==0?z==0:z==m-1)abort();}else up[p]|=1<<z;col[h]=p;continue;}
          if(reg){p=k[w];if(p>=ct[w]||of[w][p]!=o){p=0;while(p<ct[w]&&of[w][p]!=o)p++;if(p==ct[w]){if(p==60)abort();of[w][ct[w]++]=o;}}k[w]=p+1;}else{p=k[w]++;if(k[w]>ct[w])ct[w]=k[w];} if(p>=60)abort(); col[h]=2+w+4*p;}}
      c[q].reg=reg;c[q].m=m;c[q].flag=fl;c[q].up1=up[0];c[q].up2=up[1]; continue; }
    const int m=c[q].m,s0[4]={f,f+ct[0],f+ct[0]+ct[1],f+ct[0]+ct[1]+ct[2]},nl=s0[3]+ct[3],nlo=s0[2],na=f+ct[0]+ct[2],lk=reg?2*NA:8*NA; /* regular: the cells of lane 0, were it to have them, and which lanes do */
    { const i64 e=c[q].e,eu=c[q].eu,no=c[q].off,nk=c[q].kl; c[q].pl=reg?home[nd[0]]:(int)nreg; memset(buf,0,128LL*nl);memset(slot+8*e,255,8LL*nlo);memset(slot+8*eu,255,8LL*(nl-nlo));int*of2=off+no,*kq=kl+nk;
      if(reg){of2[0]=-1;of2[1]=1;}else{for(int z=0;z<8;z++)of2[z]=home[nd[z<m?z:0]];of2+=8;for(int k=0;k<nl;k++)for(int z=0;z<8;z++)of2[8*k+z]=home[nd[z<m?z:0]];}
      for(int k=0;k<na*lk;k+=NA)for(int y=0;y<NA;y++)kq[k+y]=reg&&k%lk?0:zero;
      for(int z=0;z<m;z++){int i=nd[z];for(int h=st[i];h<st[i+1];h++){const Ln*l=L+h;const int v=col[h],w=v<2?0:(v-2)%4,p=(v-2)/4,k=v<2?v:s0[w]+p,ka=v<2?v:w==0?k:f+ct[0]+p; F*o=buf+32*k+z;
          o[0]=l->S[0];o[8]=l->S[1];o[16]=l->S[2];o[24]=ir2[nb[h]];slot[8*(k<nlo?e+k:eu+k-nlo)+z]=slot0[h]; if(!reg)of2[8*k+z]=l->pl;else if(v>=2)of2[k]=l->pl-z-c[q].pl;
          if(l->at>=0){const int*cl=ax+(i64)NA*l->at;int*x=kq+ka*lk;if(reg){for(int y=0;y<NA;y++)if(cl[y]>=0){int g=0;while(g<NA&&x[NA+g]&&x[g]!=cl[y]-z)g++;if(g==NA)abort();x[g]=cl[y]-z;x[NA+g]|=1<<z;}}else for(int y=0;y<NA;y++)if(cl[y]>=0)x[8*y+z]=cl[y];}}}
      V aR=S1(1e-30f); for(int k=0;k<nl;k++){F*o=buf+32*k;const V a=_mm256_load_ps(o),b=_mm256_load_ps(o+8),d=_mm256_load_ps(o+16),ir=_mm256_load_ps(o+24),A=ADD(_mm256_sqrt_ps(FMA(a,a,FMA(b,b,MUL(MUL(d,d),ir)))),S1(1e-30f)),iA=_mm256_div_ps(S1(1),A),nR=MUL(d,iA);
        _mm256_store_ps(o,MUL(a,iA));_mm256_store_ps(o+8,MUL(b,iA));_mm256_store_ps(o+16,nR);aR=_mm256_max_ps(aR,Abs(nR));SS(SA_+8*(k<nlo?e+k:eu+k-nlo),_mm256_and_ps(_mm256_cmp_ps(ir,_mm256_setzero_ps(),_CMP_GT_OQ),_mm256_div_ps(A,S1(unit))));}
      const F ur=c[q].ur=most8(aR)/NN; for(int k=0;k<nl;k++){const F*o=buf+32*k;SN*t=S+RS*(k<nlo?e+k:eu+k-nlo);SN_(t,MUL(_mm256_load_ps(o),S1(NN))) SN_(t+8,MUL(_mm256_load_ps(o+8),S1(NN))) SN_(t+16,MUL(_mm256_load_ps(o+16),S1(1/ur)))} }
  } }
/* First with no S, to count: out is then the columns, indices, cells and lower columns in all */
void pack(i64 nc,i64 nreg,const int*sn,const int*rank,const int*home,const int*st,const int*nb,const Ln*L,const int*ax,const unsigned char*slot0,i64 zero,const int*iwn,const int*hide,const F*ir2,F unit,unsigned char*col,Ch*c,i64*out,SN*S,SF*A,int*off,int*kl,unsigned char*slot){
  #pragma omp parallel for schedule(static)
  for(i64 q=0;q<nc;q+=64)packpart(q,q+64<nc?q+64:nc,nreg,sn,rank,home,st,nb,L,ax,slot0,zero,iwn,hide,ir2,unit,col,c,S,A,off,kl,slot);
  if(S)return; i64 e=0,eu=0,no=0,nk=0;
  for(i64 q=0;q<nc;q++){ const int*n=c[q].n,reg=q<nreg,f=reg?2:0,nlo=f+n[0]+n[1],nu=n[2]+n[3],na=f+n[0]+n[2]; c[q].e=e;c[q].eu=eu;c[q].off=(int)no;c[q].kl=(int)nk;e+=nlo;eu+=nu;no+=reg?nlo+nu:8*(nlo+nu)+8;nk+=(i64)na*(reg?2*NA:8*NA);}
  for(i64 q=0;q<nc;q++)c[q].eu+=e; out[0]=e+eu;out[1]=no;out[2]=nk;out[3]=e; }
/* Keep each list of indices of the regular chunks once. no: indices in all. Returns how many are left, those of the join chunks last */
i64 share(i64 nc,i64 nreg,Ch*c,int*off,i64 no){ i64 cap=64,m=0; while(cap<2*nreg)cap*=2; int*tab=malloc(4*cap); memset(tab,-1,4*cap); const i64 j0=nreg<nc?c[nreg].off:no;
  #define LEN(c) (2+(c).n[0]+(c).n[1]+(c).n[2]+(c).n[3])
  for(i64 q=0;q<nreg;q++){ const int n=LEN(c[q]),*o=off+c[q].off; unsigned h=2166136261u; for(int k=0;k<n;k++)h=(h^(unsigned)o[k])*16777619u; h^=h>>15; i64 s=h&(cap-1); int p;
    while((p=tab[s])>=0&&(LEN(c[p])!=n||memcmp(off+c[p].off,o,4*n)))s=(s+1)&(cap-1);
    if(p>=0)c[q].off=c[p].off;else{tab[s]=(int)q;memmove(off+m,o,4*n);c[q].off=(int)m;m+=n;} } /* m is never past the list looked at */
  memmove(off+m,off+j0,4*(no-j0)); for(i64 q=nreg;q<nc;q++)c[q].off+=(int)(m-j0); free(tab); return m+no-j0; }

/* What each link adds to of the coarse matrix, in place of its slot. gp: group and wp: wall node by place; gst: rows of the groups. te and tw have room for MT a lane. Returns how many */
static i64 targetpart(i64 qa,i64 qb,const Ch*restrict c,const int*restrict off,unsigned char*restrict slot,const int*restrict gp,const int*restrict wp,const int*restrict gst,int*restrict ts,int*restrict te,int*restrict tw){ i64 n=0; c+=qa;
  for(i64 q=qa;q<qb;q++,c++){ const int f=c->reg?2:0,nk=f+c->n[0]+c->n[1]+c->n[2]+c->n[3],*o=off+c->off+(c->reg?0:8); const i64 nlo=f+c->n[0]+c->n[1]; for(int z=0;z<8;z++){int*to=te+n,*w=tw+n,nt=0;ts[8*(q-qa)+z]=(int)n;for(int k=0;k<nk;k++){unsigned char*sl=slot+8*(k<nlo?c->e+k:c->eu+k-nlo);int y=sl[z];if(y==255)continue;int i=c->reg?c->pl+o[k]+z:o[8*k+z],I=gp[i],v=wp[i]>=0?i:-1,em=y==254?-1-I:gst[I]+y,h=0;while(h<nt&&(to[h]!=em||w[h]!=v))h++;if(h==nt){if(h==MT)abort();nt++;to[h]=em;w[h]=v;}sl[z]=h;}
      n+=nt;} } return n; }
i64 targets(i64 nc,const Ch*c,const int*off,unsigned char*slot,const int*gp,const int*wp,const int*gst,int*ts,int*te,int*tw){ i64 n=0;
  #pragma omp parallel
  { enum{B=256}; int*e=malloc(4LL*8*B*MT),*w=malloc(4LL*8*B*MT),t[8*B];
    #pragma omp for ordered schedule(static,1)
    for(i64 q=0;q<nc;q+=B){ const i64 qb=q+B<nc?q+B:nc,k=targetpart(q,qb,c,off,slot,gp,wp,gst,t,e,w); i64 n0;
      #pragma omp ordered
      { n0=n;n+=k; }
      memcpy(te+n0,e,4*k);memcpy(tw+n0,w,4*k);for(i64 z=8*q;z<8*qb;z++)ts[z]=(int)(n0+t[z-8*q]); }
    free(e);free(w); } ts[8*nc]=(int)n; return n; }

/* ---- between blocks and nodes: seg holds place in the block, node, and length, of stretches in both ---- */
#define P3(a,i,j,k) (a)[(i)+(i64)ni*((j)+(i64)nj*(k))]
/* Residual of the cells of a block and wt times the change by the filter, onto the nodes. With dt, each cell counts by its own time step, and wr is over that of the node */
/* What `Grid.smooth` adds to the flow, by itself. a: half the second-order factor, b: a sixth of the fourth-order one, along a line. Rows at an end look inwards by s */
/* Rows go eight nodes at a time, the last eight again over some of those before. A row of fewer goes by a mask, k */
#define EIGHTS(i,n) for(int i=0,more_=1;more_&&((i+8<=(n))||((i=(n)<8?0:(n)-8),1));more_=i+8<(n),i+=8)
AI V some8(const F*p,I8 k,const int few){ return few?_mm256_maskload_ps(p,k):_mm256_loadu_ps(p); }
/* Sensor of n nodes: the greater of those of pressure and temperature, from three nodes s apart of which the first is at P and T. By one division for both. o has room for seven more */
AI void sense(int n,const F*restrict P,const F*restrict T,i64 s,V w,V s2max,F*restrict o){ const int few=n<8; const I8 k=_mm256_castps_si256(lanes((1<<(few?n:8))-1));
  EIGHTS(i,n){ V d[2],e[2]; for(int h=0;h<2;h++){const F*q=(h?T:P)+i;const V m=some8(q+s,k,few),t=ADD(some8(q,k,few),some8(q+2*s,k,few)),u=ADD(m,m);d[h]=Abs(SUB(t,u));e[h]=ADD(t,u);}
    _mm256_storeu_ps(o+i,_mm256_min_ps(_mm256_div_ps(MUL(w,_mm256_max_ps(MUL(d[0],e[1]),MUL(d[1],e[0]))),MUL(e[0],e[1])),s2max)); } }
/* What the filter adds along a line is a D(i) - b (D(i-1) - 2 D(i) + D(i+1)), D the second difference, and there is none past an end: -(2 a + b) D(1) at a node on one, and (a + 2 b) D(1) - b D(2) at the next.
   So with factors A and B by where a row is: AT, on an end that the nodes s apart lead away from; BY, next to one; IN, with A = a + 4 b and B = b. C: the sum of what the node itself is times, over directions */
enum{AT,BY,IN};
AI void factors(int n,const F*restrict v,F sf4,F*restrict A,F*restrict B,F*restrict C,const int at){ for(int i=0;i<n;i+=8){ const V x=_mm256_loadu_ps(v+i),a=MUL(S1(.5f),x),b=MUL(_mm256_max_ps(SUB(S1(sf4),x),_mm256_setzero_ps()),S1(1/6.f)),m=at==AT?SUB(_mm256_setzero_ps(),ADD(x,b)):at==BY?FMA(S1(2),b,a):FMA(S1(4),b,a),c=at==AT?m:at==BY?SUB(MUL(S1(-2),m),b):MUL(S1(2),SUB(b,m));
    _mm256_storeu_ps(A+i,m);_mm256_storeu_ps(B+i,b);_mm256_storeu_ps(C+i,ADD(_mm256_loadu_ps(C+i),c)); } }
/* All five variables of a row, nn apart in the flow q and no in o. A and B: by direction, w apart. Two nodes at each end of the row are to have none along it, but are read two past there. qx: q, or a copy of its row that has nodes there */
AI void inside(int n,const F*restrict q,const F*restrict qx,i64 nx,i64 nn,i64 no,i64 sj,i64 sk,const F*restrict A,const F*restrict B,const F*restrict C,i64 w,F*restrict o,const int J,const int K){ const int few=n<8; const I8 k=_mm256_castps_si256(lanes((1<<(few?n:8))-1));
  #define GET(s) some8(p+(s),k,few)
  #define TURN(at,s,A,B) if(at==AT){t=FMA(A,_mm256_fnmadd_ps(S1(2),GET(s),GET(2*(s))),t);}else if(at==BY){const V u=GET(s);t=FMA(A,ADD(GET(-(s)),u),t);t=_mm256_fnmadd_ps(B,_mm256_fnmadd_ps(S1(2),u,GET(2*(s))),t);}else{t=FMA(A,ADD(GET(-(s)),GET(s)),t);t=_mm256_fnmadd_ps(B,ADD(GET(-2*(s)),GET(2*(s))),t);}
  EIGHTS(i,n){ const V a0=_mm256_loadu_ps(A+i),b0=_mm256_loadu_ps(B+i),a1=_mm256_loadu_ps(A+w+i),b1=_mm256_loadu_ps(B+w+i),a2=_mm256_loadu_ps(A+2*w+i),b2=_mm256_loadu_ps(B+2*w+i),c0=_mm256_loadu_ps(C+i);
    #pragma GCC unroll 5
    for(int c=0;c<5;c++){ const F*p=q+c*nn+i,*r=qx+c*nx+i; V t=MUL(c0,GET(0)); t=FMA(a0,ADD(some8(r-1,k,few),some8(r+1,k,few)),t);t=_mm256_fnmadd_ps(b0,ADD(some8(r-2,k,few),some8(r+2,k,few)),t);
      TURN(J,sj,a1,b1) TURN(K,sk,a2,b2) if(few)_mm256_maskstore_ps(o+c*no+i,k,t);else _mm256_storeu_ps(o+c*no+i,t); } } }
/* Onto o, of the one plane */
NOINL void fplane(int ni,int nj,int nk,int k,const F*restrict U,const F*restrict P,const F*restrict T,F sf4,F sf2,F s2max,F*restrict o){ const i64 nn=(i64)ni*nj*nk,sj=ni,sk=(i64)ni*nj,w=ni+16; F v[ni+16],A[3][ni+16],B[3][ni+16],C[ni+16],e_[5][ni+16]; const V vw=S1(sf2),vm=S1(s2max);
  #define END(at,n) ((at)<(n)-1-(at)?(at):(n)-1-(at))
  #define KIND(e) ((e)<2?(e):IN)
  const i64 tk=k>nk-3?-sk:sk; const int K=KIND(END(k,nk));
  for(int j=0;j<nj;j++){ const i64 at=ni*(j+(i64)nj*k),tj=j>nj-3?-sj:sj; const int J=KIND(END(j,nj)); F ea[4],eb[4]; memset(C,0,sizeof C);
    sense(ni-2,P+at,T+at,1,vw,vm,v+1);v[0]=v[1];v[ni-1]=v[ni-2]; for(int e=0;e<4;e++){const int i=e<2?e:ni-4+e;const F b=fmaxf(sf4-v[i],0)*(1/6.f);ea[e]=e==0||e==3?-(v[i]+b):.5f*v[i]+2*b;eb[e]=b;}
    factors(ni,v,sf4,A[0],B[0],C,IN); for(int e=0;e<2;e++)A[0][e]=B[0][e]=C[e]=A[0][ni-1-e]=B[0][ni-1-e]=C[ni-1-e]=0;
    #define ALONG(d,at_,t) { const i64 g=at+((at_)==AT?0:-(t)),h=(t)<0?g+2*(t):g; sense(ni,P+h,T+h,(t)<0?-(t):(t),vw,vm,v); if((at_)==AT)factors(ni,v,sf4,A[d],B[d],C,AT);else if((at_)==BY)factors(ni,v,sf4,A[d],B[d],C,BY);else factors(ni,v,sf4,A[d],B[d],C,IN); }
    ALONG(1,J,tj) ALONG(2,K,tk)
    const F*q=U+at,*qx=q; i64 nx=nn; F*y=o+ni*j; if((!j&&!k)||(j==nj-1&&k==nk-1)){qx=e_[0]+2;nx=w;for(int c=0;c<5;c++){memset(e_[c],0,sizeof e_[c]);memcpy(e_[c]+2,q+c*nn,4*ni);}} /* where past its ends is outside the block */
    #define CASE(a,b) case 3*a+b:inside(ni,q,qx,nx,nn,sk,tj,tk,A[0],B[0],C,w,y,a,b);break;
    switch(3*J+K){CASE(0,0)CASE(0,1)CASE(0,2)CASE(1,0)CASE(1,1)CASE(1,2)CASE(2,0)CASE(2,1)CASE(2,2)}
    for(int c=0;c<5;c++){ const F*p=q+c*nn,*r=p+ni-1; F*z=y+c*sk; const F d1=p[0]-2*p[1]+p[2],d2=p[1]-2*p[2]+p[3],f1=r[0]-2*r[-1]+r[-2],f2=r[-1]-2*r[-2]+r[-3]; z[0]+=ea[0]*d1;z[1]+=ea[1]*d1-eb[1]*d2;z[ni-2]+=ea[2]*f1-eb[2]*f2;z[ni-1]+=ea[3]*f1; } } }
/* sm: that of the filter, on this plane. sp: the first stretch of each plane. Nodes on joins, whose lanes start at nreg8, go to z by place, to be summed by `gather` */
NOINL void rplane(int ni,int nj,int nk,int k,const F*restrict R,const F*restrict sm,const F*restrict wt,const int*restrict seg,i64 N,i64 nreg8,F*restrict b,F*restrict z,i64 Nz){ const int mi=ni-1,mj=nj-1,few=mi<8; const i64 ncl=(i64)mi*mj*(nk-1),sk=(i64)ni*nj; F t[5][ni+24]; const I8 kc=_mm256_castps_si256(lanes((1<<(few?mi:8))-1));
  for(int j=0;j<nj;j++){ i64 to[4]; int nq=0; for(int kk=k-1;kk<=k;kk++)for(int jj=j-1;jj<=j;jj++)if(kk>=0&&kk<nk-1&&jj>=0&&jj<mj)to[nq++]=mi*(jj+(i64)mj*kk);
    for(int c=0;c<5;c++){ const F*q=R+c*ncl; EIGHTS(i,mi){V v=some8(q+to[0]+i,kc,few);for(int h=1;h<nq;h++)v=ADD(v,some8(q+to[h]+i,kc,few));_mm256_storeu_ps(t[c]+1+i,v);} t[c][0]=t[c][mi+1]=0; } /* the cells round a line of nodes, with none past its ends: a node has those at i and i+1 */
    const i64 at=ni*(j+(i64)nj*k),end=at+ni; const F*x=sm+ni*(i64)j;
    for(;seg[0]>=0&&seg[0]<end;seg+=3){ const i64 o=seg[0]-at,l=seg[1]; const int n=seg[2]; const F*w=wt+l;
      if(l<nreg8)for(int i=0;i<n;i+=8){ const V m=lanes(n-i<8?(1<<(n-i))-1:255),wq=_mm256_load_ps(w+i); for(int c=0;c<5;c++){const F*y=t[c]+o+i;_mm256_store_ps(b+c*N+l+i,_mm256_and_ps(m,FMA(wq,_mm256_loadu_ps(x+c*sk+o+i),ADD(_mm256_loadu_ps(y),_mm256_loadu_ps(y+1)))));} } /* these start a chunk, and so are whole ones but for the lanes left over, which are 0 */
      else for(int c=0;c<5;c++)for(int i=0;i<n;i++)z[c*Nz+seg[0]+i]=t[c][o+i]+t[c][o+i+1]+w[i]*x[c*sk+o+i]; } } }
typedef struct{int ni,nj,nk;i64 n0;F*U;const F*P,*T,*R;const int*seg,*sp;}Bl; /* a block: its size, first place, flow, pressure and temperature, residual, and stretches */
/* The planes of all blocks, dealt out as threads come free. z has room by place, for nodes on joins. pl: block and plane of each, the largest first; tmp: room for five numbers a node of the largest, step numbers for each thread */
int threads(void){ return omp_get_max_threads(); }
/* How many are not above zero, or not a number. By their bits, as -Ofast takes it that there are none */
AI int invalid(int n,const F*restrict P){ int m=0; for(int i=0;i<n;i++){unsigned v;memcpy(&v,P+i,4);m+=v-1u>=0x7f800000u;} return m; }
/* Returns the number of nodes without a valid pressure, which one without a valid density has not either */
i64 rhs(const Bl*B,const int*pl,i64 npl,F*tmp,i64 step,F sf4,F sf2,F s2max,const F*wt,i64 N,i64 nreg8,F*b,F*z,i64 Nz){ i64 bad=0;
  #pragma omp parallel reduction(+:bad)
  { F*t=tmp+step*omp_get_thread_num();
    #pragma omp for schedule(dynamic,1)
    for(i64 i=0;i<npl;i++){const Bl*q=B+pl[2*i];const int k=pl[2*i+1],nn=q->ni*q->nj;bad+=invalid(nn,q->P+(i64)nn*k);fplane(q->ni,q->nj,q->nk,k,q->U,q->P,q->T,sf4,sf2,s2max,t);rplane(q->ni,q->nj,q->nk,k,q->R,t,wt,q->seg+3*q->sp[k],N,nreg8,b,z+q->n0,Nz);} } return bad; }
void gather(const G*L,const F*z){ const i64 N=L->N,nb=8LL*L->nc,at=8LL*L->jc[0];
  #pragma omp parallel for schedule(static)
  for(i64 l=0;l<nb-at;l++)for(int c=0;c<5;c++){F v=0;for(int h=L->cs[l];h<L->cs[l+1];h++)v+=z[c*N+L->cp[h]];L->b[c*nb+at+l]=v;} }
NOINL void aplane(i64 nn,const F*restrict x,const int*restrict seg,int n,i64 N,F*restrict U){ for(;n>0;n--,seg+=3)if(seg[2]<4)for(int c=0;c<5;c++){F*u=U+c*nn+seg[0];const F*y=x+c*N+seg[1];for(int i=0;i<seg[2];i++)u[i]+=y[i];}
  else for(int i=0;i<seg[2];i+=8){ const int few=seg[2]-i<8; const I8 k=_mm256_castps_si256(lanes(few?(1<<(seg[2]-i))-1:255)); for(int c=0;c<5;c++){F*u=U+c*nn+seg[0]+i;const V v=ADD(some8(u,k,few),some8(x+c*N+seg[1]+i,k,few));if(few)_mm256_maskstore_ps(u,k,v);else _mm256_storeu_ps(u,v);} } }
void add(const Bl*B,const int*pl,i64 npl,const F*x,i64 N){
  #pragma omp parallel for schedule(dynamic,1)
  for(i64 i=0;i<npl;i++){const Bl*q=B+pl[2*i];const int k=pl[2*i+1];aplane((i64)q->ni*q->nj*q->nk,x,q->seg+3*q->sp[k],q->sp[k+1]-q->sp[k],N,q->U);} }
/* Selective frequency damping by step, not by time: the flow drawn to its running mean M, which follows it over 1/iw steps. n: numbers in a block */
void sfd(i64 n,F gain,F iw,F*restrict U,F*restrict M){
  #pragma omp parallel for simd schedule(static)
  for(i64 i=0;i<n;i++){const F d=U[i]-M[i];U[i]-=gain*d;M[i]+=iw*d;} }
/* What the matrix takes from the flow, by place. st starts at the first of the block. uP, ur: du/dP at constant density and du/drho at constant pressure, for any gas */
NOINL void statepart(i64 i0,i64 i1,i64 nn,const F*restrict U,const F*restrict P,const F*restrict u,const F*restrict a,const F*restrict r,const F*restrict uP,const F*restrict ur,i64 N,F*restrict st){
  for(i64 i=i0;i<i1;i++){ F ir=1/U[i],vx=U[nn+i]*ir,vr=U[2*nn+i]*ir,rv=U[3*nn+i]*ir,i2=1/(r[i]*r[i]); st[VX*N+i]=vx;st[VR*N+i]=vr;st[RVT*N+i]=rv;st[W_*N+i]=rv*i2;st[HO*N+i]=(U[4*nn+i]+P[i])*ir;st[IR2*N+i]=i2;st[SA*N+i]=a[i];st[IA2*N+i]=1/(a[i]*a[i]);
    const F Pu=1/uP[i],gm=Pu*ir; st[GM*N+i]=gm;st[P0*N+i]=gm*(.5f*(vx*vx+vr*vr+rv*rv*i2)-u[i])-ur[i]*Pu;st[IRHO*N+i]=ir;} }
void state(i64 nn,const F*U,const F*P,const F*u,const F*a,const F*r,const F*uP,const F*ur,i64 N,F*st){
  #pragma omp parallel for schedule(static) if(nn>20000)
  for(i64 i=0;i<nn;i+=4096)statepart(i,i+4096<nn?i+4096:nn,nn,U,P,u,a,r,uP,ur,N,st); }
/* The least of the cells round each node, of one plane, held to what is in o. Those of a node on a join are in several blocks, so may be at it at once */
NOINL void leastplane(int ni,int nj,int nk,int k,const F*restrict dt,const int*restrict seg,i64 nreg8,F*restrict o){ const int mi=ni-1,mj=nj-1,few=mi<8; F t[ni+24]; const I8 kc=_mm256_castps_si256(lanes((1<<(few?mi:8))-1));
  for(int j=0;j<nj;j++){ i64 to[4]; int nq=0; for(int kk=k-1;kk<=k;kk++)for(int jj=j-1;jj<=j;jj++)if(kk>=0&&kk<nk-1&&jj>=0&&jj<mj)to[nq++]=mi*(jj+(i64)mj*kk);
    EIGHTS(i,mi){V v=some8(dt+to[0]+i,kc,few);for(int h=1;h<nq;h++)v=_mm256_min_ps(v,some8(dt+to[h]+i,kc,few));_mm256_storeu_ps(t+1+i,v);} t[0]=t[mi+1]=1e30f;
    const i64 at=ni*(j+(i64)nj*k),end=at+ni;
    for(;seg[0]>=0&&seg[0]<end;seg+=3){ const F*y=t+seg[0]-at; F*q=o+seg[1]; const int n=seg[2];
      if(seg[1]<nreg8)for(int i=0;i<n;i+=8)_mm256_maskstore_ps(q+i,_mm256_castps_si256(lanes(n-i<8?(1<<(n-i))-1:255)),_mm256_min_ps(_mm256_load_ps(q+i),_mm256_min_ps(_mm256_loadu_ps(y+i),_mm256_loadu_ps(y+i+1))));
      else for(int i=0;i<n;i++){ F v=fminf(y[i],y[i+1]),was; int bits,to_; memcpy(&to_,&v,4); __atomic_load((int*)(q+i),&bits,__ATOMIC_RELAXED); while(memcpy(&was,&bits,4),v<was)if(__atomic_compare_exchange_n((int*)(q+i),&bits,to_,0,__ATOMIC_RELAXED,__ATOMIC_RELAXED))break; } } } }
/* The same by planes of all blocks; dt: of each block */
void least(const Bl*B,const int*pl,i64 npl,const F*const*dt,i64 nreg8,F*o){
  #pragma omp parallel for schedule(dynamic,1)
  for(i64 i=0;i<npl;i++){const Bl*q=B+pl[2*i];const int k=pl[2*i+1];leastplane(q->ni,q->nj,q->nk,k,dt[pl[2*i]],q->seg+3*q->sp[k],nreg8,o);} }
NOINL void strengthpart(int k,int ni,int nj,const F*restrict g,const F*restrict mt,const F*restrict mu,F slope,i64 ncell,F*restrict kc){ int mi=ni-1; i64 c=(i64)k*mi*(nj-1); for(int j=0;j<nj-1;j++,c+=mi){const i64 at=ni*(j+(i64)nj*k);const F*m=mt+at,*l=mu+at,*q=g+3*c;for(int i=0;i<mi;i++){F v=l[i]+slope*m[i];kc[c+i]=v*q[3*i];kc[c+i+ncell]=v*q[3*i+1];kc[c+i+2*ncell]=v*q[3*i+2];}} }
void strength(i64 ni,i64 nj,i64 nk,const F*g,const F*mt,const F*mu,F slope,i64 ncell,F*kc){
  #pragma omp parallel for schedule(static) if((i64)ni*nj*nk>20000)
  for(int k=0;k<nk-1;k++)strengthpart(k,ni,nj,g,mt,mu,slope,ncell,kc); }
static F cfit(F Re){ if(Re<127.53373025f)return 2/Re; F l=1/logf(Re); return fmaxf(-1.767e-3f+3.177e-2f*l+2.5614e-1f*l*l,0); }
/* Drag of walls over speed, by the lanes ln of the eight nodes of each cell on one: places wn, four on the wall and four off it; A: area, height, and speed of the wall relative to the frame over radius */
void drag(i64 nw,const int*restrict wn,const int*restrict lane,const F*restrict A,const F*restrict st,const F*restrict r,i64 N,const F*restrict mu,F slope,F*restrict wd){ for(i64 f=0;f<nw;f++){const int*n=wn+8*f;F q[4]={0},ra=0,mf=0;const F Om=A[4*f+3];for(int c=0;c<4;c++){int j=n[4+c];q[0]+=.25f*st[VX*N+j];q[1]+=.25f*st[VR*N+j];q[2]+=.25f*(st[RVT*N+j]/r[j]-Om*r[j]);q[3]+=.25f/st[IRHO*N+j];mf+=.25f*mu[j];ra+=.25f*r[n[c]];}
  F t=q[2]-A[4*f+2]*ra,U=sqrtf(q[0]*q[0]+q[1]*q[1]+t*t+1e-9f),b=slope*.5f*cfit(q[3]*U*A[4*f+1]/mf)*q[3]*U*A[4*f];for(int c=0;c<8;c++)wd[lane[8*f+c]]+=b;} }

/* ---- links, eight nodes at a time ---- */
#ifndef PF
#define PF 2 /* chunks ahead to fetch the links of */
#endif
#define FETCH(a) _mm_prefetch((const char*)(a),_MM_HINT_T0)
AI i64 ahead(const G*L,const Ch*c,int d){ const i64 q=c-L->c+d; return q<0||q>=L->nc?0:RS*(L->c[q].e-c->e); } /* from the lower columns of a chunk to those of another */
AI i64 aheadu(const G*L,const Ch*c,int d){ const i64 q=c-L->c+d; return q<0||q>=L->nc?0:RS*(L->c[q].eu-c->eu); }
#define COLUMNS(p,n) {FETCH(p);FETCH((p)+(n)*RS-1);if((n)*RS*sizeof(SN)>64)for(i64 y_=64;y_<(i64)((n)*RS*sizeof(SN));y_+=64)FETCH((const char*)(p)+y_);}
/* The two columns along the line of another chunk, which no pass over the others comes to */
AI void axial(const G*L,const Ch*c,int d){ const i64 q=c-L->c+d; if(q>=0&&q<L->nc)COLUMNS(L->S+RS*L->c[q].e,2) }
#define HINT(a) _mm_prefetch((const char*)(a),_MM_HINT_T1)
/* State and change of the rows that the next line of nodes is the first to read, a line ahead: they are too many streams for the processor to follow by itself.
   Only for chunks with one node beyond along each of the two other directions, whose places give the strides. way: 1 forwards, of links to lower nodes; 2 the same to upper; 3 backwards, of all */
AI void newrows(const G*L,const Ch*c,const int way){ if(c->n[2]!=2)return; const int*o=L->off+c->off+2+c->n[0]+c->n[1]; const i64 N=L->N,a=o[0],b=o[1],sj=a<b?a:b,sk=a<b?b:a; const F*s=L->st+c->pl,*x=L->x+c->pl;
  #define ROW(at) {const i64 w=at;for(int f=0;f<6;f++)HINT(s+f*N+w);for(int f=0;f<7;f++)HINT(x+f*N+w);}
  if(way==1){ROW(2*sj-sk) ROW(sj)} else if(way==2){ROW(2*sj) ROW(2*sj+sk)} else {ROW(-2*sj) ROW(-2*sj-sk) ROW(-2*sj+sk)} }
/* What a chunk is found by, ahead of time: its own record, and only then what is of its nodes, as the one is a wait for memory that the next cannot start before */
AI void soon(const G*L,i64 q,int d){ const i64 far=q+8*d,near=q+3*d,nb=8LL*L->nc; if(far>=0&&far<L->nc){FETCH(L->c+far);FETCH((const char*)(L->c+far+1)-1);}
  if(near>=0&&near<L->nc)for(int f=0;f<5;f++)FETCH(L->b+8*near+f*nb); }
/* The same for the groups of its nodes, whose numbers are at A */
AI void soong(const G*L,const F*A,i64 q,int d){ const i64 far=q+8*d,near=q+3*d; if(far>=0&&far<L->nc)FETCH(L->g+8*far); if(near>=0&&near<L->nc)for(int z=0;z<8;z++){const int I=L->g[8*near+z];if(I>=0)FETCH(A+8LL*I);} }
AI V get(const F*a,const int*o,const int REG){ return REG?_mm256_loadu_ps(a+*o):_mm256_i32gather_ps(a,_mm256_loadu_si256((const I8*)o),4); }
typedef struct{V nx,nr,nR,vx,vr,rv,ho,un,al,Ae,Ag1,Ag2;}Co;
/* Eight nodes of eight numbers each, by number */
AI void rows8(const F*A,const int*o,V*r){ for(int h=0;h<8;h+=4){ V a[4]; for(int k=0;k<4;k++)a[k]=_mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(A+8LL*o[k]+h)),_mm_load_ps(A+8LL*o[k+4]+h),1);
    const V l=_mm256_unpacklo_ps(a[0],a[1]),m=_mm256_unpacklo_ps(a[2],a[3]),p=_mm256_unpackhi_ps(a[0],a[1]),q=_mm256_unpackhi_ps(a[2],a[3]); r[h]=_mm256_shuffle_ps(l,m,0x44);r[h+1]=_mm256_shuffle_ps(l,m,0xEE);r[h+2]=_mm256_shuffle_ps(p,q,0x44);r[h+3]=_mm256_shuffle_ps(p,q,0xEE); } }
typedef struct{V r,e,g;i64 pl;}Un; /* what the coefficients of a chunk are over, and its place */
AI Un over(const Ch*c){ const Un u={S1(c->ur),S1(c->ue),S1(c->ug),c->pl}; return u; }
AI Co coef(const G*L,const Un*u,const SN*S,const int*o,const int REG){ const i64 N=L->N; Co c; V s[8]; if(REG)for(int f=0;f<6;f++)s[f]=_mm256_loadu_ps(L->st+f*N+u->pl+*o);else rows8(L->sj,o,s);
  c.nx=MUL(LN(S),S1(1/NN));c.nr=MUL(LN(S+8),S1(1/NN));c.nR=MUL(LN(S+16),u->r);c.al=LP(S+24);c.Ae=MUL(LP(S+32),u->e);c.Ag2=MUL(LP(S+40),u->g);c.Ag1=MUL(c.Ag2,s[IA2]); c.vx=s[VX];c.vr=s[VR];c.rv=s[RVT];c.ho=s[HO]; c.un=FMA(c.vx,c.nx,FMA(c.vr,c.nr,MUL(s[W_],c.nR))); return c; }
AI Co times(Co c,V u){ c.al=MUL(c.al,u);c.Ae=MUL(c.Ae,u);c.Ag1=MUL(c.Ag1,u);c.Ag2=MUL(c.Ag2,u); return c; }
AI void apply(const Co*q,const V*x,V*t){ const V u=FMA(q->nx,x[D1],FMA(q->nr,x[D2],_mm256_fmsub_ps(q->nR,x[D3R],MUL(q->un,x[D0])))),cx=FMA(q->Ae,u,MUL(q->Ag1,x[DP])),cy=FMA(q->Ae,x[DP],MUL(q->Ag2,u));
  t[0]=ADD(t[0],FMA(q->al,x[D0],cx));t[1]=FMA(q->al,x[D1],FMA(cx,q->vx,FMA(cy,q->nx,t[1])));t[2]=FMA(q->al,x[D2],FMA(cx,q->vr,FMA(cy,q->nr,t[2])));t[3]=FMA(q->al,x[D3],FMA(cx,q->rv,FMA(cy,q->nR,t[3])));t[4]=FMA(q->al,x[D4],FMA(cx,q->ho,FMA(cy,q->un,t[4]))); }
/* Sum of M_ij x_j over n columns, over the unit of the chunk */
AI void sum(const G*L,const Ch*c,const SN*S,const int*o,int n,V*t,const int REG,const i64 next){ const i64 N=L->N; const Un u=over(c); /* o: places from that of the chunk, or for join chunks numbers in the lists of theirs */ for(int k=0;k<n;k++,o+=REG?1:8,S+=RS){ COLUMNS(S+next,1) Co q=coef(L,&u,S,o,REG); V x[8]; if(REG)for(int f=0;f<7;f++)x[f]=_mm256_loadu_ps(L->x+f*N+c->pl+*o);else rows8(L->xj,o,x); apply(&q,x,t);} }
AI void lower(const G*L,const Ch*c,V*t,const int REG,const i64 next){ const int*o=REG?L->off+c->off+2:L->jid+(c->off-L->joff)+8; sum(L,c,L->S+RS*(c->e+(REG?2:0)),o,c->n[0]+c->n[1],t,REG,next); }
AI void upper(const G*L,const Ch*c,V*t,const int REG,const i64 next){ const int f=(REG?2:0)+c->n[0]+c->n[1],*o=REG?L->off+c->off+f:L->jid+(c->off-L->joff)+8+8*f; sum(L,c,L->S+RS*c->eu,o,c->n[2]+c->n[3],t,REG,next); }
#define DS 248 /* floats a chunk of the inverse of the diagonal: six rows of five, and 1/r^2 */
AI void solve(const F*D,const V*t,V*x){ for(int f=0;f<6;f++,D+=40)x[f]=FMA(_mm256_load_ps(D),t[0],FMA(_mm256_load_ps(D+8),t[1],FMA(_mm256_load_ps(D+16),t[2],FMA(_mm256_load_ps(D+24),t[3],MUL(_mm256_load_ps(D+32),t[4]))))); x[D3R]=MUL(x[D3],_mm256_load_ps(D)); }
AI V left(V a){return _mm256_permutevar8x32_ps(a,_mm256_setr_epi32(7,0,1,2,3,4,5,6));} AI V right(V a){return _mm256_permutevar8x32_ps(a,_mm256_setr_epi32(1,2,3,4,5,6,7,0));} /* the lane before, the lane after */
#define EVEN 0x55
#define ODD 0xAA
AI void put(G*L,const Ch*c,i64 q,const V*x,const int REG,const int last){ const i64 N=L->N; V see=lanes(255); if(last)for(int f=0;f<5;f++)_mm256_store_ps(L->b+8*q+f*8LL*L->nc,x[f]); if(c->flag&2){int h=0;for(int z=0;z<c->m;z++)h|=(L->hide[8*q+z]==0)<<z;see=lanes(h);}
  if(REG){ F*o=L->x+c->pl; if(c->m==8)for(int f=0;f<7;f++)_mm256_storeu_ps(o+f*N,_mm256_and_ps(see,x[f]));else{const I8 k=_mm256_castps_si256(lanes((1<<c->m)-1));for(int f=0;f<7;f++)_mm256_maskstore_ps(o+f*N,k,_mm256_and_ps(see,x[f]));} }
  else { V T[8];for(int f=0;f<7;f++)T[f]=_mm256_and_ps(see,x[f]);T[7]=T[6];tr8(T);F*o=L->xj+64*(q-c->pl);for(int z=0;z<c->m;z++)_mm256_store_ps(o+8*z,T[z]); } }
/* last: no sweep follows, so the change goes into b as well */
AI void sweep(G*L,i64 q,const int UP,const int REG,const int last){ const Ch*c=L->c+q; const i64 N=L->N,nb=8LL*L->nc; const V z0=_mm256_setzero_ps(),unit=S1(c->unit); V t[5]={z0,z0,z0,z0,z0},x[7]; const F*D=L->Di+DS*q; const i64 next=ahead(L,c,UP?-PF:PF); {const F*E=D+(UP?-DS:DS);for(int k=0;k<DS;k+=16)FETCH(E+k);} if(REG){soon(L,q,UP?-1:1);axial(L,c,UP?-PF:PF);newrows(L,c,UP?3:1);} lower(L,c,t,REG,next); if(UP)upper(L,c,t,REG,aheadu(L,c,-PF)); for(int f=0;f<5;f++)t[f]=FMA(unit,t[f],_mm256_load_ps(L->b+8*q+f*nb));
  if(!REG){solve(D,t,x);put(L,c,q,x,0,last);return;}
  const int*o=L->off+c->off; const SN*S=L->S+RS*c->e;const F*X=L->x+c->pl; const Un un=over(c); const Co a=times(coef(L,&un,S,o,1),unit),b=times(coef(L,&un,S+RS,o+1,1),unit); V s1[7],s2[7],see=lanes(255); if(c->flag&2){int h=0;for(int z=0;z<c->m;z++)h|=(L->hide[8*q+z]==0)<<z;see=lanes(h);}
  if(!UP){ const V odd=lanes(ODD),two=lanes(ODD&((1<<(c->m-1))-1)); if(c->flag&4){const V l0=lanes(1);for(int f=0;f<7;f++)s1[f]=_mm256_and_ps(l0,_mm256_loadu_ps(X+f*N-1));apply(&a,s1,t);}
    solve(D,t,x); for(int f=0;f<7;f++){V y=_mm256_and_ps(see,x[f]);s1[f]=_mm256_and_ps(odd,left(y));s2[f]=_mm256_and_ps(two,right(y));} }
  else { const V odd=lanes(ODD),even=lanes(EVEN),l0=lanes(1),lm=lanes(1<<(c->m-1)); V m1[7],m2[7]; for(int f=0;f<7;f++){m1[f]=_mm256_loadu_ps(X+f*N-1);m2[f]=_mm256_loadu_ps(X+f*N+1);s1[f]=_mm256_and_ps(odd,m1[f]);s2[f]=_mm256_and_ps(odd,m2[f]);} apply(&a,s1,t);apply(&b,s2,t);
    solve(D,t,x); for(int f=0;f<7;f++){V y=_mm256_and_ps(see,x[f]);s1[f]=_mm256_and_ps(even,_mm256_blendv_ps(left(y),m1[f],l0));s2[f]=_mm256_and_ps(even,_mm256_blendv_ps(right(y),m2[f],lm));} }
  apply(&a,s1,t);apply(&b,s2,t);solve(D,t,x);put(L,c,q,x,1,last); }
/* ---- coarse levels, of stored blocks. A sum for each column of the blocks, as one for all waits on itself ---- */
AI void blocks(const int*nb,const H*M,const F*x,i64 k0,i64 k1,V*t,const int way){ nb+=k0;M+=25*k0; for(i64 k=k0;k<k1;k++,nb++,M+=25){const F*y=x+8LL**nb;FETCH(M+way*400);
    #pragma GCC unroll 5
    for(int c=0;c<5;c++)t[c]=FMA(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(M+5*c))),_mm256_broadcast_ss(y+c),t[c]);} }
AI V total(const V*t,F unit){ return MUL(S1(unit),ADD(ADD(t[0],t[1]),ADD(ADD(t[2],t[3]),t[4]))); }
AI void dsolve(Lev*L,i64 i,V t){ F v[8] __attribute__((aligned(32)));_mm256_store_ps(v,t);const F*D=L->Di+25*i; const V o=FMA(_mm256_loadu_ps(D),_mm256_broadcast_ss(v),MUL(_mm256_loadu_ps(D+5),_mm256_broadcast_ss(v+1))),q=FMA(_mm256_loadu_ps(D+10),_mm256_broadcast_ss(v+2),MUL(_mm256_loadu_ps(D+15),_mm256_broadcast_ss(v+3)));
  _mm256_storeu_ps(L->x+8*i,_mm256_and_ps(lanes(31),ADD(FMA(_mm256_loadu_ps(D+20),_mm256_broadcast_ss(v+4),o),q))); }
#define NIL {_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps()}
AI V around(const Lev*L,const Half*h,i64 i,const int way){ V t[5]=NIL;blocks(h->nl,h->Ml,L->x,h->sl[i],h->sl[i+1],t,way);blocks(h->nu,h->Mu,L->x,h->su[i],h->su[i+1],t,way);return total(t,h->unit[i]); }
static void csweep(Lev*L,const Half*h,int up){ if(up)for(i64 i=0;i<L->n;i++)dsolve(L,i,ADD(_mm256_loadu_ps(L->b+8*i),around(L,h,i,1)));else for(i64 i=L->n-1;i>=0;i--)dsolve(L,i,ADD(_mm256_loadu_ps(L->b+8*i),around(L,h,i,-1))); }
/* One visit. The first from the level above starts from zero, by a sweep forwards; one that goes on from there starts with what is left, as another sweep first gains nothing. Both end with a sweep back */
static void cycle(Lev*L,const Half*h,int nl,int gam,int zero){ const i64 n=L->n; if(nl==1){memset(L->x,0,32*n);for(int k=0;k<10;k++){csweep(L,h,1);csweep(L,h,0);}return;} Lev*B=L+1; const V five=lanes(31);
  if(zero)for(i64 i=0;i<n;i++){V t[5]=NIL;blocks(h->nl,h->Ml,L->x,h->sl[i],h->sl[i+1],t,1);dsolve(L,i,ADD(_mm256_loadu_ps(L->b+8*i),total(t,h->unit[i])));}
  memset(B->b,0,32LL*B->n); for(i64 i=0;i<n;i++){ int I=L->g[i];V t; /* what is left; after a sweep from zero, that of the links ahead */
    if(zero){V a[5]=NIL;blocks(h->nu,h->Mu,L->x,h->su[i],h->su[i+1],a,1);t=total(a,h->unit[i]);} else {t=ADD(_mm256_loadu_ps(L->b+8*i),around(L,h,i,1));const F*D=L->D+25*i,*x=L->x+8*i;for(int c=0;c<5;c++)t=_mm256_fnmadd_ps(_mm256_loadu_ps(D+5*c),_mm256_broadcast_ss(x+c),t);}
    if(I>=0){F*o=B->b+8LL*I;_mm256_storeu_ps(o,ADD(_mm256_loadu_ps(o),_mm256_and_ps(five,t)));} }
  for(int k=0;k<gam;k++)cycle(B,h+1,nl-1,gam,k==0);
  for(i64 i=0;i<n;i++){int I=L->g[i];if(I>=0){F*x=L->x+8*i;_mm256_storeu_ps(x,ADD(_mm256_loadu_ps(x),_mm256_loadu_ps(B->x+8LL*I)));}} csweep(L,h,0); }
/* The same by all threads, each colour in parallel. part: 1 to leave out the sweep back, 2 the one forwards, as `vcycle` has it */
#define ROWS(i,a,b) _Pragma("omp for schedule(static)") for(i64 i=a;i<b;i++)
NOINL void psweep(Lev*L,const Half*h,const int*cc,int nc){ for(int k=nc-1;k>=0;k--){ROWS(i,cc[k],cc[k+1])dsolve(L,i,ADD(_mm256_loadu_ps(L->b+8*i),around(L,h,i,-1)));} }
NOINL void psweep0(Lev*L,const Half*h,const int*cc,int nc){ for(int k=0;k<nc;k++){ROWS(i,cc[k],cc[k+1]){V t[5]=NIL;blocks(h->nl,h->Ml,L->x,h->sl[i],h->sl[i+1],t,1);dsolve(L,i,ADD(_mm256_loadu_ps(L->b+8*i),total(t,h->unit[i])));}} }
NOINL void pleft(Lev*L,const Half*h,int zero){ const V five=lanes(31); ROWS(i,0,L->n){ V t; if(zero){V a[5]=NIL;blocks(h->nu,h->Mu,L->x,h->su[i],h->su[i+1],a,1);t=total(a,h->unit[i]);} else {t=ADD(_mm256_loadu_ps(L->b+8*i),around(L,h,i,1));const F*D=L->D+25*i,*x=L->x+8*i;for(int c=0;c<5;c++)t=_mm256_fnmadd_ps(_mm256_loadu_ps(D+5*c),_mm256_broadcast_ss(x+c),t);} _mm256_storeu_ps(L->r+8*i,_mm256_and_ps(five,t)); } }
static void pcycle(const G*T,Lev*L,const Half*h,int l,int nl,int gam,int zero,int part){ const int nc=T->ncc[l]; const V five=lanes(31); Lev*B=L+1;
  if(!nc||nl==1){
    #pragma omp single
    cycle(L,h,nl,gam,zero);
    return; }
  if(part==2){ROWS(i,0,L->n){_mm256_storeu_ps(L->x+8*i,_mm256_setzero_ps());_mm256_storeu_ps(L->r+8*i,_mm256_and_ps(five,_mm256_loadu_ps(L->b+8*i)));}} else {if(zero)psweep0(L,h,T->cc[l],nc);pleft(L,h,zero);}
  { const i64 nt=omp_get_num_threads(),me=omp_get_thread_num(),a=B->n*me/nt,b=B->n*(me+1)/nt; memset(B->b+8*a,0,32*(b-a)); /* each takes the groups of its own */
    for(i64 i=0;i<L->n;i++){const i64 I=L->g[i];if(I>=a&&I<b){F*o=B->b+8*I;_mm256_storeu_ps(o,ADD(_mm256_loadu_ps(o),_mm256_loadu_ps(L->r+8*i)));}} }
  #pragma omp barrier
  for(int k=0;k<gam;k++)pcycle(T,B,h+1,l+1,nl-1,gam,k==0,0);
  ROWS(i,0,L->n){int I=L->g[i];if(I>=0){F*x=L->x+8*i;_mm256_storeu_ps(x,ADD(_mm256_loadu_ps(x),_mm256_loadu_ps(B->x+8LL*I)));}} if(part!=1)psweep(L,h,T->cc[l],nc); }
/* Blocks of a level into halves, a row at a time while it is at hand */
void halve(const Lev*L,Half*h){
  #pragma omp parallel for schedule(static)
  for(i64 i=0;i<L->n;i++){ const i64 a=25LL*L->st[i],b=25LL*L->st[i+1]; V m=_mm256_setzero_ps(); i64 k=a; for(;k+8<=b;k+=8)m=_mm256_max_ps(m,Abs(_mm256_loadu_ps(L->M+k))); F y[8],top=0;_mm256_storeu_ps(y,m); for(int z=0;z<8;z++)top=y[z]>top?y[z]:top; for(;k<b;k++)top=fmaxf(top,fabsf(L->M[k]));
    const F s=top>0?60000/top:0; const V u=S1(s); h->unit[i]=top/60000; H*l=h->Ml+25LL*h->sl[i],*w=h->Mu+25LL*h->su[i];
    for(i64 e=L->st[i];e<L->st[i+1];e++){H**o=L->nb[e]<i?&l:&w;const F*M=L->M+25*e;for(int c=0;c<3;c++)_mm_storeu_si128((__m128i*)(*o+8*c),_mm256_cvtps_ph(MUL(u,_mm256_loadu_ps(M+8*c)),0));(*o)[24]=_cvtss_sh(M[24]*s,0);*o+=25;} } }
/* `galerkin` of mgl.c by all threads: what a node adds is all to the row of its group, so each takes the groups of its own */
void coarser(const Lev*A,Lev*B){
  #pragma omp parallel
  { const i64 nt=omp_get_num_threads(),me=omp_get_thread_num(),a=B->n*me/nt,b=B->n*(me+1)/nt; memset(B->D+25*a,0,100*(b-a));memset(B->M+25LL*B->st[a],0,100LL*(B->st[b]-B->st[a]));
    for(int i=0;i<A->n;i++){const int I=A->g[i];if(I<a||I>=b)continue;F*D=B->D+25LL*I;for(int m=0;m<25;m++)D[m]+=A->D[25LL*i+m];
      for(int k=A->st[i];k<A->st[i+1];k++){int e=A->em[k];const F*M=A->M+25LL*k;if(e>=0){F*T=B->M+25LL*e;for(int m=0;m<25;m++)T[m]+=M[m];}else if(e>-2000000000)for(int m=0;m<25;m++)D[m]-=M[m];}}
    for(i64 I=a;I<b;I++)inv5(B->D+25*I,B->Di+25*I); } }
enum{GAM=2,GAM1=1}; /* Visits of each coarse level from the one above, and of the first */
AI void walls(const G*L,const Ch*c,i64 q,V*t){ for(int z=0;z<c->m;z++){int w=L->iw[8*q+z];if(w<0)continue;F o[8];_mm256_storeu_ps(o,t[z]);Pi(L->proj+9*w,L->r[8*q+z],L->Om[8*q+z],o);t[z]=_mm256_loadu_ps(o);} }
/* From the nodes of a chunk onto their groups */
AI void bring(const G*L,Lev*C,const Ch*c,i64 q,V*t){ tr8(t); if(c->flag&1)walls(L,c,q,t); for(int z=0;z<c->m;z++){int I=L->g[8*q+z];if(I<0)continue;F*B=C->b+8LL*I;_mm256_storeu_ps(B,ADD(_mm256_loadu_ps(B),t[z]));} }
/* What is left of a chunk after a sweep from zero, or all of it if there was none, onto its groups; and the change of the groups onto it */
AI void onto(G*L,Lev*C,i64 q,const int swept){ soong(L,C->b,q,1); const i64 N=L->N; const V z0=_mm256_setzero_ps(); const Ch*c=L->c+q; V t[8]={z0,z0,z0,z0,z0,z0,z0,z0};
    if(!swept){for(int f=0;f<5;f++)t[f]=_mm256_load_ps(L->b+8*q+f*8LL*L->nc);bring(L,C,c,q,t);return;}
    if(c->reg){soon(L,q,1);axial(L,c,PF);newrows(L,c,2);upper(L,c,t,1,aheadu(L,c,PF));const int*o=L->off+c->off;const SN*S=L->S+RS*c->e;const F*X=L->x+c->pl; const Un un=over(c); const Co a=coef(L,&un,S,o,1),b=coef(L,&un,S+RS,o+1,1);V u1=lanes(c->up1),u2=lanes(c->up2),x[7];for(int f=0;f<7;f++)x[f]=_mm256_and_ps(u1,_mm256_loadu_ps(X+f*N-1));apply(&a,x,t);for(int f=0;f<7;f++)x[f]=_mm256_and_ps(u2,_mm256_loadu_ps(X+f*N+1));apply(&b,x,t);} else upper(L,c,t,0,aheadu(L,c,PF)); for(int f=0;f<5;f++)t[f]=MUL(t[f],S1(c->unit));
    bring(L,C,c,q,t); }
AI void back(G*L,Lev*C,i64 q,const int last){ soong(L,C->x,q,1); const i64 N=L->N; const V z0=_mm256_setzero_ps(); const Ch*c=L->c+q; V t[8]; for(int z=0;z<8;z++){int I=L->g[8*q+z];t[z]=I<0?z0:_mm256_loadu_ps(C->x+8LL*I);} if(c->flag&1)walls(L,c,q,t); tr8(t);
    if(last)for(int f=0;f<5;f++){F*o=L->b+8*q+f*8LL*L->nc;_mm256_store_ps(o,ADD(_mm256_load_ps(o),t[f]));}

    #define BACK(at) V d[7]={t[0],t[1],t[2],t[3],t[4],FMA(at(P0),t[0],MUL(at(GM),_mm256_fnmadd_ps(at(VX),t[1],_mm256_fnmadd_ps(at(VR),t[2],_mm256_fnmadd_ps(at(W_),t[3],t[4]))))),MUL(t[3],at(IR2))}
    #define AT(f) _mm256_loadu_ps(L->st+(f)*N+*o)
    #define ATJ(f) ((f)==P0?s[7]:(f)==IR2?_mm256_load_ps(L->Di+DS*q+240):s[f])
    if(c->reg){const int*o=&c->pl;BACK(AT);F*x=L->x+c->pl;const I8 k=_mm256_castps_si256(lanes((1<<c->m)-1));for(int f=0;f<7;f++)_mm256_maskstore_ps(x+f*N,k,ADD(_mm256_loadu_ps(x+f*N),d[f]));}
    else{V s[8];for(int z=0;z<8;z++)s[z]=_mm256_load_ps(L->sj+64*(q-c->pl)+8*z);tr8(s);BACK(ATJ);V T[8];for(int f=0;f<7;f++)T[f]=d[f];T[7]=z0;tr8(T);F*o=L->xj+64*(q-c->pl);for(int z=0;z<c->m;z++)_mm256_store_ps(o+8*z,ADD(_mm256_load_ps(o+8*z),T[z]));} }
/* The regular chunks, plane by plane, each thread the next one not taken yet. A line waits for the next one of the plane before, as its links reach no further, so the order is that of one thread */
AI void await(const i64*p,i64*had,i64 v){ if(*had>=v)return; int n=0; while((*had=__atomic_load_n(p,__ATOMIC_ACQUIRE))<v){_mm_pause();if(++n>20000){sched_yield();n=0;}} }
NOINL void regular(G*L,const int up,const int last,i64 ep){ const i64 nt=omp_get_num_threads(),nu=L->nu; const int*ls=L->ls; i64*next=L->prog+16*nu+8*up; /* set to 0 before */
  for(i64 v;(v=__atomic_fetch_add(next,1,__ATOMIC_RELAXED))<nu;){ const i64 u=up?nu-1-v:v,a=L->ul[u],n=L->ul[u+1]-a,o=up?u+1:u-1; const int wait=nt>1&&(up?u+1<nu&&!L->uf[u+1]:!L->uf[u]); i64 had=0;
    for(i64 l=0;l<n;l++){ if(wait)await(L->prog+16*o,&had,ep+(l+2<n?l+2:n)); if(!up)for(i64 q=ls[a+l];q<ls[a+l+1];q++)sweep(L,q,0,1,last);else for(i64 q=ls[a+n-l]-1;q>=ls[a+n-l-1];q--)sweep(L,q,1,1,last); __atomic_store_n(L->prog+16*u,ep+l+1,__ATOMIC_RELEASE); } } }
/* Rows of eight from node k0 on, of seven numbers by place and an eighth from A8 */
NOINL void fetchj(const G*L,const F*A,const F*A8,F*o,i64 k0){ const i64 N=L->N,nj=L->nj; ROWS(i,k0/8,(nj+7)/8){ V t[8]; const I8 k=_mm256_loadu_si256((const I8*)(L->jpl+8*i)); for(int f=0;f<7;f++)t[f]=_mm256_i32gather_ps(A+f*N,k,4); t[7]=_mm256_i32gather_ps(A8,k,4); tr8(t); for(int z=0;z<8;z++)_mm256_store_ps(o+64*i+8*z,t[z]); } }
/* The changes at joins from the rows to all their places */
NOINL void tell(const G*L){ const i64 N=L->N; ROWS(i,0,L->ncpl){ const F*v=L->xj+8LL*L->cid[i];F*x=L->x+L->cpl[i]; for(int f=0;f<7;f++)x[f*N]=v[f]; } }
/* The rows of their own nodes hold from one pass to the next; those of others are read again */
NOINL void joins(G*L,const int up,const int last){ fetchj(L,L->x,L->x,L->xj,8LL*(L->nc-L->jc[0])); if(!up)for(int k=0;k<L->njc;k++){ROWS(q,L->jc[k],L->jc[k+1])sweep(L,q,0,0,last);}else for(int k=L->njc-1;k>=0;k--){ROWS(q,L->jc[k],L->jc[k+1])sweep(L,q,1,0,last);} tell(L); }
/* With no sweep before, the change is zero and the coarse levels take all of b */
NOINL void ontos(G*L,Lev*C,const int swept){ const i64 nreg=L->jc[0]; ROWS(i,0,C->n)memset(C->b+8*i,0,32);
  if(!swept){ROWS(i,0,7*L->N/16)memset(L->x+16*i,0,64); /* N is a multiple of 16 */ ROWS(q,0,L->nc-nreg)memset(L->xj+64*q,0,256);}
  for(int y=0;y<L->nrt;y++){
    #pragma omp for schedule(dynamic,1)
    for(int e=L->rp[y];e<L->rp[y+1];e++)for(i64 q=L->sec[L->ro[e]];q<L->sec[L->ro[e]+1];q++)onto(L,C,q,swept);
  } for(int k=0;k<L->ntn;k++){ROWS(q,L->jp[k],L->jp[k+1])onto(L,C,nreg+L->jo[q],swept);} }
NOINL void backs(G*L,Lev*C,const int last){ const i64 nreg=L->jc[0]; /* apart, as a join chunk takes far longer */
  #pragma omp for schedule(static) nowait
  for(i64 q=0;q<nreg;q++)back(L,C,q,last);
  ROWS(q,nreg,L->nc)back(L,C,q,last); }
/* The nodes in the links of the nq join chunks, each once, by a place of theirs: their own, by lane, then the others in the order met. A link has a node by the copy in its own block, so two places may be one node: ids has the node of each place. off: from the first of those chunks on, n of it; mark: n0 numbers, one a node. Returns how many, made up to eights with the last */
i64 compact(i64 nq,const Ch*restrict c,i64 n,const int*restrict off,const int*restrict ids,i64 n0,int*restrict mark,int*restrict jid,int*restrict jpl){ memset(mark,-1,4*n0); i64 m=8*nq;
  for(i64 q=0;q<nq;q++)for(int z=0;z<8;z++){const int o=off[c[q].off-c[0].off+(z<c[q].m?z:0)];jpl[8*q+z]=o;if(z<c[q].m)mark[ids[o]]=(int)(8*q+z);}
  for(i64 i=0;i<n;i++){const int o=ids[off[i]];int k=mark[o];if(k<0){k=mark[o]=(int)m;jpl[m++]=off[i];}jid[i]=k;} for(i64 k=m;k<(m+7)/8*8;k++)jpl[k]=m?jpl[m-1]:0; return m; }
/* The places of their own in order, and the lane of each, from the lists of copies. mark: N numbers. Returns how many */
i64 places(i64 nl,const int*restrict cs,const int*restrict cp,i64 N,int*restrict mark,int*restrict cpl,int*restrict cid){ memset(mark,-1,4*N); for(i64 l=0;l<nl;l++)for(int k=cs[l];k<cs[l+1];k++)mark[cp[k]]=(int)l; i64 m=0; for(i64 o=0;o<N;o++)if(mark[o]>=0){cpl[m]=(int)o;cid[m++]=mark[o];} return m; }
/* A forward sweep, the coarse levels and a backward sweep; part: 1 to leave out the backward one, 2 the forward one, of this level and the first coarse one */
void vcycle(G*L,Lev*C,i64 nl,i64 part){ const i64 ep=L->ep+=1LL<<21; const int fore=part!=2,aft=part!=1; L->prog[16*L->nu]=L->prog[16*L->nu+8]=0;
  #pragma omp parallel
  { if(fore){regular(L,0,!aft,ep);
    #pragma omp barrier
    joins(L,0,!aft);}
    ontos(L,C,fore); for(int k=0;k<GAM1;k++)pcycle(L,C,L->h,0,nl-1,GAM,k==0,part); backs(L,C,!aft);
    if(aft){joins(L,1,1); regular(L,1,1,ep+(1LL<<20));} } }
/* The momentum of wall nodes through the wall, from what the change just found leaves of their own rows. Other nodes see none of it: no flow crosses a wall in the residual, so it is in no other row */
NOINL void through(G*L){ const i64 nb=8LL*L->nc; const V z0=_mm256_setzero_ps();
  #pragma omp parallel
  { tell(L); fetchj(L,L->x,L->x,L->xj,nb-8LL*L->jc[0]);
    ROWS(q,0,L->nc){ const Ch*c=L->c+q; if(!(c->flag&1))continue; V t[5]={z0,z0,z0,z0,z0};
      if(c->reg){sum(L,c,L->S+RS*c->e,L->off+c->off,2,t,1,0);lower(L,c,t,1,0);upper(L,c,t,1,0);}else{lower(L,c,t,0,0);upper(L,c,t,0,0);}
      F y[5][8];for(int f=0;f<5;f++)_mm256_storeu_ps(y[f],FMA(S1(c->unit),t[f],_mm256_loadu_ps(L->wb+8*q+f*nb)));
      for(int z=0;z<c->m;z++){ const int w=L->iw[8*q+z]; if(w<0||L->hide[8*q+z])continue; const F*D=L->wk+50LL*w,*K=D+25; F*x=L->b+8*q+z,v[5];
        for(int i=0;i<5;i++){v[i]=y[i][z];for(int k=0;k<5;k++)v[i]-=D[5*i+k]*x[k*nb];} for(int i=0;i<5;i++)for(int k=0;k<5;k++)x[i*nb]+=K[5*i+k]*v[k]; } } } }
/* One cycle from b, and the change into b, limited as the package limits it. n: nodes; part: as above. Returns the root of the sum of its squares */
double step(G*L,Lev*C,i64 nl,i64 n,F dampin,i64 part){ const i64 nb=8LL*L->nc; if(L->wk){
    #pragma omp parallel for schedule(static)
    for(i64 i=0;i<5*nb;i++)L->wb[i]=L->b[i]; }
  vcycle(L,C,nl,part); if(L->wk)through(L); F m[5];F*b=L->b; for(int c=0;c<5;c++){const F*x=b+c*nb;double t=0;
    #pragma omp parallel for reduction(+:t)
    for(i64 i=0;i<nb;i+=4096){F s=0;i64 e=i+4096<nb?i+4096:nb;for(i64 j=i;j<e;j++)s+=fabsf(x[j]);t+=s;}m[c]=dampin>0&&t>0?(F)(n/(t*dampin)):0;}
  double size=0;
  #pragma omp parallel for reduction(+:size)
  for(i64 k=0;k<nb;k+=4096){ const i64 e=k+4096<nb?k+4096:nb; F s=0;
    V z=_mm256_setzero_ps(); const V one=S1(1); /* nb is a multiple of eight */
    for(i64 i=k;i<e;i+=8){ V x[5],a=_mm256_setzero_ps(); for(int c=0;c<5;c++){x[c]=_mm256_load_ps(b+c*nb+i);a=_mm256_max_ps(a,MUL(Abs(x[c]),S1(m[c])));} const V q=_mm256_div_ps(one,ADD(one,a)); for(int c=0;c<5;c++){const V v=MUL(x[c],q);_mm256_store_ps(b+c*nb+i,v);z=FMA(v,v,z);} }
    F y[8];_mm256_storeu_ps(y,z);for(int h=0;h<8;h++)s+=y[h]; size+=s; }
  return sqrt(size); }

/* ---- the matrix: inverse of the diagonal, and the blocks of the first coarse level ---- */
AI void invert(V A[5][5],V B[5][5]){ for(int i=0;i<5;i++)for(int j=0;j<5;j++)B[i][j]=S1(i==j);
  #pragma GCC unroll 5
  for(int c=0;c<5;c++){V v=_mm256_div_ps(S1(1),A[c][c]);for(int k=c+1;k<5;k++)A[c][k]=MUL(A[c][k],v);for(int k=0;k<=c;k++)B[c][k]=MUL(B[c][k],v);
    for(int i=0;i<5;i++)if(i!=c){V g=A[i][c];for(int k=c+1;k<5;k++)A[i][k]=_mm256_fnmadd_ps(g,A[c][k],A[i][k]);for(int k=0;k<=c;k++)B[i][k]=_mm256_fnmadd_ps(g,B[c][k],B[i][k]);}} }
/* D of a wall node by row, and R (R D R + s P)^-1 R: P takes the flow through the wall off, R leaves only that, s is any scale */
static void wallrows(const F*p,F r,F Om,F D[5][5],F*o){ F P[5][5],R[5][5],Q[25],B[25],T[5][5]; for(int k=0;k<5;k++){F t[5]={0};t[k]=1;Pi(p,r,Om,t);for(int i=0;i<5;i++){P[i][k]=t[i];R[i][k]=(i==k)-t[i];}}
  #define TIMES(A,B_,C) for(int i=0;i<5;i++)for(int k=0;k<5;k++){F v=0;for(int h=0;h<5;h++)v+=(A)*(B_);C=v;}
  for(int i=0;i<5;i++)for(int k=0;k<5;k++)o[5*i+k]=D[i][k];
  TIMES(R[i][h],D[h][k],T[i][k]) TIMES(T[i][h],R[h][k],Q[5*k+i]) for(int i=0;i<5;i++)for(int k=0;k<5;k++)Q[5*k+i]+=D[0][0]*P[i][k]; /* inv5 goes by columns */
  inv5(Q,B); TIMES(R[i][h],B[5*k+h],T[i][k]) TIMES(T[i][h],R[h][k],o[25+5*i+k])
  #undef TIMES
}
NOINL void some(G*L,Lev*C,const F*restrict dt,F cfl,const F*restrict kc,const F*restrict rp,const int*restrict wp,const i64 qa,const i64 qb,const int*list){ const i64 N=L->N; const F*r=L->r,*Om=L->Om;
  for(i64 qi=qa;qi<qb;qi++){ const i64 q0=list?L->jc[0]+list[qi]:qi; const Ch*c=L->c+q0; const int REG=c->reg,m=c->m,f0=REG?2:0,nk=f0+c->n[0]+c->n[1]+c->n[2]+c->n[3],na=f0+c->n[0]+c->n[2],*of=L->off+c->off+(REG?0:8),*own=REG?&c->pl:L->off+c->off; const i64 i0=8*q0; const V z0=_mm256_setzero_ps(),one1=S1(1),here=lanes((1<<m)-1);
    #define COL(k) ((k)<f0+c->n[0]?(k):(k)+c->n[1]) /* column of a viscous one */
    #define SRC(f,k) (REG?_mm256_loadu_ps(L->st+(f)*N+c->pl+of[k]):_mm256_i32gather_ps(L->st+(f)*N,_mm256_loadu_si256((const I8*)(of+8*(k))),4))
    #define OWN(f) (REG?_mm256_loadu_ps(L->st+(f)*N+*own):_mm256_i32gather_ps(L->st+(f)*N,_mm256_loadu_si256((const I8*)own),4))
    V kv[64],kf[64],al[64],Ae[64],Ag[64],top[3]={z0,z0,z0}; for(int k=0;k<nk;k++)kv[k]=kf[k]=z0;
    if(kc){const int*l=L->kl+c->kl;for(int a=0;a<na;a++){V t=z0;if(REG){for(int y=0;y<NA;y++)if(l[NA+y])t=ADD(t,_mm256_and_ps(lanes(l[NA+y]),_mm256_loadu_ps(kc+l[y])));l+=2*NA;}else{for(int y=0;y<NA;y++)t=ADD(t,_mm256_i32gather_ps(kc,_mm256_loadu_si256((const I8*)(l+8*y)),4));l+=8*NA;} int k=COL(a);kv[k]=t;kf[k]=MUL(t,SRC(IRHO,k));}}
    const V vx=OWN(VX),vr=OWN(VR),rv=OWN(RVT),ho=OWN(HO),ir2=OWN(IR2),a=OWN(SA),ia=MUL(OWN(IA2),a),p0=OWN(P0),irho=OWN(IRHO),W=OWN(W_),gm=OWN(GM),ng=SUB(z0,gm);
    V s1=z0,sg=z0,f3[3]={z0,z0,z0},Tm[6]={z0,z0,z0,z0,z0,z0}; F ac[8][MT][16] __attribute__((aligned(32))); const int*ts=L->ts+i0; if(q0+1<L->nc)for(int h=ts[8];h<ts[16];h++){const int e=L->te[h];if(e>=0){FETCH(C->M+25LL*e);FETCH(C->M+25LL*e+12);FETCH(C->M+25LL*e+24);}} for(int z=0;z<m;z++)memset(ac[z],0,64LL*(ts[z+1]-ts[z])); const int nlo=f0+c->n[0]+c->n[1]; const int*gj=L->g+i0;
    for(int k=0;k<nk;k++){ const i64 at=k<nlo?c->e+k:c->eu+k-nlo; const unsigned char*sl=L->slot+8*at; const SN*Sk=L->S+RS*at; const V A0=MUL(S1(L->unitA),LS(L->A+8*at)),nx=MUL(LN(Sk),S1(1/NN)),nr=MUL(LN(Sk+8),S1(1/NN)),nR=MUL(LN(Sk+16),S1(c->ur)),sx=MUL(A0,nx),sr=MUL(A0,nr),sR=MUL(A0,nR);
      { const V aj=SRC(SA,k),vn=FMA(SRC(VX,k),nx,FMA(SRC(VR,k),nr,MUL(SUB(SRC(W_,k),_mm256_load_ps(Om+i0)),nR))),av=Abs(vn),l1=_mm256_max_ps(av,MUL(S1(L->ef),ADD(av,aj))); /* for the sweeps, from the state of the source. As l1 >= av, there is no g2 where av > a */
        al[k]=FMA(A0,ADD(l1,vn),kf[k]);Ae[k]=FMA(A0,_mm256_max_ps(_mm256_min_ps(MUL(vn,MUL(aj,SRC(IA2,k))),one1),S1(-1)),A0);Ag[k]=MUL(A0,_mm256_max_ps(SUB(aj,l1),z0)); top[0]=_mm256_max_ps(top[0],al[k]);top[1]=_mm256_max_ps(top[1],Ae[k]);top[2]=_mm256_max_ps(top[2],Ag[k]); }
      /* sx, sr, sR: area into this node, whose own state is the source for the link the other way */
      const V A=_mm256_sqrt_ps(FMA(sx,sx,FMA(sr,sr,FMA(MUL(sR,sR),ir2,S1(1e-30f))))),iA=_mm256_div_ps(one1,A),vS=FMA(vx,sx,FMA(vr,sr,MUL(sR,SUB(W,_mm256_load_ps(Om+i0))))),v=MUL(vS,iA),av=Abs(v),l1=_mm256_max_ps(av,MUL(S1(L->ef),ADD(av,a))),sm=_mm256_max_ps(SUB(a,l1),z0),df=_mm256_max_ps(_mm256_min_ps(MUL(v,ia),one1),S1(-1)),G1=MUL(MUL(sm,A),MUL(ia,ia)),G2=MUL(sm,iA),al1=MUL(A,l1),vi=MUL(kv[k],irho);
      s1=ADD(s1,ADD(al1,vi));sg=ADD(sg,G1);f3[0]=FMA(df,sx,f3[0]);f3[1]=FMA(df,sr,f3[1]);f3[2]=FMA(df,sR,f3[2]); const V qx=MUL(G2,sx),qr=MUL(G2,sr),xx=MUL(qx,sx),xr=MUL(qx,sr),xR=MUL(qx,sR),rr=MUL(qr,sr),rR=MUL(qr,sR),RR=MUL(MUL(G2,sR),sR);
      Tm[0]=ADD(Tm[0],xx);Tm[1]=ADD(Tm[1],xr);Tm[2]=ADD(Tm[2],xR);Tm[3]=ADD(Tm[3],rr);Tm[4]=ADD(Tm[4],rR);Tm[5]=ADD(Tm[5],RR);
      if(*(const i64*)sl==-1)continue; const V eb=SUB(df,one1);
      V u[8]={ADD(SUB(al1,vS),vi),MUL(eb,sx),MUL(eb,sr),MUL(eb,sR),G1,xx,xr,xR},w8[8]={rr,rR,RR,z0,z0,z0,z0,z0}; tr8(u);tr8(w8);
      for(int z=0;z<m;z++){ if(sl[z]==255)continue; F*o=ac[z][sl[z]]; _mm256_store_ps(o,ADD(_mm256_load_ps(o),u[z]));_mm256_store_ps(o+8,ADD(_mm256_load_ps(o+8),w8[z])); } }
    { F w[3]; for(int f=0;f<3;f++)w[f]=(most8(top[f])+1e-30f)/NP; Ch*d=(Ch*)c;d->unit=w[0];d->ue=w[1]/w[0];d->ug=w[2]/w[0]; const V u0=S1(1/w[0]),u1=S1(1/w[1]),u2=S1(1/w[2]);
      for(int k=0;k<nk;k++){SN*Sk=L->S+RS*(k<nlo?c->e+k:c->eu+k-nlo);SP_(Sk+24,MUL(u0,al[k])) SP_(Sk+32,MUL(u1,Ae[k])) SP_(Sk+40,MUL(u2,Ag[k]))} }
    /* diagonal: s1 I + X (f.G + sg p) + H (f p + T G), G = rows of u by area, H = columns of Y */
    const V p[5]={p0,MUL(ng,vx),MUL(ng,vr),MUL(ng,W),gm},w3[3]={vx,vr,W},X[5]={one1,vx,vr,rv,ho}; V R1[5],R3[3][5],D[5][5],B[5][5]; const V gd[3]={one1,one1,ir2}; static const int ti[3][3]={{0,1,2},{1,3,4},{2,4,5}};
    R1[0]=_mm256_fmsub_ps(sg,p[0],FMA(f3[0],vx,FMA(f3[1],vr,MUL(f3[2],W))));R1[4]=MUL(sg,p[4]);for(int h=0;h<3;h++)R1[h+1]=FMA(sg,p[h+1],MUL(f3[h],gd[h]));
    for(int h=0;h<3;h++){const V a0=Tm[ti[h][0]],a1=Tm[ti[h][1]],a2=Tm[ti[h][2]];R3[h][0]=_mm256_fmsub_ps(f3[h],p[0],FMA(a0,vx,FMA(a1,vr,MUL(a2,W))));R3[h][1]=FMA(f3[h],p[1],a0);R3[h][2]=FMA(f3[h],p[2],a1);R3[h][3]=FMA(f3[h],p[3],MUL(a2,ir2));R3[h][4]=MUL(f3[h],p[4]);}
    const V dg=ADD(s1,_mm256_div_ps(one1,MUL(S1(cfl),_mm256_load_ps(dt+i0)))),dw=ADD(dg,MUL(_mm256_load_ps(L->wd+i0),irho));
    for(int k=0;k<5;k++){D[0][k]=R1[k];for(int h=0;h<3;h++)D[h+1][k]=FMA(X[h+1],R1[k],R3[h][k]);D[4][k]=FMA(ho,R1[k],FMA(w3[0],R3[0][k],FMA(w3[1],R3[1][k],MUL(w3[2],R3[2][k]))));D[k][k]=ADD(D[k][k],k&&k<4?dw:dg);}
    F Df[5][5][8] __attribute__((aligned(32))); for(int i=0;i<5;i++)for(int k=0;k<5;k++)_mm256_store_ps(Df[i][k],D[i][k]);
    if(c->flag&1||m<8){ for(int z=0;z<8;z++){ if(z>=m){for(int i=0;i<5;i++)for(int k=0;k<5;k++)Df[i][k][z]=i==k;continue;} i64 j=i0+z;if(L->iw[j]<0)continue; const F*pj=L->proj+9*L->iw[j]; F d[5][5];for(int i=0;i<5;i++)for(int k=0;k<5;k++)d[i][k]=Df[i][k][z];
        if(L->wk)wallrows(pj,r[j],Om[j],d,L->wk+50LL*L->iw[j]);
        for(int i=0;i<5;i++)PiT(pj,r[j],Om[j],d[i]);for(int k=0;k<5;k++){F t[5];for(int i=0;i<5;i++)t[i]=d[i][k];Pi(pj,r[j],Om[j],t);for(int i=0;i<5;i++)d[i][k]=t[i];} F sc=.1f*d[0][0];for(int k=0;k<5;k++){F t[5]={0};t[k]=1;Pi(pj,r[j],Om[j],t);for(int i=0;i<5;i++)d[i][k]+=sc*((i==k)-t[i]);}
        for(int i=0;i<5;i++)for(int k=0;k<5;k++)Df[i][k][z]=d[i][k]; } for(int i=0;i<5;i++)for(int k=0;k<5;k++)D[i][k]=_mm256_load_ps(Df[i][k]); }
    for(int z=0;z<m;z++)if(gj[z]>=0){F*T5=C->D+25LL*gj[z];for(int k=0;k<5;k++)for(int i=0;i<5;i++)T5[5*k+i]+=Df[i][k][z];}
    invert(D,B);
    if(c->flag&1){F Bf[5][5][8] __attribute__((aligned(32)));for(int i=0;i<5;i++)for(int k=0;k<5;k++)_mm256_store_ps(Bf[i][k],B[i][k]);for(int z=0;z<m;z++){i64 j=i0+z;if(L->iw[j]<0)continue;for(int i=0;i<5;i++){F t[5];for(int k=0;k<5;k++)t[k]=Bf[i][k][z];PiT(L->proj+9*L->iw[j],r[j],Om[j],t);for(int k=0;k<5;k++)Bf[i][k][z]=t[k];}}for(int i=0;i<5;i++)for(int k=0;k<5;k++)B[i][k]=_mm256_load_ps(Bf[i][k]);}
    F*o=L->Di+DS*q0; for(int f=0;f<5;f++)for(int k=0;k<5;k++)_mm256_store_ps(o+40*f+8*k,_mm256_and_ps(here,B[f][k])); for(int k=0;k<5;k++)_mm256_store_ps(o+200+8*k,_mm256_and_ps(here,FMA(p[0],B[0][k],FMA(p[1],B[1][k],FMA(p[2],B[2][k],FMA(p[3],B[3][k],MUL(p[4],B[4][k]))))))); _mm256_store_ps(o+240,ir2);
    /* blocks of the coarse level, from the sums for each target: the same for all eight nodes at once, then each to its place */
    int most=0;for(int z=0;z<m;z++)most=ts[z+1]-ts[z]>most?ts[z+1]-ts[z]:most; for(int z=m;z<8;z++)memset(ac[z],0,64LL*most);
    for(int h=0;h<most;h++){ V A[8],E[8],t[25],R[4][5]; for(int z=0;z<8;z++){const int in=z<m&&h<ts[z+1]-ts[z];A[z]=in?_mm256_load_ps(ac[z][h]):z0;E[z]=in?_mm256_load_ps(ac[z][h]+8):z0;} tr8(A);tr8(E);
      const V q[4][4]={{A[4],A[1],A[2],A[3]},{A[1],A[5],A[6],A[7]},{A[2],A[6],E[0],E[1]},{A[3],A[7],E[1],E[2]}};
      for(int g=0;g<4;g++){R[g][0]=_mm256_fmsub_ps(q[g][0],p[0],FMA(q[g][1],vx,FMA(q[g][2],vr,MUL(q[g][3],W))));R[g][1]=FMA(q[g][0],p[1],q[g][1]);R[g][2]=FMA(q[g][0],p[2],q[g][2]);R[g][3]=FMA(q[g][0],p[3],MUL(q[g][3],ir2));R[g][4]=MUL(q[g][0],p[4]);}
      for(int k=0;k<5;k++){t[5*k]=R[0][k];t[5*k+1]=FMA(vx,R[0][k],R[1][k]);t[5*k+2]=FMA(vr,R[0][k],R[2][k]);t[5*k+3]=FMA(rv,R[0][k],R[3][k]);t[5*k+4]=FMA(ho,R[0][k],FMA(vx,R[1][k],FMA(vr,R[2][k],MUL(W,R[3][k]))));t[6*k]=ADD(t[6*k],A[0]);}
      tr8(t);tr8(t+8);tr8(t+16);F last[8] __attribute__((aligned(32)));_mm256_store_ps(last,t[24]);
      for(int z=0;z<m;z++){ if(h>=ts[z+1]-ts[z])continue; const int to=L->te[ts[z]+h],tw=L->tw[ts[z]+h]; F*T5=to>=0?C->M+25LL*to:C->D+25LL*(-1-to); const V sg2=S1(to>=0?1:-1); V b0=t[z],b1=t[8+z],b2=t[16+z];F b3=last[z];
        if(L->iw[i0+z]>=0||tw>=0){ F d[25];_mm256_storeu_ps(d,b0);_mm256_storeu_ps(d+8,b1);_mm256_storeu_ps(d+16,b2);d[24]=b3; if(L->iw[i0+z]>=0)for(int i=0;i<5;i++){F v[5];for(int k=0;k<5;k++)v[k]=d[5*k+i];PiT(L->proj+9*L->iw[i0+z],r[i0+z],Om[i0+z],v);for(int k=0;k<5;k++)d[5*k+i]=v[k];}
          if(tw>=0)for(int k=0;k<5;k++)Pi(L->proj+9*wp[tw],rp[tw],Om[i0+z],d+5*k); b0=_mm256_loadu_ps(d);b1=_mm256_loadu_ps(d+8);b2=_mm256_loadu_ps(d+16);b3=d[24]; }
        _mm256_storeu_ps(T5,FMA(sg2,b0,_mm256_loadu_ps(T5)));_mm256_storeu_ps(T5+8,FMA(sg2,b1,_mm256_loadu_ps(T5+8)));_mm256_storeu_ps(T5+16,FMA(sg2,b2,_mm256_loadu_ps(T5+16)));T5[24]+=to>=0?b3:-b3; } } }
  }
void build(G*L,Lev*C,const F*dt,F cfl,const F*kc,const F*rp,const int*wp){
  #pragma omp parallel
  { fetchj(L,L->st,L->st+P0*L->N,L->sj,0); ROWS(I,0,C->n){memset(C->D+25*I,0,100);memset(C->M+25LL*C->st[I],0,100LL*(C->st[I+1]-C->st[I]));}
    for(int y=0;y<L->nrt;y++){
      #pragma omp for schedule(dynamic,1)
      for(int e=L->rp[y];e<L->rp[y+1];e++)some(L,C,dt,cfl,kc,rp,wp,L->sec[L->ro[e]],L->sec[L->ro[e]+1],0);
    }
    for(int k=0;k<L->ntn;k++){
      #pragma omp for schedule(static)
      for(int g=L->jp[k];g<L->jp[k+1];g+=4)some(L,C,dt,cfl,kc,rp,wp,g,g+4<L->jp[k+1]?g+4:L->jp[k+1],L->jo);
    }
    ROWS(I,0,C->n)inv5(C->D+25*I,C->Di+25*I); } }
