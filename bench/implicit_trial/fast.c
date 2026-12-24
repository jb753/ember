/* Fine level of the linear multigrid without stored blocks. For state j and area S (x, r, r*theta parts) into i,
     M_ij = al I + X_j (e u + g1 p_j) + Y (e p_j + g2 u),   u.d = Sx d1 + Sr d2 + R d3/r^2 - un d0,  p.d = dP,
     X = (1, Vx, Vr, r Vt, ho),  Y = (0, Sx, Sr, R, un).
   Lanes of x: d3 d0 d1 d2 d3/r^2 d4 dP -.  Lanes of an edge: -un Sx Sr R al e g1 g2. */
#include <immintrin.h>
#include <math.h>
#include <string.h>
#define F float
#define V8 __m256
typedef struct{int n;const int*st,*nb;F*M,*D,*Di;const int*g;F*x,*b,*r;const int*em;}Lev;
typedef struct{int n;const int*st,*mid,*nb,*rev,*g,*emT,*iw,*hide;const F*proj;F*E,*Di,*X,*p,*x;const F*b;}Fine;
void cycle(Lev*L,int nl,int gam,F om,int nu,int zero); void inv5x(int n,const F*A,F*B);
static void Pi(const F*p,F r,F Om,F*o){F mw=Om*o[0]*r,x=o[1],y=o[2],z=o[3]/r-mw;o[1]=p[0]*x+p[1]*y+p[2]*z;o[2]=p[3]*x+p[4]*y+p[5]*z;o[3]=r*(mw+p[6]*x+p[7]*y+p[8]*z);}
static void PiT(const F*p,F r,F Om,F*v){F w[5];for(int c=0;c<5;c++){F e[8]={0};e[c]=1;Pi(p,r,Om,e);F s=0;for(int m=0;m<5;m++)s+=v[m]*e[m];w[c]=s;}memcpy(v,w,20);} /* row times projection */
#define NB 8
static const F EYE[5][8] __attribute__((aligned(32)))={{1},{0,1},{0,0,1},{0,0,0,1},{0,0,0,0,1}};
static void invert(int m,F A[5][5][NB],F B[5][5][NB]){ /* Gauss-Jordan on eight at once; no pivoting, as the diagonal leads */
  (void)m; for(int i=0;i<5;i++)for(int j=0;j<5;j++)for(int q=0;q<NB;q++)B[i][j][q]=i==j;
  for(int c=0;c<5;c++){F v[NB];for(int q=0;q<NB;q++)v[q]=1/A[c][c][q];
    for(int k=c+1;k<5;k++)for(int q=0;q<NB;q++)A[c][k][q]*=v[q]; for(int k=0;k<=c;k++)for(int q=0;q<NB;q++)B[c][k][q]*=v[q];
    for(int i=0;i<5;i++)if(i!=c){F g[NB];for(int q=0;q<NB;q++)g[q]=A[i][c][q];
      for(int k=c+1;k<5;k++)for(int q=0;q<NB;q++)A[i][k][q]-=g[q]*A[c][k][q]; for(int k=0;k<=c;k++)for(int q=0;q<NB;q++)B[i][k][q]-=g[q]*B[c][k][q];}}}
void build(Fine*L,Lev*C,const F*restrict q,const F*restrict rho,const F*restrict a,const F*restrict r,F Om,F gm1,const F*restrict u0,const F*restrict dt,F cfl,F w,F ef,const F*kv,const F*wd){ /* kv: strength of the viscous link on each edge, in the order of E; wd: wall drag over speed; or 0 */
  memset(C->D,0,100L*C->n);memset(C->M,0,100L*C->st[C->n]);
  F A[5][5][NB],B[5][5][NB];
  for(int j0=0;j0<L->n;j0+=NB){ int m=L->n-j0<NB?L->n-j0:NB; if(m<NB)for(int i=0;i<5;i++)for(int c=0;c<5;c++)for(int z=m;z<NB;z++)A[i][c][z]=i==c;
    for(int z=0;z<m;z++){ int j=j0+z,nl=L->st[j+1]-L->st[j],ne=nl+L->mid[j+1]-L->mid[j],at[64]; for(int k=0;k<ne;k++)at[k]=k<nl?L->st[j]+k:L->mid[j]+k-nl; const F*y=q+8*j; F Vx=y[0],Vr=y[1],rVt=y[2],ho=y[3],ir2=1/(r[j]*r[j]),W=rVt*ir2,ia=1/a[j],aj=a[j];
      F ke=.5f*(Vx*Vx+Vr*Vr+rVt*rVt*ir2),*X=L->X+8L*j,*p=L->p+8L*j; X[0]=rVt;X[1]=1;X[2]=Vx;X[3]=Vr;X[4]=0;X[5]=ho;X[6]=X[7]=0;
      p[0]=gm1*(ke+u0[j]);p[1]=-gm1*Vx;p[2]=-gm1*Vr;p[3]=-gm1*W;p[4]=gm1;p[5]=ir2;p[6]=p[7]=0;
      F sx[64],sr[64],sR[64],un[64],al[64],e[64],g1[64],g2[64];
      for(int k=0;k<ne;k++){const F*Ej=L->E+8L*at[k];sx[k]=Ej[1];sr[k]=Ej[2];sR[k]=Ej[3];}
      F s1=0,sg=0,fx=0,fr=0,fR=0,xx=0,xr=0,xR=0,rr=0,rR=0,RR=0;
      #pragma omp simd reduction(+:s1,sg,fx,fr,fR,xx,xr,xR,rr,rR,RR)
      for(int k=0;k<ne;k++){ F ar2=sx[k]*sx[k]+sr[k]*sr[k]+sR[k]*sR[k]*ir2+1e-30f,ar=sqrtf(ar2),iar=1/ar,u=Vx*sx[k]+Vr*sr[k]+W*sR[k],vS=u-Om*sR[k],v=vS*iar,av=fabsf(v);
        F l1=fmaxf(av,ef*(av+aj)),l2=fabsf(v+aj),l3=fabsf(v-aj),sm=.5f*(l2+l3)-l1,df=.5f*(l2-l3)*w*ia,G2=w*sm*iar,G1=w*sm*ar*ia*ia,al1=w*ar*l1;
        s1+=al1;sg+=G1;fx+=df*sx[k];fr+=df*sr[k];fR+=df*sR[k];xx+=G2*sx[k]*sx[k];xr+=G2*sx[k]*sr[k];xR+=G2*sx[k]*sR[k];rr+=G2*sr[k]*sr[k];rR+=G2*sr[k]*sR[k];RR+=G2*sR[k]*sR[k];
        F vi=kv?kv[at[k]]/rho[j]:0;s1+=vi;un[k]=u;al[k]=al1-vS+vi;e[k]=1-df;g1[k]=G1;g2[k]=G2;} /* of the edge the other way, where S and the flux change sign */
      /* diagonal: s1 I + X (f.G + sg p) + H (f p + T G), G = rows of u by area, H = columns of Y */
      F G[3][5]={{-Vx,1,0,0,0},{-Vr,0,1,0,0},{-W,0,0,ir2,0}},H[5][3]={{0,0,0},{1,0,0},{0,1,0},{0,0,1},{Vx,Vr,W}},f[3]={fx,fr,fR},T[3][3]={{xx,xr,xR},{xr,rr,rR},{xR,rR,RR}},Xs[5]={1,Vx,Vr,rVt,ho},R1[5],R3[3][5],D[5][5];
      for(int c=0;c<5;c++){R1[c]=sg*p[c]+f[0]*G[0][c]+f[1]*G[1][c]+f[2]*G[2][c];for(int h=0;h<3;h++)R3[h][c]=f[h]*p[c]+T[h][0]*G[0][c]+T[h][1]*G[1][c]+T[h][2]*G[2][c];}
      for(int i=0;i<5;i++)for(int c=0;c<5;c++)D[i][c]=Xs[i]*R1[c]+H[i][0]*R3[0][c]+H[i][1]*R3[1][c]+H[i][2]*R3[2][c]; for(int c=0;c<5;c++)D[c][c]+=s1+1/(cfl*dt[j]); if(wd)for(int c=1;c<4;c++)D[c][c]+=wd[j]/rho[j];
      const F*pj=L->iw[j]>=0?L->proj+9*L->iw[j]:0;
      if(pj){ for(int i=0;i<5;i++)PiT(pj,r[j],Om,D[i]); for(int c=0;c<5;c++){F t[5];for(int i=0;i<5;i++)t[i]=D[i][c];Pi(pj,r[j],Om,t);for(int i=0;i<5;i++)D[i][c]=t[i];}
        F s=.1f*D[0][0];for(int c=0;c<5;c++){F t[5]={0};t[c]=1;Pi(pj,r[j],Om,t);for(int i=0;i<5;i++)D[i][c]+=s*((i==c)-t[i]);} }
      for(int i=0;i<5;i++)for(int c=0;c<5;c++)A[i][c][z]=D[i][c];
      int I=L->g[j]; if(I>=0){F*T5=C->D+25L*I;for(int c=0;c<5;c++)for(int i=0;i<5;i++)T5[5*c+i]+=D[i][c];}
      if(L->hide[j]){for(int k=0;k<ne;k++){F*o=L->E+8L*L->rev[at[k]];o[4]=o[5]=o[6]=o[7]=0;}continue;}
      F Xa[8]={1,Vx,Vr,rVt,ho,0,0,0}; V8 Xv=_mm256_loadu_ps(Xa); F ps[5]; memcpy(ps,p,20); F prj[5]; memcpy(prj,p,20); if(pj)PiT(pj,r[j],Om,prj);
      int nt=0,to[64]; F ac[64][12] __attribute__((aligned(16)));
      for(int k=0;k<ne;k++){ F*o=L->E+8L*L->rev[at[k]]; o[0]=un[k];o[4]=al[k];o[5]=e[k];o[6]=g1[k];o[7]=g2[k];
        int em=L->emT[at[k]]; if(em<-2000000000)continue; F Sx=-sx[k],Sr=-sr[k],SR=-sR[k],U=-un[k],u[5]={-U,Sx,Sr,SR*ir2,0},Y[8]={0,Sx,Sr,SR,U,0,0,0}; int i=L->nb[at[k]]; const F*pi=L->iw[i]>=0?L->proj+9*L->iw[i]:0;
        F sg2=em>=0?1:-1,*T5=em>=0?C->M+25L*em:C->D+25L*(-1-em);
        if(!pi&&!pj){ int h=0;while(h<nt&&to[h]!=em)h++; if(h==nt){to[nt++]=em;memset(ac[h],0,sizeof ac[h]);}
          F*q8=ac[h]; const F ek=e[k],gk=g2[k],qx=gk*Sx,qr=gk*Sr; q8[0]+=al[k];q8[1]+=ek*Sx;q8[2]+=ek*Sr;q8[3]+=ek*SR;q8[4]+=g1[k];q8[5]+=qx*Sx;q8[6]+=qx*Sr;q8[7]+=qx*SR;q8[8]+=qr*Sr;q8[9]+=qr*SR;q8[10]+=gk*SR*SR; }
        else { F X2[8]={1,Vx,Vr,rVt,ho}; if(pj)PiT(pj,r[j],Om,u); if(pi){Pi(pi,r[i],Om,X2);Pi(pi,r[i],Om,Y);}
          for(int c=0;c<5;c++){F d[8]={0};d[c]=al[k];if(pj)Pi(pj,r[j],Om,d);if(pi)Pi(pi,r[i],Om,d);F c1=e[k]*u[c]+g1[k]*prj[c],c2=e[k]*prj[c]+g2[k]*u[c];for(int h=0;h<5;h++)T5[5*c+h]+=sg2*(d[h]+X2[h]*c1+Y[h]*c2);} } }
      for(int h=0;h<nt;h++){ const F*A8=ac[h]; F sg2=to[h]>=0?1:-1,*T5=to[h]>=0?C->M+25L*to[h]:C->D+25L*(-1-to[h]); V8 sv=_mm256_set1_ps(sg2),t[5];
        const V8 P=_mm256_setr_ps(p[0],p[1],p[2],p[3],p[4],0,0,0),Gx=_mm256_setr_ps(-Vx,1,0,0,0,0,0,0),Gr=_mm256_setr_ps(-Vr,0,1,0,0,0,0,0),GR=_mm256_setr_ps(-W,0,0,ir2,0,0,0,0);
        const V8 Hx=_mm256_setr_ps(0,1,0,0,Vx,0,0,0),Hr=_mm256_setr_ps(0,0,1,0,Vr,0,0,0),HR=_mm256_setr_ps(0,0,0,1,W,0,0,0);
        #define B1(z) _mm256_set1_ps(z)
        #define ROW(a0,a1,a2,a3) _mm256_fmadd_ps(B1(a0),P,_mm256_fmadd_ps(B1(a1),Gx,_mm256_fmadd_ps(B1(a2),Gr,_mm256_mul_ps(B1(a3),GR))))
        F R[4][8] __attribute__((aligned(32))); _mm256_store_ps(R[0],_mm256_mul_ps(sv,ROW(A8[4],A8[1],A8[2],A8[3]))); _mm256_store_ps(R[1],_mm256_mul_ps(sv,ROW(A8[1],A8[5],A8[6],A8[7])));
        _mm256_store_ps(R[2],_mm256_mul_ps(sv,ROW(A8[2],A8[6],A8[8],A8[9]))); _mm256_store_ps(R[3],_mm256_mul_ps(sv,ROW(A8[3],A8[7],A8[9],A8[10]))); V8 av=B1(sg2*A8[0]);
        #pragma GCC unroll 5
        for(int c=0;c<5;c++){V8 y1=_mm256_fmadd_ps(Xv,_mm256_broadcast_ss(R[0]+c),_mm256_loadu_ps(T5+5*c)),y2=_mm256_mul_ps(Hx,_mm256_broadcast_ss(R[1]+c));y1=_mm256_fmadd_ps(Hr,_mm256_broadcast_ss(R[2]+c),y1);y2=_mm256_fmadd_ps(HR,_mm256_broadcast_ss(R[3]+c),y2);t[c]=_mm256_add_ps(y1,_mm256_fmadd_ps(_mm256_load_ps(EYE[c]),av,y2));}
        for(int c=0;c<5;c++)_mm256_storeu_ps(T5+5*c,t[c]); }
    }
    invert(m,A,B);
    for(int z=0;z<m;z++){int j=j0+z;const F*p=L->p+8L*j;F d[5][5];for(int i=0;i<5;i++)for(int c=0;c<5;c++)d[i][c]=B[i][c][z]; if(L->iw[j]>=0)for(int i=0;i<5;i++)PiT(L->proj+9*L->iw[j],r[j],Om,d[i]);
      F*o=L->Di+40L*j;for(int c=0;c<5;c++){F*h=o+8*c;h[0]=d[3][c];h[1]=d[0][c];h[2]=d[1][c];h[3]=d[2][c];h[4]=d[3][c]*p[5];h[5]=d[4][c];h[6]=p[0]*d[0][c]+p[1]*d[1][c]+p[2]*d[2][c]+p[3]*d[3][c]+p[4]*d[4][c];h[7]=0;}}
  }
  inv5x(C->n,C->D,C->Di); }
/* sum of M_ij x_j over edges k0 to k1, in the lanes of x */
#ifndef PF
#define PF 40
#endif
#ifndef REV
#define REV 1
#endif
static inline __attribute__((always_inline)) V8 gather(const Fine*L,long k0,long k1,long h0,long h1,const int DOWN){ V8 tx=_mm256_setzero_ps(),ta=tx;__m128 ty=_mm_setzero_ps();  const F*x=L->x,*Xn=L->X;const int*nb=L->nb;
  for(int part=0;part<2;part++,k0=h0,k1=h1)
  for(long q=k0;q<k1;q++){long k=DOWN?k0+k1-1-q:q;const F*E=L->E+8*k;if(PF)_mm_prefetch((const char*)(DOWN?E-PF*8:E+PF*8),_MM_HINT_T0);long j=8L*nb[k];__m128 el=_mm_load_ps(E);__m128 u=_mm_dp_ps(el,_mm_loadu_ps(x+j+1),0xF1);__m128 eh=_mm_load_ss(E+5),dP=_mm_load_ss(x+j+6);
    __m128 cx=_mm_fmadd_ss(eh,u,_mm_mul_ss(_mm_load_ss(E+6),dP)),cy=_mm_fmadd_ss(eh,dP,_mm_mul_ss(_mm_load_ss(E+7),u));
    ta=_mm256_fmadd_ps(_mm256_broadcast_ss(E+4),_mm256_load_ps(x+j),ta);tx=_mm256_fmadd_ps(_mm256_broadcastss_ps(cx),_mm256_load_ps(Xn+j),tx);ty=_mm_fmadd_ps(_mm_broadcastss_ps(cy),el,ty);}
  /* ty = -un Sx Sr R: to lanes 5 (sign changed), 2, 3, 0 */
  F y[4] __attribute__((aligned(16)));_mm_store_ps(y,ty); V8 yy=_mm256_setr_ps(y[3],0,y[1],y[2],0,-y[0],0,0); return _mm256_add_ps(_mm256_add_ps(ta,tx),yy);}
static inline void solve(const Fine*L,int i,V8 t){F v[8] __attribute__((aligned(32)));_mm256_store_ps(v,t);const F*D=L->Di+40L*i;static const int at[5]={1,2,3,0,5};
  V8 o=_mm256_mul_ps(_mm256_load_ps(D),_mm256_broadcast_ss(v+at[0]));V8 o2=_mm256_mul_ps(_mm256_load_ps(D+8),_mm256_broadcast_ss(v+at[1]));o=_mm256_fmadd_ps(_mm256_load_ps(D+16),_mm256_broadcast_ss(v+at[2]),o);o2=_mm256_fmadd_ps(_mm256_load_ps(D+24),_mm256_broadcast_ss(v+at[3]),o2);o=_mm256_fmadd_ps(_mm256_load_ps(D+32),_mm256_broadcast_ss(v+at[4]),o);
  _mm256_store_ps(L->x+8L*i,_mm256_add_ps(o,o2));}
int GAM=1,GAM1=0; /* 2 for a W-cycle; GAM1 visits of the first coarse level if not 0 */
void vcycle(Fine*L,Lev*C,int nl,const F*r,F Om,int first){ /* L->b in lanes as L->x */
  int n=L->n;const int*st=L->st,*mid=L->mid;
  if(first)for(int i=0;i<n;i++)solve(L,i,_mm256_add_ps(_mm256_load_ps(L->b+8L*i),gather(L,st[i],st[i+1],0,0,0)));
  memset(C->b,0,32L*C->n);
  for(int i=0;i<n;i++){int I=L->g[i];if(I<0)continue;F t[8] __attribute__((aligned(32)));_mm256_store_ps(t,gather(L,mid[i],mid[i+1],0,0,0));F o[5]={t[1],t[2],t[3],t[0],t[5]};if(L->iw[i]>=0)Pi(L->proj+9*L->iw[i],r[i],Om,o);F*B=C->b+8L*I;for(int m=0;m<5;m++)B[m]+=o[m];}
  for(int k=0;k<(GAM1?GAM1:GAM);k++)cycle(C,nl-1,GAM,1.f,1,k==0);
  for(int i=0;i<n;i++){int I=L->g[i];if(I<0)continue;F o[5];memcpy(o,C->x+8L*I,20);if(L->iw[i]>=0)Pi(L->proj+9*L->iw[i],r[i],Om,o);const F*p=L->p+8L*i;F*x=L->x+8L*i;x[1]+=o[0];x[2]+=o[1];x[3]+=o[2];x[0]+=o[3];x[4]+=o[3]*p[5];x[5]+=o[4];x[6]+=p[0]*o[0]+p[1]*o[1]+p[2]*o[2]+p[3]*o[3]+p[4]*o[4];}
  for(int i=n-1;i>=0;i--)solve(L,i,_mm256_add_ps(_mm256_load_ps(L->b+8L*i),gather(L,mid[i],mid[i+1],st[i],st[i+1],REV))); }
void run(Fine*L,Lev*C,int nl,const F*restrict R,const F*r,F Om,F*restrict b,F*restrict dU){ L->b=b; const __m256i in=_mm256_setr_epi32(3,0,1,2,5,4,6,7),out=_mm256_setr_epi32(1,2,3,0,5,7,7,7);
  for(long i=0;i<L->n;i++)_mm256_store_ps(b+8*i,_mm256_permutevar8x32_ps(_mm256_loadu_ps(R+8*i),in)); vcycle(L,C,nl,r,Om,1);
  for(long i=0;i<L->n;i++)_mm256_storeu_ps(dU+8*i,_mm256_permutevar8x32_ps(_mm256_load_ps(L->x+8*i),out)); }
/* As run, with the residual raised by k delta / dt and the change limited and added to U */
void step(Fine*L,Lev*C,int nl,const F*restrict R,const F*restrict delta,const F*restrict dt,F k,const F*r,F Om,F*restrict b,F*restrict U,F dampin){ L->b=b; const __m256i in=_mm256_setr_epi32(3,0,1,2,5,4,6,7),out=_mm256_setr_epi32(1,2,3,0,5,7,7,7);
  for(long i=0;i<L->n;i++)_mm256_store_ps(b+8*i,_mm256_permutevar8x32_ps(_mm256_fmadd_ps(_mm256_loadu_ps(delta+8*i),_mm256_set1_ps(k/dt[i]),_mm256_loadu_ps(R+8*i)),in));
  vcycle(L,C,nl,r,Om,1); double t[5]={0};
  for(long i=0;i<L->n;i++){const F*x=L->x+8*i;t[0]+=fabsf(x[1]);t[1]+=fabsf(x[2]);t[2]+=fabsf(x[3]);t[3]+=fabsf(x[0]);t[4]+=fabsf(x[5]);}
  F m[5];for(int c=0;c<5;c++)m[c]=dampin>0&&t[c]>0?(F)(L->n/(t[c]*dampin)):0;
  for(long i=0;i<L->n;i++){const F*x=L->x+8*i;F a=fmaxf(fmaxf(fmaxf(fabsf(x[1])*m[0],fabsf(x[2])*m[1]),fmaxf(fabsf(x[3])*m[2],fabsf(x[0])*m[3])),fabsf(x[5])*m[4]);
    _mm256_storeu_ps(U+8*i,_mm256_fmadd_ps(_mm256_set1_ps(1/(1+a)),_mm256_permutevar8x32_ps(_mm256_load_ps(x),out),_mm256_loadu_ps(U+8*i)));} }
