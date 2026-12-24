/* (1/(cfl dt) + w sum l) dU_i = R_i + sum_j [ A_j.S_ij + w l_ij ] dU_j ; symmetric Gauss-Seidel */
#include <math.h>
#include <string.h>
#define F float
void speeds(int n,const int*st,const int*nb,const F*S,const F*q,const F*rho,const F*a,const F*len,F*l){
  for(int i=0;i<n;i++)for(int k=st[i];k<st[i+1];k++){int j=nb[k];const F*s=S+4*k,*x=q+8*i,*y=q+8*j;
    F v=.5f*fabsf((x[4]/rho[i]+y[4]/rho[j])*s[0]+(x[5]/rho[i]+y[5]/rho[j])*s[1]+(x[6]/rho[i]+y[6]/rho[j])*s[2]); l[k]=v+.5f*(a[i]+a[j])*len[k];}}
static inline void lin(const F*q,F rho,F r,F Om,F gm1,F u0,const F*d,F*dq){ /* linearised q from dU */
  F ri=1/rho,Vt=q[2]/r; F ke=.5f*(q[0]*q[0]+q[1]*q[1]+Vt*Vt);
  F dP=gm1*(d[4]-q[0]*d[1]-q[1]*d[2]-Vt*d[3]/r+(ke+u0)*d[0]);
  dq[0]=(d[1]-q[0]*d[0])*ri; dq[1]=(d[2]-q[1]*d[0])*ri; dq[2]=(d[3]-q[2]*d[0])*ri; dq[3]=(d[4]+dP-q[3]*d[0])*ri;
  dq[4]=d[1]; dq[5]=d[2]; dq[6]=d[3]/(r*r)-Om*d[0]; dq[7]=dP; }
void sgs(int n,const int*restrict st,const int*restrict nb,const F*restrict S,const F*restrict l,const F*restrict corner,const F*restrict q,const F*restrict rho,const F*restrict r,F Om,F gm1,const F*restrict u0,
  const F*restrict dt,F cfl,F w,int nsweep,const F*restrict R,const int*restrict iw,const F*restrict proj,const int*restrict hide,F*restrict dU,F*restrict see,F*restrict dq){
  memset(see,0,32L*n); memset(dq,0,32L*n);
  for(int sw=0;sw<2*nsweep;sw++){ int up=!(sw&1);
    for(int ii=0;ii<n;ii++){ int i=up?ii:n-1-ii; F t[8]={0},L=corner[i];
      for(int k=st[i];k<st[i+1];k++){ int j=nb[k]; const F*s=S+4*k,*y=q+8*j,*e=dq+8*j,*d=see+8*j; F wl=w*l[k]; L+=l[k];
        F m=y[4]*s[0]+y[5]*s[1]+y[6]*s[2],dm=e[4]*s[0]+e[5]*s[1]+e[6]*s[2],dP=e[7];
        t[0]+=dm+wl*d[0];
        #pragma omp simd
        for(int c=0;c<4;c++) t[c+1]+=m*e[c]+dm*y[c]+dP*s[c]+wl*d[c+1]; }
      F D=1/(1/(cfl*dt[i])+w*L),*o=dU+8*i; for(int c=0;c<8;c++)o[c]=D*(R[8*i+c]+t[c]);
      if(iw[i]>=0){const F*p=proj+9*iw[i];F mw=Om*o[0]*r[i],x=o[1],y=o[2],z=o[3]/r[i]-mw;o[1]=p[0]*x+p[1]*y+p[2]*z;o[2]=p[3]*x+p[4]*y+p[5]*z;o[3]=r[i]*(mw+p[6]*x+p[7]*y+p[8]*z);}
      if(!hide[i]){memcpy(see+8*i,o,32); lin(q+8*i,rho[i],r[i],Om,gm1,u0[i],o,dq+8*i);} } } }
/* |A| dU for area s (x, r, r*theta parts), each wave at its own speed, entropy and shear at no less than ef of the fastest */
static inline void absA(const F*q,F rho,F a,F r,F Om,F gm1,F u0,const F*s,F ef,const F*d,F*o){
  F sx=s[0],sr=s[1],st=s[2]/r,A=sqrtf(sx*sx+sr*sr+st*st)+1e-30f,ia=1/A; sx*=ia;sr*=ia;st*=ia;
  F Vt=q[2]/r,un=q[0]*sx+q[1]*sr+Vt*st,vn=un-Om*r*st,ke=.5f*(q[0]*q[0]+q[1]*q[1]+Vt*Vt),mt=d[3]/r;
  F dP=gm1*(d[4]-q[0]*d[1]-q[1]*d[2]-Vt*mt+(ke+u0)*d[0]),rdu=d[1]*sx+d[2]*sr+mt*st-un*d[0];
  F l1=fmaxf(fabsf(vn),ef*(fabsf(vn)+a)),l2=fabsf(vn+a),l3=fabsf(vn-a),sm=.5f*(l2+l3)-l1,df=.5f*(l2-l3);
  F c1=(sm*dP/a+df*rdu)/a,c2=sm*rdu+df*dP/a;
  o[0]=A*(l1*d[0]+c1);o[1]=A*(l1*d[1]+q[0]*c1+sx*c2);o[2]=A*(l1*d[2]+q[1]*c1+sr*c2);o[3]=A*(l1*d[3]+r*(Vt*c1+st*c2));o[4]=A*(l1*d[4]+q[3]*c1+un*c2);}
void blocks(int n,const int*st,const int*nb,const F*S,const F*corner,const F*q,const F*rho,const F*a,const F*r,F Om,F gm1,const F*u0,const F*dt,F cfl,F w,F ef,F*Bi){
  for(int i=0;i<n;i++){ double M[5][10]={{0}}; for(int c=0;c<5;c++){F e[5]={0},o[5];e[c]=1; for(int k=st[i];k<st[i+1];k++){absA(q+8*i,rho[i],a[i],r[i],Om,gm1,u0[i],S+4*k,ef,e,o);for(int m=0;m<5;m++)M[m][c]+=w*o[m];} M[c][c]+=1/(cfl*dt[i])+w*corner[i]; M[c][5+c]=1;}
    for(int c=0;c<5;c++){int b=c;for(int m=c+1;m<5;m++)if(fabs(M[m][c])>fabs(M[b][c]))b=m; if(b!=c)for(int k=0;k<10;k++){double t=M[c][k];M[c][k]=M[b][k];M[b][k]=t;} double v=1/M[c][c];for(int k=0;k<10;k++)M[c][k]*=v;for(int m=0;m<5;m++)if(m!=c){double g=M[m][c];for(int k=0;k<10;k++)M[m][k]-=g*M[c][k];}}
    for(int m=0;m<5;m++)for(int c=0;c<5;c++)Bi[25L*i+5*m+c]=M[m][5+c];}}
void sgsb(int n,const int*st,const int*nb,const F*S,const F*q,const F*rho,const F*a,const F*r,F Om,F gm1,const F*u0,F w,F ef,int nsweep,const F*R,const int*iw,const F*proj,const int*hide,const F*Bi,F*restrict dU,F*restrict see,F*restrict dq){
  memset(see,0,32L*n); memset(dq,0,32L*n);
  for(int sw=0;sw<2*nsweep;sw++){ int up=!(sw&1);
    for(int ii=0;ii<n;ii++){ int i=up?ii:n-1-ii; F t[8]; for(int c=0;c<8;c++)t[c]=R[8*i+c];
      for(int k=st[i];k<st[i+1];k++){ int j=nb[k]; const F*s=S+4*k,*y=q+8*j,*e=dq+8*j,*d=see+8*j; F g[5];
        F m=y[4]*s[0]+y[5]*s[1]+y[6]*s[2],dm=e[4]*s[0]+e[5]*s[1]+e[6]*s[2],dP=e[7]; absA(y,rho[j],a[j],r[j],Om,gm1,u0[j],s,ef,d,g);
        t[0]+=dm+w*g[0]; for(int c=0;c<4;c++) t[c+1]+=m*e[c]+dm*y[c]+dP*s[c]+w*g[c+1]; }
      F*o=dU+8*i; const F*B=Bi+25L*i; for(int m=0;m<5;m++){F v=0;for(int c=0;c<5;c++)v+=B[5*m+c]*t[c];o[m]=v;} o[5]=o[6]=o[7]=0;
      if(iw[i]>=0){const F*p=proj+9*iw[i];F mw=Om*o[0]*r[i],x=o[1],yy=o[2],z=o[3]/r[i]-mw;o[1]=p[0]*x+p[1]*yy+p[2]*z;o[2]=p[3]*x+p[4]*yy+p[5]*z;o[3]=r[i]*(mw+p[6]*x+p[7]*yy+p[8]*z);}
      if(!hide[i]){memcpy(see+8*i,o,32); lin(q+8*i,rho[i],r[i],Om,gm1,u0[i],o,dq+8*i);} } } }
void sgsh(int n,const int*st,const int*nb,const F*S,const F*q,const F*rho,const F*a,const F*r,F Om,F gm1,const F*u0,F w,F ef,int nsweep,const F*R,const int*iw,const F*proj,const int*hide,const F*Bi,F*restrict low,F*restrict dU,F*restrict see,F*restrict dq){
  memset(see,0,32L*n); memset(dq,0,32L*n);
  for(int sw=0;sw<2*nsweep;sw++){ int up=!(sw&1);
    for(int ii=0;ii<n;ii++){ int i=up?ii:n-1-ii; F t[8]; for(int c=0;c<8;c++)t[c]=up?R[8*i+c]:low[8*i+c];
      for(int k=st[i];k<st[i+1];k++){ int j=nb[k]; if(up?j>i:j<i)continue; const F*s=S+4*k,*y=q+8*j,*e=dq+8*j,*d=see+8*j; F g[5];
        F m=y[4]*s[0]+y[5]*s[1]+y[6]*s[2],dm=e[4]*s[0]+e[5]*s[1]+e[6]*s[2],dP=e[7]; absA(y,rho[j],a[j],r[j],Om,gm1,u0[j],s,ef,d,g);
        t[0]+=dm+w*g[0]; for(int c=0;c<4;c++) t[c+1]+=m*e[c]+dm*y[c]+dP*s[c]+w*g[c+1]; }
      if(up)memcpy(low+8*i,t,32); F*o=dU+8*i; const F*B=Bi+25L*i; for(int m=0;m<5;m++){F v=0;for(int c=0;c<5;c++)v+=B[5*m+c]*t[c];o[m]=v;} o[5]=o[6]=o[7]=0;
      if(iw[i]>=0){const F*p=proj+9*iw[i];F mw=Om*o[0]*r[i],x=o[1],yy=o[2],z=o[3]/r[i]-mw;o[1]=p[0]*x+p[1]*yy+p[2]*z;o[2]=p[3]*x+p[4]*yy+p[5]*z;o[3]=r[i]*(mw+p[6]*x+p[7]*yy+p[8]*z);}
      if(!hide[i]){memcpy(see+8*i,o,32); lin(q+8*i,rho[i],r[i],Om,gm1,u0[i],o,dq+8*i);} } } }
/* ---- multigrid on the linear equations: (D - M) x = b, 5x5 blocks, column-major, M padded by 3 floats at the end ---- */
#include <immintrin.h>
typedef struct{int n;const int*st,*nb;F*M,*D,*Di;const int*g;F*x,*b,*r;const int*em;}Lev; /* g: group of a node or -1, em: coarse block of an edge, -1-I if inside group I, INT_MIN if dropped */
void inv5(const F*A,F*B){double M[5][10]={{0}};for(int m=0;m<5;m++){for(int c=0;c<5;c++)M[m][c]=A[5*c+m];M[m][5+m]=1;}
  for(int c=0;c<5;c++){int b=c;for(int m=c+1;m<5;m++)if(fabs(M[m][c])>fabs(M[b][c]))b=m;if(b!=c)for(int k=0;k<10;k++){double t=M[c][k];M[c][k]=M[b][k];M[b][k]=t;}double v=1/M[c][c];for(int k=0;k<10;k++)M[c][k]*=v;for(int m=0;m<5;m++)if(m!=c){double g=M[m][c];for(int k=0;k<10;k++)M[m][k]-=g*M[c][k];}}
  for(int m=0;m<5;m++)for(int c=0;c<5;c++)B[5*c+m]=M[m][5+c];}
static void Pi(const F*p,F r,F Om,F*o){F mw=Om*o[0]*r,x=o[1],y=o[2],z=o[3]/r-mw;o[1]=p[0]*x+p[1]*y+p[2]*z;o[2]=p[3]*x+p[4]*y+p[5]*z;o[3]=r*(mw+p[6]*x+p[7]*y+p[8]*z);}
void projR(int n,const int*iw,const F*proj,const F*r,F Om,F*R){for(int i=0;i<n;i++)if(iw[i]>=0)Pi(proj+9*iw[i],r[i],Om,R+8*i);}
void assemble(Lev*L,const F*S,const F*q,const F*rho,const F*a,const F*r,F Om,F gm1,const F*u0,const F*dt,F cfl,F w,F ef,const int*iw,const F*proj,const int*hide){
  for(int i=0;i<L->n;i++){ const F*pi=iw[i]>=0?proj+9*iw[i]:0; F*D=L->D+25L*i; memset(D,0,100);
    for(int c=0;c<5;c++){ F e[8]={0},o[8]={0},v[5]; e[c]=1; if(pi)Pi(pi,r[i],Om,e);
      for(int k=L->st[i];k<L->st[i+1];k++){absA(q+8*i,rho[i],a[i],r[i],Om,gm1,u0[i],S+4*k,ef,e,v);for(int m=0;m<5;m++)o[m]+=w*v[m];} for(int m=0;m<5;m++)o[m]+=e[m]/(cfl*dt[i]);
      if(pi)Pi(pi,r[i],Om,o); for(int m=0;m<5;m++)D[5*c+m]=o[m]; }
    if(pi){F s=.1f*D[0];for(int c=0;c<5;c++){F e[8]={0};e[c]=1;Pi(pi,r[i],Om,e);for(int m=0;m<5;m++)D[5*c+m]+=s*((m==c)-e[m]);}}
    for(int k=L->st[i];k<L->st[i+1];k++){int j=L->nb[k];F*M=L->M+25L*k; if(hide[j]){memset(M,0,100);continue;} const F*s=S+4*k,*y=q+8*j,*pj=iw[j]>=0?proj+9*iw[j]:0;
      for(int c=0;c<5;c++){F d[8]={0},e[8],g[5],t[8]={0};d[c]=1;if(pj)Pi(pj,r[j],Om,d);lin(y,rho[j],r[j],Om,gm1,u0[j],d,e);absA(y,rho[j],a[j],r[j],Om,gm1,u0[j],s,ef,d,g);
        F m=y[4]*s[0]+y[5]*s[1]+y[6]*s[2],dm=e[4]*s[0]+e[5]*s[1]+e[6]*s[2],dP=e[7]; t[0]=dm+w*g[0];for(int h=0;h<4;h++)t[h+1]=m*e[h]+dm*y[h]+dP*s[h]+w*g[h+1]; if(pi)Pi(pi,r[i],Om,t); for(int h=0;h<5;h++)M[5*c+h]=t[h];}}
    inv5(D,L->Di+25L*i);}}
void galerkin(const Lev*A,Lev*B){ memset(B->D,0,100L*B->n);memset(B->M,0,100L*B->st[B->n]);
  for(int i=0;i<A->n;i++){int I=A->g[i];if(I<0)continue;for(int m=0;m<25;m++)B->D[25L*I+m]+=A->D[25L*i+m];
    for(int k=A->st[i];k<A->st[i+1];k++){int e=A->em[k];const F*M=A->M+25L*k;if(e>=0){F*T=B->M+25L*e;for(int m=0;m<25;m++)T[m]+=M[m];}else if(e>-2000000000){F*T=B->D+25L*(-1-e);for(int m=0;m<25;m++)T[m]-=M[m];}}}
  for(int I=0;I<B->n;I++)inv5(B->D+25L*I,B->Di+25L*I);}
static inline __m256 mv(__m256 t,const F*M,const F*x){for(int c=0;c<5;c++)t=_mm256_fmadd_ps(_mm256_loadu_ps(M+5*c),_mm256_broadcast_ss(x+c),t);return t;}
static inline void dsolve(const Lev*L,int i,__m256 t){F v[8] __attribute__((aligned(32)));_mm256_store_ps(v,t);F w[8];memcpy(w,L->Di+25L*i+20,20);w[5]=w[6]=w[7]=0;
  __m256 o=_mm256_mul_ps(_mm256_loadu_ps(w),_mm256_broadcast_ss(v+4));for(int c=0;c<4;c++)o=_mm256_fmadd_ps(_mm256_loadu_ps(L->Di+25L*i+5*c),_mm256_broadcast_ss(v+c),o);_mm256_storeu_ps(L->x+8*i,o);}
static void sweep(Lev*L,int up){for(int q=0;q<L->n;q++){int i=up?q:L->n-1-q;__m256 t=_mm256_loadu_ps(L->b+8*i);for(int k=L->st[i];k<L->st[i+1];k++)t=mv(t,L->M+25L*k,L->x+8*L->nb[k]);dsolve(L,i,t);}}
static void sweep0(Lev*L){ /* forward from zero, then what is left */
  for(int i=0;i<L->n;i++){__m256 t=_mm256_loadu_ps(L->b+8*i);for(int k=L->st[i];k<L->st[i+1]&&L->nb[k]<i;k++)t=mv(t,L->M+25L*k,L->x+8*L->nb[k]);dsolve(L,i,t);}}
static void resid(Lev*L,int half){for(int i=0;i<L->n;i++){__m256 t=half?_mm256_setzero_ps():_mm256_loadu_ps(L->b+8*i);if(!half){F v[8]={0};const F*D=L->D+25L*i;for(int c=0;c<5;c++)for(int m=0;m<5;m++)v[m]+=D[5*c+m]*L->x[8*i+c];t=_mm256_sub_ps(t,_mm256_loadu_ps(v));}
    for(int k=L->st[i];k<L->st[i+1];k++)if(!half||L->nb[k]>i)t=mv(t,L->M+25L*k,L->x+8*L->nb[k]);_mm256_storeu_ps(L->r+8*i,t);}}
void cycle(Lev*L,int nl,int gam,F om,int nu,int zero){ /* x from b; zero: x is taken as zero */
  if(nl==1){memset(L->x,0,32L*L->n);for(int k=0;k<10;k++){sweep(L,1);sweep(L,0);}return;}
  if(zero){sweep0(L);for(int k=1;k<nu;k++){sweep(L,0);sweep(L,1);}resid(L,nu==1);}else{for(int k=0;k<nu;k++){sweep(L,1);if(k<nu-1)sweep(L,0);}resid(L,0);}
  Lev*B=L+1;memset(B->b,0,32L*B->n);for(int i=0;i<L->n;i++){int I=L->g[i];if(I>=0)for(int m=0;m<5;m++)B->b[8*I+m]+=L->r[8*i+m];}
  for(int k=0;k<gam;k++)cycle(B,nl-1,gam,om,nu,k==0);
  for(int i=0;i<L->n;i++){int I=L->g[i];if(I>=0)for(int m=0;m<5;m++)L->x[8*i+m]+=om*B->x[8*I+m];}
  for(int k=0;k<nu;k++){sweep(L,0);if(k<nu-1)sweep(L,1);}}
void sgsM(Lev*L,int ns){memset(L->x,0,32L*L->n);for(int k=0;k<ns;k++){sweep(L,1);sweep(L,0);}}
double rnorm(Lev*L){resid(L,0);double s=0;for(int i=0;i<L->n;i++)for(int m=0;m<5;m++)s+=(double)L->r[8*i+m]*L->r[8*i+m];return sqrt(s);}
/* pair each node with the free neighbour it is tied to most; returns the number of groups */
int pairup(int n,const int*st,const int*nb,const F*w,F th,const int*skip,int*g){int ng=0;for(int i=0;i<n;i++)g[i]=skip&&skip[i]?-1:-2;
  for(int i=0;i<n;i++)if(g[i]==-2){F mx=0,best=0;int jb=-1;for(int k=st[i];k<st[i+1];k++){int j=nb[k];if(g[j]==-1)continue;if(w[k]>mx)mx=w[k];if(g[j]==-2&&j!=i&&w[k]>best){best=w[k];jb=j;}}
    g[i]=ng;if(jb>=0&&best>=th*mx)g[jb]=ng;ng++;}return ng;}
void inv5x(int n,const F*A,F*B){for(int i=0;i<n;i++)inv5(A+25L*i,B+25L*i);}
