/* The cycle of fast.c with its nodes taken in any order: at[k] is the k-th, rank its inverse. For checking gridin.c */
#include "fast.c"
static V8 some(const Fine*L,int i,const int*rank,int later){ F keep[2][8] __attribute__((aligned(32)));V8 t=_mm256_setzero_ps();for(int h=0;h<2;h++){long a=h?L->mid[i]:L->st[i],b=h?L->mid[i+1]:L->st[i+1];for(long k=a;k<b;k++)if(!later||rank[L->nb[k]]>rank[i])t=_mm256_add_ps(t,gather(L,k,k+1,0,0,0));}return t;}
void ordered(Fine*L,Lev*C,int nl,const F*R,const F*r,F Om,F*b,F*dU,const int*at,const int*rank){ L->b=b;int n=L->n; const __m256i in=_mm256_setr_epi32(3,0,1,2,5,4,6,7),out=_mm256_setr_epi32(1,2,3,0,5,7,7,7);
  for(long i=0;i<n;i++)_mm256_store_ps(b+8*i,_mm256_permutevar8x32_ps(_mm256_loadu_ps(R+8*i),in)); memset(L->x,0,32L*n);
  for(int k=0;k<n;k++)solve(L,at[k],_mm256_add_ps(_mm256_load_ps(b+8L*at[k]),some(L,at[k],rank,0))); memset(C->b,0,32L*C->n);
  for(int i=0;i<n;i++){int I=L->g[i];if(I<0)continue;F t[8] __attribute__((aligned(32)));_mm256_store_ps(t,some(L,i,rank,1));F o[5]={t[1],t[2],t[3],t[0],t[5]};if(L->iw[i]>=0)Pi(L->proj+9*L->iw[i],r[i],Om,o);F*B=C->b+8L*I;for(int m=0;m<5;m++)B[m]+=o[m];}
  for(int k=0;k<(GAM1?GAM1:GAM);k++)cycle(C,nl-1,GAM,1.f,1,k==0);
  for(int i=0;i<n;i++){int I=L->g[i];if(I<0)continue;F o[5];memcpy(o,C->x+8L*I,20);if(L->iw[i]>=0)Pi(L->proj+9*L->iw[i],r[i],Om,o);const F*p=L->p+8L*i;F*x=L->x+8L*i;x[1]+=o[0];x[2]+=o[1];x[3]+=o[2];x[0]+=o[3];x[4]+=o[3]*p[5];x[5]+=o[4];x[6]+=p[0]*o[0]+p[1]*o[1]+p[2]*o[2]+p[3]*o[3]+p[4]*o[4];}
  for(int k=n-1;k>=0;k--)solve(L,at[k],_mm256_add_ps(_mm256_load_ps(b+8L*at[k]),some(L,at[k],rank,0)));
  for(long i=0;i<n;i++)_mm256_storeu_ps(dU+8*i,_mm256_permutevar8x32_ps(_mm256_load_ps(L->x+8*i),out)); }
