/* Setting up the trial: lists that depend on the mesh alone. Rows of neighbours (st,nb) ascend and are the same both ways. */
#include <math.h>
#include <string.h>
#define F float
/* Place of each edge's other direction. at is scratch, n long */
void reverse(long n,const int*restrict st,const int*restrict nb,int*restrict at,int*restrict rev){
  memcpy(at,st,4*n);
  for(int i=0;i<n;i++)for(int k=st[i];k<st[i+1];k++){int j=nb[k];if(j>i){int q=at[j]++;rev[k]=q;rev[q]=k;}} }
/* Areas of edges from the lower node (4 each, in the order of the rows) onto both directions, and their length with the theta part as an area */
void bothways(long n,const int*restrict st,const int*restrict nb,const int*restrict rev,const F*restrict E,const F*restrict r,F*restrict Sf,F*restrict len){ long e=0;
  for(int i=0;i<n;i++)for(int k=st[i];k<st[i+1];k++){int j=nb[k];if(j<i)continue; const F*s=E+4*e++;F*a=Sf+4L*k,*b=Sf+4L*rev[k];F t=2*s[2]/(r[i]+r[j]);
    for(int c=0;c<4;c++){a[c]=s[c];b[c]=-s[c];} len[k]=len[rev[k]]=sqrtf(s[0]*s[0]+s[1]*s[1]+t*t);} }
/* Edges to lower nodes first and then the rest, each by row: s1, mid = where the two parts of a row start, order = the edge at each place */
void halves(long n,const int*restrict st,const int*restrict nb,int*restrict s1,int*restrict mid,int*restrict order,int*restrict place){ int a=0,b=st[n]/2;
  for(int i=0;i<n;i++){s1[i]=a;mid[i]=b;for(int k=st[i];k<st[i+1];k++){int q=nb[k]<i?a++:b++;order[q]=k;place[k]=q;}} s1[n]=a;mid[n]=b; }
/* Rows between groups g (-1 for none) of the nodes, with weights summed, and the entry of the coarse matrix each edge goes to: -1-group within one, DROP to none.
   first, member (m+1, n) and pos (m) are scratch. Returns the edges between groups */
long collapse(long n,const int*restrict st,const int*restrict nb,const F*restrict w,const int*restrict g,long m,int DROP,int*restrict first,int*restrict member,int*restrict pos,int*restrict S1,int*restrict N1,F*restrict W1,int*restrict em){
  memset(first,0,4*(m+1)); for(long i=0;i<n;i++)if(g[i]>=0)first[g[i]+1]++; for(long G=0;G<m;G++)first[G+1]+=first[G];
  memcpy(pos,first,4*m); for(long i=0;i<n;i++)if(g[i]>=0)member[pos[g[i]]++]=i;
  for(long k=0;k<st[n];k++)em[k]=DROP; memset(pos,-1,4*m); int e=0; S1[0]=0;
  for(int G=0;G<m;G++){ int e0=e;
    for(int l=first[G];l<first[G+1];l++){int i=member[l];for(int k=st[i];k<st[i+1];k++){int H=g[nb[k]];if(H<0||H==G||pos[H]>=e0)continue;pos[H]=e0;int q=e++;while(q>e0&&N1[q-1]>H){N1[q]=N1[q-1];q--;}N1[q]=H;}}
    for(int q=e0;q<e;q++){pos[N1[q]]=q;W1[q]=0;}
    for(int l=first[G];l<first[G+1];l++){int i=member[l];for(int k=st[i];k<st[i+1];k++){int H=g[nb[k]];if(H<0)continue;if(H==G)em[k]=-1-G;else{em[k]=pos[H];W1[pos[H]]+=w[k];}}}
    S1[G+1]=e; }
  return e; }
/* Cells in the order of their lowest node, eight at a time: nodes c8, and G as `visc` takes it. cn ascends along a row, so its first is the lowest. L = reference length over that of x.
   at (n+1) is scratch. Returns the greatest error in the gradient of x, or of its sign */
double cells(long n,long nc,const int*restrict cn,const int*restrict cf,const int*restrict fn,const F*restrict dA,const F*restrict vol,const F*restrict x,int*restrict at,int*restrict c8,F*restrict G){
  memset(at,0,4*(n+1)); for(long c=0;c<nc;c++)at[cn[4*c]+1]++; for(long i=0;i<n;i++)at[i+1]+=at[i]; double worst=0;
  for(long c=0;c<nc;c++){ const int*q=cn+4*c; double S[4][3]={{0}},m[3]={0},g=0,V=vol[c];
    for(int s=0;s<4;s++){int f=cf[4*c+s],a=0;double z=f>0?-1:1;if(f<0)f=-f;f--;while(q[a]==fn[3L*f]||q[a]==fn[3L*f+1]||q[a]==fn[3L*f+2])a++;for(int k=0;k<3;k++)S[a][k]=z*dA[3L*f+k];}
    for(int k=0;k<3;k++){for(int a=0;a<4;a++)m[k]+=.25*S[a][k];for(int a=0;a<4;a++)S[a][k]-=m[k];}
    for(int a=0;a<4;a++)g-=S[a][0]*x[q[a]]/(3*V); g=fabs(g-1);if(g>worst)worst=g;
    long o=at[q[0]]++;F*h=G+13*(o-o%8)+o%8;memcpy(c8+4*o,q,16);for(int a=0;a<4;a++)for(int k=0;k<3;k++)h[8*(3*a+k)]=S[a][k];h[96]=1/(3*V);}
  return worst; }
/* Place in the rows of both directions of each cell's six edges */
void places(long nc,const int*restrict c8,const int*restrict st,const int*restrict nb,int*restrict at){ static const int E[6][2]={{0,1},{0,2},{0,3},{1,2},{1,3},{2,3}};
  for(long c=0;c<nc;c++)for(int e=0;e<6;e++)for(int d=0;d<2;d++){int a=c8[4*c+E[e][d]],b=c8[4*c+E[e][1-d]],k=st[a];while(nb[k]!=b)k++;at[12*c+2*e+d]=k;} }
