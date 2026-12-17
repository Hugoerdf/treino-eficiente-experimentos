#include <bits/stdc++.h>
using namespace std;
int main(){int n=1024; vector<float>a(n*n,0.5f),b(n*n,0.25f),c(n*n,0);
auto t0=chrono::high_resolution_clock::now();
#pragma omp parallel for schedule(static)
for(int i=0;i<n;i++)for(int k=0;k<n;k++){float aik=a[i*n+k]; for(int j=0;j<n;j++)c[i*n+j]+=aik*b[k*n+j];}
auto t1=chrono::high_resolution_clock::now(); double s=chrono::duration<double>(t1-t0).count();
printf("FORJA-CPP matmul1024 %.3fs %.1f GFLOPS soma=%.1f\n",s,2.0*n*n*n/s/1e9,c[0]);}
