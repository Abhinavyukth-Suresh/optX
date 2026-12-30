/* Row-major C += A*B. Nonoverlapping matrices, strides in doubles.
   GCC: gcc -O3 -march=native -std=c11 -c dgemm.c
   -DBENCH and link -lopenblas for the single-thread OpenBLAS comparison
   Set OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1 and OMP_THREAD_LIMIT=1
   Run benchmark with optional [square size] [odd repetitions 1..31]
   Requires AVX-512F*/
#define _POSIX_C_SOURCE 200809L
#include <immintrin.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <assert.h>
#ifndef MR
#define MR 12
#endif
#ifndef NR
#define NR 16
#endif
#ifndef MC
#define MC 2052
#endif
#ifndef KC
#define KC 256
#endif
#ifndef NC
#define NC 256
#endif
_Static_assert(MR>0 && NR>0 && NR%8==0 && MC>0 && KC>0 && NC>0,"invalid tile");
static inline size_t smaller(size_t a,size_t b){ return a<b?a:b; }
static inline size_t up(size_t a,size_t b){ return (a+b-1)/b*b; }

/* A packed as [row tile][depth][row], B as [column tile][depth][column]. */
static inline __attribute__((always_inline)) void kernel(size_t k,const double *restrict a,
                          const double *restrict b,double *restrict c,size_t ld,
                          size_t ar,size_t ap,size_t bp){
    __m512d sum[MR][NR/8];
    for(int i=0;i<MR;i++)
        for(int j=0;j<NR/8;j++) sum[i][j]=_mm512_loadu_pd(c+i*ld+8*j);
    #pragma GCC unroll 2
    for(size_t p=0;p<k;p++){
        __m512d v[NR/8];
        for(int j=0;j<NR/8;j++) v[j]=_mm512_loadu_pd(b+p*bp+8*j);
        #pragma GCC unroll 16
        for(int i=0;i<MR;i++){
            __m512d x=_mm512_set1_pd(a[p*ap+i*ar]);
            for(int j=0;j<NR/8;j++) sum[i][j]=_mm512_fmadd_pd(x,v[j],sum[i][j]);
        }
    }
    for(int i=0;i<MR;i++)
        for(int j=0;j<NR/8;j++) _mm512_storeu_pd(c+i*ld+8*j,sum[i][j]);
}

static void pack_a(size_t m,size_t k,const double *restrict a,size_t ld,double *restrict out){
    for(size_t i=0;i<m;i+=MR){
        size_t h=smaller(MR,m-i);
        if(h==MR){
            for(size_t p=0;p<k;p++,out+=MR)
                for(int r=0;r<MR;r++) out[r]=a[(i+r)*ld+p];
        }else{
            for(size_t p=0;p<k;p++,out+=MR){
                for(size_t r=0;r<h;r++) out[r]=a[(i+r)*ld+p];
                for(size_t r=h;r<MR;r++) out[r]=0;
            }
        }
    }
}

static void pack_b(size_t k,size_t n,const double *restrict b,size_t ld,double *restrict out){
    for(size_t t=0;t<k;t+=8)
        for(size_t j=0;j<n;j+=NR){
            size_t w=smaller(NR,n-j);
            for(size_t p=t;p<smaller(k,t+8);p++){
                double *dst=out+j*k+p*NR;
                if(w==NR) memcpy(dst,b+p*ld+j,NR*sizeof(double));
                else{
                    memcpy(dst,b+p*ld+j,w*sizeof(double));
                    memset(dst+w,0,(NR-w)*sizeof(double));
                }
            }
        }
}

void dgemm_tigerlake(int m,int k,int n,const double *restrict A,
                     const double *restrict B,double *restrict C,
                     int lda,int ldb,int ldc){
    assert(m>=0 && k>=0 && n>=0);
    if(m<=0 || k<=0 || n<=0) return;
    assert(lda>=k && ldb>=n && ldc>=n);
    /* Default packed A micro-panel: 24 KiB. B block: 512 KiB.
       The 12x16 kernel keeps 24 vectors of eight doubles */
    size_t M=m,K=k,N=n;
    /* Skip  for small products with complete tiles. */
    if(M<=96 && N<=96 && K<=128 && M%MR==0 && N%NR==0){
        for(size_t i=0;i<M;i+=MR)
            for(size_t j=0;j<N;j+=NR)
                kernel(K,A+i*lda,B+j,C+i*ldc+j,ldc,lda,1,ldb);
        return;
    }
    size_t cap=smaller(K,KC);
    double *a=_mm_malloc(up(smaller(M,MC),MR)*cap*sizeof(double),64);
    double *b=_mm_malloc(up(smaller(N,NC),NR)*cap*sizeof(double),64);
    if(!a || !b){
        if(a) _mm_free(a);
        if(b) _mm_free(b);
        for(size_t i=0;i<M;i++)
            for(size_t p=0;p<K;p++)
                for(size_t j=0;j<N;j++) C[i*ldc+j]+=A[i*lda+p]*B[p*ldb+j];
        return;
    }
    for(size_t I=0;I<M;I+=MC){
        size_t mb=smaller(MC,M-I);
        for(size_t P=0;P<K;P+=KC){
            size_t kb=smaller(KC,K-P);
            pack_a(mb,kb,A+I*lda+P,lda,a);
            for(size_t J=0;J<N;J+=NC){
                size_t nb=smaller(NC,N-J);
                pack_b(kb,nb,B+P*ldb+J,ldb,b);
                for(size_t i=0;i<mb;i+=MR)
                    for(size_t j=0;j<nb;j+=NR){
                        double *c=C+(I+i)*ldc+J+j;
                        if(i+MR<=mb && j+NR<=nb)
                            kernel(kb,a+i*kb,b+j*kb,c,ldc,1,MR,NR);
                        else{
                            /* Only copy valid rows and columns at the boundaries. */
                            double tmp[MR*NR]={0};
                            size_t h=smaller(MR,mb-i),bytes=smaller(NR,nb-j)*sizeof(double);
                            for(size_t r=0;r<h;r++) memcpy(tmp+r*NR,c+r*ldc,bytes);
                            kernel(kb,a+i*kb,b+j*kb,tmp,NR,1,MR,NR);
                            for(size_t r=0;r<h;r++) memcpy(c+r*ldc,tmp+r*NR,bytes);
                        }
                    }
            }
        }
    }
    _mm_free(b);
    _mm_free(a);
}

#ifdef BENCH
#include <cblas.h>
#ifdef _WIN32
#include <windows.h>
static double now(void){
    LARGE_INTEGER t,f;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart/f.QuadPart;
}
#else
#include <time.h>
static double now(void){
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec+t.tv_nsec*1e-9;
}
#endif
static double *matrix(size_t rows,size_t cols){
    static uint32_t seed=17;
    double *x=_mm_malloc((rows*cols+1)*sizeof(double),64);
    if(!x) exit(2);
    /* Signed dyadic fractions give exact sums for these test sizes. */
    for(size_t i=0;i<rows*cols;i++){
        seed=1664525u*seed+1013904223u;
        x[i]=((int)(seed>>22)-512)/512.;
    }
    return x;
}
static void check(double *c,double *d,size_t count){
    for(size_t i=0;i<count;i++) if(c[i]!=d[i]){
        fprintf(stderr,"Mismatch at %zu: %.17g vs %.17g\n",i,c[i],d[i]);
        exit(1);
    }
}
static void trial(int m,int k,int n,int pad,int reps){
    int la=k+pad,lb=n+2*pad,lc=n+3*pad;
    double *a=matrix(m,la),*b=matrix(k,lb),*c=matrix(m,lc),*d=matrix(m,lc);
    size_t count=(size_t)m*lc;
    memcpy(d,c,count*sizeof(double));
    double times[2][31];
    for(int r=0;r<=reps;r++){
        for(int s=0;s<2;s++){
            int which=s^(r&1);
            double start=now();
            if(which) cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,
                                  m,n,k,1.,a,la,b,lb,1.,d,lc);
            else dgemm_tigerlake(m,k,n,a,b,c,la,lb,lc);
            double dt=now()-start;
            if(r){
                int pos=r-1;
                while(pos && times[which][pos-1]>dt){
                    times[which][pos]=times[which][pos-1];
                    --pos;
                }
                times[which][pos]=dt;
            }
        }
        check(c,d,count);
    }
    if(reps){
        double x=times[0][reps/2],y=times[1][reps/2],g=2e-9*m*n*k;
        printf("%dx%d MC=%d KC=%d NC=%d size=%d custom %.2f ms %.2f GF/s OpenBLAS %.2f ms %.2f GF/s speedup %.3fx\n",
               MR,NR,MC,KC,NC,m,1e3*x,g/x,1e3*y,g/y,y/x);
    }
    _mm_free(a); _mm_free(b); _mm_free(c); _mm_free(d);
}
int main(int argc,char **argv){
    int n=argc>1?atoi(argv[1]):2048,reps=argc>2?atoi(argv[2]):7;
    if(n<1 || n>8192 || reps<1 || reps>31 || !(reps&1)) return 2;
    openblas_set_num_threads(1);
    printf("%s %s threads=%d\n",openblas_get_config(),openblas_get_corename(),openblas_get_num_threads());
    trial(48,57,48,3,0);
    trial(1,1,1,1,0);
    trial(32,512,4,3,0);
    trial(33,513,27,1,0);
    trial(19,0,17,2,0);
    trial(MC+3,KC+1,NC+5,3,0);
    for(int i=1;i<=32;i++) trial(i,3*i+1,2*i+1,1,0);
    trial(n,n,n,0,reps);
    puts("All comparisons passed.");
    return 0;
}
#endif
