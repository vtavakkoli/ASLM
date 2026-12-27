// Decode-oriented selected spectral projection, independent of libtorch.
// Fixed input tile width eight; runtime-dispatched AVX-512, scalar fallback.
#include <cstdint>
#include <cstring>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define ASLM_X86 1
#endif

extern "C" int aslm11_avx512() {
#if defined(ASLM_X86) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("avx2");
#else
    return 0;
#endif
}

static float bfload(uint16_t x) {
    uint32_t v = uint32_t(x) << 16;
    float f; std::memcpy(&f,&v,4); return f;
}
static uint16_t bfstore(float x) {
    uint32_t v; std::memcpy(&v,&x,4);
    // Round to nearest, ties to even. Preserve NaN payload as a quiet NaN.
    if ((v&0x7f800000u)==0x7f800000u && (v&0x007fffffu)) return uint16_t((v>>16)|0x40u);
    return uint16_t((v + 0x7fffu + ((v>>16)&1u))>>16);
}
template<typename T> static float val(T x) { return float(x); }
template<> float val<uint16_t>(uint16_t x) { return bfload(x); }
template<typename T> static T store(float x) { return T(x); }
template<> uint16_t store<uint16_t>(float x) { return bfstore(x); }

template<typename T> static void scalar(const T* x, const int32_t* idx,
    const float* basis, T* y, int rows, int tiles, int c, int spectral) {
    const int n=tiles*8, nc=tiles*c;
    for(int t=0;t<rows;t++) for(int j=0;j<nc;j++) {
        if(spectral) { y[t*nc+j]=x[t*n+idx[j]]; continue; }
        float acc=0;
        for(int i=0;i<8;i++) acc+=val(x[t*n+(j/c)*8+i])*basis[j*8+i];
        y[t*nc+j]=store<T>(acc);
    }
}
#if defined(ASLM_X86) && (defined(__GNUC__) || defined(__clang__))
#define AVX __attribute__((target("avx512f,avx512dq,avx2")))
AVX static float sum8(__m256 p) {
    __m128 s=_mm_add_ps(_mm256_castps256_ps128(p),_mm256_extractf128_ps(p,1));
    s=_mm_hadd_ps(s,s); s=_mm_hadd_ps(s,s); return _mm_cvtss_f32(s);
}
AVX static __m256 vec8(const float* x) { return _mm256_loadu_ps(x); }
AVX static __m256 vec8(const uint16_t* x) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(x))),16));
}
template<typename T> AVX static void avx(const T* x,const int32_t* idx,
    const float* b,T* y,int rows,int tiles,int c,int spectral) {
    const int n=tiles*8,nc=tiles*c;
    for(int t=0;t<rows;t++) {
        if(spectral) {
            int j=0;
            if constexpr(sizeof(T)==4) {
                for(;j+16<=nc;j+=16) {
                    auto ids=_mm512_loadu_si512(idx+j);
                    _mm512_storeu_ps(reinterpret_cast<float*>(y+t*nc+j),
                        _mm512_i32gather_ps(ids,reinterpret_cast<const float*>(x+t*n),4));
                }
            }
            for(;j<nc;j++) y[t*nc+j]=x[t*n+idx[j]];
            continue;
        }
        for(int tile=0;tile<tiles;tile++){
            auto v=vec8(x+t*n+tile*8);
            auto dup=_mm512_insertf32x8(_mm512_castps256_ps512(v),v,1);
            int j=0,base=tile*c;
            for(;j+1<c;j+=2){
                auto p=_mm512_mul_ps(dup,_mm512_loadu_ps(b+(base+j)*8));
                y[t*nc+base+j]=store<T>(sum8(_mm512_castps512_ps256(p)));
                y[t*nc+base+j+1]=store<T>(sum8(_mm512_extractf32x8_ps(p,1)));
            }
            if(j<c) y[t*nc+base+j]=store<T>(sum8(_mm256_mul_ps(v,_mm256_loadu_ps(b+(base+j)*8))));
        }
    }
}
#endif

template<typename T> static void project(const T* x,const int32_t* idx,const float* b,
 T* y,int rows,int tiles,int c,int spectral) {
#if defined(ASLM_X86) && (defined(__GNUC__) || defined(__clang__))
    if(aslm11_avx512()) { avx(x,idx,b,y,rows,tiles,c,spectral); return; }
#endif
    scalar(x,idx,b,y,rows,tiles,c,spectral);
}
extern "C" void aslm11_f32(const float* x,const int32_t* i,const float* b,float* y,
 int rows,int tiles,int c,int spectral) {project(x,i,b,y,rows,tiles,c,spectral);}
extern "C" void aslm11_bf16(const uint16_t* x,const int32_t* i,const float* b,uint16_t* y,
 int rows,int tiles,int c,int spectral) {project(x,i,b,y,rows,tiles,c,spectral);}
