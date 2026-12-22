#ifndef TANNIC_CUDA_TEMPLATES_F_HPP
#define TANNIC_CUDA_TEMPLATES_F_HPP 
#include <cuda_fp16.h> 
#include <cuda_bf16.h>  

class Neg {
public:
    template<class T>
    __device__ __forceinline__ auto operator()(T x) const {
        return -x;
    }

    __device__ __forceinline__ __half operator()(__half x) const {
        return __hneg(x);  
    } 

    __device__ __forceinline__ __nv_bfloat16 operator()(__nv_bfloat16 x) const {
        return __hneg(x);
    }
};   

struct Add {
public:
    template<class T, class U>
    __device__ __forceinline__ auto operator()(T x, U y) const {
        return x + y;
    }

    __device__ __forceinline__ __half operator()(__half x, __half y) const {
        return __hadd(x, y);
    }

    __device__ __forceinline__ __nv_bfloat16 operator()(__nv_bfloat16 x, __nv_bfloat16 y) const {
        return __hadd(x, y);
    }
};

struct Sub {
public:
    template<class T, class U>
    __device__ __forceinline__ auto operator()(T x, U y) const {
        return x - y;
    }

    __device__ __forceinline__ __half operator()(__half x, __half y) const {
        return __hsub(x, y);
    }

    __device__ __forceinline__ __nv_bfloat16 operator()(__nv_bfloat16 x, __nv_bfloat16 y) const {
        return __hsub(x, y);
    }
};

struct Mul {
public:
    template<class T, class U>
    __device__ __forceinline__ auto operator()(T x, U y) const {
        return x * y;
    }

    __device__ __forceinline__ __half operator()(__half x, __half y) const {
        return __hmul(x, y);
    }

    __device__ __forceinline__ __nv_bfloat16 operator()(__nv_bfloat16 x, __nv_bfloat16 y) const {
        return __hmul(x, y);
    }
};

struct Div {
public:
    template<class T, class U>
    __device__ __forceinline__ auto operator()(T x, U y) const {
        return x / y;
    }

    __device__ __forceinline__ __half operator()(__half x, __half y) const {
        return __hdiv(x, y);
    }

    __device__ __forceinline__ __nv_bfloat16 operator()(__nv_bfloat16 x, __nv_bfloat16 y) const {
        return __hdiv(x, y);
    }
};

struct Pow {
public:
    template<class T, class U>
    __device__ __forceinline__ auto operator()(T x, U y) const {
        return pow(x, y);
    } 
};

struct Exp { 
public:
 
    template<class T>
    __device__ __forceinline__ auto operator()(T x) const {
        return exp(x);
    }

    __device__ __forceinline__ __half operator()(__half x) const {
        return __float2half(expf(__half2float(x)));
    }
};

class Log {
public: 
    template<class T>
    __device__ __forceinline__ auto operator()(T x) const {
        return log(x);
    }

    __device__ __forceinline__ __half operator()(__half x) const {
        return __float2half(logf(__half2float(x)));
    }
      
};
 
struct Sqrt { 
public: 
    template<class T>
    __device__ __forceinline__ auto operator()(T x) const {
        return sqrt(x);
    }

    __device__ __forceinline__ __half operator()(__half a) const {
        return hsqrt(a);
    }
      
};
 
struct Abs {
public: 
    template<class T>
    __device__ __forceinline__ auto operator()(T x) const {
        return abs(x);
    }

    __device__ __forceinline__ __half operator()(__half x) const {
        return __habs(x);
    } 
};

struct Sin {
public: 
    template<class T>
    __device__ __forceinline__ auto operator()(T x) const {
        return sin(x);
    }

    __device__ __forceinline__ __half operator()(__half x) const {
        return __float2half(sinf(__half2float(x)));
    } 
};

struct Cos {
public: 
    template<class T>
    __device__ __forceinline__ auto operator()(T x) const {
        return cos(x);
    }

    __device__ __forceinline__ __half operator()(__half x) const {
        return __float2half(cosf(__half2float(x)));
    } 
};

struct Tan {
public: 

    template<class T>
    __device__ __forceinline__ auto operator()(T x) const {
        return tan(x);
    } 
};

struct Sinh {

    template<class T>
    __device__ __forceinline__ auto operator()(T x) const {
        return sinh(x);
    } 
};

struct Cosh { 
public: 
    template<class T>
    __device__ __forceinline__ auto operator()(T x) const {
        return cosh(x);
    }   
};

struct Tanh {  
public: 
    template<class T>
    __device__ __forceinline__ auto operator()(T x) const {
        return tanh(x);
    } 
};  

struct EQ {
public:
    template<class T, class U>
    __device__ __forceinline__ auto operator()(T x, U y) const {
        return x == y;
    }

    __device__ __forceinline__ bool operator()(__half x, __half y) const {
        return __heq(x, y);
    }

    __device__ __forceinline__ bool operator()(__nv_bfloat16 x, __nv_bfloat16 y) const {
        return __heq(x, y);
    }
};

struct NE {
public:
    template<class T, class U>
    __device__ __forceinline__ auto operator()(T x, U y) const {
        return x != y;
    }

    __device__ __forceinline__ bool operator()(__half x, __half y) const {
        return __hne(x, y);
    }

    __device__ __forceinline__ bool operator()(__nv_bfloat16 x, __nv_bfloat16 y) const {
        return __hne(x, y);
    }
};

struct GT {
public:
    template<class T, class U>
    __device__ __forceinline__ auto operator()(T x, U y) const {
        return x > y;
    }

    __device__ __forceinline__ bool operator()(__half x, __half y) const {
        return __hgt(x, y);
    }

    __device__ __forceinline__ bool operator()(__nv_bfloat16 x, __nv_bfloat16 y) const {
        return __hgt(x, y);
    }
};

struct GE {
public:
    template<class T, class U>
    __device__ __forceinline__ auto operator()(T x, U y) const {
        return x >= y;
    }

    __device__ __forceinline__ bool operator()(__half x, __half y) const {
        return __hge(x, y);
    }

    __device__ __forceinline__ bool operator()(__nv_bfloat16 x, __nv_bfloat16 y) const {
        return __hge(x, y);
    }
};

struct LT {
public:
    template<class T, class U>
    __device__ __forceinline__ auto operator()(T x, U y) const {
        return x < y;
    }

    __device__ __forceinline__ bool operator()(__half x, __half y) const {
        return __hlt(x, y);
    }

    __device__ __forceinline__ bool operator()(__nv_bfloat16 x, __nv_bfloat16 y) const {
        return __hlt(x, y);
    }
};

struct LE {
public:
    template<class T, class U>
    __device__ __forceinline__ auto operator()(T x, U y) const {
        return x <= y;
    }

    __device__ __forceinline__ bool operator()(__half x, __half y) const {
        return __hle(x, y);
    }

    __device__ __forceinline__ bool operator()(__nv_bfloat16 x, __nv_bfloat16 y) const {
        return __hle(x, y);
    }
};

#endif
