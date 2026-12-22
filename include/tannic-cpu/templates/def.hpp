#ifndef TANNIC_CPU_TEMPLATES_DEF_HPP
#define TANNIC_CPU_TEMPLATES_DEF_HPP
#ifndef TANNIC_HAS_CPU_FLOAT16
    #if defined(__STDCPP_FLOAT16_T__) && __STDCPP_FLOAT16_T__
        #include <stdfloat>  
        #define TANNIC_HAS_CPU_FLOAT16 1
        using half = std::float16_t;
    #else
        #define TANNIC_HAS_CPU_FLOAT16 0
    #endif
#endif

#ifndef TANNIC_HAS_CUDA_BFLOAT16
    #if defined(__STDCPP_BFLOAT16_T__) && __STDCPP_BFLOAT16_T__
        #include <stdfloat>   
        #define TANNIC_HAS_CPU_BFLOAT16 1
        using bhalf = std::bfloat16_t;
    #else
        #define TANNIC_HAS_CPU_BFLOAT16 0
    #endif
#endif    

#define TANNIC_MAX_CPU_TENSOR_RANK 8 
#endif