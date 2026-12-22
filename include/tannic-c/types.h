#ifndef TANNIC_TYPES_H
#define TANNIC_TYPES_H

#ifdef __cplusplus 
extern "C" { 
#endif

enum type {
    UNKNOWN,
    BOOL, 
    UINT8,
    UINT16,
    UINT32,
    UINT64,
    INT8,
    INT16,
    INT32,
    INT64,
    FLOAT16,
    BFLOAT16,
    FLOAT32,
    FLOAT64,
    COMPLEX64,   
    COMPLEX128,   
    TYPES
};

#ifdef __cplusplus 
} 
#endif

#endif