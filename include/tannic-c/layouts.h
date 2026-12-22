#ifndef TANNIC_LAYOUTS_H
#define TANNIC_LAYOUTS_H

#ifdef __cplusplus
#include <cstdint>
extern "C" {
#elif 
#include <stdint.h> 
#endif

typedef uint8_t rank_t;
typedef int64_t extent_t;
typedef int64_t stride_t;

struct layout_t {
    rank_t rank;
    extent_t extent;  
    stride_t stride; 
    const extent_t* extents;
    const stride_t* strides; 
};

#ifdef __cplusplus
}
#endif

#endif
