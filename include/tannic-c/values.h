#ifndef TANNIC_VALUES_H
#define TANNIC_VALUES_H

#include "types.h"
#include "layouts.h"
#ifdef __cplusplus 
extern "C" {
#endif

enum value {
    SCALAR,
    VECTOR,
    TENSOR
};
 
struct value_t {
    enum value kind;
    enum type  type; 
    void* address; 
    struct layout_t layout;
};

#ifdef __cplusplus 
}
#endif

#endif