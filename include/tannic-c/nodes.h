#ifndef TANNIC_NODES_H
#define TANNIC_NODES_H

#ifdef __cplusplus
extern "C" {
#endif

enum node {
    COMPUTATION
};

struct node_t {
    enum node kind;
};

#ifdef __cplusplus
}
#endif

#endif