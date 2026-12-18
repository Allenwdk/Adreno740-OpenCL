/* SPDX-License-Identifier: MIT */
/*
 * a740_cl_compiler.h - Native OpenCL C 1.2/3.0 & SPIR-V -> Adreno 740 (A7xx ir3) Compiler API
 */
#ifndef A740_CL_COMPILER_H
#define A740_CL_COMPILER_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#define A740_CL_MAX_KERNELS      64u
#define A740_CL_MAX_ARGS         32u
#define A740_CL_MAX_NAME_LEN     128u
#define A740_CL_BINARY_MAGIC     0x4C433741u /* 'A7CL' */
#define A740_CL_BINARY_VERSION   7u /* enum and aggregate layouts, vector masks and cast precedence */

typedef enum a740_cl_arg_kind {
    A740_ARG_GLOBAL_PTR   = 0,
    A740_ARG_CONSTANT_PTR = 1,
    A740_ARG_LOCAL_PTR    = 2,
    A740_ARG_SCALAR_32    = 3,
    A740_ARG_SCALAR_64    = 4,
    A740_ARG_VECTOR       = 5,
    A740_ARG_IMAGE        = 6,
    A740_ARG_SAMPLER      = 7,
} a740_cl_arg_kind_t;

typedef struct a740_cl_arg_meta {
    char               name[A740_CL_MAX_NAME_LEN];
    char               type_name[64];
    a740_cl_arg_kind_t kind;
    uint32_t           size_bytes;     /* Expected host arg size (or 0 for __local) */
    uint32_t           const_scalar;   /* Starting scalar index in c[] (e.g. 16 = c4.x) */
    uint32_t           const_dwords;   /* Number of 32-bit dwords occupied in c[] */
    uint32_t           addr_qual;      /* CL_KERNEL_ARG_ADDRESS_* */
    uint32_t           access_qual;    /* CL_KERNEL_ARG_ACCESS_* */
    uint64_t           type_qual;      /* CL_KERNEL_ARG_TYPE_* */
    uint32_t           hw_slot;        /* tex_slot / samp_slot / uav_slot for images & samplers */
    bool               is_image_write; /* true -> UAV slot (stib), false -> TEX slot (sam/isam) */
    bool               is_image_3d;    /* true -> image3d_t */
} a740_cl_arg_meta_t;

typedef struct a740_cl_compiled_kernel {
    char                name[A740_CL_MAX_NAME_LEN];
    uint32_t            num_args;
    a740_cl_arg_meta_t  args[A740_CL_MAX_ARGS];

    /* A740 hardware resource metadata */
    uint32_t            full_regs;          /* 1..48 */
    uint32_t            half_regs;          /* 0..48 */
    uint32_t            branchstack;        /* 0..63 */
    uint32_t            constlen_vec4s;     /* vec4s needed in constant RAM */
    uint32_t            static_local_bytes; /* static __local arrays in bytes */
    uint32_t            pvt_mem_bytes;      /* per-fiber private memory stack bytes */
    uint32_t            num_tex;            /* bound SP_CS_TEXMEMOBJ slots */
    uint32_t            num_samp;           /* bound SP_CS_SAMPLER slots */
    uint32_t            num_uav;            /* bound SP_CS_UAV slots */
    uint32_t            reqd_wg_size[3];    /* 0 if unspecified */
    bool                uses_barrier;
    struct {
        uint32_t address, filter;
        bool normalized;
    } inline_samplers[16]; /* filter == 0 for host-bound sampler slots */

    /* Native A740 64-bit ISA binary (padded to 128-byte icache blocks) */
    uint64_t           *isa_words;
    uint32_t            isa_word_count;
} a740_cl_compiled_kernel_t;

typedef struct a740_cl_compiled_program {
    uint32_t                    num_kernels;
    a740_cl_compiled_kernel_t  *kernels;
    char                       *build_log;
    size_t                      build_log_len;
} a740_cl_compiled_program_t;

/* Preprocessor (OpenCL C #define, #ifdef, #ifndef, #if, #elif, #else, #endif, #undef, #pragma) */
char *a740_cl_preprocess(const char *source, const char *options, char **out_log);

/* Compile OpenCL C source -> native A740 ISA kernels */
int a740_cl_compile_source(const char *source,
                           const char *options,
                           a740_cl_compiled_program_t *out_prog);

/* Compile SPIR-V binary (clCreateProgramWithIL) -> native A740 ISA kernels */
int a740_cl_compile_spirv(const void *il_bytes,
                          size_t il_len,
                          const char *options,
                          a740_cl_compiled_program_t *out_prog);

/* Serialize / Deserialize compiled A7CL program binary (clGetProgramInfo BINARY / clCreateProgramWithBinary) */
int a740_cl_serialize_program(const a740_cl_compiled_program_t *prog,
                              uint8_t **out_buf,
                              size_t *out_size);
int a740_cl_deserialize_program(const uint8_t *buf,
                                size_t size,
                                a740_cl_compiled_program_t *out_prog);

void a740_cl_compiled_program_free(a740_cl_compiled_program_t *prog);

#ifdef __cplusplus
}
#endif

#endif /* A740_CL_COMPILER_H */
