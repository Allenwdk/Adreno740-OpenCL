/* SPDX-License-Identifier: MIT */
/*
 * a740_cl_spirv.c - Native OpenCL SPIR-V 1.0..1.5 -> Adreno 740 (A7xx ir3) Compiler Backend
 *
 * Translates SPIR-V Kernel modules (clCreateProgramWithIL) directly into
 * hardware-native 64-bit Adreno 740 shader ISA with zero LLVM/Vulkan dependency.
 */
#include "a740_cl_compiler.h"
#include "a740_cl_icd.h"
#include "a740_isa.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* SPIR-V Opcodes */
enum {
    SPV_OP_EXT_INST_IMPORT      = 11,
    SPV_OP_EXT_INST             = 12,
    SPV_OP_ENTRY_POINT          = 15,
    SPV_OP_EXECUTION_MODE       = 16,
    SPV_OP_NAME                 = 5,
    SPV_OP_TYPE_VOID            = 19,
    SPV_OP_TYPE_BOOL            = 20,
    SPV_OP_TYPE_INT             = 21,
    SPV_OP_TYPE_FLOAT           = 22,
    SPV_OP_TYPE_VECTOR          = 23,
    SPV_OP_TYPE_IMAGE           = 25,
    SPV_OP_TYPE_SAMPLER         = 26,
    SPV_OP_TYPE_SAMPLED_IMAGE   = 27,
    SPV_OP_TYPE_ARRAY           = 28,
    SPV_OP_TYPE_STRUCT          = 30,
    SPV_OP_TYPE_POINTER         = 32,
    SPV_OP_TYPE_FUNCTION        = 33,
    SPV_OP_CONSTANT_TRUE        = 41,
    SPV_OP_CONSTANT_FALSE       = 42,
    SPV_OP_CONSTANT             = 43,
    SPV_OP_CONSTANT_COMPOSITE   = 44,
    SPV_OP_CONSTANT_NULL        = 46,
    SPV_OP_FUNCTION             = 54,
    SPV_OP_FUNCTION_PARAMETER   = 55,
    SPV_OP_FUNCTION_END         = 56,
    SPV_OP_FUNCTION_CALL        = 57,
    SPV_OP_VARIABLE             = 59,
    SPV_OP_LOAD                 = 61,
    SPV_OP_STORE                = 62,
    SPV_OP_ACCESS_CHAIN         = 65,
    SPV_OP_INBOUNDS_ACCESS_CHAIN = 66,
    SPV_OP_PTR_ACCESS_CHAIN     = 67,
    SPV_OP_INBOUNDS_PTR_AC      = 70,
    SPV_OP_DECORATE             = 71,
    SPV_OP_MEMBER_DECORATE      = 72,
    SPV_OP_VECTOR_SHUFFLE       = 79,
    SPV_OP_COMPOSITE_EXTRACT    = 81,
    SPV_OP_COMPOSITE_INSERT     = 82,
    SPV_OP_SAMPLED_IMAGE        = 86,
    SPV_OP_IMAGE_SAMPLE_EXP_LOD = 88,
    SPV_OP_IMAGE_FETCH          = 95,
    SPV_OP_IMAGE_READ           = 98,
    SPV_OP_IMAGE_WRITE          = 99,
    SPV_OP_CONVERT_F_TO_U       = 109,
    SPV_OP_CONVERT_F_TO_S       = 110,
    SPV_OP_CONVERT_S_TO_F       = 111,
    SPV_OP_CONVERT_U_TO_F       = 112,
    SPV_OP_UCONVERT             = 113,
    SPV_OP_SCONVERT             = 114,
    SPV_OP_FCONVERT             = 115,
    SPV_OP_BITCAST              = 124,
    SPV_OP_SNEGATE              = 126,
    SPV_OP_FNEGATE              = 127,
    SPV_OP_IADD                 = 128,
    SPV_OP_FADD                 = 129,
    SPV_OP_ISUB                 = 130,
    SPV_OP_FSUB                 = 131,
    SPV_OP_IMUL                 = 132,
    SPV_OP_FMUL                 = 133,
    SPV_OP_UDIV                 = 134,
    SPV_OP_SDIV                 = 135,
    SPV_OP_FDIV                 = 136,
    SPV_OP_SELECT               = 169,
    SPV_OP_IEQUAL               = 170,
    SPV_OP_INOT_EQUAL           = 171,
    SPV_OP_UGREATER_THAN        = 172,
    SPV_OP_SGREATER_THAN        = 173,
    SPV_OP_UGREATER_THAN_EQ     = 174,
    SPV_OP_SGREATER_THAN_EQ     = 175,
    SPV_OP_ULESS_THAN           = 176,
    SPV_OP_SLESS_THAN           = 177,
    SPV_OP_ULESS_THAN_EQ        = 178,
    SPV_OP_SLESS_THAN_EQ        = 179,
    SPV_OP_FORD_EQUAL           = 180,
    SPV_OP_FORD_NOT_EQUAL       = 182,
    SPV_OP_FORD_LESS_THAN       = 184,
    SPV_OP_FORD_GREATER_THAN    = 186,
    SPV_OP_FORD_LESS_THAN_EQ    = 188,
    SPV_OP_FORD_GREATER_THAN_EQ = 190,
    SPV_OP_SHR_LOGICAL          = 194,
    SPV_OP_SHR_ARITH            = 195,
    SPV_OP_SHL                  = 196,
    SPV_OP_BITWISE_OR           = 197,
    SPV_OP_BITWISE_XOR          = 198,
    SPV_OP_BITWISE_AND          = 199,
    SPV_OP_NOT                  = 200,
    SPV_OP_CONTROL_BARRIER      = 224,
    SPV_OP_MEMORY_BARRIER       = 225,
    SPV_OP_ATOMIC_EXCHANGE      = 229,
    SPV_OP_ATOMIC_IADD          = 234,
    SPV_OP_ATOMIC_ISUB          = 235,
    SPV_OP_ATOMIC_SMIN          = 236,
    SPV_OP_ATOMIC_UMIN          = 237,
    SPV_OP_ATOMIC_SMAX          = 238,
    SPV_OP_ATOMIC_UMAX          = 239,
    SPV_OP_ATOMIC_AND           = 240,
    SPV_OP_ATOMIC_OR            = 241,
    SPV_OP_ATOMIC_XOR           = 242,
    SPV_OP_PHI                  = 245,
    SPV_OP_LABEL                = 248,
    SPV_OP_BRANCH               = 249,
    SPV_OP_BRANCH_COND          = 250,
    SPV_OP_SWITCH               = 251,
    SPV_OP_RETURN               = 253,
    SPV_OP_RETURN_VALUE         = 254,
};

typedef enum spv_tkind {
    SPV_T_NONE = 0,
    SPV_T_VOID,
    SPV_T_BOOL,
    SPV_T_INT,
    SPV_T_FLOAT,
    SPV_T_VECTOR,
    SPV_T_POINTER,
    SPV_T_STRUCT,
    SPV_T_ARRAY,
    SPV_T_IMAGE,
    SPV_T_SAMPLER,
    SPV_T_SAMPLED_IMAGE,
    SPV_T_FUNC,
} spv_tkind_t;

typedef struct spv_id_info {
    spv_tkind_t tkind;
    uint32_t    bits;
    uint32_t    is_signed;
    uint32_t    vec_count;
    uint32_t    elem_type_id;
    uint32_t    storage_class;
    uint32_t    struct_members[16];
    uint32_t    member_offsets[16];
    uint32_t    num_members;
    uint32_t    byte_size;
    bool        is_img_3d;
    bool        is_img_write;

    /* Value/SSA state */
    uint32_t    type_id;
    uint32_t    reg;         /* allocated GPR (lo for 64-bit / ptr) */
    uint32_t    off_reg;     /* non-zero for AccessChain derived pointers */
    bool        has_off_reg;
    bool        is_const;
    uint64_t    const_val;
    int32_t     builtin;     /* -1 if none; else SPIR-V BuiltIn id */
    uint32_t    hw_slot;     /* tex/samp/uav slot */
    uint32_t    img_id;      /* for OpSampledImage */
    uint32_t    samp_id;
    char        name[64];
} spv_id_info_t;

typedef struct spv_branch_patch {
    uint32_t insn_idx;
    uint32_t target_label_id;
} spv_branch_patch_t;

typedef struct spv_label_pc {
    uint32_t label_id;
    uint32_t pc;
} spv_label_pc_t;

typedef struct spv_phi_copy {
    uint32_t pred_label_id;
    uint32_t dst_id;
    uint32_t src_id;
} spv_phi_copy_t;

static uint32_t spv_alloc_reg(uint32_t *next_reg, uint32_t *max_reg, uint32_t count) {
    if (count == 0) count = 1u;
    if (count > 1u && (*next_reg & 1u)) (*next_reg)++;
    if (*next_reg + count > 180u) *next_reg = 160u;
    uint32_t r = *next_reg;
    *next_reg += count;
    if (*next_reg > *max_reg) *max_reg = *next_reg;
    return r;
}

static uint32_t spv_type_size_bytes(const spv_id_info_t *ids, uint32_t bound, uint32_t tid) {
    if (tid >= bound) return 4u;
    const spv_id_info_t *t = &ids[tid];
    switch (t->tkind) {
        case SPV_T_BOOL:   return 4u;
        case SPV_T_INT:
        case SPV_T_FLOAT:  return t->bits >= 64u ? 8u : (t->bits >= 32u ? 4u : (t->bits >= 16u ? 2u : 1u));
        case SPV_T_VECTOR: return t->vec_count * spv_type_size_bytes(ids, bound, t->elem_type_id);
        case SPV_T_POINTER: return 8u;
        case SPV_T_STRUCT: return t->byte_size ? t->byte_size : 4u;
        default:           return 4u;
    }
}

static uint32_t spv_type_reg_slots(const spv_id_info_t *ids, uint32_t bound, uint32_t tid) {
    if (tid >= bound) return 1u;
    const spv_id_info_t *t = &ids[tid];
    if (t->tkind == SPV_T_POINTER) return (t->storage_class == 4u) ? 1u : 2u; /* Workgroup=4 -> 32-bit offset */
    if (t->tkind == SPV_T_INT || t->tkind == SPV_T_FLOAT) return (t->bits >= 64u) ? 2u : 1u;
    if (t->tkind == SPV_T_VECTOR) {
        uint32_t es = spv_type_reg_slots(ids, bound, t->elem_type_id);
        return t->vec_count * es;
    }
    return 1u;
}

static bool spv_type_is_float(const spv_id_info_t *ids, uint32_t bound, uint32_t tid) {
    if (tid >= bound) return false;
    if (ids[tid].tkind == SPV_T_FLOAT) return true;
    if (ids[tid].tkind == SPV_T_VECTOR && ids[tid].elem_type_id < bound)
        return ids[ids[tid].elem_type_id].tkind == SPV_T_FLOAT;
    return false;
}

static bool spv_type_is_64(const spv_id_info_t *ids, uint32_t bound, uint32_t tid) {
    if (tid >= bound) return false;
    return (ids[tid].tkind == SPV_T_INT || ids[tid].tkind == SPV_T_FLOAT) && ids[tid].bits >= 64u;
}

static uint32_t spv_materialize_reg(a740_isa_stream_t *isa, spv_id_info_t *ids, uint32_t bound,
                                    uint32_t id, uint32_t *next_reg, uint32_t *max_reg) {
    if (id >= bound) return 4u;
    if (ids[id].reg != 0) return ids[id].reg;
    uint32_t slots = spv_type_reg_slots(ids, bound, ids[id].type_id);
    uint32_t r = spv_alloc_reg(next_reg, max_reg, slots);
    ids[id].reg = r;
    if (ids[id].is_const) {
        a740_isa_emit(isa, a740_enc_mov_imm(r, A740_TYPE_U32, (uint32_t)(ids[id].const_val & 0xFFFFFFFFULL), A740_FLAG_NONE));
        if (slots >= 2u) {
            a740_isa_emit(isa, a740_enc_mov_imm(r + 1u, A740_TYPE_U32, (uint32_t)(ids[id].const_val >> 32), A740_FLAG_NONE));
        }
    }
    return r;
}

static void spv_emit_phi_copies_for_pred(a740_isa_stream_t *isa, spv_id_info_t *ids, uint32_t bound,
                                         const spv_phi_copy_t *copies, uint32_t ncopies,
                                         uint32_t cur_label, uint32_t *next_reg, uint32_t *max_reg) {
    for (uint32_t ci = 0; ci < ncopies; ci++) {
        if (copies[ci].pred_label_id != cur_label) continue;
        uint32_t dst_r = spv_materialize_reg(isa, ids, bound, copies[ci].dst_id, next_reg, max_reg);
        uint32_t src_r = spv_materialize_reg(isa, ids, bound, copies[ci].src_id, next_reg, max_reg);
        uint32_t slots = spv_type_reg_slots(ids, bound, ids[copies[ci].dst_id].type_id);
        for (uint32_t k = 0; k < slots; k++) {
            a740_isa_emit(isa, a740_enc_mov_gpr(dst_r + k, A740_TYPE_U32, src_r + k, A740_TYPE_U32, A740_FLAG_NONE));
        }
    }
}

int a740_cl_compile_spirv(const void *il_bytes,
                          size_t il_len,
                          const char *options,
                          a740_cl_compiled_program_t *out_prog) {
    (void)options;
    if (!il_bytes || il_len < 20u || (il_len & 3u) != 0 || !out_prog) return -1;
    memset(out_prog, 0, sizeof(*out_prog));

    const uint32_t *w = (const uint32_t *)il_bytes;
    size_t nwords = il_len / 4u;
    if (w[0] != 0x07230203u) return -1;

    uint32_t bound = w[3];
    if (bound == 0 || bound > 65536u) return -1;

    spv_id_info_t *ids = (spv_id_info_t *)calloc(bound, sizeof(*ids));
    if (!ids) return -1;
    for (uint32_t id = 0; id < bound; id++) ids[id].builtin = -1;

    typedef struct spv_ep {
        uint32_t fn_id;
        char     name[A740_CL_MAX_NAME_LEN];
        uint32_t local_size[3];
    } spv_ep_t;
    spv_ep_t eps[A740_CL_MAX_KERNELS];
    uint32_t num_eps = 0;
    uint32_t opencl_std_id = 0;

    /* Pass 1: Entry points, names, decorations, types, constants, builtins */
    size_t i = 5u;
    while (i < nwords) {
        uint32_t wc = w[i] >> 16;
        uint32_t op = w[i] & 0xFFFFu;
        if (wc == 0 || i + wc > nwords) { free(ids); return -1; }

        if (op == SPV_OP_EXT_INST_IMPORT && wc >= 3u && w[i + 1u] < bound) {
            const char *en = (const char *)&w[i + 2u];
            if (strncmp(en, "OpenCL.std", 10) == 0) opencl_std_id = w[i + 1u];
        } else if (op == SPV_OP_ENTRY_POINT && wc >= 4u && w[i + 1u] == 6u && num_eps < A740_CL_MAX_KERNELS) {
            spv_ep_t *ep = &eps[num_eps++];
            memset(ep, 0, sizeof(*ep));
            ep->fn_id = w[i + 2u];
            const char *name = (const char *)&w[i + 3u];
            size_t maxb = (wc - 3u) * 4u, nl = 0;
            while (nl < maxb && nl < A740_CL_MAX_NAME_LEN - 1u && name[nl]) nl++;
            memcpy(ep->name, name, nl);
        } else if (op == SPV_OP_EXECUTION_MODE && wc >= 6u && w[i + 2u] == 17u) {
            for (uint32_t e = 0; e < num_eps; e++) {
                if (eps[e].fn_id == w[i + 1u]) {
                    eps[e].local_size[0] = w[i + 3u];
                    eps[e].local_size[1] = w[i + 4u];
                    eps[e].local_size[2] = w[i + 5u];
                }
            }
        } else if (op == SPV_OP_NAME && wc >= 3u && w[i + 1u] < bound) {
            const char *nm = (const char *)&w[i + 2u];
            size_t maxb = (wc - 2u) * 4u, nl = 0;
            while (nl < maxb && nl < 63u && nm[nl]) nl++;
            memcpy(ids[w[i + 1u]].name, nm, nl);
        } else if (op == SPV_OP_DECORATE && wc >= 4u && w[i + 1u] < bound && w[i + 2u] == 11u) {
            ids[w[i + 1u]].builtin = (int32_t)w[i + 3u];
        } else if (op == SPV_OP_MEMBER_DECORATE && wc >= 5u && w[i + 1u] < bound && w[i + 3u] == 35u) {
            if (w[i + 2u] < 16u) ids[w[i + 1u]].member_offsets[w[i + 2u]] = w[i + 4u];
        } else if (op == SPV_OP_TYPE_VOID && wc >= 2u && w[i + 1u] < bound) {
            ids[w[i + 1u]].tkind = SPV_T_VOID;
        } else if (op == SPV_OP_TYPE_BOOL && wc >= 2u && w[i + 1u] < bound) {
            ids[w[i + 1u]].tkind = SPV_T_BOOL; ids[w[i + 1u]].bits = 32u;
        } else if (op == SPV_OP_TYPE_INT && wc >= 4u && w[i + 1u] < bound) {
            ids[w[i + 1u]].tkind = SPV_T_INT;
            ids[w[i + 1u]].bits = w[i + 2u];
            ids[w[i + 1u]].is_signed = w[i + 3u];
        } else if (op == SPV_OP_TYPE_FLOAT && wc >= 3u && w[i + 1u] < bound) {
            ids[w[i + 1u]].tkind = SPV_T_FLOAT;
            ids[w[i + 1u]].bits = w[i + 2u];
        } else if (op == SPV_OP_TYPE_VECTOR && wc >= 4u && w[i + 1u] < bound) {
            ids[w[i + 1u]].tkind = SPV_T_VECTOR;
            ids[w[i + 1u]].elem_type_id = w[i + 2u];
            ids[w[i + 1u]].vec_count = w[i + 3u];
        } else if (op == SPV_OP_TYPE_IMAGE && wc >= 9u && w[i + 1u] < bound) {
            ids[w[i + 1u]].tkind = SPV_T_IMAGE;
            ids[w[i + 1u]].elem_type_id = w[i + 2u];
            ids[w[i + 1u]].is_img_3d = (w[i + 3u] == 2u); /* Dim3D = 2 */
            ids[w[i + 1u]].is_img_write = (wc >= 10u && (w[i + 9u] == 1u || w[i + 9u] == 2u));
        } else if (op == SPV_OP_TYPE_SAMPLER && wc >= 2u && w[i + 1u] < bound) {
            ids[w[i + 1u]].tkind = SPV_T_SAMPLER;
        } else if (op == SPV_OP_TYPE_SAMPLED_IMAGE && wc >= 3u && w[i + 1u] < bound) {
            ids[w[i + 1u]].tkind = SPV_T_SAMPLED_IMAGE;
            ids[w[i + 1u]].elem_type_id = w[i + 2u];
        } else if (op == SPV_OP_TYPE_POINTER && wc >= 4u && w[i + 1u] < bound) {
            ids[w[i + 1u]].tkind = SPV_T_POINTER;
            ids[w[i + 1u]].storage_class = w[i + 2u];
            ids[w[i + 1u]].elem_type_id = w[i + 3u];
        } else if (op == SPV_OP_TYPE_STRUCT && wc >= 2u && w[i + 1u] < bound) {
            spv_id_info_t *st = &ids[w[i + 1u]];
            st->tkind = SPV_T_STRUCT;
            uint32_t nm = wc - 2u;
            if (nm > 16u) nm = 16u;
            st->num_members = nm;
            uint32_t off = 0;
            for (uint32_t m = 0; m < nm; m++) {
                st->struct_members[m] = w[i + 2u + m];
                if (st->member_offsets[m] == 0 && m > 0) st->member_offsets[m] = off;
                uint32_t msz = spv_type_size_bytes(ids, bound, w[i + 2u + m]);
                off = st->member_offsets[m] + msz;
            }
            st->byte_size = (off + 3u) & ~3u;
        } else if (op == SPV_OP_CONSTANT_TRUE && wc >= 3u && w[i + 2u] < bound) {
            ids[w[i + 2u]].type_id = w[i + 1u]; ids[w[i + 2u]].is_const = true; ids[w[i + 2u]].const_val = 1ULL;
        } else if (op == SPV_OP_CONSTANT_FALSE && wc >= 3u && w[i + 2u] < bound) {
            ids[w[i + 2u]].type_id = w[i + 1u]; ids[w[i + 2u]].is_const = true; ids[w[i + 2u]].const_val = 0ULL;
        } else if (op == SPV_OP_CONSTANT_NULL && wc >= 3u && w[i + 2u] < bound) {
            ids[w[i + 2u]].type_id = w[i + 1u]; ids[w[i + 2u]].is_const = true; ids[w[i + 2u]].const_val = 0ULL;
        } else if (op == SPV_OP_CONSTANT && wc >= 4u && w[i + 2u] < bound) {
            ids[w[i + 2u]].type_id = w[i + 1u];
            ids[w[i + 2u]].is_const = true;
            ids[w[i + 2u]].const_val = (uint64_t)w[i + 3u];
            if (wc >= 5u) ids[w[i + 2u]].const_val |= ((uint64_t)w[i + 4u]) << 32;
        } else if (op == SPV_OP_VARIABLE && wc >= 4u && w[i + 2u] < bound) {
            ids[w[i + 2u]].type_id = w[i + 1u];
        }
        i += wc;
    }

    a740_cl_compiled_kernel_t *kernels =
        (a740_cl_compiled_kernel_t *)calloc(num_eps ? num_eps : 1u, sizeof(*kernels));
    if (!kernels) { free(ids); return -1; }

    /* Pass 2: Compile each OpEntryPoint Kernel function into native A740 64-bit ir3 ISA */
    for (uint32_t e = 0; e < num_eps; e++) {
        a740_cl_compiled_kernel_t *k = &kernels[e];
        snprintf(k->name, sizeof(k->name), "%s", eps[e].name);
        k->reqd_wg_size[0] = eps[e].local_size[0];
        k->reqd_wg_size[1] = eps[e].local_size[1];
        k->reqd_wg_size[2] = eps[e].local_size[2];

        /* Locate OpFunction for eps[e].fn_id */
        size_t fn_start = 0, fn_end = 0;
        size_t pos = 5u;
        while (pos < nwords) {
            uint32_t wc = w[pos] >> 16;
            uint32_t op = w[pos] & 0xFFFFu;
            if (op == SPV_OP_FUNCTION && wc >= 5u && w[pos + 2u] == eps[e].fn_id) {
                fn_start = pos;
                size_t q = pos + wc;
                while (q < nwords) {
                    uint32_t qwc = w[q] >> 16;
                    uint32_t qop = w[q] & 0xFFFFu;
                    if (qop == SPV_OP_FUNCTION_END) { fn_end = q; break; }
                    q += qwc;
                }
                break;
            }
            pos += wc;
        }

        a740_isa_stream_t isa;
        a740_isa_init(&isa);
        uint32_t next_reg = 4u, max_reg = 4u;
        uint32_t next_const = A740_C_ARG_BASE_SCALAR;

        if (fn_start > 0 && fn_end > fn_start) {
            /* Clear SSA regs before compiling this kernel */
            for (uint32_t id = 0; id < bound; id++) {
                ids[id].reg = 0;
                ids[id].off_reg = 0;
                ids[id].has_off_reg = false;
            }

            /* Pre-scan OpPhi instructions in this function */
            spv_phi_copy_t phi_copies[128];
            uint32_t num_phi_copies = 0;
            for (size_t p = fn_start; p < fn_end; ) {
                uint32_t wc = w[p] >> 16;
                uint32_t op = w[p] & 0xFFFFu;
                if (op == SPV_OP_PHI && wc >= 5u && w[p + 2u] < bound) {
                    ids[w[p + 2u]].type_id = w[p + 1u];
                    for (uint32_t pi = 3u; pi + 1u < wc && num_phi_copies < 128u; pi += 2u) {
                        phi_copies[num_phi_copies].src_id = w[p + pi];
                        phi_copies[num_phi_copies].pred_label_id = w[p + pi + 1u];
                        phi_copies[num_phi_copies].dst_id = w[p + 2u];
                        num_phi_copies++;
                    }
                }
                p += wc;
            }

            spv_label_pc_t labels[128];
            uint32_t num_labels = 0;
            spv_branch_patch_t patches[256];
            uint32_t num_patches = 0;
            uint32_t cur_label = 0;

            for (size_t p = fn_start; p < fn_end; ) {
                uint32_t wc = w[p] >> 16;
                uint32_t op = w[p] & 0xFFFFu;

                if (op == SPV_OP_FUNCTION_PARAMETER && wc >= 3u && w[p + 2u] < bound) {
                    uint32_t tid = w[p + 1u];
                    uint32_t pid = w[p + 2u];
                    ids[pid].type_id = tid;
                    if (k->num_args < A740_CL_MAX_ARGS) {
                        a740_cl_arg_meta_t *am = &k->args[k->num_args++];
                        memset(am, 0, sizeof(*am));
                        snprintf(am->name, sizeof(am->name), "%s", ids[pid].name[0] ? ids[pid].name : "arg");
                        const spv_id_info_t *t = &ids[tid];
                        if (t->tkind == SPV_T_IMAGE) {
                            am->kind = A740_ARG_IMAGE;
                            am->size_bytes = sizeof(void *);
                            am->is_image_write = t->is_img_write;
                            am->is_image_3d = t->is_img_3d;
                            am->hw_slot = am->is_image_write ? k->num_uav++ : k->num_tex++;
                            ids[pid].hw_slot = am->hw_slot;
                            next_const = (next_const + 3u) & ~3u;
                            am->const_scalar = next_const; am->const_dwords = 4u;
                            next_const += 4u;
                        } else if (t->tkind == SPV_T_SAMPLER) {
                            am->kind = A740_ARG_SAMPLER;
                            am->size_bytes = sizeof(void *);
                            am->hw_slot = k->num_samp++;
                            ids[pid].hw_slot = am->hw_slot;
                            am->const_scalar = next_const; am->const_dwords = 1u;
                            next_const += 1u;
                        } else if (t->tkind == SPV_T_POINTER && t->storage_class == 4u) {
                            am->kind = A740_ARG_LOCAL_PTR;
                            am->addr_qual = CL_KERNEL_ARG_ADDRESS_LOCAL;
                            am->const_scalar = next_const; am->const_dwords = 1u;
                            next_const += 1u;
                            uint32_t r = spv_alloc_reg(&next_reg, &max_reg, 1);
                            ids[pid].reg = r;
                            a740_isa_emit(&isa, a740_enc_mov_const(r, A740_TYPE_U32, am->const_scalar, A740_TYPE_U32, A740_FLAG_NONE));
                        } else if (t->tkind == SPV_T_POINTER) {
                            if (next_const & 1u) next_const++;
                            am->kind = (t->storage_class == 0u) ? A740_ARG_CONSTANT_PTR : A740_ARG_GLOBAL_PTR;
                            am->addr_qual = (t->storage_class == 0u) ? CL_KERNEL_ARG_ADDRESS_CONSTANT : CL_KERNEL_ARG_ADDRESS_GLOBAL;
                            am->size_bytes = sizeof(void *);
                            am->const_scalar = next_const; am->const_dwords = 2u;
                            next_const += 2u;
                            uint32_t r = spv_alloc_reg(&next_reg, &max_reg, 2);
                            ids[pid].reg = r;
                            a740_isa_emit(&isa, a740_enc_mov_const(r, A740_TYPE_U32, am->const_scalar, A740_TYPE_U32, A740_FLAG_NONE));
                            a740_isa_emit(&isa, a740_enc_mov_const(r + 1u, A740_TYPE_U32, am->const_scalar + 1u, A740_TYPE_U32, A740_FLAG_NONE));
                        } else {
                            uint32_t slots = spv_type_reg_slots(ids, bound, tid);
                            if (slots >= 2u && (next_const & 1u)) next_const++;
                            am->kind = (slots >= 2u) ? A740_ARG_SCALAR_64 : A740_ARG_SCALAR_32;
                            am->size_bytes = spv_type_size_bytes(ids, bound, tid);
                            am->const_scalar = next_const; am->const_dwords = slots;
                            next_const += slots;
                            uint32_t r = spv_alloc_reg(&next_reg, &max_reg, slots);
                            ids[pid].reg = r;
                            for (uint32_t s = 0; s < slots; s++) {
                                a740_isa_emit(&isa, a740_enc_mov_const(r + s, A740_TYPE_U32, am->const_scalar + s, A740_TYPE_U32, A740_FLAG_NONE));
                            }
                        }
                    }
                } else if (op == SPV_OP_LABEL && wc >= 2u) {
                    cur_label = w[p + 1u];
                    if (num_labels < 128u) {
                        labels[num_labels].label_id = cur_label;
                        labels[num_labels].pc = isa.len;
                        num_labels++;
                    }
                    if (isa.len > 0) a740_isa_emit(&isa, a740_enc_nop(0, A740_FLAG_JP));
                } else if (op == SPV_OP_PHI && wc >= 3u && w[p + 2u] < bound) {
                    (void)spv_materialize_reg(&isa, ids, bound, w[p + 2u], &next_reg, &max_reg);
                } else if ((op == SPV_OP_ACCESS_CHAIN || op == SPV_OP_INBOUNDS_ACCESS_CHAIN ||
                            op == SPV_OP_PTR_ACCESS_CHAIN || op == SPV_OP_INBOUNDS_PTR_AC) &&
                           wc >= 5u && w[p + 2u] < bound && w[p + 3u] < bound) {
                    uint32_t tid = w[p + 1u], rid = w[p + 2u], base_id = w[p + 3u];
                    ids[rid].type_id = tid;
                    ids[rid].reg = ids[base_id].reg;
                    uint32_t idx_id = w[p + 4u];
                    uint32_t idx_r = spv_materialize_reg(&isa, ids, bound, idx_id, &next_reg, &max_reg);
                    uint32_t elem_tid = (tid < bound) ? ids[tid].elem_type_id : 0;
                    uint32_t stride = spv_type_size_bytes(ids, bound, elem_tid);
                    uint32_t off_r = spv_alloc_reg(&next_reg, &max_reg, 1);
                    if (stride == 4u) {
                        a740_isa_emit(&isa, a740_enc_cat2_2(A740_OPC_SHL_B, off_r, a740_gpr(idx_r), a740_imm_src(2u), A740_FLAG_NONE));
                    } else if (stride == 8u) {
                        a740_isa_emit(&isa, a740_enc_cat2_2(A740_OPC_SHL_B, off_r, a740_gpr(idx_r), a740_imm_src(3u), A740_FLAG_NONE));
                    } else if (stride == 16u) {
                        a740_isa_emit(&isa, a740_enc_cat2_2(A740_OPC_SHL_B, off_r, a740_gpr(idx_r), a740_imm_src(4u), A740_FLAG_NONE));
                    } else {
                        uint32_t sr = spv_alloc_reg(&next_reg, &max_reg, 1);
                        a740_isa_emit(&isa, a740_enc_mov_imm(sr, A740_TYPE_U32, stride, A740_FLAG_NONE));
                        a740_isa_emit(&isa, a740_enc_cat2_2(A740_OPC_MUL_U24, off_r, a740_gpr(idx_r), a740_gpr(sr), A740_FLAG_NONE));
                    }
                    ids[rid].off_reg = off_r;
                    ids[rid].has_off_reg = true;
                } else if (op == SPV_OP_LOAD && wc >= 4u && w[p + 2u] < bound && w[p + 3u] < bound) {
                    uint32_t tid = w[p + 1u], rid = w[p + 2u], ptr_id = w[p + 3u];
                    ids[rid].type_id = tid;
                    uint32_t slots = spv_type_reg_slots(ids, bound, tid);
                    uint32_t dst = spv_alloc_reg(&next_reg, &max_reg, slots);
                    ids[rid].reg = dst;
                    if (ids[ptr_id].builtin >= 0) {
                        int32_t bi = ids[ptr_id].builtin;
                        uint32_t comps = (ids[tid].tkind == SPV_T_VECTOR) ? ids[tid].vec_count : 1u;
                        for (uint32_t d = 0; d < comps && d < 3u; d++) {
                            if (bi == 28) { /* GlobalInvocationId */
                                uint32_t ls = spv_alloc_reg(&next_reg, &max_reg, 1);
                                uint32_t gid = spv_alloc_reg(&next_reg, &max_reg, 1);
                                a740_isa_emit(&isa, a740_enc_mov_const(ls, A740_TYPE_U32, A740_C_LOCAL_SIZE_X + d, A740_TYPE_U32, A740_FLAG_NONE));
                                a740_isa_emit(&isa, a740_enc_cat3(A740_OPC_MAD_U24, gid, a740_gpr(A740_SHARED_WGID_X + d), a740_gpr(ls), a740_gpr(A740_LOCAL_ID_X + d), A740_FLAG_NONE));
                                a740_isa_emit(&isa, a740_enc_cat2_2(A740_OPC_ADD_U, dst + d, a740_gpr(gid), a740_const_src(A740_C_GLOBAL_OFF_X + d), A740_FLAG_NONE));
                            } else if (bi == 27) { /* LocalInvocationId */
                                a740_isa_emit(&isa, a740_enc_mov_gpr(dst + d, A740_TYPE_U32, A740_LOCAL_ID_X + d, A740_TYPE_U32, A740_FLAG_NONE));
                            } else if (bi == 26) { /* WorkgroupId */
                                a740_isa_emit(&isa, a740_enc_mov_gpr(dst + d, A740_TYPE_U32, A740_SHARED_WGID_X + d, A740_TYPE_U32, A740_FLAG_NONE));
                            } else if (bi == 25) { /* WorkgroupSize */
                                a740_isa_emit(&isa, a740_enc_mov_const(dst + d, A740_TYPE_U32, A740_C_LOCAL_SIZE_X + d, A740_TYPE_U32, A740_FLAG_NONE));
                            } else if (bi == 31) { /* GlobalSize */
                                a740_isa_emit(&isa, a740_enc_mov_const(dst + d, A740_TYPE_U32, A740_C_GLOBAL_SIZE_X + d, A740_TYPE_U32, A740_FLAG_NONE));
                            }
                        }
                    } else {
                        a740_type_t it = spv_type_is_float(ids, bound, tid) && !spv_type_is_64(ids, bound, tid)
                            ? A740_TYPE_F32 : A740_TYPE_U32;
                        uint32_t sc = (ids[ptr_id].type_id < bound) ? ids[ids[ptr_id].type_id].storage_class : 5u;
                        if (sc == 4u) {
                            uint32_t off = ids[ptr_id].has_off_reg ? ids[ptr_id].off_reg : ids[ptr_id].reg;
                            a740_isa_emit(&isa, a740_enc_ldl(dst, off, 0, it, slots, A740_FLAG_NONE));
                        } else if (ids[ptr_id].has_off_reg) {
                            a740_isa_emit(&isa, a740_enc_ldg_a(dst, ids[ptr_id].reg, ids[ptr_id].off_reg, it, slots, A740_FLAG_NONE));
                        } else {
                            a740_isa_emit(&isa, a740_enc_ldg(dst, ids[ptr_id].reg, 0, it, slots, A740_FLAG_NONE));
                        }
                        a740_isa_emit(&isa, a740_enc_nop(0, A740_FLAG_SY));
                    }
                } else if (op == SPV_OP_STORE && wc >= 3u && w[p + 1u] < bound && w[p + 2u] < bound) {
                    uint32_t ptr_id = w[p + 1u], val_id = w[p + 2u];
                    uint32_t vreg = spv_materialize_reg(&isa, ids, bound, val_id, &next_reg, &max_reg);
                    uint32_t vtid = ids[val_id].type_id;
                    uint32_t slots = spv_type_reg_slots(ids, bound, vtid);
                    a740_type_t it = spv_type_is_float(ids, bound, vtid) && !spv_type_is_64(ids, bound, vtid)
                        ? A740_TYPE_F32 : A740_TYPE_U32;
                    uint32_t sc = (ids[ptr_id].type_id < bound) ? ids[ids[ptr_id].type_id].storage_class : 5u;
                    if (sc == 4u) {
                        uint32_t off = ids[ptr_id].has_off_reg ? ids[ptr_id].off_reg : ids[ptr_id].reg;
                        a740_isa_emit(&isa, a740_enc_stl(off, 0, vreg, it, slots, A740_FLAG_NONE));
                    } else if (ids[ptr_id].has_off_reg) {
                        a740_isa_emit(&isa, a740_enc_stg_a(ids[ptr_id].reg, ids[ptr_id].off_reg, vreg, it, slots, A740_FLAG_NONE));
                    } else {
                        a740_isa_emit(&isa, a740_enc_stg(ids[ptr_id].reg, 0, vreg, it, slots, A740_FLAG_NONE));
                    }
                } else if (op == SPV_OP_COMPOSITE_EXTRACT && wc >= 5u && w[p + 2u] < bound && w[p + 3u] < bound) {
                    ids[w[p + 2u]].type_id = w[p + 1u];
                    uint32_t src_r = spv_materialize_reg(&isa, ids, bound, w[p + 3u], &next_reg, &max_reg);
                    ids[w[p + 2u]].reg = src_r + w[p + 4u];
                } else if ((op == SPV_OP_IADD || op == SPV_OP_FADD || op == SPV_OP_ISUB || op == SPV_OP_FSUB ||
                            op == SPV_OP_IMUL || op == SPV_OP_FMUL || op == SPV_OP_FDIV ||
                            op == SPV_OP_BITWISE_AND || op == SPV_OP_BITWISE_OR || op == SPV_OP_BITWISE_XOR ||
                            op == SPV_OP_SHL || op == SPV_OP_SHR_LOGICAL || op == SPV_OP_SHR_ARITH) &&
                           wc >= 5u && w[p + 2u] < bound) {
                    uint32_t tid = w[p + 1u], rid = w[p + 2u], a_id = w[p + 3u], b_id = w[p + 4u];
                    ids[rid].type_id = tid;
                    uint32_t ra = spv_materialize_reg(&isa, ids, bound, a_id, &next_reg, &max_reg);
                    uint32_t rb = spv_materialize_reg(&isa, ids, bound, b_id, &next_reg, &max_reg);
                    uint32_t slots = spv_type_reg_slots(ids, bound, tid);
                    uint32_t rd = spv_alloc_reg(&next_reg, &max_reg, slots);
                    ids[rid].reg = rd;
                    bool is64 = spv_type_is_64(ids, bound, tid);
                    if (is64 && spv_type_is_float(ids, bound, tid)) {
                        uint32_t t0 = spv_alloc_reg(&next_reg, &max_reg, 1), t1 = spv_alloc_reg(&next_reg, &max_reg, 1);
                        uint32_t t2 = spv_alloc_reg(&next_reg, &max_reg, 1), t3 = spv_alloc_reg(&next_reg, &max_reg, 1);
                        if (op == SPV_OP_FADD) a740_emit_f64_add(&isa, rd, rd + 1u, ra, ra + 1u, rb, rb + 1u, false, t0, t1, t2, t3);
                        else if (op == SPV_OP_FSUB) a740_emit_f64_add(&isa, rd, rd + 1u, ra, ra + 1u, rb, rb + 1u, true, t0, t1, t2, t3);
                        else if (op == SPV_OP_FMUL) a740_emit_f64_mul(&isa, rd, rd + 1u, ra, ra + 1u, rb, rb + 1u, t0, t1, t2, t3);
                        else if (op == SPV_OP_FDIV) a740_emit_f64_div(&isa, rd, rd + 1u, ra, ra + 1u, rb, rb + 1u, t0, t1, t2, t3);
                    } else if (is64) {
                        uint32_t t0 = spv_alloc_reg(&next_reg, &max_reg, 1), t1 = spv_alloc_reg(&next_reg, &max_reg, 1);
                        if (op == SPV_OP_IADD) a740_emit_i64_add(&isa, rd, rd + 1u, ra, ra + 1u, rb, rb + 1u, t0);
                        else if (op == SPV_OP_ISUB) a740_emit_i64_sub(&isa, rd, rd + 1u, ra, ra + 1u, rb, rb + 1u, t0);
                        else if (op == SPV_OP_IMUL) {
                            uint32_t t2 = spv_alloc_reg(&next_reg, &max_reg, 1), t3 = spv_alloc_reg(&next_reg, &max_reg, 1);
                            a740_emit_i64_mul(&isa, rd, rd + 1u, ra, ra + 1u, rb, rb + 1u, t0, t1, t2, t3);
                        } else if (op == SPV_OP_SHL) a740_emit_i64_shl(&isa, rd, rd + 1u, ra, ra + 1u, rb, t0, t1);
                        else if (op == SPV_OP_SHR_LOGICAL || op == SPV_OP_SHR_ARITH)
                            a740_emit_i64_shr(&isa, rd, rd + 1u, ra, ra + 1u, rb, op == SPV_OP_SHR_ARITH, t0, t1);
                    } else {
                        for (uint32_t c = 0; c < slots; c++) {
                            if (op == SPV_OP_FADD)      a740_isa_emit(&isa, a740_enc_cat2_2(A740_OPC_ADD_F, rd + c, a740_gpr(ra + c), a740_gpr(rb + c), A740_FLAG_NONE));
                            else if (op == SPV_OP_FSUB) { a740_src_t sb = a740_gpr(rb + c); sb.neg = true; a740_isa_emit(&isa, a740_enc_cat2_2(A740_OPC_ADD_F, rd + c, a740_gpr(ra + c), sb, A740_FLAG_NONE)); }
                            else if (op == SPV_OP_FMUL) a740_isa_emit(&isa, a740_enc_cat2_2(A740_OPC_MUL_F, rd + c, a740_gpr(ra + c), a740_gpr(rb + c), A740_FLAG_NONE));
                            else if (op == SPV_OP_FDIV) {
                                uint32_t rcp = spv_alloc_reg(&next_reg, &max_reg, 1);
                                a740_isa_emit(&isa, a740_enc_cat4(A740_OPC_RCP, rcp, a740_gpr(rb + c), A740_FLAG_NONE));
                                a740_isa_emit(&isa, a740_enc_cat2_2(A740_OPC_MUL_F, rd + c, a740_gpr(ra + c), a740_gpr(rcp), A740_FLAG_SS));
                            }
                            else if (op == SPV_OP_IADD) a740_isa_emit(&isa, a740_enc_cat2_2(A740_OPC_ADD_U, rd + c, a740_gpr(ra + c), a740_gpr(rb + c), A740_FLAG_NONE));
                            else if (op == SPV_OP_ISUB) a740_isa_emit(&isa, a740_enc_cat2_2(A740_OPC_SUB_U, rd + c, a740_gpr(ra + c), a740_gpr(rb + c), A740_FLAG_NONE));
                            else if (op == SPV_OP_IMUL) a740_isa_emit(&isa, a740_enc_cat2_2(A740_OPC_MULL_U, rd + c, a740_gpr(ra + c), a740_gpr(rb + c), A740_FLAG_NONE));
                            else if (op == SPV_OP_BITWISE_AND) a740_isa_emit(&isa, a740_enc_cat2_2(A740_OPC_AND_B, rd + c, a740_gpr(ra + c), a740_gpr(rb + c), A740_FLAG_NONE));
                            else if (op == SPV_OP_BITWISE_OR)  a740_isa_emit(&isa, a740_enc_cat2_2(A740_OPC_OR_B, rd + c, a740_gpr(ra + c), a740_gpr(rb + c), A740_FLAG_NONE));
                            else if (op == SPV_OP_BITWISE_XOR) a740_isa_emit(&isa, a740_enc_cat2_2(A740_OPC_XOR_B, rd + c, a740_gpr(ra + c), a740_gpr(rb + c), A740_FLAG_NONE));
                            else if (op == SPV_OP_SHL)         a740_isa_emit(&isa, a740_enc_cat2_2(A740_OPC_SHL_B, rd + c, a740_gpr(ra + c), a740_gpr(rb + c), A740_FLAG_NONE));
                            else if (op == SPV_OP_SHR_LOGICAL) a740_isa_emit(&isa, a740_enc_cat2_2(A740_OPC_SHR_B, rd + c, a740_gpr(ra + c), a740_gpr(rb + c), A740_FLAG_NONE));
                            else if (op == SPV_OP_SHR_ARITH)   a740_isa_emit(&isa, a740_enc_cat2_2(A740_OPC_ASHR_B, rd + c, a740_gpr(ra + c), a740_gpr(rb + c), A740_FLAG_NONE));
                        }
                    }
                } else if (op >= SPV_OP_IEQUAL && op <= SPV_OP_FORD_GREATER_THAN_EQ && wc >= 5u && w[p + 2u] < bound) {
                    uint32_t rid = w[p + 2u];
                    ids[rid].type_id = w[p + 1u];
                    uint32_t ra = spv_materialize_reg(&isa, ids, bound, w[p + 3u], &next_reg, &max_reg);
                    uint32_t rb = spv_materialize_reg(&isa, ids, bound, w[p + 4u], &next_reg, &max_reg);
                    uint32_t rd = spv_alloc_reg(&next_reg, &max_reg, 1);
                    ids[rid].reg = rd;
                    a740_cat2_opc_t cop = A740_OPC_CMPS_U;
                    a740_cond_t cc = A740_COND_EQ;
                    if (op >= SPV_OP_FORD_EQUAL) cop = A740_OPC_CMPS_F;
                    else if (op == SPV_OP_SLESS_THAN || op == SPV_OP_SLESS_THAN_EQ || op == SPV_OP_SGREATER_THAN || op == SPV_OP_SGREATER_THAN_EQ) cop = A740_OPC_CMPS_S;
                    if (op == SPV_OP_INOT_EQUAL || op == SPV_OP_FORD_NOT_EQUAL) cc = A740_COND_NE;
                    else if (op == SPV_OP_ULESS_THAN || op == SPV_OP_SLESS_THAN || op == SPV_OP_FORD_LESS_THAN) cc = A740_COND_LT;
                    else if (op == SPV_OP_ULESS_THAN_EQ || op == SPV_OP_SLESS_THAN_EQ || op == SPV_OP_FORD_LESS_THAN_EQ) cc = A740_COND_LE;
                    else if (op == SPV_OP_UGREATER_THAN || op == SPV_OP_SGREATER_THAN || op == SPV_OP_FORD_GREATER_THAN) cc = A740_COND_GT;
                    else if (op == SPV_OP_UGREATER_THAN_EQ || op == SPV_OP_SGREATER_THAN_EQ || op == SPV_OP_FORD_GREATER_THAN_EQ) cc = A740_COND_GE;
                    a740_isa_emit(&isa, a740_enc_cat2_cmp(cop, cc, rd, a740_gpr(ra), a740_gpr(rb), A740_FLAG_NONE));
                } else if (op == SPV_OP_SELECT && wc >= 6u && w[p + 2u] < bound) {
                    ids[w[p + 2u]].type_id = w[p + 1u];
                    uint32_t rc = spv_materialize_reg(&isa, ids, bound, w[p + 3u], &next_reg, &max_reg);
                    uint32_t rt = spv_materialize_reg(&isa, ids, bound, w[p + 4u], &next_reg, &max_reg);
                    uint32_t rf = spv_materialize_reg(&isa, ids, bound, w[p + 5u], &next_reg, &max_reg);
                    uint32_t rd = spv_alloc_reg(&next_reg, &max_reg, 1);
                    ids[w[p + 2u]].reg = rd;
                    a740_isa_emit(&isa, a740_enc_cat3(A740_OPC_SEL_B32, rd, a740_gpr(rt), a740_gpr(rc), a740_gpr(rf), A740_FLAG_NONE));
                } else if (op == SPV_OP_EXT_INST && wc >= 6u && w[p + 3u] == opencl_std_id && w[p + 2u] < bound) {
                    uint32_t rid = w[p + 2u], ext_op = w[p + 4u];
                    ids[rid].type_id = w[p + 1u];
                    uint32_t ra = spv_materialize_reg(&isa, ids, bound, w[p + 5u], &next_reg, &max_reg);
                    uint32_t rd = spv_alloc_reg(&next_reg, &max_reg, 1);
                    ids[rid].reg = rd;
                    if (ext_op == 61u || ext_op == 56u || ext_op == 57u || ext_op == 14u || ext_op == 20u || ext_op == 38u) {
                        a740_cat4_opc_t c4 = A740_OPC_SQRT;
                        if (ext_op == 56u) c4 = A740_OPC_RSQ;
                        else if (ext_op == 57u) c4 = A740_OPC_SIN;
                        else if (ext_op == 14u) c4 = A740_OPC_COS;
                        else if (ext_op == 20u) c4 = A740_OPC_EXP2;
                        else if (ext_op == 38u) c4 = A740_OPC_LOG2;
                        a740_isa_emit(&isa, a740_enc_cat4(c4, rd, a740_gpr(ra), A740_FLAG_NONE));
                        a740_isa_emit(&isa, a740_enc_nop(0, A740_FLAG_SS));
                    } else if ((ext_op == 26u || ext_op == 39u) && wc >= 8u) { /* fma / mad */
                        uint32_t rb = spv_materialize_reg(&isa, ids, bound, w[p + 6u], &next_reg, &max_reg);
                        uint32_t rc = spv_materialize_reg(&isa, ids, bound, w[p + 7u], &next_reg, &max_reg);
                        a740_isa_emit(&isa, a740_enc_cat3(A740_OPC_MAD_F32, rd, a740_gpr(ra), a740_gpr(rb), a740_gpr(rc), A740_FLAG_NONE));
                    } else if (ext_op == 23u) { /* fabs */
                        a740_src_t sa = a740_gpr(ra); sa.abs = true;
                        a740_isa_emit(&isa, a740_enc_cat2_1(A740_OPC_ABSNEG_F, rd, sa, A740_FLAG_NONE));
                    } else if (ext_op == 25u) { /* floor */
                        a740_isa_emit(&isa, a740_enc_cat2_1(A740_OPC_FLOOR_F, rd, a740_gpr(ra), A740_FLAG_NONE));
                    } else if (ext_op == 151u) { /* clz */
                        a740_isa_emit(&isa, a740_enc_cat2_1(A740_OPC_CLZ_B, rd, a740_gpr(ra), A740_FLAG_NONE));
                    } else if (ext_op == 166u) { /* popcount */
                        a740_isa_emit(&isa, a740_enc_cat2_1(A740_OPC_CBITS_B, rd, a740_gpr(ra), A740_FLAG_NONE));
                    }
                } else if (op == SPV_OP_SAMPLED_IMAGE && wc >= 5u && w[p + 2u] < bound) {
                    ids[w[p + 2u]].type_id = w[p + 1u];
                    ids[w[p + 2u]].img_id = w[p + 3u];
                    ids[w[p + 2u]].samp_id = w[p + 4u];
                } else if ((op == SPV_OP_IMAGE_SAMPLE_EXP_LOD || op == SPV_OP_IMAGE_READ || op == SPV_OP_IMAGE_FETCH) &&
                           wc >= 5u && w[p + 2u] < bound && w[p + 3u] < bound) {
                    uint32_t rid = w[p + 2u], img_ref = w[p + 3u], coord_id = w[p + 4u];
                    ids[rid].type_id = w[p + 1u];
                    uint32_t rd = spv_alloc_reg(&next_reg, &max_reg, 4);
                    ids[rid].reg = rd;
                    uint32_t cr = spv_materialize_reg(&isa, ids, bound, coord_id, &next_reg, &max_reg);
                    uint32_t tex = ids[img_ref].img_id ? ids[ids[img_ref].img_id].hw_slot : ids[img_ref].hw_slot;
                    uint32_t smp = ids[img_ref].samp_id ? ids[ids[img_ref].samp_id].hw_slot : 0u;
                    a740_type_t it = spv_type_is_float(ids, bound, w[p + 1u]) ? A740_TYPE_F32 : A740_TYPE_U32;
                    if (op == SPV_OP_IMAGE_SAMPLE_EXP_LOD) {
                        a740_isa_emit(&isa, a740_enc_sam(rd, cr, tex, smp, it, 0xFu, false, A740_FLAG_NONE));
                    } else {
                        a740_isa_emit(&isa, a740_enc_isam(rd, cr, tex, smp, it, 0xFu, false, A740_FLAG_NONE));
                    }
                    a740_isa_emit(&isa, a740_enc_nop(0, A740_FLAG_SY));
                } else if (op == SPV_OP_IMAGE_WRITE && wc >= 4u && w[p + 1u] < bound) {
                    uint32_t img_id = w[p + 1u], cr = spv_materialize_reg(&isa, ids, bound, w[p + 2u], &next_reg, &max_reg);
                    uint32_t vr = spv_materialize_reg(&isa, ids, bound, w[p + 3u], &next_reg, &max_reg);
                    a740_type_t it = spv_type_is_float(ids, bound, ids[w[p + 3u]].type_id) ? A740_TYPE_F32 : A740_TYPE_U32;
                    a740_isa_emit(&isa, a740_enc_stib(ids[img_id].hw_slot, cr, vr, it, 2u, 4u, A740_FLAG_NONE));
                } else if (op == SPV_OP_CONTROL_BARRIER || op == SPV_OP_MEMORY_BARRIER) {
                    k->uses_barrier = true;
                    a740_isa_emit(&isa, (op == SPV_OP_CONTROL_BARRIER)
                                  ? a740_enc_bar(true, true, true, true, A740_FLAG_NONE)
                                  : a740_enc_fence(true, true, true, true, A740_FLAG_NONE));
                    a740_isa_emit(&isa, a740_enc_nop(0, A740_FLAG_SY | A740_FLAG_SS));
                } else if (op == SPV_OP_BRANCH && wc >= 2u) {
                    spv_emit_phi_copies_for_pred(&isa, ids, bound, phi_copies, num_phi_copies, cur_label, &next_reg, &max_reg);
                    if (num_patches < 256u) {
                        patches[num_patches].insn_idx = a740_isa_emit(&isa, a740_enc_jump(0));
                        patches[num_patches].target_label_id = w[p + 1u];
                        num_patches++;
                    }
                } else if (op == SPV_OP_BRANCH_COND && wc >= 4u) {
                    spv_emit_phi_copies_for_pred(&isa, ids, bound, phi_copies, num_phi_copies, cur_label, &next_reg, &max_reg);
                    uint32_t cr = spv_materialize_reg(&isa, ids, bound, w[p + 1u], &next_reg, &max_reg);
                    a740_isa_emit(&isa, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_NE, A740_PRED_P0X, a740_gpr(cr), a740_imm_src(0u), A740_FLAG_NONE));
                    if (num_patches + 1u < 256u) {
                        patches[num_patches].insn_idx = a740_isa_emit(&isa, a740_enc_br(A740_PRED_P0X, true, 0));
                        patches[num_patches].target_label_id = w[p + 3u]; /* false label */
                        num_patches++;
                        patches[num_patches].insn_idx = a740_isa_emit(&isa, a740_enc_jump(0));
                        patches[num_patches].target_label_id = w[p + 2u]; /* true label */
                        num_patches++;
                    }
                    if (k->branchstack < 16u) k->branchstack++;
                } else if (op == SPV_OP_RETURN || op == SPV_OP_RETURN_VALUE) {
                    a740_isa_emit(&isa, a740_enc_nop(0, A740_FLAG_SY | A740_FLAG_SS));
                    a740_isa_emit(&isa, a740_enc_end());
                }
                p += wc;
            }

            /* Resolve all branch patches against label PCs */
            for (uint32_t pi = 0; pi < num_patches; pi++) {
                for (uint32_t li = 0; li < num_labels; li++) {
                    if (labels[li].label_id == patches[pi].target_label_id) {
                        a740_patch_branch(&isa, patches[pi].insn_idx, (int32_t)labels[li].pc - (int32_t)patches[pi].insn_idx);
                        break;
                    }
                }
            }
        }

        a740_isa_finalize(&isa);
        k->isa_words = isa.insns;
        k->isa_word_count = isa.len;
        k->full_regs = (max_reg >> 2) + 1u;
        if (k->full_regs < 2u) k->full_regs = 2u;
        if (k->full_regs > 48u) k->full_regs = 48u;
        k->constlen_vec4s = (next_const + 3u) / 4u;
        if (k->constlen_vec4s < 4u) k->constlen_vec4s = 4u;
    }

    free(ids);
    out_prog->num_kernels = num_eps;
    out_prog->kernels = kernels;
    return 0;
}
