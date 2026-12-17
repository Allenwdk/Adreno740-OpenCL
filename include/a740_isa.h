/* SPDX-License-Identifier: MIT */
/*
 * a740_isa.h - Adreno 740 (A7xx / ir3) 64-bit Native ISA Encoder
 *
 * Emits hardware-native 64-bit Adreno A7xx shader instructions (cat0..cat6)
 * directly for compute kernels. Verified in CI against Mesa 27.0 ir3_disasm.
 */
#ifndef A740_ISA_H
#define A740_ISA_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Register IDs (linear scalar numbering: r0.x=0, r0.y=1, ..., r47.w=191, r48.x=192) ---- */
#define A740_REG(r, c)          (((uint32_t)(r) << 2) | ((uint32_t)(c) & 3u))
#define A740_CONST(c, comp)     (((uint32_t)(c) << 2) | ((uint32_t)(comp) & 3u))

/* Predicate register p0.x..p0.w = reg 62 (0xF8..0xFB) */
#define A740_PRED_P0X           A740_REG(62, 0)

/* Shared GPRs (read-only wave-uniform registers populated by SP_CS_WIE_CNTL_0) */
#define A740_SHARED_WGID_X      A740_REG(48, 0) /* 0xC0 */
#define A740_SHARED_WGID_Y      A740_REG(48, 1) /* 0xC1 */
#define A740_SHARED_WGID_Z      A740_REG(48, 2) /* 0xC2 */

/* Local invocation ID populated by SP_CS_WIE_CNTL_0.LOCALIDREGID = 0x00 */
#define A740_LOCAL_ID_X         A740_REG(0, 0)
#define A740_LOCAL_ID_Y         A740_REG(0, 1)
#define A740_LOCAL_ID_Z         A740_REG(0, 2)

/* Constant RAM ABI layout (loaded via CP_LOAD_STATE6_FRAG) */
#define A740_C_LOCAL_SIZE_X     A740_CONST(0, 0)
#define A740_C_LOCAL_SIZE_Y     A740_CONST(0, 1)
#define A740_C_LOCAL_SIZE_Z     A740_CONST(0, 2)
#define A740_C_WORK_DIM         A740_CONST(0, 3)

#define A740_C_GLOBAL_OFF_X     A740_CONST(1, 0)
#define A740_C_GLOBAL_OFF_Y     A740_CONST(1, 1)
#define A740_C_GLOBAL_OFF_Z     A740_CONST(1, 2)
#define A740_C_RESERVED_1W      A740_CONST(1, 3)

#define A740_C_GLOBAL_SIZE_X    A740_CONST(2, 0)
#define A740_C_GLOBAL_SIZE_Y    A740_CONST(2, 1)
#define A740_C_GLOBAL_SIZE_Z    A740_CONST(2, 2)
#define A740_C_RESERVED_2W      A740_CONST(2, 3)

#define A740_C_NUM_GROUPS_X     A740_CONST(3, 0)
#define A740_C_NUM_GROUPS_Y     A740_CONST(3, 1)
#define A740_C_NUM_GROUPS_Z     A740_CONST(3, 2)
#define A740_C_RESERVED_3W      A740_CONST(3, 3)

/* Kernel arguments start at c4.x (scalar index 16) */
#define A740_C_ARG_BASE_SCALAR  16u

/* ---- Sync & Control Flags ---- */
#define A740_FLAG_NONE          0u
#define A740_FLAG_SY            (1u << 0) /* wait for long-latency (cat5/cat6) */
#define A740_FLAG_SS            (1u << 1) /* wait for short-latency (cat4/SFU) */
#define A740_FLAG_JP            (1u << 2) /* join point */
#define A740_FLAG_UL            (1u << 3) /* unlock */

/* ---- IR3 Type Enums (cat1 / cat6) ---- */
typedef enum a740_type {
    A740_TYPE_F16 = 0,
    A740_TYPE_F32 = 1,
    A740_TYPE_U16 = 2,
    A740_TYPE_U32 = 3,
    A740_TYPE_S16 = 4,
    A740_TYPE_S32 = 5,
    A740_TYPE_U8  = 6,
    A740_TYPE_S8  = 7,
} a740_type_t;

/* ---- Source Operand Descriptor ---- */
typedef enum a740_src_kind {
    A740_SRC_GPR   = 0,
    A740_SRC_CONST = 1,
    A740_SRC_IMM   = 2,
} a740_src_kind_t;

typedef struct a740_src {
    a740_src_kind_t kind;
    uint32_t        val;   /* GPR scalar id, const scalar id, or immediate */
    bool            neg;
    bool            abs;
} a740_src_t;

static inline a740_src_t a740_gpr(uint32_t reg) {
    a740_src_t s = { A740_SRC_GPR, reg, false, false };
    return s;
}

static inline a740_src_t a740_const_src(uint32_t c) {
    a740_src_t s = { A740_SRC_CONST, c, false, false };
    return s;
}

static inline a740_src_t a740_imm_src(uint32_t imm) {
    a740_src_t s = { A740_SRC_IMM, imm, false, false };
    return s;
}

/* ---- Cat2 ALU Opcodes (ir3 6-bit opc) ---- */
typedef enum a740_cat2_opc {
    A740_OPC_ADD_F      = 0,
    A740_OPC_MIN_F      = 1,
    A740_OPC_MAX_F      = 2,
    A740_OPC_MUL_F      = 3,
    A740_OPC_SIGN_F     = 4,
    A740_OPC_CMPS_F     = 5,
    A740_OPC_ABSNEG_F   = 6,
    A740_OPC_CMPV_F     = 7,
    A740_OPC_FLOOR_F    = 9,
    A740_OPC_CEIL_F     = 10,
    A740_OPC_RNDNE_F    = 11,
    A740_OPC_RNDAZ_F    = 12,
    A740_OPC_TRUNC_F    = 13,
    A740_OPC_ADD_U      = 16,
    A740_OPC_ADD_S      = 17,
    A740_OPC_SUB_U      = 18,
    A740_OPC_SUB_S      = 19,
    A740_OPC_CMPS_U     = 20,
    A740_OPC_CMPS_S     = 21,
    A740_OPC_MIN_U      = 22,
    A740_OPC_MIN_S      = 23,
    A740_OPC_MAX_U      = 24,
    A740_OPC_MAX_S      = 25,
    A740_OPC_ABSNEG_S   = 26,
    A740_OPC_AND_B      = 28,
    A740_OPC_OR_B       = 29,
    A740_OPC_NOT_B      = 30,
    A740_OPC_XOR_B      = 31,
    A740_OPC_MUL_U24    = 48,
    A740_OPC_MUL_S24    = 49,
    A740_OPC_MULL_U     = 50,
    A740_OPC_BFREV_B    = 51,
    A740_OPC_CLZ_S      = 52,
    A740_OPC_CLZ_B      = 53,
    A740_OPC_SHL_B      = 54,
    A740_OPC_SHR_B      = 55,
    A740_OPC_ASHR_B     = 56,
    A740_OPC_BARY_F     = 57,
    A740_OPC_CBITS_B    = 61,
} a740_cat2_opc_t;

/* ---- Cat2 Condition Codes for CMPS.* ---- */
typedef enum a740_cond {
    A740_COND_LT = 0,
    A740_COND_LE = 1,
    A740_COND_GT = 2,
    A740_COND_GE = 3,
    A740_COND_EQ = 4,
    A740_COND_NE = 5,
} a740_cond_t;

/* ---- Cat3 Opcodes ---- */
typedef enum a740_cat3_opc {
    A740_OPC_MAD_U16    = 0,
    A740_OPC_MADSH_U16  = 1,
    A740_OPC_MAD_S16    = 2,
    A740_OPC_MADSH_M16  = 3,
    A740_OPC_MAD_U24    = 4,
    A740_OPC_MAD_S24    = 5,
    A740_OPC_MAD_F16    = 6,
    A740_OPC_MAD_F32    = 7,
    A740_OPC_SEL_B16    = 8,
    A740_OPC_SEL_B32    = 9,
    A740_OPC_SEL_S16    = 10,
    A740_OPC_SEL_S32    = 11,
    A740_OPC_SEL_F16    = 12,
    A740_OPC_SEL_F32    = 13,
    A740_OPC_SHRM       = 17,
} a740_cat3_opc_t;

/* ---- Cat4 SFU Opcodes ---- */
typedef enum a740_cat4_opc {
    A740_OPC_RCP   = 0,
    A740_OPC_RSQ   = 1,
    A740_OPC_LOG2  = 2,
    A740_OPC_EXP2  = 3,
    A740_OPC_SIN   = 4,
    A740_OPC_COS   = 5,
    A740_OPC_SQRT  = 6,
} a740_cat4_opc_t;

/* ---- Cat6 Atomic Opcodes ---- */
typedef enum a740_atomic_op {
    A740_ATOMIC_ADD     = 0,
    A740_ATOMIC_SUB     = 1,
    A740_ATOMIC_XCHG    = 2,
    A740_ATOMIC_INC     = 3,
    A740_ATOMIC_DEC     = 4,
    A740_ATOMIC_CMPXCHG = 5,
    A740_ATOMIC_MIN     = 6,
    A740_ATOMIC_MAX     = 7,
    A740_ATOMIC_AND     = 8,
    A740_ATOMIC_OR      = 9,
    A740_ATOMIC_XOR     = 10,
} a740_atomic_op_t;

/* ---- Instruction Stream Builder ---- */
typedef struct a740_isa_stream {
    uint64_t *insns;
    uint32_t  cap;
    uint32_t  len;
    bool      oom;
} a740_isa_stream_t;

void     a740_isa_init(a740_isa_stream_t *s);
void     a740_isa_free(a740_isa_stream_t *s);
uint32_t a740_isa_emit(a740_isa_stream_t *s, uint64_t insn);
void     a740_isa_set_flags(uint64_t *insn, uint32_t flags);

/* Cat0 Control Flow */
uint64_t a740_enc_nop(uint32_t rpt, uint32_t flags);
uint64_t a740_enc_end(void);
uint64_t a740_enc_chmask(void);
uint64_t a740_enc_chsh(void);
uint64_t a740_enc_jump(int32_t rel_insns);
uint64_t a740_enc_br(uint32_t pred_reg, bool inv, int32_t rel_insns);
void     a740_patch_branch(a740_isa_stream_t *s, uint32_t idx, int32_t rel_insns);

/* Cat1 Move / Convert */
uint64_t a740_enc_mov_imm(uint32_t dst, a740_type_t type, uint32_t imm32, uint32_t flags);
uint64_t a740_enc_mov_gpr(uint32_t dst, a740_type_t dst_t, uint32_t src, a740_type_t src_t, uint32_t flags);
uint64_t a740_enc_mov_const(uint32_t dst, a740_type_t dst_t, uint32_t const_id, a740_type_t src_t, uint32_t flags);

/* Cat2 ALU (1-src and 2-src) */
uint64_t a740_enc_cat2_1(a740_cat2_opc_t opc, uint32_t dst, a740_src_t src0, uint32_t flags);
uint64_t a740_enc_cat2_2(a740_cat2_opc_t opc, uint32_t dst, a740_src_t src0, a740_src_t src1, uint32_t flags);
uint64_t a740_enc_cat2_cmp(a740_cat2_opc_t opc, a740_cond_t cond, uint32_t dst, a740_src_t src0, a740_src_t src1, uint32_t flags);

/* Cat3 3-src ALU (mad, sel) */
uint64_t a740_enc_cat3(a740_cat3_opc_t opc, uint32_t dst, a740_src_t src0, a740_src_t src1, a740_src_t src2, uint32_t flags);

/* Cat4 SFU (rcp, rsq, log2, exp2, sin, cos, sqrt) */
uint64_t a740_enc_cat4(a740_cat4_opc_t opc, uint32_t dst, a740_src_t src0, uint32_t flags);

/* Cat5 Texture Sampling (ir3-cat5.xml) */
uint64_t a740_enc_sam(uint32_t dst, uint32_t coord_gpr, uint32_t tex_id, uint32_t samp_id, a740_type_t type, uint32_t wrmask, bool is_3d, uint32_t flags);
uint64_t a740_enc_isam(uint32_t dst, uint32_t coord_gpr, uint32_t tex_id, uint32_t samp_id, a740_type_t type, uint32_t wrmask, bool is_3d, uint32_t flags);

/* Cat6 Global / Local / Private Memory, Images, Atomics */
uint64_t a740_enc_ldg(uint32_t dst, uint32_t addr_lo_gpr, int32_t imm_off, a740_type_t type, uint32_t dsize, uint32_t flags);
uint64_t a740_enc_stg(uint32_t addr_lo_gpr, int32_t imm_off, uint32_t src_gpr, a740_type_t type, uint32_t dsize, uint32_t flags);
uint64_t a740_enc_ldg_a(uint32_t dst, uint32_t addr_lo_gpr, uint32_t byte_off_gpr, a740_type_t type, uint32_t dsize, uint32_t flags);
uint64_t a740_enc_stg_a(uint32_t addr_lo_gpr, uint32_t byte_off_gpr, uint32_t src_gpr, a740_type_t type, uint32_t dsize, uint32_t flags);
uint64_t a740_enc_ldl(uint32_t dst, uint32_t off_gpr, int32_t imm_off, a740_type_t type, uint32_t dsize, uint32_t flags);
uint64_t a740_enc_stl(uint32_t off_gpr, int32_t imm_off, uint32_t src_gpr, a740_type_t type, uint32_t dsize, uint32_t flags);
uint64_t a740_enc_ldp(uint32_t dst, uint32_t off_gpr, int32_t imm_off, a740_type_t type, uint32_t dsize, uint32_t flags);
uint64_t a740_enc_stp(uint32_t off_gpr, int32_t imm_off, uint32_t src_gpr, a740_type_t type, uint32_t dsize, uint32_t flags);
uint64_t a740_enc_stib(uint32_t uav_id, uint32_t coord_gpr, uint32_t val_gpr, a740_type_t type, uint32_t dims, uint32_t comps, uint32_t flags);
uint64_t a740_enc_ldib(uint32_t dst, uint32_t uav_id, uint32_t coord_gpr, a740_type_t type, uint32_t dims, uint32_t comps, uint32_t flags);
uint64_t a740_enc_atomic_g(a740_atomic_op_t op, uint32_t dst, uint32_t addr_lo_gpr, uint32_t data_gpr, a740_type_t type, uint32_t flags);
uint64_t a740_enc_atomic_l(a740_atomic_op_t op, uint32_t dst, uint32_t off_gpr, uint32_t data_gpr, a740_type_t type, uint32_t flags);

/* Cat7 Barriers & Fences (ir3-cat7.xml) */
uint64_t a740_enc_bar(bool global_mem, bool local_mem, bool read, bool write, uint32_t flags);
uint64_t a740_enc_fence(bool global_mem, bool local_mem, bool read, bool write, uint32_t flags);

/* 64-bit Integer (int64/uint64) & IEEE-754 FP64 Lowering Emitters (tmp0..tmp3 are 4 scratch GPRs) */
void a740_emit_i64_add(a740_isa_stream_t *s, uint32_t dst_lo, uint32_t dst_hi, uint32_t a_lo, uint32_t a_hi, uint32_t b_lo, uint32_t b_hi, uint32_t tmp);
void a740_emit_i64_sub(a740_isa_stream_t *s, uint32_t dst_lo, uint32_t dst_hi, uint32_t a_lo, uint32_t a_hi, uint32_t b_lo, uint32_t b_hi, uint32_t tmp);
void a740_emit_i64_mul(a740_isa_stream_t *s, uint32_t dst_lo, uint32_t dst_hi, uint32_t a_lo, uint32_t a_hi, uint32_t b_lo, uint32_t b_hi, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3);
void a740_emit_i64_shl(a740_isa_stream_t *s, uint32_t dst_lo, uint32_t dst_hi, uint32_t a_lo, uint32_t a_hi, uint32_t sh, uint32_t t0, uint32_t t1);
void a740_emit_i64_shr(a740_isa_stream_t *s, uint32_t dst_lo, uint32_t dst_hi, uint32_t a_lo, uint32_t a_hi, uint32_t sh, bool is_signed, uint32_t t0, uint32_t t1);
void a740_emit_i64_cmp(a740_isa_stream_t *s, a740_cond_t cond, bool is_signed, uint32_t dst, uint32_t a_lo, uint32_t a_hi, uint32_t b_lo, uint32_t b_hi, uint32_t t0, uint32_t t1);

void a740_emit_f64_from_f32(a740_isa_stream_t *s, uint32_t dst_lo, uint32_t dst_hi, uint32_t src_f32, uint32_t t0, uint32_t t1, uint32_t t2);
void a740_emit_f32_from_f64(a740_isa_stream_t *s, uint32_t dst_f32, uint32_t src_lo, uint32_t src_hi, uint32_t t0, uint32_t t1, uint32_t t2);
void a740_emit_f64_add(a740_isa_stream_t *s, uint32_t dst_lo, uint32_t dst_hi, uint32_t a_lo, uint32_t a_hi, uint32_t b_lo, uint32_t b_hi, bool is_sub, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3);
void a740_emit_f64_mul(a740_isa_stream_t *s, uint32_t dst_lo, uint32_t dst_hi, uint32_t a_lo, uint32_t a_hi, uint32_t b_lo, uint32_t b_hi, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3);
void a740_emit_f64_div(a740_isa_stream_t *s, uint32_t dst_lo, uint32_t dst_hi, uint32_t a_lo, uint32_t a_hi, uint32_t b_lo, uint32_t b_hi, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3);
void a740_emit_f64_cmp(a740_isa_stream_t *s, a740_cond_t cond, uint32_t dst, uint32_t a_lo, uint32_t a_hi, uint32_t b_lo, uint32_t b_hi, uint32_t t0, uint32_t t1, uint32_t t2);

/* Insert A7xx pipeline delay NOPs, (sy)/(ss) sync flags, and (jp) join points (Mesa ir3_delay.c) */
void     a740_isa_legalize_delays(a740_isa_stream_t *s);

/* Legalize delays, terminate with end/chmask/chsh, and pad to 16-insn (128B) icache block */
void     a740_isa_finalize(a740_isa_stream_t *s);

#ifdef __cplusplus
}
#endif

#endif /* A740_ISA_H */
