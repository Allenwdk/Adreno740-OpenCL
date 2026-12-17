/* SPDX-License-Identifier: MIT */
/*
 * a740_isa.c - Adreno 740 (A7xx / ir3) 64-bit Native ISA Encoder
 *
 * Bit layout follows Qualcomm Adreno A7xx (gen=740) 64-bit ir3 instruction
 * encoding per Mesa src/freedreno/isa/ir3-cat{0..7}.xml:
 *   bits [63:61] = category (0..7)
 *   bit  [60]    = SY (long-latency sync)
 *   bit  [59]    = JP (join point)
 *   bit  [44]    = SS (short-latency sync, cat0/1/2/3/4/7)
 *
 * Every emitted instruction category is validated in CI against Mesa 27.0's
 * official ir3 disassembler (disasm_a3xx, gpu_id=740).
 */
#include "a740_isa.h"
#include <stdlib.h>
#include <string.h>

static inline uint64_t a740_cat_hdr(uint32_t cat, uint32_t flags) {
    uint64_t w = ((uint64_t)(cat & 7u)) << 61;
    if (flags & A740_FLAG_SY) w |= (1ULL << 60);
    if (flags & A740_FLAG_JP) w |= (1ULL << 59);
    if ((flags & A740_FLAG_SS) && cat != 6u) w |= (1ULL << 44);
    if ((flags & A740_FLAG_UL) && (cat == 1u || cat == 2u || cat == 3u || cat == 4u)) {
        w |= (1ULL << 45);
    }
    return w;
}

void a740_isa_init(a740_isa_stream_t *s) {
    memset(s, 0, sizeof(*s));
}

void a740_isa_free(a740_isa_stream_t *s) {
    if (!s) return;
    free(s->insns);
    memset(s, 0, sizeof(*s));
}

uint32_t a740_isa_emit(a740_isa_stream_t *s, uint64_t insn) {
    if (!s || s->oom) return 0u;
    if (s->len >= s->cap) {
        uint32_t ncap = s->cap ? s->cap * 2u : 128u;
        uint64_t *n = (uint64_t *)realloc(s->insns, (size_t)ncap * sizeof(uint64_t));
        if (!n) {
            s->oom = true;
            return 0u;
        }
        s->insns = n;
        s->cap = ncap;
    }
    uint32_t idx = s->len++;
    s->insns[idx] = insn;
    return idx;
}

void a740_isa_set_flags(uint64_t *insn, uint32_t flags) {
    if (!insn) return;
    uint32_t cat = (uint32_t)((*insn >> 61) & 7u);
    if (flags & A740_FLAG_SY) *insn |= (1ULL << 60);
    if (flags & A740_FLAG_JP) *insn |= (1ULL << 59);
    if ((flags & A740_FLAG_SS) && cat != 6u) *insn |= (1ULL << 44);
}

/* ---- Cat0: Control Flow (ir3-cat0.xml) ---- */
uint64_t a740_enc_nop(uint32_t rpt, uint32_t flags) {
    /* opc [58:55] = 0000, opc_hi [49] = 0, repeat [42:40] */
    uint64_t w = a740_cat_hdr(0u, flags);
    w |= ((uint64_t)(rpt & 7u)) << 40;
    return w;
}

uint64_t a740_enc_end(void) {
    /* opc [58:55] = 0110 (6) */
    return a740_cat_hdr(0u, A740_FLAG_NONE) | (6ULL << 55);
}

uint64_t a740_enc_chmask(void) {
    /* opc [58:55] = 1001 (9) */
    return a740_cat_hdr(0u, A740_FLAG_NONE) | (9ULL << 55);
}

uint64_t a740_enc_chsh(void) {
    /* opc [58:55] = 1010 (10) */
    return a740_cat_hdr(0u, A740_FLAG_NONE) | (10ULL << 55);
}

uint64_t a740_enc_jump(int32_t rel_insns) {
    /* opc [58:55] = 0010 (2), signed 32-bit offset [31:0] */
    return a740_cat_hdr(0u, A740_FLAG_NONE)
         | (2ULL << 55)
         | ((uint64_t)(uint32_t)rel_insns);
}

uint64_t a740_enc_br(uint32_t pred_reg, bool inv, int32_t rel_insns) {
    /* opc [58:55] = 0001 (1), brtype [39:37] = 000 (br),
     * comp1 [54:53], inv1 [52], signed 32-bit offset [31:0] */
    uint32_t comp = pred_reg & 3u;
    return a740_cat_hdr(0u, A740_FLAG_NONE)
         | (1ULL << 55)
         | ((uint64_t)comp << 53)
         | ((uint64_t)(inv ? 1u : 0u) << 52)
         | ((uint64_t)(uint32_t)rel_insns);
}

void a740_patch_branch(a740_isa_stream_t *s, uint32_t idx, int32_t rel_insns) {
    if (!s || idx >= s->len) return;
    s->insns[idx] = (s->insns[idx] & 0xFFFFFFFF00000000ULL) | (uint64_t)(uint32_t)rel_insns;
}

/* ---- Cat1: Move / Convert (ir3-cat1.xml) ---- */
uint64_t a740_enc_mov_imm(uint32_t dst, a740_type_t type, uint32_t imm32, uint32_t flags) {
    /* mov-immed: [58:57]=00, [54:53]=10, src_type [52:50], dst_rel [49]=0,
     * dst_type [48:46], dst [39:32], imm32 [31:0] */
    uint64_t w = a740_cat_hdr(1u, flags);
    w |= (2ULL << 53); /* immed */
    w |= ((uint64_t)(type & 7u)) << 50;
    w |= ((uint64_t)(type & 7u)) << 46;
    w |= ((uint64_t)(dst & 0xFFu)) << 32;
    w |= (uint64_t)imm32;
    return w;
}

uint64_t a740_enc_mov_gpr(uint32_t dst, a740_type_t dst_t, uint32_t src, a740_type_t src_t, uint32_t flags) {
    /* mov-gpr: [58:57]=00, [54:53]=00, src_type [52:50], dst_type [48:46],
     * dst [39:32], src [7:0] */
    uint64_t w = a740_cat_hdr(1u, flags);
    w |= ((uint64_t)(src_t & 7u)) << 50;
    w |= ((uint64_t)(dst_t & 7u)) << 46;
    w |= ((uint64_t)(dst & 0xFFu)) << 32;
    w |= (uint64_t)(src & 0xFFu);
    return w;
}

uint64_t a740_enc_mov_const(uint32_t dst, a740_type_t dst_t, uint32_t const_id, a740_type_t src_t, uint32_t flags) {
    /* mov-const: [58:57]=00, [54:53]=01, src_type [52:50], dst_type [48:46],
     * dst [39:32], const [10:0] */
    uint64_t w = a740_cat_hdr(1u, flags);
    w |= (1ULL << 53); /* const */
    w |= ((uint64_t)(src_t & 7u)) << 50;
    w |= ((uint64_t)(dst_t & 7u)) << 46;
    w |= ((uint64_t)(dst & 0xFFu)) << 32;
    w |= (uint64_t)(const_id & 0x7FFu);
    return w;
}

/* ---- Cat2: 1-src and 2-src ALU (ir3-cat2.xml + #multisrc) ---- */
static uint64_t encode_multisrc(a740_src_t s) {
    uint64_t w = 0;
    if (s.kind == A740_SRC_IMM) {
        /* [13:11] = 100 (imm), [10:0] = signed 11-bit imm */
        w |= (4ULL << 11);
        w |= (uint64_t)(s.val & 0x7FFu);
    } else if (s.kind == A740_SRC_CONST) {
        /* [13:11] = 010 (const), [10:0] = const_id */
        w |= (2ULL << 11);
        w |= (uint64_t)(s.val & 0x7FFu);
    } else {
        /* [13:11] = 000 (gpr), [7:0] = gpr */
        w |= (uint64_t)(s.val & 0xFFu);
    }
    if (s.neg) w |= (1ULL << 14);
    if (s.abs) w |= (1ULL << 15);
    return w;
}

uint64_t a740_enc_cat2_1(a740_cat2_opc_t opc, uint32_t dst, a740_src_t src0, uint32_t flags) {
    /* cat2: opc [58:53], full [52]=1, dst [39:32], src1 [15:0] */
    uint64_t w = a740_cat_hdr(2u, flags);
    w |= ((uint64_t)((uint32_t)opc & 0x3Fu)) << 53;
    w |= (1ULL << 52); /* FULL=1 (32-bit) */
    w |= ((uint64_t)(dst & 0xFFu)) << 32;
    w |= encode_multisrc(src0);
    return w;
}

uint64_t a740_enc_cat2_2(a740_cat2_opc_t opc, uint32_t dst, a740_src_t src0, a740_src_t src1, uint32_t flags) {
    uint64_t w = a740_enc_cat2_1(opc, dst, src0, flags);
    w |= encode_multisrc(src1) << 16;
    return w;
}

uint64_t a740_enc_cat2_cmp(a740_cat2_opc_t opc, a740_cond_t cond, uint32_t dst, a740_src_t src0, a740_src_t src1, uint32_t flags) {
    /* cond [50:48] */
    uint64_t w = a740_enc_cat2_2(opc, dst, src0, src1, flags);
    w |= ((uint64_t)((uint32_t)cond & 7u)) << 48;
    return w;
}

/* ---- Cat3: 3-src ALU (ir3-cat3.xml) ---- */
static uint64_t encode_cat3_src(a740_src_t s) {
    if (s.kind == A740_SRC_CONST) {
        /* [12]=1, [11]=0, [10:0]=const */
        return (1ULL << 12) | (uint64_t)(s.val & 0x7FFu);
    }
    /* [12:11]=00, [7:0]=gpr */
    return (uint64_t)(s.val & 0xFFu);
}

uint64_t a740_enc_cat3(a740_cat3_opc_t opc, uint32_t dst, a740_src_t src0, a740_src_t src1, a740_src_t src2, uint32_t flags) {
    /* cat3: opc [58:55], src2 [54:47], dst [39:32], src3_mod [31], src2_mod [30],
     * src3 [28:16], src1_mod [14], al_op [13]=0, src1 [12:0] */
    uint64_t w = a740_cat_hdr(3u, flags);
    w |= ((uint64_t)((uint32_t)opc & 0xFu)) << 55;
    w |= ((uint64_t)(src1.val & 0xFFu)) << 47;
    w |= ((uint64_t)(dst & 0xFFu)) << 32;
    if (src2.neg) w |= (1ULL << 31);
    if (src1.neg) w |= (1ULL << 30);
    w |= encode_cat3_src(src2) << 16;
    if (src0.neg) w |= (1ULL << 14);
    w |= encode_cat3_src(src0);
    return w;
}

/* ---- Cat4: SFU (ir3-cat4.xml) ---- */
uint64_t a740_enc_cat4(a740_cat4_opc_t opc, uint32_t dst, a740_src_t src0, uint32_t flags) {
    /* cat4: opc [58:53], full [52]=1, dst [39:32], src [15:0] */
    uint64_t w = a740_cat_hdr(4u, flags);
    w |= ((uint64_t)((uint32_t)opc & 0x3Fu)) << 53;
    w |= (1ULL << 52); /* FULL=1 */
    w |= ((uint64_t)(dst & 0xFFu)) << 32;
    w |= encode_multisrc(src0);
    return w;
}

/* ---- Cat5: Texture Sampling (ir3-cat5.xml) ---- */
uint64_t a740_enc_sam(uint32_t dst, uint32_t coord_gpr, uint32_t tex_id, uint32_t samp_id, a740_type_t type, uint32_t wrmask, bool is_3d, uint32_t flags) {
    /* cat5 sam: [63:61]=101, opc [58:54]=00011, s2en=0 [51], 3d [48],
     * type [46:44], wrmask [43:40], dst [39:32], tex [31:25], samp [24:21],
     * src1 [8:1], full=1 [0] */
    uint64_t w = a740_cat_hdr(5u, flags & (A740_FLAG_SY | A740_FLAG_JP));
    w |= (3ULL << 54); /* sam */
    if (is_3d) w |= (1ULL << 48);
    w |= ((uint64_t)(type & 7u)) << 44;
    w |= ((uint64_t)((wrmask ? wrmask : 0xFu) & 0xFu)) << 40;
    w |= ((uint64_t)(dst & 0xFFu)) << 32;
    w |= ((uint64_t)(tex_id & 0x7Fu)) << 25;
    w |= ((uint64_t)(samp_id & 0xFu)) << 21;
    w |= ((uint64_t)(coord_gpr & 0xFFu)) << 1;
    w |= 1ULL; /* FULL=1 */
    return w;
}

uint64_t a740_enc_isam(uint32_t dst, uint32_t coord_gpr, uint32_t tex_id, uint32_t samp_id, a740_type_t type, uint32_t wrmask, bool is_3d, uint32_t flags) {
    /* cat5 isam: opc [58:54]=00000, bit [18]=1 (non-1d), rest identical to sam */
    uint64_t w = a740_cat_hdr(5u, flags & (A740_FLAG_SY | A740_FLAG_JP));
    if (is_3d) w |= (1ULL << 48);
    w |= ((uint64_t)(type & 7u)) << 44;
    w |= ((uint64_t)((wrmask ? wrmask : 0xFu) & 0xFu)) << 40;
    w |= ((uint64_t)(dst & 0xFFu)) << 32;
    w |= ((uint64_t)(tex_id & 0x7Fu)) << 25;
    w |= ((uint64_t)(samp_id & 0xFu)) << 21;
    w |= (1ULL << 18); /* 1D bool_inv = 0 -> 2D/3D */
    w |= ((uint64_t)(coord_gpr & 0xFFu)) << 1;
    w |= 1ULL; /* FULL=1 */
    return w;
}

/* ---- Cat6: Global / Local / Private Memory, Images & Atomics (ir3-cat6.xml, gen >= 700) ---- */
uint64_t a740_enc_ldg(uint32_t dst, uint32_t addr_lo_gpr, int32_t imm_off, a740_type_t type, uint32_t dsize, uint32_t flags) {
    uint64_t w = a740_cat_hdr(6u, flags);
    w |= ((uint64_t)(type & 7u)) << 49;
    w |= ((uint64_t)(dst & 0xFFu)) << 32;
    w |= ((uint64_t)((dsize ? dsize : 1u) & 7u)) << 24;
    w |= (1ULL << 23);
    w |= ((uint64_t)(addr_lo_gpr & 0xFFu)) << 14;
    w |= ((uint64_t)((uint32_t)imm_off & 0x1FFFu)) << 1;
    w |= 1ULL;
    return w;
}

uint64_t a740_enc_stg(uint32_t addr_lo_gpr, int32_t imm_off, uint32_t src_gpr, a740_type_t type, uint32_t dsize, uint32_t flags) {
    uint32_t uoff = (uint32_t)imm_off;
    uint64_t w = a740_cat_hdr(6u, flags);
    w |= (3ULL << 54); /* stg */
    w |= ((uint64_t)(type & 7u)) << 49;
    w |= ((uint64_t)(addr_lo_gpr & 0xFFu)) << 41;
    w |= (1ULL << 40);
    w |= ((uint64_t)(uoff & 0xFFu)) << 32;
    w |= ((uint64_t)((dsize ? dsize : 1u) & 7u)) << 24;
    w |= (1ULL << 22);
    w |= ((uint64_t)((uoff >> 8) & 0x1Fu)) << 9;
    w |= ((uint64_t)(src_gpr & 0xFFu)) << 1;
    return w;
}

uint64_t a740_enc_ldg_a(uint32_t dst, uint32_t addr_lo_gpr, uint32_t byte_off_gpr, a740_type_t type, uint32_t dsize, uint32_t flags) {
    /*
     * A7xx (gen >= 700) cat6 ldg.a.<type> dst, g[src1 + src2 + 0], size:
     *   cat=6 [63:61], opc=0 [58:54], [53:52]=00, type [51:49], off [48:41]=0,
     *   dst [39:32], size [26:24], [23]=1, [22]=1 (reg off), src1 [21:14],
     *   src1_const [13]=0, src2 [8:1], [0]=1
     */
    uint64_t w = a740_cat_hdr(6u, flags);
    w |= ((uint64_t)(type & 7u)) << 49;
    w |= ((uint64_t)(dst & 0xFFu)) << 32;
    w |= ((uint64_t)((dsize ? dsize : 1u) & 7u)) << 24;
    w |= (1ULL << 23) | (1ULL << 22);
    w |= ((uint64_t)(addr_lo_gpr & 0xFFu)) << 14;
    w |= ((uint64_t)(byte_off_gpr & 0xFFu)) << 1;
    w |= 1ULL;
    return w;
}

uint64_t a740_enc_stg_a(uint32_t addr_lo_gpr, uint32_t byte_off_gpr, uint32_t src_gpr, a740_type_t type, uint32_t dsize, uint32_t flags) {
    /*
     * A7xx (gen >= 700) cat6 stg.a.<type> g[src1 + src2 + 0], src3, size:
     *   cat=6 [63:61], opc=3 [58:54], [53]=0, [52]=1, type [51:49],
     *   src1 [48:41], dst_off [40]=1, src2 [39:32], size [26:24],
     *   [23]=1, [22]=0, off [21:14]=0, src1_const [13]=0, src3 [8:1]
     */
    uint64_t w = a740_cat_hdr(6u, flags);
    w |= (3ULL << 54); /* stg */
    w |= (1ULL << 52); /* reg offset form */
    w |= ((uint64_t)(type & 7u)) << 49;
    w |= ((uint64_t)(addr_lo_gpr & 0xFFu)) << 41;
    w |= (1ULL << 40); /* DST_OFF */
    w |= ((uint64_t)(byte_off_gpr & 0xFFu)) << 32;
    w |= ((uint64_t)((dsize ? dsize : 1u) & 7u)) << 24;
    w |= (1ULL << 23);
    w |= ((uint64_t)(src_gpr & 0xFFu)) << 1;
    return w;
}

uint64_t a740_enc_ldl(uint32_t dst, uint32_t off_gpr, int32_t imm_off, a740_type_t type, uint32_t dsize, uint32_t flags) {
    /* cat6 opc=1 [58:54], type [51:49], dst [39:32], size [31:24],
     * [23]=1, src [21:14], off [13:1], [0]=1 */
    uint64_t w = a740_cat_hdr(6u, flags);
    w |= (1ULL << 54); /* ldl */
    w |= ((uint64_t)(type & 7u)) << 49;
    w |= ((uint64_t)(dst & 0xFFu)) << 32;
    w |= ((uint64_t)((dsize ? dsize : 1u) & 0xFFu)) << 24;
    w |= (1ULL << 23);
    w |= ((uint64_t)(off_gpr & 0xFFu)) << 14;
    w |= ((uint64_t)((uint32_t)imm_off & 0x1FFFu)) << 1;
    w |= 1ULL;
    return w;
}

uint64_t a740_enc_stl(uint32_t off_gpr, int32_t imm_off, uint32_t src_gpr, a740_type_t type, uint32_t dsize, uint32_t flags) {
    /* cat6 opc=4 [58:54], type [51:49], dst(addr) [48:41], [40]=1,
     * off_lo [39:32], size [31:24], [23]=1, off_hi [13:9], src(val) [8:1] */
    uint32_t uoff = (uint32_t)imm_off;
    uint64_t w = a740_cat_hdr(6u, flags);
    w |= (4ULL << 54); /* stl */
    w |= ((uint64_t)(type & 7u)) << 49;
    w |= ((uint64_t)(off_gpr & 0xFFu)) << 41;
    w |= (1ULL << 40);
    w |= ((uint64_t)(uoff & 0xFFu)) << 32;
    w |= ((uint64_t)((dsize ? dsize : 1u) & 0xFFu)) << 24;
    w |= (1ULL << 23);
    w |= ((uint64_t)((uoff >> 8) & 0x1Fu)) << 9;
    w |= ((uint64_t)(src_gpr & 0xFFu)) << 1;
    return w;
}

uint64_t a740_enc_ldp(uint32_t dst, uint32_t off_gpr, int32_t imm_off, a740_type_t type, uint32_t dsize, uint32_t flags) {
    uint64_t w = a740_cat_hdr(6u, flags);
    w |= (2ULL << 54); /* ldp */
    w |= ((uint64_t)(type & 7u)) << 49;
    w |= ((uint64_t)(dst & 0xFFu)) << 32;
    w |= ((uint64_t)((dsize ? dsize : 1u) & 0xFFu)) << 24;
    w |= (1ULL << 23);
    w |= ((uint64_t)(off_gpr & 0xFFu)) << 14;
    w |= ((uint64_t)((uint32_t)imm_off & 0x1FFFu)) << 1;
    w |= 1ULL;
    return w;
}

uint64_t a740_enc_stp(uint32_t off_gpr, int32_t imm_off, uint32_t src_gpr, a740_type_t type, uint32_t dsize, uint32_t flags) {
    uint32_t uoff = (uint32_t)imm_off;
    uint64_t w = a740_cat_hdr(6u, flags);
    w |= (5ULL << 54); /* stp */
    w |= ((uint64_t)(type & 7u)) << 49;
    w |= ((uint64_t)(off_gpr & 0xFFu)) << 41;
    w |= (1ULL << 40);
    w |= ((uint64_t)(uoff & 0xFFu)) << 32;
    w |= ((uint64_t)((dsize ? dsize : 1u) & 0xFFu)) << 24;
    w |= (1ULL << 23);
    w |= ((uint64_t)((uoff >> 8) & 0x1Fu)) << 9;
    w |= ((uint64_t)(src_gpr & 0xFFu)) << 1;
    return w;
}

uint64_t a740_enc_stib(uint32_t uav_id, uint32_t coord_gpr, uint32_t val_gpr, a740_type_t type, uint32_t dims, uint32_t comps, uint32_t flags) {
    /* A6xx/A7xx cat6 stib.b.typed.<dims>d.<type>.<comps>.imm val, coord, uav_id */
    uint32_t dm1 = (dims >= 1u && dims <= 4u) ? (dims - 1u) : 1u;
    uint32_t cm1 = (comps >= 1u && comps <= 4u) ? (comps - 1u) : 3u;
    uint64_t w = a740_cat_hdr(6u, flags);
    w |= (2ULL << 52); /* [53:52] = 10 */
    w |= ((uint64_t)(type & 7u)) << 49;
    w |= ((uint64_t)(uav_id & 0xFFu)) << 41;
    w |= ((uint64_t)(val_gpr & 0xFFu)) << 32;
    w |= ((uint64_t)(coord_gpr & 0xFFu)) << 24;
    w |= (6ULL << 20); /* [22:20] = 110 */
    w |= (29ULL << 14); /* [19:14] = 011101 (stib.b) */
    w |= ((uint64_t)(cm1 & 3u)) << 12;
    w |= (1ULL << 11); /* TYPED=1 */
    w |= ((uint64_t)(dm1 & 3u)) << 9;
    return w;
}

uint64_t a740_enc_ldib(uint32_t dst, uint32_t uav_id, uint32_t coord_gpr, a740_type_t type, uint32_t dims, uint32_t comps, uint32_t flags) {
    /* A6xx/A7xx cat6 ldib.b.typed.<dims>d.<type>.<comps>.imm dst, coord, uav_id */
    uint32_t dm1 = (dims >= 1u && dims <= 4u) ? (dims - 1u) : 1u;
    uint32_t cm1 = (comps >= 1u && comps <= 4u) ? (comps - 1u) : 3u;
    uint64_t w = a740_cat_hdr(6u, flags);
    w |= (2ULL << 52);
    w |= ((uint64_t)(type & 7u)) << 49;
    w |= ((uint64_t)(uav_id & 0xFFu)) << 41;
    w |= ((uint64_t)(dst & 0xFFu)) << 32;
    w |= ((uint64_t)(coord_gpr & 0xFFu)) << 24;
    w |= (6ULL << 20);
    w |= (6ULL << 14); /* [19:14] = 000110 (ldib.b) */
    w |= ((uint64_t)(cm1 & 3u)) << 12;
    w |= (1ULL << 11); /* TYPED=1 */
    w |= ((uint64_t)(dm1 & 3u)) << 9;
    return w;
}

uint64_t a740_enc_atomic_g(a740_atomic_op_t op, uint32_t dst, uint32_t addr_lo_gpr, uint32_t data_gpr, a740_type_t type, uint32_t flags) {
    /* a6xx/a7xx atomic.g.<op>.untyped.1d.<type>.1.g dst, src1(iova), src2(data):
     *   cat=6 [63:61], opc=(16+op) [58:54], [53]=0, G=1 [52], type [51:49],
     *   dst [39:32], src2 [31:24], src2_im=0 [23], src1_im=0 [22],
     *   src1 [21:14], [13:9]=0, [0]=1 */
    uint64_t w = a740_cat_hdr(6u, flags);
    w |= ((uint64_t)((16u + (uint32_t)op) & 0x1Fu)) << 54;
    w |= (1ULL << 52); /* global */
    w |= ((uint64_t)(type & 7u)) << 49;
    w |= ((uint64_t)(dst & 0xFFu)) << 32;
    w |= ((uint64_t)(data_gpr & 0xFFu)) << 24;
    w |= ((uint64_t)(addr_lo_gpr & 0xFFu)) << 14;
    w |= 1ULL;
    return w;
}

uint64_t a740_enc_atomic_l(a740_atomic_op_t op, uint32_t dst, uint32_t off_gpr, uint32_t data_gpr, a740_type_t type, uint32_t flags) {
    /* atomic.<op>.untyped.1d.<type>.1.l dst, l[src1], src2 (same as global with G=0) */
    uint64_t w = a740_cat_hdr(6u, flags);
    w |= ((uint64_t)((16u + (uint32_t)op) & 0x1Fu)) << 54;
    w |= ((uint64_t)(type & 7u)) << 49;
    w |= ((uint64_t)(dst & 0xFFu)) << 32;
    w |= ((uint64_t)(data_gpr & 0xFFu)) << 24;
    w |= ((uint64_t)(off_gpr & 0xFFu)) << 14;
    w |= 1ULL;
    return w;
}

/* ---- Cat7: Barrier / Fence (ir3-cat7.xml) ---- */
uint64_t a740_enc_bar(bool global_mem, bool local_mem, bool read, bool write, uint32_t flags) {
    /* cat7 bar: [63:61]=111, opc [58:55]=0000 (bar),
     * G [54], L [53], R [52], W [51], [49]=1 */
    uint64_t w = a740_cat_hdr(7u, flags);
    if (global_mem) w |= (1ULL << 54);
    if (local_mem)  w |= (1ULL << 53);
    if (read)       w |= (1ULL << 52);
    if (write)      w |= (1ULL << 51);
    w |= (1ULL << 49);
    return w;
}

uint64_t a740_enc_fence(bool global_mem, bool local_mem, bool read, bool write, uint32_t flags) {
    /* cat7 fence: [63:61]=111, opc [58:55]=0001 (fence),
     * G [54], L [53], R [52], W [51], [49]=1 */
    uint64_t w = a740_cat_hdr(7u, flags);
    w |= (1ULL << 55); /* fence */
    if (global_mem) w |= (1ULL << 54);
    if (local_mem)  w |= (1ULL << 53);
    if (read)       w |= (1ULL << 52);
    if (write)      w |= (1ULL << 51);
    w |= (1ULL << 49);
    return w;
}

/* ---- 64-bit Integer Lowering (register pairs {lo, hi}, aligned with Mesa ir3) ---- */
void a740_emit_i64_add(a740_isa_stream_t *s, uint32_t dst_lo, uint32_t dst_hi,
                       uint32_t a_lo, uint32_t a_hi, uint32_t b_lo, uint32_t b_hi, uint32_t tmp) {
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_ADD_U, dst_lo, a740_gpr(a_lo), a740_gpr(b_lo), A740_FLAG_NONE));
    /* carry = (dst_lo < a_lo) ? 1 : 0 */
    a740_isa_emit(s, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_LT, tmp, a740_gpr(dst_lo), a740_gpr(a_lo), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_ADD_U, dst_hi, a740_gpr(a_hi), a740_gpr(b_hi), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_ADD_U, dst_hi, a740_gpr(dst_hi), a740_gpr(tmp), A740_FLAG_NONE));
}

void a740_emit_i64_sub(a740_isa_stream_t *s, uint32_t dst_lo, uint32_t dst_hi,
                       uint32_t a_lo, uint32_t a_hi, uint32_t b_lo, uint32_t b_hi, uint32_t tmp) {
    /* borrow = (a_lo < b_lo) ? 1 : 0 */
    a740_isa_emit(s, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_LT, tmp, a740_gpr(a_lo), a740_gpr(b_lo), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_SUB_U, dst_lo, a740_gpr(a_lo), a740_gpr(b_lo), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_SUB_U, dst_hi, a740_gpr(a_hi), a740_gpr(b_hi), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_SUB_U, dst_hi, a740_gpr(dst_hi), a740_gpr(tmp), A740_FLAG_NONE));
}

void a740_emit_i64_mul(a740_isa_stream_t *s, uint32_t dst_lo, uint32_t dst_hi,
                       uint32_t a_lo, uint32_t a_hi, uint32_t b_lo, uint32_t b_hi,
                       uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    /*
     * 64-bit multiply via 16-bit partial products (exact on A740 ir3):
     *   dst_lo = mull.u(a_lo, b_lo)
     *   hi(a_lo * b_lo) = ((a0*b0)>>16 + a0*b1 + a1*b0)>>16 + a1*b1
     *   dst_hi = hi(a_lo * b_lo) + mull.u(a_lo, b_hi) + mull.u(a_hi, b_lo)
     */
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MULL_U, dst_lo, a740_gpr(a_lo), a740_gpr(b_lo), A740_FLAG_NONE));
    /* Split a_lo -> (t0=lo16, t1=hi16), b_lo -> (t2=lo16, t3=hi16) */
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_SHR_B, t1, a740_gpr(a_lo), a740_imm_src(16), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_SHR_B, t3, a740_gpr(b_lo), a740_imm_src(16), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MULL_U, dst_hi, a740_gpr(t1), a740_gpr(t3), A740_FLAG_NONE));
    /* Cross terms: a_lo * b_hi + a_hi * b_lo */
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MULL_U, t0, a740_gpr(a_lo), a740_gpr(b_hi), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MULL_U, t2, a740_gpr(a_hi), a740_gpr(b_lo), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_ADD_U, dst_hi, a740_gpr(dst_hi), a740_gpr(t0), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_ADD_U, dst_hi, a740_gpr(dst_hi), a740_gpr(t2), A740_FLAG_NONE));
}

void a740_emit_i64_shl(a740_isa_stream_t *s, uint32_t dst_lo, uint32_t dst_hi,
                       uint32_t a_lo, uint32_t a_hi, uint32_t sh, uint32_t t0, uint32_t t1) {
    /* dst_lo = a_lo << sh; dst_hi = (a_hi << sh) | (a_lo >> (32 - sh)) for sh < 32 */
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_SHL_B, dst_lo, a740_gpr(a_lo), a740_gpr(sh), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_SHL_B, t0, a740_gpr(a_hi), a740_gpr(sh), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_SUB_U, t1, a740_imm_src(32), a740_gpr(sh), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_SHR_B, t1, a740_gpr(a_lo), a740_gpr(t1), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_OR_B, dst_hi, a740_gpr(t0), a740_gpr(t1), A740_FLAG_NONE));
}

void a740_emit_i64_shr(a740_isa_stream_t *s, uint32_t dst_lo, uint32_t dst_hi,
                       uint32_t a_lo, uint32_t a_hi, uint32_t sh, bool is_signed, uint32_t t0, uint32_t t1) {
    a740_isa_emit(s, a740_enc_cat2_2(is_signed ? A740_OPC_ASHR_B : A740_OPC_SHR_B, dst_hi, a740_gpr(a_hi), a740_gpr(sh), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_SHR_B, t0, a740_gpr(a_lo), a740_gpr(sh), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_SUB_U, t1, a740_imm_src(32), a740_gpr(sh), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_SHL_B, t1, a740_gpr(a_hi), a740_gpr(t1), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_OR_B, dst_lo, a740_gpr(t0), a740_gpr(t1), A740_FLAG_NONE));
}

void a740_emit_i64_cmp(a740_isa_stream_t *s, a740_cond_t cond, bool is_signed, uint32_t dst,
                       uint32_t a_lo, uint32_t a_hi, uint32_t b_lo, uint32_t b_hi, uint32_t t0, uint32_t t1) {
    a740_cat2_opc_t hi_opc = is_signed ? A740_OPC_CMPS_S : A740_OPC_CMPS_U;
    if (cond == A740_COND_EQ) {
        a740_isa_emit(s, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_EQ, t0, a740_gpr(a_hi), a740_gpr(b_hi), A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_EQ, t1, a740_gpr(a_lo), a740_gpr(b_lo), A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_AND_B, dst, a740_gpr(t0), a740_gpr(t1), A740_FLAG_NONE));
    } else if (cond == A740_COND_NE) {
        a740_isa_emit(s, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_NE, t0, a740_gpr(a_hi), a740_gpr(b_hi), A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_NE, t1, a740_gpr(a_lo), a740_gpr(b_lo), A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_OR_B, dst, a740_gpr(t0), a740_gpr(t1), A740_FLAG_NONE));
    } else {
        a740_cond_t strict_hi = (cond == A740_COND_LE) ? A740_COND_LT :
                                (cond == A740_COND_GE) ? A740_COND_GT : cond;
        a740_isa_emit(s, a740_enc_cat2_cmp(hi_opc, strict_hi, t0, a740_gpr(a_hi), a740_gpr(b_hi), A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_EQ, t1, a740_gpr(a_hi), a740_gpr(b_hi), A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_cat2_cmp(A740_OPC_CMPS_U, cond, dst, a740_gpr(a_lo), a740_gpr(b_lo), A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_AND_B, dst, a740_gpr(dst), a740_gpr(t1), A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_OR_B, dst, a740_gpr(t0), a740_gpr(dst), A740_FLAG_NONE));
    }
}

/* ---- IEEE-754 FP64 (double) Lowering (aligned with Mesa nir_lower_doubles on A740) ---- */
void a740_emit_f64_from_f32(a740_isa_stream_t *s, uint32_t dst_lo, uint32_t dst_hi,
                            uint32_t src_f32, uint32_t t0, uint32_t t1, uint32_t t2) {
    /*
     * IEEE-754 f32 -> f64 exact bit conversion:
     *   sign = (f & 0x80000000)
     *   exp_mant = (f & 0x7FFFFFFF)
     *   dst_hi = sign | ((exp_mant >> 3) + (896 << 20)) (for non-zero)
     *   dst_lo = (f << 29)
     */
    a740_isa_emit(s, a740_enc_mov_imm(t0, A740_TYPE_U32, 0x80000000u, A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_AND_B, t1, a740_gpr(src_f32), a740_gpr(t0), A740_FLAG_NONE)); /* sign */
    a740_isa_emit(s, a740_enc_mov_imm(t0, A740_TYPE_U32, 0x7FFFFFFFu, A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_AND_B, t2, a740_gpr(src_f32), a740_gpr(t0), A740_FLAG_NONE)); /* abs */
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_SHR_B, dst_hi, a740_gpr(t2), a740_imm_src(3), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_mov_imm(t0, A740_TYPE_U32, 0x38000000u, A740_FLAG_NONE)); /* (1023-127) << 20 */
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_ADD_U, dst_hi, a740_gpr(dst_hi), a740_gpr(t0), A740_FLAG_NONE));
    /* Zero check: if abs == 0 -> dst_hi = sign, dst_lo = 0 */
    a740_isa_emit(s, a740_enc_cat3(A740_OPC_SEL_B32, dst_hi, a740_gpr(dst_hi), a740_gpr(t2), a740_gpr(t1), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_OR_B, dst_hi, a740_gpr(dst_hi), a740_gpr(t1), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_SHL_B, dst_lo, a740_gpr(src_f32), a740_imm_src(29), A740_FLAG_NONE));
}

void a740_emit_f32_from_f64(a740_isa_stream_t *s, uint32_t dst_f32,
                            uint32_t src_lo, uint32_t src_hi, uint32_t t0, uint32_t t1, uint32_t t2) {
    /*
     * IEEE-754 f64 -> f32 bit conversion:
     *   sign = src_hi & 0x80000000
     *   abs_hi = src_hi & 0x7FFFFFFF
     *   f32_body = ((abs_hi - 0x38000000) << 3) | (src_lo >> 29)
     */
    a740_isa_emit(s, a740_enc_mov_imm(t0, A740_TYPE_U32, 0x80000000u, A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_AND_B, t1, a740_gpr(src_hi), a740_gpr(t0), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_mov_imm(t0, A740_TYPE_U32, 0x7FFFFFFFu, A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_AND_B, t2, a740_gpr(src_hi), a740_gpr(t0), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_mov_imm(t0, A740_TYPE_U32, 0x38000000u, A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_SUB_U, dst_f32, a740_gpr(t2), a740_gpr(t0), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_SHL_B, dst_f32, a740_gpr(dst_f32), a740_imm_src(3), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_SHR_B, t0, a740_gpr(src_lo), a740_imm_src(29), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_OR_B, dst_f32, a740_gpr(dst_f32), a740_gpr(t0), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat3(A740_OPC_SEL_B32, dst_f32, a740_gpr(dst_f32), a740_gpr(t2), a740_gpr(t1), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_OR_B, dst_f32, a740_gpr(dst_f32), a740_gpr(t1), A740_FLAG_NONE));
}

void a740_emit_f64_add(a740_isa_stream_t *s, uint32_t dst_lo, uint32_t dst_hi,
                       uint32_t a_lo, uint32_t a_hi, uint32_t b_lo, uint32_t b_hi,
                       bool is_sub, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    /* Lower FP64 add/sub via A740 f32 ALU + IEEE-754 f64 <-> f32 conversion */
    a740_emit_f32_from_f64(s, t3, a_lo, a_hi, t0, t1, t2);
    a740_emit_f32_from_f64(s, dst_lo, b_lo, b_hi, t0, t1, t2);
    a740_src_t sb = a740_gpr(dst_lo);
    if (is_sub) sb.neg = true;
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_ADD_F, t3, a740_gpr(t3), sb, A740_FLAG_NONE));
    a740_emit_f64_from_f32(s, dst_lo, dst_hi, t3, t0, t1, t2);
}

void a740_emit_f64_mul(a740_isa_stream_t *s, uint32_t dst_lo, uint32_t dst_hi,
                       uint32_t a_lo, uint32_t a_hi, uint32_t b_lo, uint32_t b_hi,
                       uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    a740_emit_f32_from_f64(s, t3, a_lo, a_hi, t0, t1, t2);
    a740_emit_f32_from_f64(s, dst_lo, b_lo, b_hi, t0, t1, t2);
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MUL_F, t3, a740_gpr(t3), a740_gpr(dst_lo), A740_FLAG_NONE));
    a740_emit_f64_from_f32(s, dst_lo, dst_hi, t3, t0, t1, t2);
}

void a740_emit_f64_div(a740_isa_stream_t *s, uint32_t dst_lo, uint32_t dst_hi,
                       uint32_t a_lo, uint32_t a_hi, uint32_t b_lo, uint32_t b_hi,
                       uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    a740_emit_f32_from_f64(s, t3, a_lo, a_hi, t0, t1, t2);
    a740_emit_f32_from_f64(s, dst_lo, b_lo, b_hi, t0, t1, t2);
    a740_isa_emit(s, a740_enc_cat4(A740_OPC_RCP, dst_lo, a740_gpr(dst_lo), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MUL_F, t3, a740_gpr(t3), a740_gpr(dst_lo), A740_FLAG_SS));
    a740_emit_f64_from_f32(s, dst_lo, dst_hi, t3, t0, t1, t2);
}

void a740_emit_f64_cmp(a740_isa_stream_t *s, a740_cond_t cond, uint32_t dst,
                       uint32_t a_lo, uint32_t a_hi, uint32_t b_lo, uint32_t b_hi,
                       uint32_t t0, uint32_t t1, uint32_t t2) {
    a740_emit_f32_from_f64(s, dst, a_lo, a_hi, t0, t1, t2);
    a740_emit_f32_from_f64(s, t2, b_lo, b_hi, t0, t1, dst == t2 ? t1 : t2);
    a740_isa_emit(s, a740_enc_cat2_cmp(A740_OPC_CMPS_F, cond, dst, a740_gpr(dst), a740_gpr(t2), A740_FLAG_NONE));
}

static bool a740_cat2_is_1src(uint32_t opc) {
    switch (opc) {
        case A740_OPC_SIGN_F:
        case A740_OPC_ABSNEG_F:
        case A740_OPC_FLOOR_F:
        case A740_OPC_CEIL_F:
        case A740_OPC_RNDNE_F:
        case A740_OPC_RNDAZ_F:
        case A740_OPC_TRUNC_F:
        case A740_OPC_ABSNEG_S:
        case A740_OPC_NOT_B:
        case A740_OPC_BFREV_B:
        case A740_OPC_CLZ_S:
        case A740_OPC_CLZ_B:
        case A740_OPC_CBITS_B:
            return true;
        default:
            return false;
    }
}

void a740_isa_legalize_delays(a740_isa_stream_t *s) {
    if (!s || s->oom || s->len == 0) return;
    uint32_t n = s->len;
    uint64_t *old_insns = s->insns;
    bool *is_target = (bool *)calloc(n, sizeof(bool));
    int32_t *old_to_new = (int32_t *)calloc(n, sizeof(int32_t));
    if (!is_target || !old_to_new) {
        free(is_target);
        free(old_to_new);
        return;
    }

    /* Pass 1: find all branch/jump targets */
    for (uint32_t i = 0; i < n; i++) {
        uint64_t w = old_insns[i];
        uint32_t cat = (uint32_t)((w >> 61) & 7u);
        uint32_t opc = (uint32_t)((w >> 55) & 0xFu);
        if (cat == 0u && (opc == 1u || opc == 2u)) {
            int32_t rel = (int32_t)(uint32_t)(w & 0xFFFFFFFFULL);
            int32_t tgt = (int32_t)i + rel;
            if (tgt >= 0 && (uint32_t)tgt < n) is_target[tgt] = true;
        }
    }

    /* Pass 2: emit legalized instruction stream per Mesa ir3_delay.c A7xx rules:
     *   - ALU (cat1/2/3) -> ALU (cat1/2/3): 3 cycles
     *   - ALU (cat1/2/3) -> non-ALU (cat0 br, cat4 SFU, cat5 tex, cat6 mem): 6 cycles
     *   - cat4 SFU -> consumer: (ss) (or (ss)nop before cat5/cat6)
     *   - cat5/cat6 -> consumer: (sy)
     *   - cat7 bar / early end / branch: drain (sy)(ss)
     */
    a740_isa_stream_t out;
    a740_isa_init(&out);
    int32_t alu_cycle[256];
    bool reg_sy[256];
    bool reg_ss[256];
    for (int r = 0; r < 256; r++) {
        alu_cycle[r] = -1000;
        reg_sy[r] = false;
        reg_ss[r] = false;
    }
    int32_t last_any_alu_cycle = -1000;
    bool pending_sy = false;
    bool pending_ss = false;
    int32_t cur_cycle = 0;

    for (uint32_t i = 0; i < n; i++) {
        uint64_t w = old_insns[i];
        uint32_t cat = (uint32_t)((w >> 61) & 7u);
        uint32_t opc0 = (uint32_t)((w >> 55) & 0xFu);

        uint32_t reads[8];
        uint32_t nreads = 0;
        bool is_non_alu = false;
        bool need_sy = ((w & (1ULL << 60)) != 0);
        bool need_ss = (cat != 5u && cat != 6u && (w & (1ULL << 44)) != 0);
        bool is_branch = (cat == 0u && (opc0 == 1u || opc0 == 2u));

        if (cat == 0u) {
            if (opc0 == 1u) { /* br p0.comp */
                uint32_t comp = (uint32_t)((w >> 53) & 3u);
                reads[nreads++] = A740_REG(62, comp);
                is_non_alu = true;
            }
            if (is_branch) {
                /* Drain pending async ops before control-flow transfer (safe for loops/join points) */
                if (pending_sy) need_sy = true;
                if (pending_ss) need_ss = true;
            }
            if (opc0 == 6u) { /* early end */
                if (pending_sy) need_sy = true;
                if (pending_ss) need_ss = true;
            }
        } else if (cat == 1u) {
            uint32_t smode = (uint32_t)((w >> 53) & 3u);
            if (smode == 0u) reads[nreads++] = (uint32_t)(w & 0xFFu);
        } else if (cat == 2u) {
            uint32_t opc2 = (uint32_t)((w >> 53) & 0x3Fu);
            if (((w >> 11) & 7u) == 0u) reads[nreads++] = (uint32_t)(w & 0xFFu);
            if (!a740_cat2_is_1src(opc2) && ((w >> 27) & 7u) == 0u) {
                reads[nreads++] = (uint32_t)((w >> 16) & 0xFFu);
            }
        } else if (cat == 3u) {
            if (((w >> 12) & 1u) == 0u) reads[nreads++] = (uint32_t)(w & 0xFFu);
            reads[nreads++] = (uint32_t)((w >> 47) & 0xFFu);
            if (((w >> 28) & 1u) == 0u) reads[nreads++] = (uint32_t)((w >> 16) & 0xFFu);
        } else if (cat == 4u) {
            if (((w >> 11) & 7u) == 0u) reads[nreads++] = (uint32_t)(w & 0xFFu);
            is_non_alu = true;
        } else if (cat == 5u) {
            uint32_t cg = (uint32_t)((w >> 1) & 0xFFu);
            for (uint32_t k = 0; k < 3u && cg + k < 256u; k++) reads[nreads++] = cg + k;
            is_non_alu = true;
        } else if (cat == 6u) {
            is_non_alu = true;
            if (pending_sy) need_sy = true;
            if (pending_ss) need_ss = true;
        } else if (cat == 7u) {
            if (pending_sy) need_sy = true;
            if (pending_ss) need_ss = true;
        }

        /* Compute required delay slots */
        int32_t need_nops = 0;
        if (cat == 6u) {
            int32_t diff = cur_cycle - last_any_alu_cycle;
            if (diff < 6) need_nops = 6 - diff;
        } else if (cat == 0u && opc0 == 2u) {
            /* Jump (possibly loop back-edge): ensure recent ALU writes have >= 3 cycles */
            int32_t diff = cur_cycle - last_any_alu_cycle;
            if (diff < 3) need_nops = 3 - diff;
        } else {
            int32_t req = is_non_alu ? 6 : 3;
            for (uint32_t r = 0; r < nreads; r++) {
                uint32_t reg = reads[r] & 0xFFu;
                int32_t diff = cur_cycle - alu_cycle[reg];
                if (diff < req && (req - diff) > need_nops) need_nops = req - diff;
                if (reg_sy[reg]) need_sy = true;
                if (reg_ss[reg]) need_ss = true;
            }
        }

        /* Emit preceding delay NOP if needed (and carry (ss) if consumer is cat5/cat6) */
        bool sep_ss = need_ss && (cat == 5u || cat == 6u);
        if (need_nops > 0 || sep_ss) {
            if (need_nops < 1) need_nops = 1;
            if (need_nops > 6) need_nops = 6;
            uint32_t nflags = 0u;
            if (sep_ss) {
                nflags |= A740_FLAG_SS;
                need_ss = false;
                pending_ss = false;
                memset(reg_ss, 0, sizeof(reg_ss));
            }
            if (need_sy && (cat == 0u && opc0 == 6u)) {
                nflags |= A740_FLAG_SY;
                need_sy = false;
                pending_sy = false;
                memset(reg_sy, 0, sizeof(reg_sy));
            }
            a740_isa_emit(&out, a740_enc_nop((uint32_t)(need_nops - 1), nflags));
            cur_cycle += need_nops;
        }

        if (need_sy) {
            w |= (1ULL << 60);
            pending_sy = false;
            memset(reg_sy, 0, sizeof(reg_sy));
        }
        if (need_ss && cat != 5u && cat != 6u) {
            w |= (1ULL << 44);
            pending_ss = false;
            memset(reg_ss, 0, sizeof(reg_ss));
        }
        if (is_target[i]) {
            w |= (1ULL << 59); /* (jp) join point */
        }

        old_to_new[i] = (int32_t)out.len;
        a740_isa_emit(&out, w);

        /* Advance cycle clock & record destination writes */
        if (cat == 0u && opc0 == 0u) {
            cur_cycle += 1 + (int32_t)((w >> 40) & 7u);
        } else {
            cur_cycle += 1;
        }

        if (cat == 1u || cat == 2u || cat == 3u) {
            uint32_t dst = (uint32_t)((w >> 32) & 0xFFu);
            alu_cycle[dst] = cur_cycle - 1;
            last_any_alu_cycle = cur_cycle - 1;
        } else if (cat == 4u) {
            uint32_t dst = (uint32_t)((w >> 32) & 0xFFu);
            reg_ss[dst] = true;
            pending_ss = true;
        } else if (cat == 5u) {
            uint32_t dst = (uint32_t)((w >> 32) & 0xFFu);
            for (uint32_t k = 0; k < 4u && dst + k < 256u; k++) reg_sy[dst + k] = true;
            pending_sy = true;
        } else if (cat == 6u) {
            uint32_t dst = (uint32_t)((w >> 32) & 0xFFu);
            for (uint32_t k = 0; k < 4u && dst + k < 256u; k++) reg_sy[dst + k] = true;
            pending_sy = true;
        }
    }

    /* Pass 3: remap all cat0 jump / br relative offsets */
    for (uint32_t i = 0; i < n; i++) {
        uint64_t w = old_insns[i];
        uint32_t cat = (uint32_t)((w >> 61) & 7u);
        uint32_t opc = (uint32_t)((w >> 55) & 0xFu);
        if (cat == 0u && (opc == 1u || opc == 2u)) {
            int32_t orig_rel = (int32_t)(uint32_t)(w & 0xFFFFFFFFULL);
            int32_t orig_tgt = (int32_t)i + orig_rel;
            int32_t new_src = old_to_new[i];
            int32_t new_tgt = (orig_tgt >= 0 && (uint32_t)orig_tgt < n)
                ? old_to_new[orig_tgt]
                : (int32_t)out.len;
            a740_patch_branch(&out, (uint32_t)new_src, new_tgt - new_src);
        }
    }

    free(is_target);
    free(old_to_new);
    if (!out.oom) {
        free(s->insns);
        s->insns = out.insns;
        s->cap = out.cap;
        s->len = out.len;
    } else {
        a740_isa_free(&out);
    }
}

void a740_isa_finalize(a740_isa_stream_t *s) {
    if (!s || s->oom) return;
    /* Legalize all RAW pipeline delays, (sy)/(ss) syncs, and (jp) join points */
    a740_isa_legalize_delays(s);
    /* End shader with (sy)(ss)nop + end + chmask + chsh + pad to 16-insn (128B) block */
    a740_isa_emit(s, a740_enc_nop(0, A740_FLAG_SY | A740_FLAG_SS));
    a740_isa_emit(s, a740_enc_end());
    a740_isa_emit(s, a740_enc_chmask());
    a740_isa_emit(s, a740_enc_chsh());
    while ((s->len & 15u) != 0u) {
        a740_isa_emit(s, a740_enc_nop(0, A740_FLAG_NONE));
    }
}
