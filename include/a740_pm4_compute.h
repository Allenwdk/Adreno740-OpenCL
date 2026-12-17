/* SPDX-License-Identifier: MIT */
/*
 * a740_pm4_compute.h - Silicon-verified Adreno 740 (GEN7_2_1) PM4 Compute Packet Emitter
 *
 * Register offsets, cold-start compute prelude, texture/sampler/UAV descriptors,
 * and dispatch packets cross-checked against Linux mainline Mesa Freedreno
 * (fd6_emit.cc, fd6_compute.cc, fd6_texture.cc, a6xx.xml, adreno_pm4.xml).
 */
#ifndef A740_PM4_COMPUTE_H
#define A740_PM4_COMPUTE_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- PM4 Packet Headers ---- */
#define A740_PM4_TYPE4_PKT              (4u << 28)
#define A740_PM4_TYPE7_PKT              (7u << 28)

/* ---- Core A7xx CP Opcodes ---- */
#define A740_CP_NOP                     0x10u
#define A740_CP_WAIT_MEM_WRITES         0x12u
#define A740_CP_WAIT_FOR_ME             0x13u
#define A740_CP_THREAD_CONTROL          0x17u /* 23 */
#define A740_CP_WAIT_FOR_IDLE           0x26u
#define A740_CP_EXEC_CS                 0x33u /* 51 */
#define A740_CP_LOAD_STATE6_FRAG        0x34u /* 52 */
#define A740_CP_MEM_WRITE               0x3Du
#define A740_CP_INDIRECT_BUFFER         0x3Fu
#define A740_CP_SET_DRAW_STATE          0x43u
#define A740_CP_EVENT_WRITE7            0x46u /* 70 */
#define A740_CP_CONTEXT_REG_BUNCH       0x5Cu /* 92 */
#define A740_CP_SET_MODE                0x63u /* 99 */
#define A740_CP_SET_MARKER              0x65u /* 101 */

/* ---- CP_THREAD_CONTROL_0 ---- */
#define A740_CP_SET_THREAD_BR           1u
#define A740_CP_CONCURRENT_BIN_DISABLE  0x08000000u

/* ---- CP_SET_MARKER Modes ---- */
#define A740_RM6_COMPUTE                8u

/* ---- CP_LOAD_STATE6_0 Fields ---- */
#define A740_ST6_SHADER                 0u
#define A740_ST6_CONSTANTS              1u
#define A740_ST6_UBO                    2u
#define A740_ST6_UAV                    3u
#define A740_SS6_DIRECT                 0u
#define A740_SS6_BINDLESS               1u
#define A740_SS6_INDIRECT               2u
#define A740_SB6_CS_TEX                 5u
#define A740_SB6_CS_SHADER              13u
#define A740_SB6_UAV                    14u

/* ---- CP_EVENT_WRITE7 Events (exact values from Mesa adreno_pm4.xml) ---- */
#define A740_EV_CCU_INVALIDATE_DEPTH    24u
#define A740_EV_CCU_INVALIDATE_COLOR    25u
#define A740_EV_LRZ_CACHE_INVALIDATE    40u
#define A740_EV_CACHE_CLEAN             49u
#define A740_EV_CACHE_INVALIDATE7       51u
#define A740_EV_DEBUG_LABEL             63u

/* ---- A740 Compute Registers (Exact Addresses from Mesa a6xx.xml) ---- */
#define REG_A740_SP_MODE_CNTL                   0xAB00u
#define REG_A740_SP_PS_INSTR_SIZE               0xAB05u
#define REG_A740_SP_UPDATE_CNTL                 0xAB1Fu
#define REG_A740_TPL1_MODE_CNTL                 0xB309u

#define REG_A740_SP_CS_CNTL_0                   0xA9B0u
#define REG_A740_SP_CS_CNTL_1                   0xA9B1u
#define REG_A740_SP_CS_PROGRAM_COUNTER_OFFSET   0xA9B3u
#define REG_A740_SP_CS_BASE                     0xA9B4u /* 64-bit: 0xA9B4 lo, 0xA9B5 hi */
#define REG_A740_SP_CS_PVT_MEM_PARAM            0xA9B6u
#define REG_A740_SP_CS_PVT_MEM_BASE             0xA9B7u /* 64-bit: 0xA9B7 lo, 0xA9B8 hi */
#define REG_A740_SP_CS_PVT_MEM_SIZE             0xA9B9u
#define REG_A740_SP_CS_TSIZE                    0xA9BAu
#define REG_A740_SP_CS_CONFIG                   0xA9BBu
#define REG_A740_SP_CS_INSTR_SIZE               0xA9BCu
#define REG_A740_SP_CS_PVT_MEM_STACK_OFFSET     0xA9BDu
#define REG_A740_SP_CS_HYSTERESIS               0xA9BEu
#define REG_A740_SP_CS_WIE_CNTL_0               0xA9C2u
#define REG_A740_SP_CS_WIE_CNTL_1               0xA9C3u
#define REG_A740_SP_CS_VGS_CNTL                 0xA9C5u
#define REG_A740_SP_PS_WAVE_CNTL                0xA9C6u
#define REG_A740_SP_CS_CONST_CONFIG             0xA9CDu
#define REG_A740_SP_CS_NDRANGE_0                0xA9D4u /* ..0xA9DA = NDRANGE_0..6 */
#define REG_A740_SP_CS_WGE_CNTL                 0xA9DBu
#define REG_A740_SP_CS_KERNEL_GROUP_X           0xA9DCu
#define REG_A740_SP_CS_KERNEL_GROUP_Y           0xA9DDu
#define REG_A740_SP_CS_KERNEL_GROUP_Z           0xA9DEu
#define REG_A740_SP_CS_NDRANGE_7                0xA9DFu
#define REG_A740_SP_CS_SAMPLER_BASE             0xA9E2u /* 64-bit: 0xA9E2 lo, 0xA9E3 hi */
#define REG_A740_SP_CS_TEXMEMOBJ_BASE           0xA9E6u /* 64-bit: 0xA9E6 lo, 0xA9E7 hi */
#define REG_A740_SP_CS_UAV_BASE                 0xA9F8u /* 64-bit: 0xA9F8 lo, 0xA9F9 hi */

/* ---- Register Bitfields (exact values from Mesa a6xx.xml & adreno_common.xml) ---- */
#define A740_SP_MODE_CNTL_CONST_DEMOTION        (1u << 0)
#define A740_SP_MODE_CNTL_ISAMMODE_CL           (1u << 1)
#define A740_SP_MODE_CNTL_ISAMMODE_GL           (2u << 1)

/* TPL1_MODE_CNTL for OpenCL kernels (Mesa fd6_program.cc MESA_SHADER_KERNEL):
 * ISAMMODE_CL (1 << 0) | ARRAYCOORDROUNDMODE=COORD_ROUND_NEAREST_EVEN (1 << 3) */
#define A740_TPL1_MODE_CNTL_CL                  ((1u << 0) | (1u << 3))

#define A740_SP_UPDATE_CNTL_ALL_COMPUTE         0x01FFFEFFu

#define A740_SP_CS_CONST_CONFIG_ENABLED         (1u << 8)
#define A740_SP_CS_CONST_CONFIG_READ_IMM_SHARED (1u << 9)

#define A740_SP_CS_CONFIG_ENABLED               (1u << 8)
#define A740_SP_CS_CONFIG_NTEX(n)               (((uint32_t)(n) & 0xFFu) << 9)
#define A740_SP_CS_CONFIG_NSAMP(n)              (((uint32_t)(n) & 0x1Fu) << 17)
#define A740_SP_CS_CONFIG_NUAV(n)               (((uint32_t)(n) & 0x7Fu) << 22)

/* enum a3xx_threadmode: MULTI = 0, SINGLE = 1 (Mesa adreno_common.xml) */
#define A740_SP_CS_CNTL_0_THREADMODE_MULTI      0u
#define A740_SP_CS_CNTL_0_THREADMODE_SINGLE     (1u << 0)
#define A740_SP_CS_CNTL_0_MERGEDREGS            (1u << 31)

#define A740_THREAD64                           0u
#define A740_THREAD128                          1u

#define A740_CONSTLEN_128                       0u
#define A740_CONSTLEN_192                       1u
#define A740_CONSTLEN_256                       2u
#define A740_CONSTLEN_512                       3u

/* Shared GPR register IDs for SP_CS_WIE_CNTL_0 (A740 silicon rule: MUST be r48..r55 or 0xFC!) */
#define A740_REGID_DISABLED                     0xFCu
#define A740_REGID_LOCAL_ID_R0X                 0x00u /* r0.x, r0.y, r0.z */
#define A740_REGID_SHARED_WGID_R48X             0xC0u /* r48.x, r48.y, r48.z (shared GPR) */

/* A6xx/A7xx Texture / UAV hardware formats (exact enum a6xx_format from Mesa a6xx_enums.xml) */
#define A740_FMT6_8_UNORM                       3u   /* 0x03 */
#define A740_FMT6_8_8_UNORM                     15u  /* 0x0F */
#define A740_FMT6_16_FLOAT                      23u  /* 0x17 */
#define A740_FMT6_8_8_8_8_UNORM                 48u  /* 0x30 */
#define A740_FMT6_8_8_8_8_UINT                  51u  /* 0x33 */
#define A740_FMT6_8_8_8_8_SINT                  52u  /* 0x34 */
#define A740_FMT6_16_16_FLOAT                   69u  /* 0x45 */
#define A740_FMT6_32_FLOAT                      74u  /* 0x4A */
#define A740_FMT6_32_UINT                       75u  /* 0x4B */
#define A740_FMT6_32_SINT                       76u  /* 0x4C */
#define A740_FMT6_16_16_16_16_FLOAT             98u  /* 0x62 */
#define A740_FMT6_32_32_FLOAT                   103u /* 0x67 */
#define A740_FMT6_32_32_32_32_FLOAT             130u /* 0x82 */
#define A740_FMT6_32_32_32_32_UINT              131u /* 0x83 */
#define A740_FMT6_32_32_32_32_SINT              132u /* 0x84 */

/* Odd-parity helper required by Adreno A6xx/A7xx CP packet headers */
static inline uint32_t a740_pm4_odd_parity(uint32_t v) {
    v ^= v >> 16;
    v ^= v >> 8;
    v ^= v >> 4;
    v &= 0xFu;
    return (0x6996u >> v) & 1u;
}

static inline uint32_t a740_pm4_type4_hdr(uint32_t reg, uint32_t count) {
    return A740_PM4_TYPE4_PKT
         | (count & 0x7Fu)
         | (a740_pm4_odd_parity(count & 0x7Fu) << 7)
         | ((reg & 0x3FFFFu) << 8)
         | (a740_pm4_odd_parity(reg & 0x3FFFFu) << 27);
}

static inline uint32_t a740_pm4_type7_hdr(uint32_t opcode, uint32_t count) {
    return A740_PM4_TYPE7_PKT
         | (count & 0x7FFFu)
         | (a740_pm4_odd_parity(count & 0x7FFFu) << 15)
         | ((opcode & 0x7Fu) << 16)
         | (a740_pm4_odd_parity(opcode & 0x7Fu) << 23);
}

typedef struct a740_pm4_buf {
    uint32_t *words;
    uint32_t  cap;
    uint32_t  len;
} a740_pm4_buf_t;

typedef struct a740_cs_dispatch_desc {
    /* Emit Linux mainline A740 cold-start GPU compute init prelude before dispatch */
    bool     emit_cold_start;

    /* Shader binary GPU VA (must be 32-byte aligned) and size in bytes */
    uint64_t shader_va;
    uint32_t shader_size_bytes;

    /* Optional private memory (per-fiber stack/spill) GPU VA & per-fiber byte size */
    uint64_t pvt_mem_va;
    uint32_t pvt_mem_per_fiber;

    /* Register & memory footprint */
    uint32_t full_regs;         /* 1..48 */
    uint32_t half_regs;         /* 0..48 */
    uint32_t branchstack;       /* 0..63 */
    uint32_t local_mem_bytes;   /* 0..32768 (on-chip LM) */
    uint32_t constlen_vec4s;    /* 1..512 (vec4 units loaded via CP_LOAD_STATE6_FRAG) */
    bool     thread128;         /* false = THREAD64, true = THREAD128 */

    /* Optional hardware texture / sampler / UAV descriptor tables (64B / 16B / 64B per slot) */
    uint64_t tex_desc_va;
    uint32_t num_tex;
    uint64_t samp_desc_va;
    uint32_t num_samp;
    uint64_t uav_desc_va;
    uint32_t num_uav;

    /* NDRange dimensions */
    uint32_t work_dim;          /* 1..3 */
    uint32_t num_groups[3];     /* gx, gy, gz */
    uint32_t local_size[3];     /* lx, ly, lz */
    uint32_t global_offset[3];  /* gox, goy, goz */

    /* Constant RAM payload (c0.x .. c{constlen-1}.w), padded to 16B */
    const uint32_t *const_dwords;
    uint32_t        const_dword_count;
} a740_cs_dispatch_desc_t;

/* Pack a 16-dword (64-byte) A6xx/A7xx hardware texture/UAV descriptor (linear pitch image) */
void a740_pack_tex_memobj_desc(uint32_t out_dw[16],
                               uint64_t gpu_va,
                               uint32_t fmt6,
                               uint32_t width,
                               uint32_t height,
                               uint32_t depth,
                               uint32_t row_pitch,
                               uint32_t slice_pitch,
                               bool is_3d);

/* Pack a 4-dword (16-byte) A6xx/A7xx hardware sampler descriptor */
void a740_pack_tex_sampler_desc(uint32_t out_dw[4],
                                bool normalized_coords,
                                uint32_t addressing_mode,
                                uint32_t filter_mode);

int a740_pm4_emit_cold_start_init(a740_pm4_buf_t *buf);
int a740_pm4_emit_compute_dispatch(a740_pm4_buf_t *buf, const a740_cs_dispatch_desc_t *desc);
int a740_pm4_emit_cache_flush(a740_pm4_buf_t *buf);

#ifdef __cplusplus
}
#endif

#endif /* A740_PM4_COMPUTE_H */
