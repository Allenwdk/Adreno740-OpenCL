/* SPDX-License-Identifier: MIT */
/*
 * a740_pm4_compute.c - Adreno 740 (GEN7_2_1) Native Compute PM4 Packet Stream Emitter
 *
 * Aligned with Linux mainline Mesa Freedreno (fd6_emit.cc / fd6_compute.cc / fd6_texture.cc):
 *   - Cold-start A740 compute prelude (CP_SET_MODE, CP_THREAD_CONTROL, CACHE_INVALIDATE7,
 *     SP_UPDATE_CNTL, CP_WAIT_FOR_IDLE)
 *   - Full A740 compute register bunch (SP_CS_CNTL_0/1, SP_CS_BASE, SP_CS_PVT_MEM_*,
 *     SP_CS_CONFIG with NTEX/NSAMP/NUAV, SP_CS_WGE_CNTL, SP_CS_WIE_CNTL_0/1, SP_CS_HYSTERESIS)
 *   - Hardware Texture / Sampler / UAV descriptor binding (SP_CS_TEXMEMOBJ_BASE,
 *     SP_CS_SAMPLER_BASE, SP_CS_UAV_BASE + CP_LOAD_STATE6_FRAG)
 *   - SP_CS_NDRANGE_0..7 + SP_CS_KERNEL_GROUP_X/Y/Z + CP_EXEC_CS
 *   - A740 icache > 127 errata WA + UCHE cache clean/invalidate + WFI
 */
#include "a740_pm4_compute.h"
#include <string.h>

static int pm4_push(a740_pm4_buf_t *b, uint32_t w) {
    if (!b || b->len >= b->cap) return -1;
    b->words[b->len++] = w;
    return 0;
}

static int pm4_pkt4(a740_pm4_buf_t *b, uint32_t reg, const uint32_t *vals, uint32_t count) {
    if (!b || b->len + 1u + count > b->cap) return -1;
    b->words[b->len++] = a740_pm4_type4_hdr(reg, count);
    for (uint32_t i = 0; i < count; i++) b->words[b->len++] = vals[i];
    return 0;
}

static int pm4_pkt7(a740_pm4_buf_t *b, uint32_t op, const uint32_t *vals, uint32_t count) {
    if (!b || b->len + 1u + count > b->cap) return -1;
    b->words[b->len++] = a740_pm4_type7_hdr(op, count);
    for (uint32_t i = 0; i < count; i++) b->words[b->len++] = vals[i];
    return 0;
}

static int pm4_reg_bunch(a740_pm4_buf_t *b, const uint32_t *pairs, uint32_t num_pairs) {
    return pm4_pkt7(b, A740_CP_CONTEXT_REG_BUNCH, pairs, num_pairs * 2u);
}

void a740_pack_tex_memobj_desc(uint32_t out_dw[16],
                               uint64_t gpu_va,
                               uint32_t fmt6,
                               uint32_t width,
                               uint32_t height,
                               uint32_t depth,
                               uint32_t row_pitch,
                               uint32_t slice_pitch,
                               bool is_3d) {
    memset(out_dw, 0, 16u * sizeof(uint32_t));
    if (width == 0) width = 1u;
    if (height == 0) height = 1u;
    if (depth == 0) depth = 1u;
    /*
     * Exact A6xx/A7xx A6XX_TEX_MEMOBJ (16 dwords, linear TILE6_LINEAR = 0)
     * per Mesa a6xx_descriptors.xml + fdl/fd6_view.cc:
     *   dw[0]: tile_mode [1:0]=0, swiz_x [6:4]=0(R), swiz_y [9:7]=1(G),
     *          swiz_z [12:10]=2(B), swiz_w [15:13]=3(A), fmt [29:22]
     *   dw[1]: width [14:0], height [29:15]
     *   dw[2]: pitchalign [3:0]=0 (64B), pitch [28:7] = raw byte stride,
     *          type [31:29]: 1 = A6XX_TEX_2D, 3 = A6XX_TEX_3D
     *   dw[3]: array_pitch [22:0] (shr 12 -> 4096-byte units)
     *   dw[4]: base_lo [31:5] (32-byte aligned)
     *   dw[5]: base_hi [16:0], depth [29:17]
     */
    uint32_t swiz = (0u << 4) | (1u << 7) | (2u << 10) | (3u << 13);
    out_dw[0] = swiz | ((fmt6 & 0xFFu) << 22);
    out_dw[1] = (width & 0x7FFFu) | ((height & 0x7FFFu) << 15);
    uint32_t tex_type = is_3d ? 3u : 1u; /* A6XX_TEX_3D = 3, A6XX_TEX_2D = 1 */
    out_dw[2] = ((row_pitch & 0x3FFFFFu) << 7) | (tex_type << 29);
    out_dw[3] = ((slice_pitch + 4095u) >> 12) & 0x007FFFFFu;
    out_dw[4] = (uint32_t)(gpu_va & 0xFFFFFFE0ULL);
    out_dw[5] = ((uint32_t)(gpu_va >> 32) & 0x1FFFFu) | ((depth & 0x1FFFu) << 17);
}

void a740_pack_tex_sampler_desc(uint32_t out_dw[4],
                                bool normalized_coords,
                                uint32_t addressing_mode,
                                uint32_t filter_mode) {
    memset(out_dw, 0, 4u * sizeof(uint32_t));
    /*
     * Exact A6xx/A7xx A6XX_TEX_SAMP (4 dwords)
     * per Mesa a6xx_descriptors.xml + fd6_texture.cc:
     *   dw[0]: xy_mag [2:1], xy_min [4:3] (0=nearest, 1=linear),
     *          wrap_s [7:5], wrap_t [10:8], wrap_r [13:11]
     *          (0=repeat, 1=clamp_to_edge, 2=mirror_repeat, 3=clamp_to_border)
     *   dw[1]: cubemap_seamless_filt_off [4]=1, unnorm_coords [5]=!norm,
     *          mipfilter_linear_far [6]=1 (no mipmaps)
     *   dw[2]: chroma_linear [5] = (filt == linear)
     */
    uint32_t filt = (filter_mode == 0x1141u) ? 1u : 0u; /* CL_FILTER_LINEAR -> 1 */
    uint32_t wrap = 1u; /* CL_ADDRESS_CLAMP_TO_EDGE (0x1131) -> A6XX_TEX_CLAMP_TO_EDGE */
    if (addressing_mode == 0x1133u) wrap = 0u;      /* CL_ADDRESS_REPEAT -> A6XX_TEX_REPEAT */
    else if (addressing_mode == 0x1134u) wrap = 2u; /* CL_ADDRESS_MIRRORED_REPEAT -> A6XX_TEX_MIRROR_REPEAT */
    else if (addressing_mode == 0x1132u) wrap = 3u; /* CL_ADDRESS_CLAMP -> A6XX_TEX_CLAMP_TO_BORDER */
    out_dw[0] = (filt << 1) | (filt << 3) | (wrap << 5) | (wrap << 8) | (wrap << 11);
    out_dw[1] = (1u << 4) | ((!normalized_coords ? 1u : 0u) << 5) | (1u << 6);
    out_dw[2] = (filt ? (1u << 5) : 0u);
}

int a740_pm4_emit_cold_start_init(a740_pm4_buf_t *buf) {
    if (!buf) return -1;
    /* Exact Linux mainline Mesa fd6_emit_restore<A7XX> compute-safe prelude */
    uint32_t mode0 = 0u;
    if (pm4_pkt7(buf, A740_CP_SET_MODE, &mode0, 1) != 0) return -1;

    uint32_t tc = A740_CP_SET_THREAD_BR | A740_CP_CONCURRENT_BIN_DISABLE;
    if (pm4_pkt7(buf, A740_CP_THREAD_CONTROL, &tc, 1) != 0) return -1;

    uint32_t ev_ccu_c = A740_EV_CCU_INVALIDATE_COLOR;
    uint32_t ev_ccu_d = A740_EV_CCU_INVALIDATE_DEPTH;
    uint32_t ev_lrz   = A740_EV_LRZ_CACHE_INVALIDATE;
    uint32_t ev_inv   = A740_EV_CACHE_INVALIDATE7;
    if (pm4_pkt7(buf, A740_CP_EVENT_WRITE7, &ev_ccu_c, 1) != 0) return -1;
    if (pm4_pkt7(buf, A740_CP_EVENT_WRITE7, &ev_ccu_d, 1) != 0) return -1;
    if (pm4_pkt7(buf, A740_CP_EVENT_WRITE7, &ev_lrz, 1) != 0) return -1;
    if (pm4_pkt7(buf, A740_CP_EVENT_WRITE7, &ev_inv, 1) != 0) return -1;
    if (pm4_push(buf, a740_pm4_type7_hdr(A740_CP_WAIT_FOR_IDLE, 0)) != 0) return -1;

    uint32_t sp_update = A740_SP_UPDATE_CNTL_ALL_COMPUTE;
    if (pm4_pkt4(buf, REG_A740_SP_UPDATE_CNTL, &sp_update, 1) != 0) return -1;
    if (pm4_push(buf, a740_pm4_type7_hdr(A740_CP_WAIT_FOR_IDLE, 0)) != 0) return -1;
    return 0;
}

int a740_pm4_emit_cache_flush(a740_pm4_buf_t *buf) {
    if (!buf) return -1;
    if (pm4_push(buf, a740_pm4_type7_hdr(A740_CP_WAIT_MEM_WRITES, 0)) != 0) return -1;
    if (pm4_push(buf, a740_pm4_type7_hdr(A740_CP_WAIT_FOR_IDLE, 0)) != 0) return -1;
    uint32_t ev_clean = A740_EV_CACHE_CLEAN;
    if (pm4_pkt7(buf, A740_CP_EVENT_WRITE7, &ev_clean, 1) != 0) return -1;
    uint32_t ev_inv = A740_EV_CACHE_INVALIDATE7;
    if (pm4_pkt7(buf, A740_CP_EVENT_WRITE7, &ev_inv, 1) != 0) return -1;
    if (pm4_push(buf, a740_pm4_type7_hdr(A740_CP_WAIT_FOR_IDLE, 0)) != 0) return -1;
    return 0;
}

int a740_pm4_emit_compute_dispatch(a740_pm4_buf_t *buf, const a740_cs_dispatch_desc_t *d) {
    if (!buf || !d) return -1;
    if (d->shader_va == 0 || (d->shader_va & 0x1Fu) != 0) return -1;
    if (d->local_mem_bytes > 32768u || d->full_regs > 63u || d->half_regs > 63u ||
        d->branchstack > 63u || d->constlen_vec4s > 512u) return -1;

    uint32_t gx = d->num_groups[0] ? d->num_groups[0] : 1u;
    uint32_t gy = d->num_groups[1] ? d->num_groups[1] : 1u;
    uint32_t gz = d->num_groups[2] ? d->num_groups[2] : 1u;
    uint32_t lx = d->local_size[0] ? d->local_size[0] : 1u;
    uint32_t ly = d->local_size[1] ? d->local_size[1] : 1u;
    uint32_t lz = d->local_size[2] ? d->local_size[2] : 1u;
    if (lx > 1024u || ly > 1024u || lz > 64u || (uint64_t)lx * ly * lz > 1024ULL) return -1;

    if (d->emit_cold_start) {
        if (a740_pm4_emit_cold_start_init(buf) != 0) return -1;
    }

    uint32_t dim = d->work_dim;
    if (dim < 1u) dim = 1u;
    if (dim > 3u) dim = 3u;

    /* 16 instructions = 128 bytes per icache block */
    uint32_t instrlen = (d->shader_size_bytes + 127u) / 128u;
    if (instrlen == 0) instrlen = 1u;

    /* SP_CS_CNTL_1.SHARED_SIZE: 5-bit (0..31): 1 = 2 KiB, (bytes - 1)/1024 up to 31 = 32 KiB */
    uint32_t shared_blocks = (d->local_mem_bytes <= 2048u)
        ? 1u
        : ((d->local_mem_bytes - 1u) / 1024u);
    if (shared_blocks > 31u) shared_blocks = 31u;

    uint32_t constlen = d->constlen_vec4s ? d->constlen_vec4s : 4u;
    constlen = (constlen + 3u) & ~3u;
    if (constlen > 512u) constlen = 512u;

    uint32_t ram_mode = A740_CONSTLEN_128;
    if (constlen > 256u)      ram_mode = A740_CONSTLEN_512;
    else if (constlen > 192u) ram_mode = A740_CONSTLEN_256;
    else if (constlen > 128u) ram_mode = A740_CONSTLEN_192;

    uint32_t ts = (d->thread128 && (lx * ly * lz > 64u)) ? A740_THREAD128 : A740_THREAD64;
    uint32_t full_regs = d->full_regs ? d->full_regs : 1u;

    /* Private memory (optional per-fiber stack/spill, exact Mesa A740 fibers_per_sp = 4096) */
    uint32_t pvt_param = 0u;
    uint32_t pvt_size  = 0u;
    uint32_t pvt_stack_off = 0u;
    uint64_t pvt_va    = 0u;
    if (d->pvt_mem_va && d->pvt_mem_per_fiber > 0) {
        uint32_t per_fiber = (d->pvt_mem_per_fiber + 511u) & ~511u;
        uint32_t per_sp = (per_fiber * 4096u + 4095u) & ~4095u;
        uint32_t per_fiber_512 = per_fiber >> 9;
        uint32_t hw_stack_blocks = (per_fiber_512 > 0) ? (per_fiber_512 - 1u) : 0u;
        pvt_param = (per_fiber_512 & 0xFFu) | ((hw_stack_blocks & 0xFFu) << 24);
        pvt_size  = ((per_sp >> 12) & 0x3FFFFu) | (1u << 31); /* PERWAVEMEMLAYOUT = 1 */
        pvt_stack_off = (per_sp >> 11) & 0x7FFFFu;
        pvt_va    = d->pvt_mem_va;
    }

    /* Mesa ir3_shader_branchstack_hw: align to multiple of 2 on gen >= 5 */
    uint32_t branchstack_hw = (d->branchstack + 1u) & ~1u;
    if (branchstack_hw > 64u) branchstack_hw = 64u;

    /* Mesa ir3_cs_wg_tile_height(ly, z_column_order=false): 16 >> min(ctz(ly), 4) */
    uint32_t ctz_ly = 0u;
    while (ctz_ly < 4u && (((ly >> ctz_ly) & 1u) == 0u)) ctz_ly++;
    uint32_t wg_tile_h = 16u >> ctz_ly;

    /* Pack exact A740 compute pipeline registers (Mesa fd6_program.cc + fd6_compute.cc) */
    uint32_t sp_mode = A740_SP_MODE_CNTL_CONST_DEMOTION | A740_SP_MODE_CNTL_ISAMMODE_CL;
    uint32_t tpl1_mode = A740_TPL1_MODE_CNTL_CL;
    uint32_t sp_update = A740_SP_UPDATE_CNTL_ALL_COMPUTE;
    uint32_t cs_const_cfg = ((constlen >> 2) & 0xFFu)
                          | A740_SP_CS_CONST_CONFIG_ENABLED
                          | A740_SP_CS_CONST_CONFIG_READ_IMM_SHARED;
    uint32_t cs_config = A740_SP_CS_CONFIG_ENABLED
                       | A740_SP_CS_CONFIG_NTEX(d->num_tex)
                       | A740_SP_CS_CONFIG_NSAMP(d->num_samp)
                       | A740_SP_CS_CONFIG_NUAV(d->num_uav);
    uint32_t cs_cntl_0 = A740_SP_CS_CNTL_0_THREADMODE_MULTI
                       | ((d->half_regs & 0x3Fu) << 1)
                       | ((full_regs & 0x3Fu) << 7)
                       | ((branchstack_hw & 0x7Fu) << 13)
                       | ((ts & 1u) << 20)
                       | A740_SP_CS_CNTL_0_MERGEDREGS;
    uint32_t cs_cntl_1 = (shared_blocks & 0x1Fu) | ((ram_mode & 0x3u) << 5);
    uint32_t cs_wge = (A740_REGID_DISABLED & 0xFFu)
                    | ((ts & 1u) << 9)
                    | (4u << 20) /* wgtilewidth = 4 */
                    | ((wg_tile_h & 0x3Fu) << 26);
    /* A740 silicon rule: WGIDCONSTID MUST be shared GPR r48.x (0xC0), others disabled (0xFC) */
    uint32_t cs_wie_0 = (A740_REGID_SHARED_WGID_R48X & 0xFFu)
                      | ((A740_REGID_DISABLED & 0xFFu) << 8)
                      | ((A740_REGID_DISABLED & 0xFFu) << 16)
                      | ((A740_REGID_LOCAL_ID_R0X & 0xFFu) << 24);
    uint32_t cs_wie_1 = (A740_REGID_DISABLED & 0xFFu)
                      | ((ts & 1u) << 8); /* WORKITEMRASTORDER_LINEAR = 0 */

    /* Disable all 3D draw states before compute */
    uint32_t sds_disable[3] = { (1u << 20), 0u, 0u }; /* DISABLE_ALL_GROUPS */
    if (pm4_pkt7(buf, A740_CP_SET_DRAW_STATE, sds_disable, 3) != 0) return -1;

    uint32_t bunch[44] = {
        REG_A740_SP_MODE_CNTL,                 sp_mode,
        REG_A740_TPL1_MODE_CNTL,               tpl1_mode,
        REG_A740_SP_UPDATE_CNTL,               sp_update,
        REG_A740_SP_CS_CONST_CONFIG,           cs_const_cfg,
        REG_A740_SP_CS_CONFIG,                 cs_config,
        REG_A740_SP_CS_CNTL_0,                 cs_cntl_0,
        REG_A740_SP_CS_INSTR_SIZE,             instrlen,
        REG_A740_SP_CS_PROGRAM_COUNTER_OFFSET, 0u,
        REG_A740_SP_CS_BASE,                   (uint32_t)(d->shader_va & 0xFFFFFFFFULL),
        REG_A740_SP_CS_BASE + 1u,              (uint32_t)(d->shader_va >> 32),
        REG_A740_SP_CS_PVT_MEM_PARAM,          pvt_param,
        REG_A740_SP_CS_PVT_MEM_BASE,           (uint32_t)(pvt_va & 0xFFFFFFFFULL),
        REG_A740_SP_CS_PVT_MEM_BASE + 1u,      (uint32_t)(pvt_va >> 32),
        REG_A740_SP_CS_PVT_MEM_SIZE,           pvt_size,
        REG_A740_SP_CS_PVT_MEM_STACK_OFFSET,   pvt_stack_off,
        REG_A740_SP_CS_TSIZE,                  d->num_tex,
        REG_A740_SP_CS_VGS_CNTL,               0u,
        REG_A740_SP_CS_CNTL_1,                 cs_cntl_1,
        REG_A740_SP_CS_WGE_CNTL,               cs_wge,
        REG_A740_SP_CS_WIE_CNTL_0,             cs_wie_0,
        REG_A740_SP_CS_WIE_CNTL_1,             cs_wie_1,
        REG_A740_SP_CS_HYSTERESIS,             0u,
    };
    if (pm4_reg_bunch(buf, bunch, 22u) != 0) return -1;

    /* Always emit SP_PS_WAVE_CNTL = THREAD64 alongside compute state (Mesa A740 rule) */
    uint32_t ps_wave = A740_THREAD64;
    if (pm4_pkt4(buf, REG_A740_SP_PS_WAVE_CNTL, &ps_wave, 1) != 0) return -1;

    /* Bind hardware Texture, Sampler, and UAV descriptor bases if kernel uses OpenCL images */
    if (d->num_tex > 0 && d->tex_desc_va) {
        uint32_t base[2] = { (uint32_t)(d->tex_desc_va & 0xFFFFFFFFULL), (uint32_t)(d->tex_desc_va >> 32) };
        if (pm4_pkt4(buf, REG_A740_SP_CS_TEXMEMOBJ_BASE, base, 2) != 0) return -1;
        uint32_t ls[3] = {
            (0u << 0) | (A740_ST6_CONSTANTS << 14) | (A740_SS6_INDIRECT << 16)
                | (A740_SB6_CS_TEX << 18) | ((d->num_tex & 0x3FFu) << 22),
            base[0], base[1],
        };
        if (pm4_pkt7(buf, A740_CP_LOAD_STATE6_FRAG, ls, 3) != 0) return -1;
    }
    if (d->num_samp > 0 && d->samp_desc_va) {
        uint32_t base[2] = { (uint32_t)(d->samp_desc_va & 0xFFFFFFFFULL), (uint32_t)(d->samp_desc_va >> 32) };
        if (pm4_pkt4(buf, REG_A740_SP_CS_SAMPLER_BASE, base, 2) != 0) return -1;
        uint32_t ls[3] = {
            (0u << 0) | (A740_ST6_SHADER << 14) | (A740_SS6_INDIRECT << 16)
                | (A740_SB6_CS_TEX << 18) | ((d->num_samp & 0x3FFu) << 22),
            base[0], base[1],
        };
        if (pm4_pkt7(buf, A740_CP_LOAD_STATE6_FRAG, ls, 3) != 0) return -1;
    }
    if (d->num_uav > 0 && d->uav_desc_va) {
        uint32_t base[2] = { (uint32_t)(d->uav_desc_va & 0xFFFFFFFFULL), (uint32_t)(d->uav_desc_va >> 32) };
        if (pm4_pkt4(buf, REG_A740_SP_CS_UAV_BASE, base, 2) != 0) return -1;
        /* Mesa fd6_image.cc: compute UAVs load into SB6_CS_SHADER with ST6_UAV */
        uint32_t ls[3] = {
            (0u << 0) | (A740_ST6_UAV << 14) | (A740_SS6_INDIRECT << 16)
                | (A740_SB6_CS_SHADER << 18) | ((d->num_uav & 0x3FFu) << 22),
            base[0], base[1],
        };
        if (pm4_pkt7(buf, A740_CP_LOAD_STATE6_FRAG, ls, 3) != 0) return -1;
    }

    /* Upload CS constants (c0..cN) directly via CP_LOAD_STATE6_FRAG */
    if (d->const_dwords && d->const_dword_count > 0) {
        uint32_t vec4s = (d->const_dword_count + 3u) / 4u;
        uint32_t padded_dw = vec4s * 4u;
        uint32_t ls0 = (0u << 0) /* dst_off = 0 */
                     | (A740_ST6_CONSTANTS << 14)
                     | (A740_SS6_DIRECT << 16)
                     | (A740_SB6_CS_SHADER << 18)
                     | ((vec4s & 0x3FFu) << 22);
        if (buf->len + 4u + padded_dw > buf->cap) return -1;
        buf->words[buf->len++] = a740_pm4_type7_hdr(A740_CP_LOAD_STATE6_FRAG, 3u + padded_dw);
        buf->words[buf->len++] = ls0;
        buf->words[buf->len++] = 0u;
        buf->words[buf->len++] = 0u;
        for (uint32_t i = 0; i < padded_dw; i++) {
            buf->words[buf->len++] = (i < d->const_dword_count) ? d->const_dwords[i] : 0u;
        }
    }

    /* A740 errata: when cs.instrlen > 127, roll context with SP_PS_INSTR_SIZE + DEBUG_LABEL */
    bool instrlen_wa = (instrlen > 127u);
    uint32_t dbg_label = A740_EV_DEBUG_LABEL;
    if (instrlen_wa) {
        if (pm4_pkt4(buf, REG_A740_SP_PS_INSTR_SIZE, &instrlen, 1) != 0) return -1;
        if (pm4_pkt7(buf, A740_CP_EVENT_WRITE7, &dbg_label, 1) != 0) return -1;
    }

    /* Set compute marker */
    uint32_t marker = A740_RM6_COMPUTE;
    if (pm4_pkt7(buf, A740_CP_SET_MARKER, &marker, 1) != 0) return -1;

    /* SP_CS_NDRANGE_0..6 (0xA9D4..0xA9DA) */
    uint32_t nd0 = (dim & 0x3u)
                 | (((lx - 1u) & 0x3FFu) << 2)
                 | (((ly - 1u) & 0x3FFu) << 12)
                 | (((lz - 1u) & 0x3FFu) << 22);
    uint32_t ndrange[7] = {
        nd0,
        gx * lx, d->global_offset[0],
        gy * ly, d->global_offset[1],
        gz * lz, d->global_offset[2],
    };
    if (pm4_pkt4(buf, REG_A740_SP_CS_NDRANGE_0, ndrange, 7) != 0) return -1;

    /* SP_CS_KERNEL_GROUP_X/Y/Z (0xA9DC..0xA9DE) — emitted by Linux mainline fd6_compute.cc */
    uint32_t kgrp[3] = { gx, gy, gz };
    if (pm4_pkt4(buf, REG_A740_SP_CS_KERNEL_GROUP_X, kgrp, 3) != 0) return -1;

    /* SP_CS_NDRANGE_7 (0xA9DF): last workgroup local size */
    uint32_t nd7 = (((lx - 1u) & 0x3FFu) << 2)
                 | (((ly - 1u) & 0x3FFu) << 12)
                 | (((lz - 1u) & 0x3FFu) << 22);
    if (pm4_pkt4(buf, REG_A740_SP_CS_NDRANGE_7, &nd7, 1) != 0) return -1;

    /* Dispatch workgroups */
    uint32_t exec_cs[4] = { 0u, gx, gy, gz };
    if (pm4_pkt7(buf, A740_CP_EXEC_CS, exec_cs, 4) != 0) return -1;

    if (instrlen_wa) {
        if (pm4_pkt7(buf, A740_CP_EVENT_WRITE7, &dbg_label, 1) != 0) return -1;
    }

    /* Flush UCHE and wait for compute completion so CPU/subsequent commands see writes */
    return a740_pm4_emit_cache_flush(buf);
}
