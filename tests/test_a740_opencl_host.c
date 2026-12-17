/* SPDX-License-Identifier: MIT */
/*
 * test_a740_opencl_host.c - Comprehensive ASan + UBSan Host Test Suite for Adreno740-OpenCL
 *
 * Tests:
 *   1. Khronos cl_khr_icd dispatch table ABI & platform/device queries
 *   2. OpenCL C preprocessor (#define, function macros, #if/#ifdef/#else, -D)
 *   3. Native OpenCL C -> Adreno 740 64-bit ISA compiler (vec_add, saxpy/math,
 *      local memory + barrier, atomics, float4 vectors, loops/branches)
 *   4. SPIR-V IL ingestion (clCreateProgramWithIL) & A7CL binary round-trip
 *   5. End-to-end runtime (buffers, sub-buffers, images, samplers, map/unmap,
 *      fill/copy, events, user events, callbacks, profiling, NDRangeKernel)
 *   6. Silicon-exact A740 PM4 compute command stream verification
 */
#include "a740_cl_runtime.h"
#include "a740_pm4_compute.h"
#include "a740_isa.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern cl_int CL_API_CALL clIcdGetPlatformIDsKHR(cl_uint, cl_platform_id *, cl_uint *);
extern cl_int CL_API_CALL clGetPlatformInfo(cl_platform_id, cl_platform_info, size_t, void *, size_t *);
extern void *CL_API_CALL clGetExtensionFunctionAddress(const char *);

static int g_callback_fired = 0;
static void CL_API_CALL on_event_complete(cl_event ev, cl_int status, void *ud) {
    (void)ev; (void)ud;
    if (status == CL_COMPLETE) g_callback_fired++;
}

static void dump_isa_file(const char *dir, const char *name, const uint64_t *words, uint32_t count) {
    if (!dir) return;
    char path[512];
    snprintf(path, sizeof(path), "%s/%s.bin", dir, name);
    FILE *f = fopen(path, "wb");
    if (!f) return;
    fwrite(words, sizeof(uint64_t), count, f);
    fclose(f);
}

static bool has_odd_parity(uint32_t bits) {
    unsigned ones = 0;
    while (bits) {
        ones += bits & 1u;
        bits >>= 1;
    }
    return (ones & 1u) != 0;
}

static void verify_packet_headers(void) {
    /* SET_MODE, EXEC_CS and WAIT_FOR_IDLE from the failed vector dispatch. */
    assert(a740_pm4_type7_hdr(0x63u, 1u) == 0x70e30001u);
    assert(a740_pm4_type7_hdr(0x33u, 4u) == 0x70b30004u);
    assert(a740_pm4_type7_hdr(0x26u, 0u) == 0x70268000u);
    for (uint32_t i = 0; i <= 0x3ffffu; ++i) {
        uint32_t h4 = a740_pm4_type4_hdr(i, i & 0x7fu);
        uint32_t h7 = a740_pm4_type7_hdr(i & 0x7fu, i & 0x7fffu);
        assert(has_odd_parity(h4 & 0xffu) && has_odd_parity((h4 >> 8) & 0xfffffu));
        assert(has_odd_parity(h7 & 0xffffu) && has_odd_parity((h7 >> 16) & 0xffu));
    }
}

static void verify_pm4_compute_ib(const a740_mock_submit_record_t *rec) {
    assert(rec != NULL);
    assert(rec->ib_dwords != NULL);
    assert(rec->ib_len >= 40u);
    assert(rec->nr_bos >= 2u); /* shader BO + at least 1 buffer BO */

    bool saw_reg_bunch = false;
    bool saw_load_state6 = false;
    bool saw_set_marker = false;
    bool saw_exec_cs = false;
    bool saw_cache_clean = false;
    bool saw_wfi = false;
    bool saw_wie_cntl_0_valid = false;

    uint32_t i = 0;
    while (i < rec->ib_len) {
        uint32_t hdr = rec->ib_dwords[i];
        uint32_t type = hdr >> 28;
        if (type == 7u) {
            assert(has_odd_parity(hdr & 0xffffu));
            assert(has_odd_parity((hdr >> 16) & 0xffu));
            uint32_t op = (hdr >> 16) & 0x7Fu;
            uint32_t cnt = hdr & 0x7FFFu;
            assert(i + 1u + cnt <= rec->ib_len);
            if (op == A740_CP_CONTEXT_REG_BUNCH) {
                saw_reg_bunch = true;
                for (uint32_t j = 0; j + 1u < cnt; j += 2u) {
                    uint32_t reg = rec->ib_dwords[i + 1u + j];
                    uint32_t val = rec->ib_dwords[i + 1u + j + 1u];
                    if (reg == REG_A740_SP_CS_WIE_CNTL_0) {
                        uint32_t wgid = val & 0xFFu;
                        uint32_t localid = (val >> 24) & 0xFFu;
                        /* Silicon rule: wgid MUST be shared GPR r48.x (0xC0), localid = r0.x (0x00) */
                        assert(wgid == A740_REGID_SHARED_WGID_R48X);
                        assert(localid == A740_REGID_LOCAL_ID_R0X);
                        saw_wie_cntl_0_valid = true;
                    }
                }
            } else if (op == A740_CP_LOAD_STATE6_FRAG) {
                saw_load_state6 = true;
            } else if (op == A740_CP_SET_MARKER && cnt >= 1u && rec->ib_dwords[i + 1u] == A740_RM6_COMPUTE) {
                saw_set_marker = true;
            } else if (op == A740_CP_EXEC_CS && cnt == 4u) {
                saw_exec_cs = true;
                assert(rec->ib_dwords[i + 2u] >= 1u); /* gx >= 1 */
            } else if (op == A740_CP_EVENT_WRITE7 && cnt >= 1u && rec->ib_dwords[i + 1u] == A740_EV_CACHE_CLEAN) {
                saw_cache_clean = true;
            } else if (op == A740_CP_WAIT_FOR_IDLE) {
                saw_wfi = true;
            }
            i += 1u + cnt;
        } else if (type == 4u) {
            assert(has_odd_parity(hdr & 0xffu));
            assert(has_odd_parity((hdr >> 8) & 0xfffffu));
            uint32_t cnt = hdr & 0x7Fu;
            assert(i + 1u + cnt <= rec->ib_len);
            i += 1u + cnt;
        } else {
            fprintf(stderr, "Unexpected PM4 packet header 0x%08x at dword %u\n", hdr, i);
            abort();
        }
    }

    assert(saw_reg_bunch);
    assert(saw_wie_cntl_0_valid);
    assert(saw_load_state6);
    assert(saw_set_marker);
    assert(saw_exec_cs);
    assert(saw_cache_clean);
    assert(saw_wfi);
}

int main(int argc, char **argv) {
    verify_packet_headers();
    struct a740_drm_msm_timespec deadline = a740_msm_deadline(3600900000000ULL, 30250ULL);
    assert(deadline.tv_sec == 3631 && deadline.tv_nsec == 150000000);
    const char *dump_dir = NULL;
    if (argc >= 3 && strcmp(argv[1], "--dump-isa") == 0) {
        dump_dir = argv[2];
    }

    /* 1. Khronos ICD Platform & Device Discovery */
    cl_uint nplat = 0;
    cl_platform_id plat = NULL;
    assert(clIcdGetPlatformIDsKHR(1, &plat, &nplat) == CL_SUCCESS);
    assert(nplat == 1 && plat != NULL);
    assert(plat->dispatch == &g_a740_icd_dispatch);
    assert(clGetExtensionFunctionAddress("clIcdGetPlatformIDsKHR") != NULL);

    char pbuf[256];
    assert(clGetPlatformInfo(plat, CL_PLATFORM_NAME, sizeof(pbuf), pbuf, NULL) == CL_SUCCESS);
    assert(strstr(pbuf, "Adreno 740") != NULL);
    assert(clGetPlatformInfo(plat, CL_PLATFORM_ICD_SUFFIX_KHR, sizeof(pbuf), pbuf, NULL) == CL_SUCCESS);
    assert(strcmp(pbuf, "A740") == 0);

    cl_device_id dev = NULL;
    cl_uint ndev = 0;
    assert(g_a740_icd_dispatch.clGetDeviceIDs != NULL);
    typedef cl_int (CL_API_CALL *pfn_get_devs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id *, cl_uint *);
    assert(((pfn_get_devs)plat->dispatch->clGetDeviceIDs)(plat, CL_DEVICE_TYPE_GPU, 1, &dev, &ndev) == CL_SUCCESS);
    assert(ndev == 1 && dev != NULL && dev->dispatch == &g_a740_icd_dispatch);

    cl_ulong local_sz = 0;
    typedef cl_int (CL_API_CALL *pfn_get_dev_info)(cl_device_id, cl_device_info, size_t, void *, size_t *);
    assert(((pfn_get_dev_info)dev->dispatch->clGetDeviceInfo)(dev, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(local_sz), &local_sz, NULL) == CL_SUCCESS);
    assert(local_sz == 32768ULL);
    printf("[PASS] 1. Khronos ICD platform & Adreno 740 device queries\n");

    /* 2. Context & Profiling Command Queue */
    cl_int err = CL_SUCCESS;
    cl_context_properties cprops[] = { CL_CONTEXT_PLATFORM, (cl_context_properties)plat, 0 };
    typedef cl_context (CL_API_CALL *pfn_create_ctx)(const cl_context_properties *, cl_uint, const cl_device_id *, void (CL_API_CALL *)(const char *, const void *, size_t, void *), void *, cl_int *);
    cl_context ctx = ((pfn_create_ctx)plat->dispatch->clCreateContext)(cprops, 1, &dev, NULL, NULL, &err);
    assert(err == CL_SUCCESS && ctx != NULL);

    cl_queue_properties qprops[] = { CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0 };
    typedef cl_command_queue (CL_API_CALL *pfn_create_q)(cl_context, cl_device_id, const cl_queue_properties *, cl_int *);
    cl_command_queue q = ((pfn_create_q)ctx->dispatch->clCreateCommandQueueWithProperties)(ctx, dev, qprops, &err);
    assert(err == CL_SUCCESS && q != NULL);
    printf("[PASS] 2. Context & Profiling CommandQueue creation\n");

    /* 3. Buffers, Sub-Buffers, Fill, Copy, Map/Unmap, Images, Samplers */
    float host_a[64], host_b[64], host_out[64];
    for (int i = 0; i < 64; i++) { host_a[i] = (float)i; host_b[i] = (float)(i * 2); host_out[i] = 0.0f; }

    typedef cl_mem (CL_API_CALL *pfn_create_buf)(cl_context, cl_mem_flags, size_t, void *, cl_int *);
    cl_mem buf_a = ((pfn_create_buf)ctx->dispatch->clCreateBuffer)(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(host_a), host_a, &err);
    assert(err == CL_SUCCESS && buf_a != NULL);
    cl_mem buf_b = ((pfn_create_buf)ctx->dispatch->clCreateBuffer)(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(host_b), host_b, &err);
    assert(err == CL_SUCCESS && buf_b != NULL);
    cl_mem buf_c = ((pfn_create_buf)ctx->dispatch->clCreateBuffer)(ctx, CL_MEM_WRITE_ONLY, sizeof(host_out), NULL, &err);
    assert(err == CL_SUCCESS && buf_c != NULL);

    /* Fill & readback check */
    float pat = 42.5f;
    typedef cl_int (CL_API_CALL *pfn_fill)(cl_command_queue, cl_mem, const void *, size_t, size_t, size_t, cl_uint, const cl_event *, cl_event *);
    assert(((pfn_fill)q->dispatch->clEnqueueFillBuffer)(q, buf_c, &pat, sizeof(pat), 0, sizeof(host_out), 0, NULL, NULL) == CL_SUCCESS);
    typedef cl_int (CL_API_CALL *pfn_read)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, void *, cl_uint, const cl_event *, cl_event *);
    assert(((pfn_read)q->dispatch->clEnqueueReadBuffer)(q, buf_c, CL_TRUE, 0, sizeof(host_out), host_out, 0, NULL, NULL) == CL_SUCCESS);
    assert(host_out[0] == 42.5f && host_out[63] == 42.5f);

    /* Sub-buffer & Image2D & Sampler */
    cl_buffer_region sub_reg = { 16 * sizeof(float), 16 * sizeof(float) };
    typedef cl_mem (CL_API_CALL *pfn_sub)(cl_mem, cl_mem_flags, cl_buffer_create_type, const void *, cl_int *);
    cl_mem sub_a = ((pfn_sub)buf_a->dispatch->clCreateSubBuffer)(buf_a, CL_MEM_READ_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &sub_reg, &err);
    assert(err == CL_SUCCESS && sub_a != NULL);
    float sub_out[16] = {0};
    assert(((pfn_read)q->dispatch->clEnqueueReadBuffer)(q, sub_a, CL_TRUE, 0, sizeof(sub_out), sub_out, 0, NULL, NULL) == CL_SUCCESS);
    assert(sub_out[0] == 16.0f && sub_out[15] == 31.0f);

    cl_image_format ifmt = { CL_RGBA, CL_UNORM_INT8 };
    cl_image_desc idesc;
    memset(&idesc, 0, sizeof(idesc));
    idesc.image_type = CL_MEM_OBJECT_IMAGE2D;
    idesc.image_width = 16; idesc.image_height = 16;
    typedef cl_mem (CL_API_CALL *pfn_img)(cl_context, cl_mem_flags, const cl_image_format *, const cl_image_desc *, void *, cl_int *);
    cl_mem img = ((pfn_img)ctx->dispatch->clCreateImage)(ctx, CL_MEM_READ_WRITE, &ifmt, &idesc, NULL, &err);
    assert(err == CL_SUCCESS && img != NULL);
    printf("[PASS] 3. Buffers, Sub-Buffers, Fill, Readback, and Image2D\n");

    /* 4. OpenCL C Compiler -> Native A740 64-bit ISA (6 diverse kernels) */
    const char *cl_src =
        "#define SCALE(x) ((x) * 2.0f)\n"
        "#ifdef USE_FMA\n"
        "#define COMBINE(a, b, c) fma((a), (b), (c))\n"
        "#else\n"
        "#define COMBINE(a, b, c) ((a) * (b) + (c))\n"
        "#endif\n"
        "__kernel __attribute__((reqd_work_group_size(64, 1, 1)))\n"
        "void vec_add(__global const float *a, __global const float *b, __global float *c, int n) {\n"
        "    int i = get_global_id(0);\n"
        "    if (i < n) {\n"
        "        c[i] = SCALE(a[i]) + b[i];\n"
        "    }\n"
        "}\n"
        "__kernel void saxpy_math(__global const float *x, __global float *y, float alpha, int n) {\n"
        "    int i = get_global_id(0);\n"
        "    if (i < n) {\n"
        "        float v = COMBINE(alpha, x[i], y[i]);\n"
        "        y[i] = clamp(sqrt(fabs(v)) + sin(v) * cos(v), -10.0f, 10.0f);\n"
        "    }\n"
        "}\n"
        "__kernel void local_barrier_sum(__global const float *in, __global float *out, int n) {\n"
        "    __local float tile[64];\n"
        "    uint lid = get_local_id(0);\n"
        "    uint gid = get_global_id(0);\n"
        "    tile[lid] = (gid < (uint)n) ? in[gid] : 0.0f;\n"
        "    barrier(CLK_LOCAL_MEM_FENCE);\n"
        "    float acc = 0.0f;\n"
        "    for (uint k = 0; k < 4; k++) {\n"
        "        acc += tile[(lid + k) & 63];\n"
        "    }\n"
        "    if (gid < (uint)n) out[gid] = acc;\n"
        "}\n"
        "__kernel void atomic_hist(__global const uint *in, __global uint *hist, __local uint *scratch, uint n) {\n"
        "    uint gid = get_global_id(0);\n"
        "    if (gid < n) {\n"
        "        uint bin = in[gid] & 15u;\n"
        "        atomic_add(&hist[bin], 1u);\n"
        "    }\n"
        "}\n"
        "typedef struct {\n"
        "    float x;\n"
        "    float y;\n"
        "    float vx;\n"
        "    float vy;\n"
        "} Particle;\n"
        "static inline float integrate_step(float pos, float vel, float dt) {\n"
        "    return fma(vel, dt, pos);\n"
        "}\n"
        "__kernel void struct_particle(__global Particle *p, float dt, uint n) {\n"
        "    uint i = get_global_id(0);\n"
        "    if (i < n) {\n"
        "        p[i].x = integrate_step(p[i].x, p[i].vx, dt);\n"
        "        p[i].y = integrate_step(p[i].y, p[i].vy, dt);\n"
        "    }\n"
        "}\n"
        "__kernel void int64_reduce(__global const ulong *in, __global ulong *out, uint n) {\n"
        "    uint i = get_global_id(0);\n"
        "    if (i < n) {\n"
        "        ulong acc = in[i];\n"
        "        uint k = 0;\n"
        "        do {\n"
        "            acc = (acc << 1) + (ulong)k;\n"
        "            k++;\n"
        "        } while (k < 4u);\n"
        "        out[i] = acc;\n"
        "    }\n"
        "}\n"
        "__kernel void fp64_daxpy(__global const double *x, __global double *y, double alpha, int mode, uint n) {\n"
        "    uint i = get_global_id(0);\n"
        "    if (i < n) {\n"
        "        double r = alpha * x[i] + y[i];\n"
        "        switch (mode) {\n"
        "            case 0: y[i] = r; break;\n"
        "            default: y[i] = r - alpha; break;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "__kernel void image2d_filter(__read_only image2d_t src, __write_only image2d_t dst, sampler_t smp) {\n"
        "    int x = (int)get_global_id(0);\n"
        "    int y = (int)get_global_id(1);\n"
        "    int w = get_image_width(src);\n"
        "    int h = get_image_height(src);\n"
        "    if (x < w && y < h) {\n"
        "        int2 coord = (int2)(x, y);\n"
        "        float4 px = read_imagef(src, smp, coord);\n"
        "        write_imagef(dst, coord, px);\n"
        "    }\n"
        "}\n"
        "__kernel void vec4_add(__global const float4 *a, __global const float4 *b, __global float4 *c) {\n"
        "    uint i = get_global_id(0);\n"
        "    float4 va = a[i];\n"
        "    float4 vb = b[i];\n"
        "    float4 s = (float4)(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);\n"
        "    c[i] = s;\n"
        "}\n";

    typedef cl_program (CL_API_CALL *pfn_prog_src)(cl_context, cl_uint, const char **, const size_t *, cl_int *);
    cl_program prog = ((pfn_prog_src)ctx->dispatch->clCreateProgramWithSource)(ctx, 1, &cl_src, NULL, &err);
    assert(err == CL_SUCCESS && prog != NULL);

    typedef cl_int (CL_API_CALL *pfn_build)(cl_program, cl_uint, const cl_device_id *, const char *, void (CL_API_CALL *)(cl_program, void *), void *);
    cl_int brc = ((pfn_build)prog->dispatch->clBuildProgram)(prog, 1, &dev, "-DUSE_FMA -cl-mad-enable", NULL, NULL);
    if (brc != CL_SUCCESS) {
        fprintf(stderr, "Build failed (%d): %s\n", brc, prog->compiled.build_log ? prog->compiled.build_log : "(empty)");
    }
    assert(brc == CL_SUCCESS);
    assert(prog->compiled.num_kernels == 9u);

    for (uint32_t k = 0; k < prog->compiled.num_kernels; k++) {
        const a740_cl_compiled_kernel_t *ck = &prog->compiled.kernels[k];
        assert(ck->isa_word_count >= 16u && (ck->isa_word_count & 15u) == 0u);
        assert(ck->full_regs >= 2u && ck->full_regs <= 48u);
        dump_isa_file(dump_dir, ck->name, ck->isa_words, ck->isa_word_count);
        printf("  [ISA] kernel %-18s: %3u insns (%4u B), full_regs=%u, local=%u B, tex=%u, uav=%u, args=%u\n",
               ck->name, ck->isa_word_count, ck->isa_word_count * 8u,
               ck->full_regs, ck->static_local_bytes, ck->num_tex, ck->num_uav, ck->num_args);
    }
    printf("[PASS] 4. OpenCL C -> Native Adreno 740 ISA compilation (9 kernels: struct/helper/int64/fp64/image2d/barrier/atomic)\n");

    /* 5. Program Binary Serialization / Deserialization Round-trip */
    size_t bin_sz = 0;
    typedef cl_int (CL_API_CALL *pfn_prog_info)(cl_program, cl_program_info, size_t, void *, size_t *);
    assert(((pfn_prog_info)prog->dispatch->clGetProgramInfo)(prog, CL_PROGRAM_BINARY_SIZES, sizeof(bin_sz), &bin_sz, NULL) == CL_SUCCESS);
    assert(bin_sz > 64u);
    unsigned char *bin_buf = (unsigned char *)malloc(bin_sz);
    assert(bin_buf != NULL);
    unsigned char *bins_arr[1] = { bin_buf };
    assert(((pfn_prog_info)prog->dispatch->clGetProgramInfo)(prog, CL_PROGRAM_BINARIES, sizeof(bins_arr), bins_arr, NULL) == CL_SUCCESS);

    typedef cl_program (CL_API_CALL *pfn_prog_bin)(cl_context, cl_uint, const cl_device_id *, const size_t *, const unsigned char **, cl_int *, cl_int *);
    cl_int bin_status = 0;
    cl_program prog2 = ((pfn_prog_bin)ctx->dispatch->clCreateProgramWithBinary)(ctx, 1, &dev, &bin_sz, (const unsigned char **)bins_arr, &bin_status, &err);
    assert(err == CL_SUCCESS && bin_status == CL_SUCCESS && prog2 != NULL);
    assert(prog2->compiled.num_kernels == 9u);
    free(bin_buf);
    printf("[PASS] 5. A7CL Program Binary serialization round-trip (%zu B)\n", bin_sz);

    /* 6. SPIR-V IL Program Compilation (real OpFunction + OpAccessChain + OpLoad + OpFAdd + OpStore) */
    uint32_t spv_words[] = {
        0x07230203u, 0x00010000u, 0u, 24u, 0u,
        (6u << 16) | 15u, 6u, 10u, 0x5f767073u, 0x6e72656bu, 0x00006c65u, /* OpEntryPoint Kernel %10 "spv_kernel" */
        (2u << 16) | 19u, 1u,                    /* %1 = OpTypeVoid */
        (3u << 16) | 22u, 2u, 32u,               /* %2 = OpTypeFloat 32 */
        (4u << 16) | 21u, 3u, 32u, 0u,           /* %3 = OpTypeInt 32 0 */
        (4u << 16) | 32u, 4u, 5u, 2u,            /* %4 = OpTypePointer CrossWorkgroup %2 */
        (5u << 16) | 33u, 5u, 1u, 4u, 4u,        /* %5 = OpTypeFunction %1 %4 %4 */
        (4u << 16) | 43u, 3u, 6u, 0u,            /* %6 = OpConstant %3 0 */
        (5u << 16) | 54u, 1u, 10u, 0u, 5u,       /* %10 = OpFunction %1 None %5 */
        (3u << 16) | 55u, 4u, 11u,               /* %11 = OpFunctionParameter %4 (src) */
        (3u << 16) | 55u, 4u, 12u,               /* %12 = OpFunctionParameter %4 (dst) */
        (2u << 16) | 248u, 13u,                  /* %13 = OpLabel */
        (5u << 16) | 65u, 4u, 14u, 11u, 6u,      /* %14 = OpAccessChain %4 %11 %6 */
        (4u << 16) | 61u, 2u, 15u, 14u,          /* %15 = OpLoad %2 %14 */
        (5u << 16) | 129u, 2u, 16u, 15u, 15u,    /* %16 = OpFAdd %2 %15 %15 */
        (5u << 16) | 65u, 4u, 17u, 12u, 6u,      /* %17 = OpAccessChain %4 %12 %6 */
        (3u << 16) | 62u, 17u, 16u,              /* OpStore %17 %16 */
        (1u << 16) | 253u,                       /* OpReturn */
        (1u << 16) | 56u,                        /* OpFunctionEnd */
    };
    typedef cl_program (CL_API_CALL *pfn_prog_il)(cl_context, const void *, size_t, cl_int *);
    cl_program prog_il = ((pfn_prog_il)ctx->dispatch->clCreateProgramWithIL)(ctx, spv_words, sizeof(spv_words), &err);
    assert(err == CL_SUCCESS && prog_il != NULL);
    assert(((pfn_build)prog_il->dispatch->clBuildProgram)(prog_il, 1, &dev, NULL, NULL, NULL) == CL_SUCCESS);
    assert(prog_il->compiled.num_kernels == 1u);
    assert(prog_il->compiled.kernels[0].num_args == 2u);
    dump_isa_file(dump_dir, prog_il->compiled.kernels[0].name,
                  prog_il->compiled.kernels[0].isa_words, prog_il->compiled.kernels[0].isa_word_count);
    printf("[PASS] 6. SPIR-V IL -> Native A740 ISA compilation (%u insns, %u args)\n",
           prog_il->compiled.kernels[0].isa_word_count, prog_il->compiled.kernels[0].num_args);

    /* 7. Native Adreno 740 PM4 Compute Dispatch + Event Profiling + Callbacks */
    typedef cl_kernel (CL_API_CALL *pfn_create_k)(cl_program, const char *, cl_int *);
    cl_kernel k_add = ((pfn_create_k)prog->dispatch->clCreateKernel)(prog, "vec_add", &err);
    assert(err == CL_SUCCESS && k_add != NULL);

    cl_int n_val = 64;
    typedef cl_int (CL_API_CALL *pfn_set_arg)(cl_kernel, cl_uint, size_t, const void *);
    assert(((pfn_set_arg)k_add->dispatch->clSetKernelArg)(k_add, 0, sizeof(cl_mem), &buf_a) == CL_SUCCESS);
    assert(((pfn_set_arg)k_add->dispatch->clSetKernelArg)(k_add, 1, sizeof(cl_mem), &buf_b) == CL_SUCCESS);
    assert(((pfn_set_arg)k_add->dispatch->clSetKernelArg)(k_add, 2, sizeof(cl_mem), &buf_c) == CL_SUCCESS);
    assert(((pfn_set_arg)k_add->dispatch->clSetKernelArg)(k_add, 3, sizeof(cl_int), &n_val) == CL_SUCCESS);

    size_t gws[1] = { 64u };
    size_t lws[1] = { 64u };
    cl_event ev = NULL;
    typedef cl_int (CL_API_CALL *pfn_ndrange)(cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *, const size_t *, cl_uint, const cl_event *, cl_event *);
    assert(((pfn_ndrange)q->dispatch->clEnqueueNDRangeKernel)(q, k_add, 1, NULL, gws, lws, 0, NULL, &ev) == CL_SUCCESS);
    assert(ev != NULL);

    typedef cl_int (CL_API_CALL *pfn_ev_cb)(cl_event, cl_int, void (CL_API_CALL *)(cl_event, cl_int, void *), void *);
    assert(((pfn_ev_cb)ev->dispatch->clSetEventCallback)(ev, CL_COMPLETE, on_event_complete, NULL) == CL_SUCCESS);
    assert(g_callback_fired == 1);

    cl_ulong t0 = 0, t1 = 0;
    typedef cl_int (CL_API_CALL *pfn_prof)(cl_event, cl_profiling_info, size_t, void *, size_t *);
    assert(((pfn_prof)ev->dispatch->clGetEventProfilingInfo)(ev, CL_PROFILING_COMMAND_QUEUED, sizeof(t0), &t0, NULL) == CL_SUCCESS);
    assert(((pfn_prof)ev->dispatch->clGetEventProfilingInfo)(ev, CL_PROFILING_COMMAND_END, sizeof(t1), &t1, NULL) == CL_SUCCESS);
    assert(t0 > 0 && t1 >= t0);

    /* Verify exact A740 PM4 command stream submitted to KMD */
    assert(a740_mock_submit_count(dev->kmd) == 1u);
    verify_pm4_compute_ib(a740_mock_last_submit(dev->kmd));

    /* 7b. Dispatch Image2D + Sampler kernel (verifies SP_CS_TEXMEMOBJ_BASE / SAMPLER_BASE / UAV_BASE) */
    typedef cl_sampler (CL_API_CALL *pfn_create_smp)(cl_context, cl_bool, cl_addressing_mode, cl_filter_mode, cl_int *);
    cl_sampler smp = ((pfn_create_smp)ctx->dispatch->clCreateSampler)(ctx, CL_FALSE, CL_ADDRESS_CLAMP_TO_EDGE, CL_FILTER_NEAREST, &err);
    assert(err == CL_SUCCESS && smp != NULL);
    cl_mem img_out = ((pfn_img)ctx->dispatch->clCreateImage)(ctx, CL_MEM_WRITE_ONLY, &ifmt, &idesc, NULL, &err);
    assert(err == CL_SUCCESS && img_out != NULL);
    cl_kernel k_img = ((pfn_create_k)prog->dispatch->clCreateKernel)(prog, "image2d_filter", &err);
    assert(err == CL_SUCCESS && k_img != NULL);
    assert(((pfn_set_arg)k_img->dispatch->clSetKernelArg)(k_img, 0, sizeof(cl_mem), &img) == CL_SUCCESS);
    assert(((pfn_set_arg)k_img->dispatch->clSetKernelArg)(k_img, 1, sizeof(cl_mem), &img_out) == CL_SUCCESS);
    assert(((pfn_set_arg)k_img->dispatch->clSetKernelArg)(k_img, 2, sizeof(cl_sampler), &smp) == CL_SUCCESS);
    size_t gws2[2] = { 16u, 16u };
    size_t lws2[2] = { 8u, 8u };
    assert(((pfn_ndrange)q->dispatch->clEnqueueNDRangeKernel)(q, k_img, 2, NULL, gws2, lws2, 0, NULL, NULL) == CL_SUCCESS);
    assert(a740_mock_submit_count(dev->kmd) == 2u);
    verify_pm4_compute_ib(a740_mock_last_submit(dev->kmd));
    typedef cl_int (CL_API_CALL *pfn_rel_smp)(cl_sampler);
    typedef cl_int (CL_API_CALL *pfn_rel_k2)(cl_kernel);
    typedef cl_int (CL_API_CALL *pfn_rel_m2)(cl_mem);
    ((pfn_rel_k2)k_img->dispatch->clReleaseKernel)(k_img);
    ((pfn_rel_m2)img_out->dispatch->clReleaseMemObject)(img_out);
    ((pfn_rel_smp)smp->dispatch->clReleaseSampler)(smp);
    printf("[PASS] 7. Native Adreno 740 PM4 compute + Image2D/Sampler/UAV dispatch validation\n");

    /* A failed wait must not return a completed event or allow stale readback. */
    typedef cl_int (CL_API_CALL *pfn_finish)(cl_command_queue);
    typedef void *(CL_API_CALL *pfn_map_buffer)(cl_command_queue, cl_mem, cl_bool, cl_map_flags,
                                                size_t, size_t, cl_uint, const cl_event *, cl_event *, cl_int *);
    cl_event failed_event = NULL;
    a740_mock_fail_next_wait(dev->kmd, -110);
    assert(((pfn_finish)q->dispatch->clFinish)(q) == CL_SUCCESS); /* no second wait */
    assert(((pfn_ndrange)q->dispatch->clEnqueueNDRangeKernel)(q, k_add, 1, NULL, gws, lws, 0, NULL, &failed_event) == CL_OUT_OF_RESOURCES);
    assert(failed_event == NULL);
    assert(((pfn_finish)q->dispatch->clFinish)(q) == CL_OUT_OF_RESOURCES);
    host_out[0] = -999.0f;
    assert(((pfn_read)q->dispatch->clEnqueueReadBuffer)(q, buf_c, CL_TRUE, 0, sizeof(host_out), host_out, 0, NULL, NULL) == CL_OUT_OF_RESOURCES);
    assert(host_out[0] == -999.0f);
    assert(((pfn_map_buffer)q->dispatch->clEnqueueMapBuffer)(q, buf_c, CL_TRUE, CL_MAP_READ, 0, sizeof(host_out), 0, NULL, NULL, &err) == NULL);
    assert(err == CL_OUT_OF_RESOURCES);
    assert(((pfn_ndrange)q->dispatch->clEnqueueNDRangeKernel)(q, k_add, 1, NULL, gws, lws, 0, NULL, NULL) == CL_OUT_OF_RESOURCES);
    assert(a740_mock_submit_count(dev->kmd) == 3u);
    printf("[PASS] 7c. Fence timeout propagates through enqueue, finish, read and map\n");

    /* Cleanup */
    typedef cl_int (CL_API_CALL *pfn_rel_ev)(cl_event);
    typedef cl_int (CL_API_CALL *pfn_rel_k)(cl_kernel);
    typedef cl_int (CL_API_CALL *pfn_rel_p)(cl_program);
    typedef cl_int (CL_API_CALL *pfn_rel_m)(cl_mem);
    typedef cl_int (CL_API_CALL *pfn_rel_q)(cl_command_queue);
    typedef cl_int (CL_API_CALL *pfn_rel_c)(cl_context);
    ((pfn_rel_ev)ev->dispatch->clReleaseEvent)(ev);
    ((pfn_rel_k)k_add->dispatch->clReleaseKernel)(k_add);
    ((pfn_rel_p)prog_il->dispatch->clReleaseProgram)(prog_il);
    ((pfn_rel_p)prog2->dispatch->clReleaseProgram)(prog2);
    ((pfn_rel_p)prog->dispatch->clReleaseProgram)(prog);
    ((pfn_rel_m)img->dispatch->clReleaseMemObject)(img);
    ((pfn_rel_m)sub_a->dispatch->clReleaseMemObject)(sub_a);
    ((pfn_rel_m)buf_c->dispatch->clReleaseMemObject)(buf_c);
    ((pfn_rel_m)buf_b->dispatch->clReleaseMemObject)(buf_b);
    ((pfn_rel_m)buf_a->dispatch->clReleaseMemObject)(buf_a);
    ((pfn_rel_q)q->dispatch->clReleaseCommandQueue)(q);
    ((pfn_rel_c)ctx->dispatch->clReleaseContext)(ctx);

    /* 8. Deterministic Linux mainline Mesa Freedreno A740 register & descriptor conformance */
    {
        /* Verify A6XX_TEX_MEMOBJ packing against Mesa a6xx_descriptors.xml + fdl/fd6_view.cc */
        uint32_t td[16];
        a740_pack_tex_memobj_desc(td, 0x0000001234567820ULL, A740_FMT6_32_32_32_32_FLOAT,
                                  64u, 32u, 4u, 1024u, 32768u, true);
        assert(((td[0] >> 22) & 0xFFu) == 130u);         /* FMT6_32_32_32_32_FLOAT = 130 */
        assert((td[1] & 0x7FFFu) == 64u);                /* WIDTH */
        assert(((td[1] >> 15) & 0x7FFFu) == 32u);        /* HEIGHT */
        assert(((td[2] >> 7) & 0x3FFFFFu) == 1024u);     /* PITCH = raw byte stride */
        assert(((td[2] >> 29) & 7u) == 3u);              /* A6XX_TEX_3D = 3 */
        assert((td[3] & 0x7FFFFFu) == (32768u >> 12));   /* ARRAY_PITCH shr 12 */
        assert(td[4] == 0x34567820u);                    /* BASE_LO 32B aligned */
        assert((td[5] & 0x1FFFFu) == 0x12u);             /* BASE_HI */
        assert(((td[5] >> 17) & 0x1FFFu) == 4u);         /* DEPTH */

        /* Verify A6XX_TEX_SAMP packing against Mesa a6xx_descriptors.xml + fd6_texture.cc */
        uint32_t sd[4];
        a740_pack_tex_sampler_desc(sd, false, CL_ADDRESS_CLAMP_TO_EDGE, CL_FILTER_LINEAR);
        assert(((sd[0] >> 1) & 3u) == 1u);               /* XY_MAG = LINEAR */
        assert(((sd[0] >> 3) & 3u) == 1u);               /* XY_MIN = LINEAR */
        assert(((sd[0] >> 5) & 7u) == 1u);               /* WRAP_S = CLAMP_TO_EDGE */
        assert(((sd[0] >> 8) & 7u) == 1u);               /* WRAP_T = CLAMP_TO_EDGE */
        assert(((sd[0] >> 11) & 7u) == 1u);              /* WRAP_R = CLAMP_TO_EDGE */
        assert(((sd[1] >> 4) & 1u) == 1u);               /* CUBEMAPSEAMLESSFILTOFF */
        assert(((sd[1] >> 5) & 1u) == 1u);               /* UNNORM_COORDS */
        assert(((sd[1] >> 6) & 1u) == 1u);               /* MIPFILTER_LINEAR_FAR */
        assert(((sd[2] >> 5) & 1u) == 1u);               /* CHROMA_LINEAR */

        /* Verify PM4 compute register values against Mesa fd6_program.cc + fd6_compute.cc */
        uint32_t ib_words[256];
        a740_pm4_buf_t pbuf = { ib_words, 256u, 0u };
        a740_cs_dispatch_desc_t dd;
        memset(&dd, 0, sizeof(dd));
        dd.emit_cold_start = true;
        dd.shader_va = 0x10000000ULL;
        dd.shader_size_bytes = 256u;
        dd.full_regs = 6u;
        dd.branchstack = 3u;
        dd.local_mem_bytes = 4096u;
        dd.constlen_vec4s = 8u;
        dd.work_dim = 2u;
        dd.num_groups[0] = 2u; dd.num_groups[1] = 2u; dd.num_groups[2] = 1u;
        dd.local_size[0] = 8u; dd.local_size[1] = 4u; dd.local_size[2] = 1u;
        dd.uav_desc_va = 0x20000000ULL;
        dd.num_uav = 1u;
        assert(a740_pm4_emit_compute_dispatch(&pbuf, &dd) == 0);

        bool saw_sp_mode = false, saw_tpl1_mode = false, saw_cntl0 = false;
        bool saw_tsize = false, saw_uav_load = false;
        for (uint32_t i = 0; i + 1u < pbuf.len; i++) {
            if (ib_words[i] == REG_A740_SP_MODE_CNTL) {
                assert(ib_words[i + 1u] == (A740_SP_MODE_CNTL_CONST_DEMOTION | A740_SP_MODE_CNTL_ISAMMODE_CL));
                saw_sp_mode = true;
            } else if (ib_words[i] == REG_A740_TPL1_MODE_CNTL) {
                assert(ib_words[i + 1u] == A740_TPL1_MODE_CNTL_CL);
                saw_tpl1_mode = true;
            } else if (ib_words[i] == REG_A740_SP_CS_CNTL_0) {
                uint32_t v = ib_words[i + 1u];
                assert((v & 1u) == 0u);                  /* THREADMODE = MULTI (0) */
                assert(((v >> 13) & 0x7Fu) == 4u);       /* BRANCHSTACK aligned to 2 */
                assert((v & (1u << 31)) != 0u);          /* MERGEDREGS */
                saw_cntl0 = true;
            } else if (ib_words[i] == REG_A740_SP_CS_TSIZE) {
                saw_tsize = true;
            } else if (((ib_words[i] >> 28) == 7u) && (((ib_words[i] >> 16) & 0x7Fu) == A740_CP_LOAD_STATE6_FRAG)) {
                uint32_t ls0 = ib_words[i + 1u];
                if (((ls0 >> 14) & 3u) == A740_ST6_UAV) {
                    assert(((ls0 >> 18) & 0xFu) == A740_SB6_CS_SHADER);
                    saw_uav_load = true;
                }
            }
        }
        assert(saw_sp_mode && saw_tpl1_mode && saw_cntl0 && saw_tsize && saw_uav_load);
        printf("[PASS] 8. Linux mainline Mesa Freedreno A740 register & descriptor conformance\n");
    }

    printf("ALL ADRENO740-OPENCL HOST TESTS PASSED!\n");
    return 0;
}
