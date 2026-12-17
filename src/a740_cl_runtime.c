/* SPDX-License-Identifier: MIT */
/*
 * a740_cl_runtime.c - Native Adreno 740 OpenCL 3.0 / 1.2 Runtime Implementation
 *
 * Implements the full OpenCL 3.0 / 1.2 runtime directly over Adreno740-KMD (Adreno740.sys)
 * via WDDM D3DKMTEscape + A740 PM4 compute command streams + native A740 ISA kernels.
 * Zero Vulkan dependency.
 */
#include "a740_cl_runtime.h"
#include "a740_pm4_compute.h"
#include "a740_isa.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <time.h>
#endif

/* ---- Global Platform & Device Singleton ---- */
static struct _cl_platform_id g_platform;
static struct _cl_device_id   g_device;
static bool                   g_initialized = false;
static a740_mutex_t           g_init_lock;
static bool                   g_init_lock_ready = false;

static void ensure_init_lock(void) {
    if (!g_init_lock_ready) {
        a740_mutex_init(&g_init_lock);
        g_init_lock_ready = true;
    }
}

uint64_t a740_cl_now_ns(void) {
#ifdef _WIN32
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    if (freq.QuadPart <= 0) return 0;
    return (uint64_t)((double)cnt.QuadPart * 1e9 / (double)freq.QuadPart);
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

cl_platform_id a740_cl_get_platform(void) {
    ensure_init_lock();
    a740_mutex_lock(&g_init_lock);
    if (!g_initialized) {
        a740_kmd_dev_t *kmd = a740_kmd_open();
        if (kmd) {
            memset(&g_platform, 0, sizeof(g_platform));
            memset(&g_device, 0, sizeof(g_device));
            g_platform.dispatch = &g_a740_icd_dispatch;
            g_platform.magic = A740_CL_MAGIC_PLATFORM;
            g_platform.device = &g_device;

            g_device.dispatch = &g_a740_icd_dispatch;
            g_device.magic = A740_CL_MAGIC_DEVICE;
            g_device.platform = &g_platform;
            g_device.kmd = kmd;
            a740_kmd_get_info(kmd, &g_device.kmd_info);
            a740_mutex_init(&g_device.lock);

            /* Query system memory to report realistic global_mem_size (half of RAM, min 2 GiB) */
            uint64_t total_ram = 8ULL * 1024ULL * 1024ULL * 1024ULL;
#ifdef _WIN32
            MEMORYSTATUSEX ms;
            ms.dwLength = sizeof(ms);
            if (GlobalMemoryStatusEx(&ms) && ms.ullTotalPhys > 0) {
                total_ram = ms.ullTotalPhys;
            }
#endif
            g_device.global_mem_size = total_ram / 2ULL;
            if (g_device.global_mem_size < 2ULL * 1024ULL * 1024ULL * 1024ULL)
                g_device.global_mem_size = 2ULL * 1024ULL * 1024ULL * 1024ULL;
            g_device.max_alloc_size = g_device.global_mem_size / 2ULL;
            g_initialized = true;
        }
    }
    a740_mutex_unlock(&g_init_lock);
    return g_initialized ? &g_platform : NULL;
}

/* ---- Info Return Helper ---- */
static cl_int ret_info(const void *src, size_t src_sz, size_t dst_sz, void *dst, size_t *ret_sz) {
    if (ret_sz) *ret_sz = src_sz;
    if (dst) {
        if (dst_sz < src_sz) return CL_INVALID_VALUE;
        if (src_sz > 0) memcpy(dst, src, src_sz);
    }
    return CL_SUCCESS;
}

static cl_int ret_str(const char *s, size_t dst_sz, void *dst, size_t *ret_sz) {
    return ret_info(s, strlen(s) + 1u, dst_sz, dst, ret_sz);
}

static cl_int ret_u32(cl_uint v, size_t dst_sz, void *dst, size_t *ret_sz) {
    return ret_info(&v, sizeof(v), dst_sz, dst, ret_sz);
}

static cl_int ret_u64(cl_ulong v, size_t dst_sz, void *dst, size_t *ret_sz) {
    return ret_info(&v, sizeof(v), dst_sz, dst, ret_sz);
}

static cl_int ret_sz(size_t v, size_t dst_sz, void *dst, size_t *ret_sz) {
    return ret_info(&v, sizeof(v), dst_sz, dst, ret_sz);
}

static cl_int ret_ptr(const void *p, size_t dst_sz, void *dst, size_t *ret_sz) {
    return ret_info(&p, sizeof(p), dst_sz, dst, ret_sz);
}

/* ---- Event Helpers ---- */
static cl_event event_create(cl_context ctx, cl_command_queue q, cl_command_type type, bool is_user) {
    cl_event ev = (cl_event)calloc(1, sizeof(*ev));
    if (!ev) return NULL;
    ev->dispatch = &g_a740_icd_dispatch;
    ev->magic = A740_CL_MAGIC_EVENT;
    atomic_init(&ev->refcnt, 1);
    ev->context = ctx;
    if (ctx) atomic_fetch_add(&ctx->refcnt, 1);
    ev->queue = q;
    if (q) atomic_fetch_add(&q->refcnt, 1);
    ev->cmd_type = type;
    ev->is_user_event = is_user;
    atomic_init(&ev->status, is_user ? CL_SUBMITTED : CL_QUEUED);
    uint64_t now = a740_cl_now_ns();
    ev->t_queued = now;
    ev->t_submit = now;
    ev->t_start = now;
    ev->t_end = now;
    a740_mutex_init(&ev->lock);
    return ev;
}

static void event_complete(cl_event ev, cl_int status) {
    if (!ev) return;
    a740_mutex_lock(&ev->lock);
    ev->t_end = a740_cl_now_ns();
    atomic_store(&ev->status, status);
    a740_event_cb_t *cbs = ev->callbacks;
    ev->callbacks = NULL;
    a740_mutex_unlock(&ev->lock);

    while (cbs) {
        a740_event_cb_t *next = cbs->next;
        if (cbs->pfn) cbs->pfn(ev, status, cbs->user_data);
        free(cbs);
        cbs = next;
    }
}

static cl_int wait_event_list(cl_uint n, const cl_event *list) {
    if (n == 0 && !list) return CL_SUCCESS;
    if ((n > 0 && !list) || (n == 0 && list)) return CL_INVALID_EVENT_WAIT_LIST;
    for (cl_uint i = 0; i < n; i++) {
        cl_event ev = list[i];
        if (!ev || ev->magic != A740_CL_MAGIC_EVENT) return CL_INVALID_EVENT_WAIT_LIST;
        if (ev->queue && ev->fence) {
            a740_kmd_wait_fence(ev->queue->device->kmd, ev->fence, 30000ULL);
            ev->fence = 0;
            event_complete(ev, CL_COMPLETE);
        }
        cl_int st = atomic_load(&ev->status);
        if (st < 0) return CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST;
    }
    return CL_SUCCESS;
}

static size_t image_element_size(const cl_image_format *fmt) {
    if (!fmt) return 4u;
    size_t ch = 4u;
    switch (fmt->image_channel_order) {
        case CL_R: case CL_A: case CL_INTENSITY: case CL_LUMINANCE: ch = 1u; break;
        case CL_RG: case CL_RA: ch = 2u; break;
        case CL_RGB: ch = 3u; break;
        default: ch = 4u; break;
    }
    size_t comp = 1u;
    switch (fmt->image_channel_data_type) {
        case CL_SNORM_INT8: case CL_UNORM_INT8: case CL_SIGNED_INT8: case CL_UNSIGNED_INT8: comp = 1u; break;
        case CL_SNORM_INT16: case CL_UNORM_INT16: case CL_SIGNED_INT16: case CL_UNSIGNED_INT16: case CL_HALF_FLOAT: comp = 2u; break;
        default: comp = 4u; break;
    }
    return ch * comp;
}

static a740_kmd_bo_t *mem_root_bo(cl_mem m, size_t *out_off) {
    size_t off = 0;
    while (m->parent) {
        off += m->offset;
        m = m->parent;
    }
    if (out_off) *out_off = off;
    return &m->bo;
}

/* =========================================================================
 * Platform & Device API
 * ========================================================================= */

cl_int CL_API_CALL a740_clGetPlatformIDs(cl_uint num_entries, cl_platform_id *platforms, cl_uint *num_platforms) {
    if ((!platforms && !num_platforms) || (platforms && num_entries == 0))
        return CL_INVALID_VALUE;
    cl_platform_id p = a740_cl_get_platform();
    if (!p) {
        if (num_platforms) *num_platforms = 0;
        return CL_SUCCESS;
    }
    if (num_platforms) *num_platforms = 1;
    if (platforms) platforms[0] = p;
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clIcdGetPlatformIDsKHR(cl_uint num_entries, cl_platform_id *platforms, cl_uint *num_platforms) {
    cl_platform_id p = a740_cl_get_platform();
    if (!p) return CL_PLATFORM_NOT_FOUND_KHR;
    return a740_clGetPlatformIDs(num_entries, platforms, num_platforms);
}

static const char *kPlatformExtensions =
    "cl_khr_icd cl_khr_il_program cl_khr_global_int32_base_atomics cl_khr_global_int32_extended_atomics "
    "cl_khr_local_int32_base_atomics cl_khr_local_int32_extended_atomics cl_khr_byte_addressable_store "
    "cl_khr_fp16 cl_khr_3d_image_writes";

cl_int CL_API_CALL a740_clGetPlatformInfo(cl_platform_id platform, cl_platform_info param_name,
                                          size_t param_value_size, void *param_value, size_t *param_value_size_ret) {
    if (!platform) platform = a740_cl_get_platform();
    if (!platform || platform->magic != A740_CL_MAGIC_PLATFORM) return CL_INVALID_PLATFORM;
    switch (param_name) {
        case CL_PLATFORM_PROFILE:    return ret_str("FULL_PROFILE", param_value_size, param_value, param_value_size_ret);
        case CL_PLATFORM_VERSION:    return ret_str("OpenCL 3.0 SharkyWoA Adreno740 Native", param_value_size, param_value, param_value_size_ret);
        case CL_PLATFORM_NAME:       return ret_str("SharkyWoA Adreno 740 Native OpenCL", param_value_size, param_value, param_value_size_ret);
        case CL_PLATFORM_VENDOR:     return ret_str("Qualcomm / SharkyWoA", param_value_size, param_value, param_value_size_ret);
        case CL_PLATFORM_EXTENSIONS: return ret_str(kPlatformExtensions, param_value_size, param_value, param_value_size_ret);
        case CL_PLATFORM_ICD_SUFFIX_KHR: return ret_str("A740", param_value_size, param_value, param_value_size_ret);
        case CL_PLATFORM_NUMERIC_VERSION: return ret_u32(CL_MAKE_VERSION(3, 0, 0), param_value_size, param_value, param_value_size_ret);
        case CL_PLATFORM_HOST_TIMER_RESOLUTION: return ret_u64(1ULL, param_value_size, param_value, param_value_size_ret);
        case CL_PLATFORM_EXTENSIONS_WITH_VERSION: {
            static const cl_name_version exts[] = {
                { CL_MAKE_VERSION(1, 0, 0), "cl_khr_icd" },
                { CL_MAKE_VERSION(1, 0, 0), "cl_khr_il_program" },
                { CL_MAKE_VERSION(1, 0, 0), "cl_khr_global_int32_base_atomics" },
                { CL_MAKE_VERSION(1, 0, 0), "cl_khr_local_int32_base_atomics" },
                { CL_MAKE_VERSION(1, 0, 0), "cl_khr_byte_addressable_store" },
                { CL_MAKE_VERSION(1, 0, 0), "cl_khr_fp16" },
            };
            return ret_info(exts, sizeof(exts), param_value_size, param_value, param_value_size_ret);
        }
        default: return CL_INVALID_VALUE;
    }
}

cl_int CL_API_CALL a740_clGetDeviceIDs(cl_platform_id platform, cl_device_type device_type,
                                       cl_uint num_entries, cl_device_id *devices, cl_uint *num_devices) {
    if (!platform) platform = a740_cl_get_platform();
    if (!platform || platform->magic != A740_CL_MAGIC_PLATFORM) return CL_INVALID_PLATFORM;
    if ((devices && num_entries == 0) || (!devices && !num_devices)) return CL_INVALID_VALUE;
    cl_device_type valid_mask = CL_DEVICE_TYPE_DEFAULT | CL_DEVICE_TYPE_CPU | CL_DEVICE_TYPE_GPU |
                                CL_DEVICE_TYPE_ACCELERATOR | CL_DEVICE_TYPE_CUSTOM;
    if (device_type != CL_DEVICE_TYPE_ALL && (device_type & ~valid_mask)) return CL_INVALID_DEVICE_TYPE;
    if (!(device_type & (CL_DEVICE_TYPE_GPU | CL_DEVICE_TYPE_DEFAULT))) {
        if (num_devices) *num_devices = 0;
        return CL_DEVICE_NOT_FOUND;
    }
    if (num_devices) *num_devices = 1;
    if (devices) devices[0] = platform->device;
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clGetDeviceInfo(cl_device_id device, cl_device_info param_name,
                                        size_t param_value_size, void *param_value, size_t *param_value_size_ret) {
    if (!device || device->magic != A740_CL_MAGIC_DEVICE) return CL_INVALID_DEVICE;
    switch (param_name) {
        case CL_DEVICE_TYPE: return ret_u64(CL_DEVICE_TYPE_GPU, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_VENDOR_ID: return ret_u32(0x5143u, param_value_size, param_value, param_value_size_ret); /* Qualcomm */
        case CL_DEVICE_MAX_COMPUTE_UNITS: return ret_u32(device->kmd_info.num_compute_units ? device->kmd_info.num_compute_units : 6u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS: return ret_u32(3u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_MAX_WORK_GROUP_SIZE: return ret_sz(1024u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_MAX_WORK_ITEM_SIZES: {
            size_t sizes[3] = { 1024u, 1024u, 64u };
            return ret_info(sizes, sizeof(sizes), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_PREFERRED_VECTOR_WIDTH_CHAR:
        case CL_DEVICE_NATIVE_VECTOR_WIDTH_CHAR:   return ret_u32(4u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_PREFERRED_VECTOR_WIDTH_SHORT:
        case CL_DEVICE_NATIVE_VECTOR_WIDTH_SHORT:  return ret_u32(2u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_PREFERRED_VECTOR_WIDTH_INT:
        case CL_DEVICE_NATIVE_VECTOR_WIDTH_INT:
        case CL_DEVICE_PREFERRED_VECTOR_WIDTH_LONG:
        case CL_DEVICE_NATIVE_VECTOR_WIDTH_LONG:
        case CL_DEVICE_PREFERRED_VECTOR_WIDTH_FLOAT:
        case CL_DEVICE_NATIVE_VECTOR_WIDTH_FLOAT:
        case CL_DEVICE_PREFERRED_VECTOR_WIDTH_HALF:
        case CL_DEVICE_NATIVE_VECTOR_WIDTH_HALF:   return ret_u32(1u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_PREFERRED_VECTOR_WIDTH_DOUBLE:
        case CL_DEVICE_NATIVE_VECTOR_WIDTH_DOUBLE: return ret_u32(0u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_MAX_CLOCK_FREQUENCY: return ret_u32((cl_uint)(device->kmd_info.max_freq_hz / 1000000ULL), param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_ADDRESS_BITS: return ret_u32(64u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_MAX_MEM_ALLOC_SIZE: return ret_u64(device->max_alloc_size, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_IMAGE_SUPPORT: return ret_u32(CL_TRUE, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_MAX_READ_IMAGE_ARGS: return ret_u32(128u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_MAX_WRITE_IMAGE_ARGS:
        case CL_DEVICE_MAX_READ_WRITE_IMAGE_ARGS: return ret_u32(64u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_IMAGE2D_MAX_WIDTH:
        case CL_DEVICE_IMAGE2D_MAX_HEIGHT: return ret_sz(16384u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_IMAGE3D_MAX_WIDTH:
        case CL_DEVICE_IMAGE3D_MAX_HEIGHT:
        case CL_DEVICE_IMAGE3D_MAX_DEPTH: return ret_sz(2048u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_IMAGE_MAX_BUFFER_SIZE: return ret_sz(134217728u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_IMAGE_MAX_ARRAY_SIZE: return ret_sz(2048u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_IMAGE_PITCH_ALIGNMENT:
        case CL_DEVICE_IMAGE_BASE_ADDRESS_ALIGNMENT: return ret_u32(64u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_MAX_SAMPLERS: return ret_u32(16u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_MAX_PARAMETER_SIZE: return ret_sz(1024u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_MEM_BASE_ADDR_ALIGN: return ret_u32(4096u * 8u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_MIN_DATA_TYPE_ALIGN_SIZE: return ret_u32(128u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_SINGLE_FP_CONFIG:
        case CL_DEVICE_HALF_FP_CONFIG:
        case CL_DEVICE_DOUBLE_FP_CONFIG:
            return ret_u64(CL_FP_INF_NAN | CL_FP_ROUND_TO_NEAREST | CL_FP_FMA, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_GLOBAL_MEM_CACHE_TYPE: return ret_u32(CL_READ_WRITE_CACHE, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_GLOBAL_MEM_CACHELINE_SIZE: return ret_u32(64u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_GLOBAL_MEM_CACHE_SIZE: return ret_u64(1024ULL * 1024ULL, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_GLOBAL_MEM_SIZE: return ret_u64(device->global_mem_size, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_MAX_CONSTANT_BUFFER_SIZE: return ret_u64(65536ULL, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_MAX_CONSTANT_ARGS: return ret_u32(8u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_LOCAL_MEM_TYPE: return ret_u32(CL_LOCAL, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_LOCAL_MEM_SIZE: return ret_u64(32768ULL, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_ERROR_CORRECTION_SUPPORT: return ret_u32(CL_FALSE, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_HOST_UNIFIED_MEMORY: return ret_u32(CL_TRUE, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_PROFILING_TIMER_RESOLUTION: return ret_sz(52u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_ENDIAN_LITTLE:
        case CL_DEVICE_AVAILABLE:
        case CL_DEVICE_COMPILER_AVAILABLE:
        case CL_DEVICE_LINKER_AVAILABLE: return ret_u32(CL_TRUE, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_EXECUTION_CAPABILITIES: return ret_u64(CL_EXEC_KERNEL | CL_EXEC_NATIVE_KERNEL, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_QUEUE_ON_HOST_PROPERTIES: return ret_u64(CL_QUEUE_PROFILING_ENABLE | CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_NAME: return ret_str("Qualcomm Adreno 740 (SM8550 Native OpenCL)", param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_VENDOR: return ret_str("Qualcomm / SharkyWoA", param_value_size, param_value, param_value_size_ret);
        case CL_DRIVER_VERSION: return ret_str("1.0.0-a740-native", param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_PROFILE: return ret_str("FULL_PROFILE", param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_VERSION: return ret_str("OpenCL 3.0 Adreno740 Native", param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_OPENCL_C_VERSION: return ret_str("OpenCL C 1.2 ", param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_EXTENSIONS: return ret_str(kPlatformExtensions, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_PLATFORM: return ret_ptr(device->platform, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_BUILT_IN_KERNELS: return ret_str("", param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_PARENT_DEVICE: return ret_ptr(NULL, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_PARTITION_MAX_SUB_DEVICES: return ret_u32(0u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_PARTITION_PROPERTIES:
        case CL_DEVICE_PARTITION_TYPE: {
            cl_device_partition_property z = 0;
            return ret_info(&z, sizeof(z), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_PARTITION_AFFINITY_DOMAIN: return ret_u64(0ULL, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_REFERENCE_COUNT: return ret_u32(1u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_PREFERRED_INTEROP_USER_SYNC: return ret_u32(CL_TRUE, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_PRINTF_BUFFER_SIZE: return ret_sz(1048576u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_SVM_CAPABILITIES: return ret_u64(CL_DEVICE_SVM_COARSE_GRAIN_BUFFER, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_IL_VERSION: return ret_str("SPIR-V_1.2", param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_NUMERIC_VERSION: return ret_u32(CL_MAKE_VERSION(3, 0, 0), param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_ATOMIC_MEMORY_CAPABILITIES:
        case CL_DEVICE_ATOMIC_FENCE_CAPABILITIES:
            return ret_u64(CL_DEVICE_ATOMIC_ORDER_RELAXED | CL_DEVICE_ATOMIC_ORDER_ACQ_REL |
                           CL_DEVICE_ATOMIC_SCOPE_WORK_GROUP | CL_DEVICE_ATOMIC_SCOPE_DEVICE,
                           param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_NON_UNIFORM_WORK_GROUP_SUPPORT:
        case CL_DEVICE_WORK_GROUP_COLLECTIVE_FUNCTIONS_SUPPORT:
        case CL_DEVICE_GENERIC_ADDRESS_SPACE_SUPPORT:
        case CL_DEVICE_PIPE_SUPPORT:
            return ret_u32(CL_FALSE, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_DEVICE_ENQUEUE_CAPABILITIES:
        case CL_DEVICE_QUEUE_ON_DEVICE_PROPERTIES:
            return ret_u64(0ULL, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_PREFERRED_WORK_GROUP_SIZE_MULTIPLE:
            return ret_sz(64u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_OPENCL_C_ALL_VERSIONS: {
            static const cl_name_version vers[] = {
                { CL_MAKE_VERSION(1, 0, 0), "OpenCL C" },
                { CL_MAKE_VERSION(1, 1, 0), "OpenCL C" },
                { CL_MAKE_VERSION(1, 2, 0), "OpenCL C" },
                { CL_MAKE_VERSION(3, 0, 0), "OpenCL C" },
            };
            return ret_info(vers, sizeof(vers), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_OPENCL_C_FEATURES: {
            static const cl_name_version feats[] = {
                { CL_MAKE_VERSION(3, 0, 0), "__opencl_c_images" },
                { CL_MAKE_VERSION(3, 0, 0), "__opencl_c_3d_image_writes" },
            };
            return ret_info(feats, sizeof(feats), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_EXTENSIONS_WITH_VERSION: {
            static const cl_name_version exts[] = {
                { CL_MAKE_VERSION(1, 0, 0), "cl_khr_icd" },
                { CL_MAKE_VERSION(1, 0, 0), "cl_khr_il_program" },
                { CL_MAKE_VERSION(1, 0, 0), "cl_khr_global_int32_base_atomics" },
                { CL_MAKE_VERSION(1, 0, 0), "cl_khr_local_int32_base_atomics" },
                { CL_MAKE_VERSION(1, 0, 0), "cl_khr_byte_addressable_store" },
                { CL_MAKE_VERSION(1, 0, 0), "cl_khr_fp16" },
            };
            return ret_info(exts, sizeof(exts), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_ILS_WITH_VERSION: {
            static const cl_name_version ils[] = {
                { CL_MAKE_VERSION(1, 2, 0), "SPIR-V" },
            };
            return ret_info(ils, sizeof(ils), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_BUILT_IN_KERNELS_WITH_VERSION:
            return ret_info(NULL, 0, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_LATEST_CONFORMANCE_VERSION_PASSED:
            return ret_str("", param_value_size, param_value, param_value_size_ret);
        default:
            return CL_INVALID_VALUE;
    }
}

cl_int CL_API_CALL a740_clRetainDevice(cl_device_id device) {
    return (device && device->magic == A740_CL_MAGIC_DEVICE) ? CL_SUCCESS : CL_INVALID_DEVICE;
}

cl_int CL_API_CALL a740_clReleaseDevice(cl_device_id device) {
    return (device && device->magic == A740_CL_MAGIC_DEVICE) ? CL_SUCCESS : CL_INVALID_DEVICE;
}

cl_int CL_API_CALL a740_clCreateSubDevices(cl_device_id in_device, const cl_device_partition_property *properties,
                                           cl_uint num_devices, cl_device_id *out_devices, cl_uint *num_devices_ret) {
    (void)properties; (void)num_devices; (void)out_devices; (void)num_devices_ret;
    if (!in_device || in_device->magic != A740_CL_MAGIC_DEVICE) return CL_INVALID_DEVICE;
    return CL_DEVICE_PARTITION_FAILED;
}

/* =========================================================================
 * Context API
 * ========================================================================= */

cl_context CL_API_CALL a740_clCreateContext(const cl_context_properties *properties, cl_uint num_devices,
                                            const cl_device_id *devices,
                                            void (CL_API_CALL *pfn_notify)(const char *, const void *, size_t, void *),
                                            void *user_data, cl_int *errcode_ret) {
    if (num_devices == 0 || !devices) {
        if (errcode_ret) *errcode_ret = CL_INVALID_VALUE;
        return NULL;
    }
    if (!devices[0] || devices[0]->magic != A740_CL_MAGIC_DEVICE) {
        if (errcode_ret) *errcode_ret = CL_INVALID_DEVICE;
        return NULL;
    }
    cl_context ctx = (cl_context)calloc(1, sizeof(*ctx));
    if (!ctx) {
        if (errcode_ret) *errcode_ret = CL_OUT_OF_HOST_MEMORY;
        return NULL;
    }
    ctx->dispatch = &g_a740_icd_dispatch;
    ctx->magic = A740_CL_MAGIC_CONTEXT;
    atomic_init(&ctx->refcnt, 1);
    ctx->device = devices[0];
    ctx->pfn_notify = pfn_notify;
    ctx->user_data = user_data;
    a740_mutex_init(&ctx->lock);
    if (properties) {
        size_t n = 0;
        while (properties[n] != 0) n += 2;
        n++;
        ctx->properties = (cl_context_properties *)malloc(n * sizeof(cl_context_properties));
        if (ctx->properties) {
            memcpy(ctx->properties, properties, n * sizeof(cl_context_properties));
            ctx->num_properties = n;
        }
    }
    if (errcode_ret) *errcode_ret = CL_SUCCESS;
    return ctx;
}

cl_context CL_API_CALL a740_clCreateContextFromType(const cl_context_properties *properties, cl_device_type device_type,
                                                    void (CL_API_CALL *pfn_notify)(const char *, const void *, size_t, void *),
                                                    void *user_data, cl_int *errcode_ret) {
    cl_platform_id p = a740_cl_get_platform();
    cl_device_id dev = NULL;
    cl_int rc = a740_clGetDeviceIDs(p, device_type, 1, &dev, NULL);
    if (rc != CL_SUCCESS) {
        if (errcode_ret) *errcode_ret = rc;
        return NULL;
    }
    return a740_clCreateContext(properties, 1, &dev, pfn_notify, user_data, errcode_ret);
}

cl_int CL_API_CALL a740_clRetainContext(cl_context context) {
    if (!context || context->magic != A740_CL_MAGIC_CONTEXT) return CL_INVALID_CONTEXT;
    atomic_fetch_add(&context->refcnt, 1);
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clReleaseContext(cl_context context) {
    if (!context || context->magic != A740_CL_MAGIC_CONTEXT) return CL_INVALID_CONTEXT;
    if (atomic_fetch_sub(&context->refcnt, 1) == 1) {
        a740_dtor_cb_t *cb = context->dtors;
        while (cb) {
            a740_dtor_cb_t *next = cb->next;
            if (cb->pfn) cb->pfn(context, cb->user_data);
            free(cb);
            cb = next;
        }
        a740_mutex_destroy(&context->lock);
        free(context->properties);
        context->magic = 0;
        free(context);
    }
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clGetContextInfo(cl_context context, cl_context_info param_name,
                                         size_t param_value_size, void *param_value, size_t *param_value_size_ret) {
    if (!context || context->magic != A740_CL_MAGIC_CONTEXT) return CL_INVALID_CONTEXT;
    switch (param_name) {
        case CL_CONTEXT_REFERENCE_COUNT: return ret_u32((cl_uint)atomic_load(&context->refcnt), param_value_size, param_value, param_value_size_ret);
        case CL_CONTEXT_NUM_DEVICES:     return ret_u32(1u, param_value_size, param_value, param_value_size_ret);
        case CL_CONTEXT_DEVICES:         return ret_ptr(context->device, param_value_size, param_value, param_value_size_ret);
        case CL_CONTEXT_PROPERTIES:
            return ret_info(context->properties, context->num_properties * sizeof(cl_context_properties),
                            param_value_size, param_value, param_value_size_ret);
        default: return CL_INVALID_VALUE;
    }
}

cl_int CL_API_CALL a740_clSetContextDestructorCallback(cl_context context,
                                                       void (CL_API_CALL *pfn_notify)(cl_context, void *),
                                                       void *user_data) {
    if (!context || context->magic != A740_CL_MAGIC_CONTEXT) return CL_INVALID_CONTEXT;
    if (!pfn_notify) return CL_INVALID_VALUE;
    a740_dtor_cb_t *cb = (a740_dtor_cb_t *)malloc(sizeof(*cb));
    if (!cb) return CL_OUT_OF_HOST_MEMORY;
    cb->pfn = (void (CL_API_CALL *)(void *, void *))(void *)pfn_notify;
    cb->user_data = user_data;
    a740_mutex_lock(&context->lock);
    cb->next = context->dtors;
    context->dtors = cb;
    a740_mutex_unlock(&context->lock);
    return CL_SUCCESS;
}

/* =========================================================================
 * Command Queue API
 * ========================================================================= */

cl_command_queue CL_API_CALL a740_clCreateCommandQueue(cl_context context, cl_device_id device,
                                                       cl_command_queue_properties properties, cl_int *errcode_ret) {
    if (!context || context->magic != A740_CL_MAGIC_CONTEXT) {
        if (errcode_ret) *errcode_ret = CL_INVALID_CONTEXT;
        return NULL;
    }
    if (!device || device != context->device) {
        if (errcode_ret) *errcode_ret = CL_INVALID_DEVICE;
        return NULL;
    }
    cl_command_queue q = (cl_command_queue)calloc(1, sizeof(*q));
    if (!q) {
        if (errcode_ret) *errcode_ret = CL_OUT_OF_HOST_MEMORY;
        return NULL;
    }
    q->dispatch = &g_a740_icd_dispatch;
    q->magic = A740_CL_MAGIC_QUEUE;
    atomic_init(&q->refcnt, 1);
    q->context = context;
    atomic_fetch_add(&context->refcnt, 1);
    q->device = device;
    q->properties = properties;
    a740_mutex_init(&q->lock);
    if (errcode_ret) *errcode_ret = CL_SUCCESS;
    return q;
}

cl_command_queue CL_API_CALL a740_clCreateCommandQueueWithProperties(cl_context context, cl_device_id device,
                                                                     const cl_queue_properties *properties, cl_int *errcode_ret) {
    cl_command_queue_properties props = 0;
    if (properties) {
        for (size_t i = 0; properties[i] != 0; i += 2) {
            if (properties[i] == CL_QUEUE_PROPERTIES) props = properties[i + 1];
        }
    }
    return a740_clCreateCommandQueue(context, device, props, errcode_ret);
}

cl_int CL_API_CALL a740_clRetainCommandQueue(cl_command_queue q) {
    if (!q || q->magic != A740_CL_MAGIC_QUEUE) return CL_INVALID_COMMAND_QUEUE;
    atomic_fetch_add(&q->refcnt, 1);
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clReleaseCommandQueue(cl_command_queue q) {
    if (!q || q->magic != A740_CL_MAGIC_QUEUE) return CL_INVALID_COMMAND_QUEUE;
    if (atomic_fetch_sub(&q->refcnt, 1) == 1) {
        if (q->last_fence) a740_kmd_wait_fence(q->device->kmd, q->last_fence, 30000ULL);
        a740_mutex_destroy(&q->lock);
        a740_clReleaseContext(q->context);
        q->magic = 0;
        free(q);
    }
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clGetCommandQueueInfo(cl_command_queue q, cl_command_queue_info param_name,
                                              size_t param_value_size, void *param_value, size_t *param_value_size_ret) {
    if (!q || q->magic != A740_CL_MAGIC_QUEUE) return CL_INVALID_COMMAND_QUEUE;
    switch (param_name) {
        case CL_QUEUE_CONTEXT:         return ret_ptr(q->context, param_value_size, param_value, param_value_size_ret);
        case CL_QUEUE_DEVICE:          return ret_ptr(q->device, param_value_size, param_value, param_value_size_ret);
        case CL_QUEUE_REFERENCE_COUNT: return ret_u32((cl_uint)atomic_load(&q->refcnt), param_value_size, param_value, param_value_size_ret);
        case CL_QUEUE_PROPERTIES:      return ret_u64(q->properties, param_value_size, param_value, param_value_size_ret);
        default: return CL_INVALID_VALUE;
    }
}

cl_int CL_API_CALL a740_clFlush(cl_command_queue q) {
    if (!q || q->magic != A740_CL_MAGIC_QUEUE) return CL_INVALID_COMMAND_QUEUE;
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clFinish(cl_command_queue q) {
    if (!q || q->magic != A740_CL_MAGIC_QUEUE) return CL_INVALID_COMMAND_QUEUE;
    a740_mutex_lock(&q->lock);
    uint32_t f = q->last_fence;
    q->last_fence = 0;
    a740_mutex_unlock(&q->lock);
    if (f) a740_kmd_wait_fence(q->device->kmd, f, 30000ULL);
    return CL_SUCCESS;
}

/* =========================================================================
 * Memory Objects (Buffers, Sub-Buffers, Images, SVM)
 * ========================================================================= */

cl_mem CL_API_CALL a740_clCreateBuffer(cl_context context, cl_mem_flags flags, size_t size,
                                       void *host_ptr, cl_int *errcode_ret) {
    if (!context || context->magic != A740_CL_MAGIC_CONTEXT) {
        if (errcode_ret) *errcode_ret = CL_INVALID_CONTEXT;
        return NULL;
    }
    if (size == 0 || size > context->device->max_alloc_size) {
        if (errcode_ret) *errcode_ret = CL_INVALID_BUFFER_SIZE;
        return NULL;
    }
    bool use_hp = (flags & CL_MEM_USE_HOST_PTR) != 0;
    bool copy_hp = (flags & CL_MEM_COPY_HOST_PTR) != 0;
    if ((use_hp || copy_hp) && !host_ptr) {
        if (errcode_ret) *errcode_ret = CL_INVALID_HOST_PTR;
        return NULL;
    }
    if (!use_hp && !copy_hp && host_ptr) {
        if (errcode_ret) *errcode_ret = CL_INVALID_HOST_PTR;
        return NULL;
    }

    cl_mem m = (cl_mem)calloc(1, sizeof(*m));
    if (!m) {
        if (errcode_ret) *errcode_ret = CL_OUT_OF_HOST_MEMORY;
        return NULL;
    }
    if (a740_kmd_bo_alloc(context->device->kmd, size, A740_MSM_BO_CACHED_COHERENT, &m->bo) != 0) {
        free(m);
        if (errcode_ret) *errcode_ret = CL_MEM_OBJECT_ALLOCATION_FAILURE;
        return NULL;
    }
    m->dispatch = &g_a740_icd_dispatch;
    m->magic = A740_CL_MAGIC_MEM;
    atomic_init(&m->refcnt, 1);
    m->context = context;
    atomic_fetch_add(&context->refcnt, 1);
    m->type = CL_MEM_OBJECT_BUFFER;
    m->flags = flags;
    m->size = size;
    m->host_ptr = use_hp ? host_ptr : NULL;
    m->owns_bo = true;
    a740_mutex_init(&m->lock);

    if ((use_hp || copy_hp) && host_ptr && m->bo.cpu_ptr) {
        a740_kmd_bo_cpu_prep(context->device->kmd, &m->bo, A740_MSM_PREP_WRITE, 5000ULL);
        memcpy(m->bo.cpu_ptr, host_ptr, size);
        a740_kmd_bo_cpu_fini(context->device->kmd, &m->bo);
    }

    if (errcode_ret) *errcode_ret = CL_SUCCESS;
    return m;
}

cl_mem CL_API_CALL a740_clCreateBufferWithProperties(cl_context context, const cl_mem_properties *properties,
                                                     cl_mem_flags flags, size_t size, void *host_ptr, cl_int *errcode_ret) {
    (void)properties;
    return a740_clCreateBuffer(context, flags, size, host_ptr, errcode_ret);
}

cl_mem CL_API_CALL a740_clCreateSubBuffer(cl_mem buffer, cl_mem_flags flags, cl_buffer_create_type create_type,
                                          const void *create_info, cl_int *errcode_ret) {
    if (!buffer || buffer->magic != A740_CL_MAGIC_MEM || buffer->parent) {
        if (errcode_ret) *errcode_ret = CL_INVALID_MEM_OBJECT;
        return NULL;
    }
    if (create_type != CL_BUFFER_CREATE_TYPE_REGION || !create_info) {
        if (errcode_ret) *errcode_ret = CL_INVALID_VALUE;
        return NULL;
    }
    const cl_buffer_region *reg = (const cl_buffer_region *)create_info;
    if (reg->size == 0 || reg->origin + reg->size > buffer->size) {
        if (errcode_ret) *errcode_ret = CL_INVALID_VALUE;
        return NULL;
    }
    cl_mem sub = (cl_mem)calloc(1, sizeof(*sub));
    if (!sub) {
        if (errcode_ret) *errcode_ret = CL_OUT_OF_HOST_MEMORY;
        return NULL;
    }
    sub->dispatch = &g_a740_icd_dispatch;
    sub->magic = A740_CL_MAGIC_MEM;
    atomic_init(&sub->refcnt, 1);
    sub->context = buffer->context;
    atomic_fetch_add(&buffer->context->refcnt, 1);
    sub->type = CL_MEM_OBJECT_BUFFER;
    sub->flags = flags ? flags : buffer->flags;
    sub->size = reg->size;
    sub->parent = buffer;
    atomic_fetch_add(&buffer->refcnt, 1);
    sub->offset = reg->origin;
    sub->owns_bo = false;
    a740_mutex_init(&sub->lock);
    if (errcode_ret) *errcode_ret = CL_SUCCESS;
    return sub;
}

cl_mem CL_API_CALL a740_clCreateImage(cl_context context, cl_mem_flags flags, const cl_image_format *image_format,
                                      const cl_image_desc *image_desc, void *host_ptr, cl_int *errcode_ret) {
    if (!context || context->magic != A740_CL_MAGIC_CONTEXT) {
        if (errcode_ret) *errcode_ret = CL_INVALID_CONTEXT;
        return NULL;
    }
    if (!image_format || !image_desc || image_desc->image_width == 0) {
        if (errcode_ret) *errcode_ret = CL_INVALID_IMAGE_DESCRIPTOR;
        return NULL;
    }
    size_t esz = image_element_size(image_format);
    size_t w = image_desc->image_width;
    size_t h = image_desc->image_height ? image_desc->image_height : 1u;
    size_t d = image_desc->image_depth ? image_desc->image_depth : 1u;
    size_t row_pitch = image_desc->image_row_pitch ? image_desc->image_row_pitch : ((w * esz + 63u) & ~63u);
    size_t slice_pitch = image_desc->image_slice_pitch ? image_desc->image_slice_pitch : (row_pitch * h);
    size_t total = slice_pitch * d;

    cl_mem m = a740_clCreateBuffer(context, flags & ~(CL_MEM_COPY_HOST_PTR | CL_MEM_USE_HOST_PTR), total, NULL, errcode_ret);
    if (!m) return NULL;
    m->type = image_desc->image_type;
    m->flags = flags;
    m->img_format = *image_format;
    m->img_desc = *image_desc;
    m->img_desc.image_height = h;
    m->img_desc.image_depth = d;
    m->img_desc.image_row_pitch = row_pitch;
    m->img_desc.image_slice_pitch = slice_pitch;
    m->element_size = esz;
    if ((flags & (CL_MEM_COPY_HOST_PTR | CL_MEM_USE_HOST_PTR)) && host_ptr && m->bo.cpu_ptr) {
        size_t src_rp = image_desc->image_row_pitch ? image_desc->image_row_pitch : (w * esz);
        for (size_t z = 0; z < d; z++) {
            for (size_t y = 0; y < h; y++) {
                memcpy((uint8_t *)m->bo.cpu_ptr + z * slice_pitch + y * row_pitch,
                       (const uint8_t *)host_ptr + (z * h + y) * src_rp,
                       w * esz);
            }
        }
    }
    return m;
}

cl_mem CL_API_CALL a740_clCreateImageWithProperties(cl_context context, const cl_mem_properties *properties,
                                                    cl_mem_flags flags, const cl_image_format *image_format,
                                                    const cl_image_desc *image_desc, void *host_ptr, cl_int *errcode_ret) {
    (void)properties;
    return a740_clCreateImage(context, flags, image_format, image_desc, host_ptr, errcode_ret);
}

cl_mem CL_API_CALL a740_clCreateImage2D(cl_context context, cl_mem_flags flags, const cl_image_format *image_format,
                                        size_t w, size_t h, size_t row_pitch, void *host_ptr, cl_int *errcode_ret) {
    cl_image_desc d;
    memset(&d, 0, sizeof(d));
    d.image_type = CL_MEM_OBJECT_IMAGE2D;
    d.image_width = w; d.image_height = h; d.image_depth = 1; d.image_row_pitch = row_pitch;
    return a740_clCreateImage(context, flags, image_format, &d, host_ptr, errcode_ret);
}

cl_mem CL_API_CALL a740_clCreateImage3D(cl_context context, cl_mem_flags flags, const cl_image_format *image_format,
                                        size_t w, size_t h, size_t depth, size_t row_pitch, size_t slice_pitch,
                                        void *host_ptr, cl_int *errcode_ret) {
    cl_image_desc d;
    memset(&d, 0, sizeof(d));
    d.image_type = CL_MEM_OBJECT_IMAGE3D;
    d.image_width = w; d.image_height = h; d.image_depth = depth;
    d.image_row_pitch = row_pitch; d.image_slice_pitch = slice_pitch;
    return a740_clCreateImage(context, flags, image_format, &d, host_ptr, errcode_ret);
}

cl_int CL_API_CALL a740_clRetainMemObject(cl_mem memobj) {
    if (!memobj || memobj->magic != A740_CL_MAGIC_MEM) return CL_INVALID_MEM_OBJECT;
    atomic_fetch_add(&memobj->refcnt, 1);
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clReleaseMemObject(cl_mem memobj) {
    if (!memobj || memobj->magic != A740_CL_MAGIC_MEM) return CL_INVALID_MEM_OBJECT;
    if (atomic_fetch_sub(&memobj->refcnt, 1) == 1) {
        a740_dtor_cb_t *cb = memobj->dtors;
        while (cb) {
            a740_dtor_cb_t *next = cb->next;
            if (cb->pfn) cb->pfn(memobj, cb->user_data);
            free(cb);
            cb = next;
        }
        if (memobj->owns_bo) a740_kmd_bo_free(memobj->context->device->kmd, &memobj->bo);
        if (memobj->parent) a740_clReleaseMemObject(memobj->parent);
        a740_mutex_destroy(&memobj->lock);
        a740_clReleaseContext(memobj->context);
        memobj->magic = 0;
        free(memobj);
    }
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clGetSupportedImageFormats(cl_context context, cl_mem_flags flags, cl_mem_object_type image_type,
                                                   cl_uint num_entries, cl_image_format *image_formats, cl_uint *num_image_formats) {
    (void)flags; (void)image_type;
    if (!context || context->magic != A740_CL_MAGIC_CONTEXT) return CL_INVALID_CONTEXT;
    static const cl_image_format fmts[] = {
        { CL_RGBA, CL_UNORM_INT8 }, { CL_RGBA, CL_FLOAT }, { CL_RGBA, CL_HALF_FLOAT },
        { CL_RGBA, CL_UNSIGNED_INT32 }, { CL_RGBA, CL_SIGNED_INT32 },
        { CL_BGRA, CL_UNORM_INT8 }, { CL_R, CL_UNORM_INT8 }, { CL_R, CL_FLOAT },
        { CL_RG, CL_UNORM_INT8 }, { CL_RG, CL_FLOAT },
    };
    cl_uint cnt = (cl_uint)(sizeof(fmts) / sizeof(fmts[0]));
    if (num_image_formats) *num_image_formats = cnt;
    if (image_formats && num_entries > 0) {
        cl_uint n = num_entries < cnt ? num_entries : cnt;
        memcpy(image_formats, fmts, n * sizeof(cl_image_format));
    }
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clGetMemObjectInfo(cl_mem m, cl_mem_info param_name, size_t sz, void *val, size_t *ret) {
    if (!m || m->magic != A740_CL_MAGIC_MEM) return CL_INVALID_MEM_OBJECT;
    switch (param_name) {
        case CL_MEM_TYPE: return ret_u32(m->type, sz, val, ret);
        case CL_MEM_FLAGS: return ret_u64(m->flags, sz, val, ret);
        case CL_MEM_SIZE: return ret_sz(m->size, sz, val, ret);
        case CL_MEM_HOST_PTR: return ret_ptr(m->host_ptr, sz, val, ret);
        case CL_MEM_MAP_COUNT: return ret_u32(m->map_count, sz, val, ret);
        case CL_MEM_REFERENCE_COUNT: return ret_u32((cl_uint)atomic_load(&m->refcnt), sz, val, ret);
        case CL_MEM_CONTEXT: return ret_ptr(m->context, sz, val, ret);
        case CL_MEM_ASSOCIATED_MEMOBJECT: return ret_ptr(m->parent, sz, val, ret);
        case CL_MEM_OFFSET: return ret_sz(m->offset, sz, val, ret);
        case CL_MEM_USES_SVM_POINTER: return ret_u32(CL_FALSE, sz, val, ret);
        default: return CL_INVALID_VALUE;
    }
}

cl_int CL_API_CALL a740_clGetImageInfo(cl_mem m, cl_image_info param_name, size_t sz, void *val, size_t *ret) {
    if (!m || m->magic != A740_CL_MAGIC_MEM || m->type == CL_MEM_OBJECT_BUFFER) return CL_INVALID_MEM_OBJECT;
    switch (param_name) {
        case CL_IMAGE_FORMAT: return ret_info(&m->img_format, sizeof(m->img_format), sz, val, ret);
        case CL_IMAGE_ELEMENT_SIZE: return ret_sz(m->element_size, sz, val, ret);
        case CL_IMAGE_ROW_PITCH: return ret_sz(m->img_desc.image_row_pitch, sz, val, ret);
        case CL_IMAGE_SLICE_PITCH: return ret_sz(m->img_desc.image_slice_pitch, sz, val, ret);
        case CL_IMAGE_WIDTH: return ret_sz(m->img_desc.image_width, sz, val, ret);
        case CL_IMAGE_HEIGHT: return ret_sz(m->img_desc.image_height, sz, val, ret);
        case CL_IMAGE_DEPTH: return ret_sz(m->img_desc.image_depth, sz, val, ret);
        case CL_IMAGE_ARRAY_SIZE: return ret_sz(m->img_desc.image_array_size, sz, val, ret);
        case CL_IMAGE_NUM_MIP_LEVELS: return ret_u32(m->img_desc.num_mip_levels, sz, val, ret);
        case CL_IMAGE_NUM_SAMPLES: return ret_u32(m->img_desc.num_samples, sz, val, ret);
        default: return CL_INVALID_VALUE;
    }
}

cl_int CL_API_CALL a740_clSetMemObjectDestructorCallback(cl_mem m, void (CL_API_CALL *pfn)(cl_mem, void *), void *ud) {
    if (!m || m->magic != A740_CL_MAGIC_MEM) return CL_INVALID_MEM_OBJECT;
    if (!pfn) return CL_INVALID_VALUE;
    a740_dtor_cb_t *cb = (a740_dtor_cb_t *)malloc(sizeof(*cb));
    if (!cb) return CL_OUT_OF_HOST_MEMORY;
    cb->pfn = (void (CL_API_CALL *)(void *, void *))(void *)pfn;
    cb->user_data = ud;
    a740_mutex_lock(&m->lock);
    cb->next = m->dtors;
    m->dtors = cb;
    a740_mutex_unlock(&m->lock);
    return CL_SUCCESS;
}

void *CL_API_CALL a740_clSVMAlloc(cl_context context, cl_svm_mem_flags flags, size_t size, cl_uint alignment) {
    (void)flags; (void)alignment;
    if (!context || context->magic != A740_CL_MAGIC_CONTEXT || size == 0) return NULL;
    return calloc(1, size);
}

void CL_API_CALL a740_clSVMFree(cl_context context, void *svm_pointer) {
    (void)context;
    free(svm_pointer);
}

/* =========================================================================
 * Sampler API
 * ========================================================================= */

cl_sampler CL_API_CALL a740_clCreateSampler(cl_context context, cl_bool normalized_coords,
                                            cl_addressing_mode addressing_mode, cl_filter_mode filter_mode,
                                            cl_int *errcode_ret) {
    if (!context || context->magic != A740_CL_MAGIC_CONTEXT) {
        if (errcode_ret) *errcode_ret = CL_INVALID_CONTEXT;
        return NULL;
    }
    cl_sampler s = (cl_sampler)calloc(1, sizeof(*s));
    if (!s) {
        if (errcode_ret) *errcode_ret = CL_OUT_OF_HOST_MEMORY;
        return NULL;
    }
    s->dispatch = &g_a740_icd_dispatch;
    s->magic = A740_CL_MAGIC_SAMPLER;
    atomic_init(&s->refcnt, 1);
    s->context = context;
    atomic_fetch_add(&context->refcnt, 1);
    s->normalized_coords = normalized_coords;
    s->addressing_mode = addressing_mode;
    s->filter_mode = filter_mode;
    if (errcode_ret) *errcode_ret = CL_SUCCESS;
    return s;
}

cl_sampler CL_API_CALL a740_clCreateSamplerWithProperties(cl_context context, const cl_sampler_properties *props, cl_int *err) {
    cl_bool norm = CL_TRUE;
    cl_addressing_mode addr = CL_ADDRESS_CLAMP;
    cl_filter_mode filt = CL_FILTER_NEAREST;
    if (props) {
        for (size_t i = 0; props[i] != 0; i += 2) {
            if (props[i] == CL_SAMPLER_NORMALIZED_COORDS) norm = (cl_bool)props[i + 1];
            else if (props[i] == CL_SAMPLER_ADDRESSING_MODE) addr = (cl_addressing_mode)props[i + 1];
            else if (props[i] == CL_SAMPLER_FILTER_MODE) filt = (cl_filter_mode)props[i + 1];
        }
    }
    return a740_clCreateSampler(context, norm, addr, filt, err);
}

cl_int CL_API_CALL a740_clRetainSampler(cl_sampler s) {
    if (!s || s->magic != A740_CL_MAGIC_SAMPLER) return CL_INVALID_SAMPLER;
    atomic_fetch_add(&s->refcnt, 1);
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clReleaseSampler(cl_sampler s) {
    if (!s || s->magic != A740_CL_MAGIC_SAMPLER) return CL_INVALID_SAMPLER;
    if (atomic_fetch_sub(&s->refcnt, 1) == 1) {
        a740_clReleaseContext(s->context);
        s->magic = 0;
        free(s);
    }
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clGetSamplerInfo(cl_sampler s, cl_sampler_info param, size_t sz, void *val, size_t *ret) {
    if (!s || s->magic != A740_CL_MAGIC_SAMPLER) return CL_INVALID_SAMPLER;
    switch (param) {
        case CL_SAMPLER_REFERENCE_COUNT:   return ret_u32((cl_uint)atomic_load(&s->refcnt), sz, val, ret);
        case CL_SAMPLER_CONTEXT:           return ret_ptr(s->context, sz, val, ret);
        case CL_SAMPLER_NORMALIZED_COORDS: return ret_u32(s->normalized_coords, sz, val, ret);
        case CL_SAMPLER_ADDRESSING_MODE:   return ret_u32(s->addressing_mode, sz, val, ret);
        case CL_SAMPLER_FILTER_MODE:       return ret_u32(s->filter_mode, sz, val, ret);
        default: return CL_INVALID_VALUE;
    }
}

/* =========================================================================
 * Program & Compiler API
 * ========================================================================= */

static void program_free_kernel_bos(cl_program p) {
    if (!p->kernel_bos) return;
    for (uint32_t i = 0; i < p->num_kernel_bos; i++) {
        a740_kmd_bo_free(p->device->kmd, &p->kernel_bos[i]);
    }
    free(p->kernel_bos);
    p->kernel_bos = NULL;
    p->num_kernel_bos = 0;
}

static int program_upload_kernels(cl_program p) {
    program_free_kernel_bos(p);
    if (p->compiled.num_kernels == 0) return 0;
    p->kernel_bos = (a740_kmd_bo_t *)calloc(p->compiled.num_kernels, sizeof(a740_kmd_bo_t));
    if (!p->kernel_bos) return -1;
    p->num_kernel_bos = p->compiled.num_kernels;
    for (uint32_t i = 0; i < p->compiled.num_kernels; i++) {
        size_t bytes = (size_t)p->compiled.kernels[i].isa_word_count * sizeof(uint64_t);
        if (bytes < 128u) bytes = 128u;
        if (a740_kmd_bo_alloc(p->device->kmd, bytes, A740_MSM_BO_CACHED_COHERENT, &p->kernel_bos[i]) != 0) {
            program_free_kernel_bos(p);
            return -1;
        }
        a740_kmd_bo_cpu_prep(p->device->kmd, &p->kernel_bos[i], A740_MSM_PREP_WRITE, 5000ULL);
        memcpy(p->kernel_bos[i].cpu_ptr, p->compiled.kernels[i].isa_words,
               (size_t)p->compiled.kernels[i].isa_word_count * sizeof(uint64_t));
        a740_kmd_bo_cpu_fini(p->device->kmd, &p->kernel_bos[i]);
    }
    return 0;
}

cl_program CL_API_CALL a740_clCreateProgramWithSource(cl_context context, cl_uint count, const char **strings,
                                                      const size_t *lengths, cl_int *errcode_ret) {
    if (!context || context->magic != A740_CL_MAGIC_CONTEXT) {
        if (errcode_ret) *errcode_ret = CL_INVALID_CONTEXT;
        return NULL;
    }
    if (count == 0 || !strings) {
        if (errcode_ret) *errcode_ret = CL_INVALID_VALUE;
        return NULL;
    }
    size_t total = 0;
    for (cl_uint i = 0; i < count; i++) {
        if (!strings[i]) {
            if (errcode_ret) *errcode_ret = CL_INVALID_VALUE;
            return NULL;
        }
        total += (lengths && lengths[i] > 0) ? lengths[i] : strlen(strings[i]);
    }
    char *buf = (char *)malloc(total + 1u);
    if (!buf) {
        if (errcode_ret) *errcode_ret = CL_OUT_OF_HOST_MEMORY;
        return NULL;
    }
    size_t pos = 0;
    for (cl_uint i = 0; i < count; i++) {
        size_t l = (lengths && lengths[i] > 0) ? lengths[i] : strlen(strings[i]);
        memcpy(buf + pos, strings[i], l);
        pos += l;
    }
    buf[total] = '\0';

    cl_program p = (cl_program)calloc(1, sizeof(*p));
    if (!p) {
        free(buf);
        if (errcode_ret) *errcode_ret = CL_OUT_OF_HOST_MEMORY;
        return NULL;
    }
    p->dispatch = &g_a740_icd_dispatch;
    p->magic = A740_CL_MAGIC_PROGRAM;
    atomic_init(&p->refcnt, 1);
    p->context = context;
    atomic_fetch_add(&context->refcnt, 1);
    p->device = context->device;
    p->source = buf;
    p->source_len = total;
    p->build_status = CL_BUILD_NONE;
    p->binary_type = CL_PROGRAM_BINARY_TYPE_NONE;
    a740_mutex_init(&p->lock);
    if (errcode_ret) *errcode_ret = CL_SUCCESS;
    return p;
}

cl_program CL_API_CALL a740_clCreateProgramWithIL(cl_context context, const void *il, size_t length, cl_int *errcode_ret) {
    if (!context || context->magic != A740_CL_MAGIC_CONTEXT) {
        if (errcode_ret) *errcode_ret = CL_INVALID_CONTEXT;
        return NULL;
    }
    if (!il || length == 0) {
        if (errcode_ret) *errcode_ret = CL_INVALID_VALUE;
        return NULL;
    }
    cl_program p = (cl_program)calloc(1, sizeof(*p));
    if (!p) {
        if (errcode_ret) *errcode_ret = CL_OUT_OF_HOST_MEMORY;
        return NULL;
    }
    p->il = (uint8_t *)malloc(length);
    if (!p->il) {
        free(p);
        if (errcode_ret) *errcode_ret = CL_OUT_OF_HOST_MEMORY;
        return NULL;
    }
    memcpy(p->il, il, length);
    p->il_len = length;
    p->dispatch = &g_a740_icd_dispatch;
    p->magic = A740_CL_MAGIC_PROGRAM;
    atomic_init(&p->refcnt, 1);
    p->context = context;
    atomic_fetch_add(&context->refcnt, 1);
    p->device = context->device;
    p->build_status = CL_BUILD_NONE;
    p->binary_type = CL_PROGRAM_BINARY_TYPE_NONE;
    a740_mutex_init(&p->lock);
    if (errcode_ret) *errcode_ret = CL_SUCCESS;
    return p;
}

cl_program CL_API_CALL a740_clCreateProgramWithBinary(cl_context context, cl_uint num_devices, const cl_device_id *device_list,
                                                      const size_t *lengths, const unsigned char **binaries,
                                                      cl_int *binary_status, cl_int *errcode_ret) {
    if (!context || context->magic != A740_CL_MAGIC_CONTEXT) {
        if (errcode_ret) *errcode_ret = CL_INVALID_CONTEXT;
        return NULL;
    }
    if (num_devices == 0 || !device_list || !lengths || !binaries || !binaries[0] || lengths[0] == 0) {
        if (errcode_ret) *errcode_ret = CL_INVALID_VALUE;
        return NULL;
    }
    cl_program p = (cl_program)calloc(1, sizeof(*p));
    if (!p) {
        if (errcode_ret) *errcode_ret = CL_OUT_OF_HOST_MEMORY;
        return NULL;
    }
    if (a740_cl_deserialize_program(binaries[0], lengths[0], &p->compiled) != 0) {
        free(p);
        if (binary_status) binary_status[0] = CL_INVALID_BINARY;
        if (errcode_ret) *errcode_ret = CL_INVALID_BINARY;
        return NULL;
    }
    p->dispatch = &g_a740_icd_dispatch;
    p->magic = A740_CL_MAGIC_PROGRAM;
    atomic_init(&p->refcnt, 1);
    p->context = context;
    atomic_fetch_add(&context->refcnt, 1);
    p->device = context->device;
    p->build_status = CL_BUILD_SUCCESS;
    p->binary_type = CL_PROGRAM_BINARY_TYPE_EXECUTABLE;
    a740_mutex_init(&p->lock);
    program_upload_kernels(p);
    if (binary_status) binary_status[0] = CL_SUCCESS;
    if (errcode_ret) *errcode_ret = CL_SUCCESS;
    return p;
}

cl_int CL_API_CALL a740_clRetainProgram(cl_program p) {
    if (!p || p->magic != A740_CL_MAGIC_PROGRAM) return CL_INVALID_PROGRAM;
    atomic_fetch_add(&p->refcnt, 1);
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clReleaseProgram(cl_program p) {
    if (!p || p->magic != A740_CL_MAGIC_PROGRAM) return CL_INVALID_PROGRAM;
    if (atomic_fetch_sub(&p->refcnt, 1) == 1) {
        program_free_kernel_bos(p);
        a740_cl_compiled_program_free(&p->compiled);
        free(p->source);
        free(p->il);
        free(p->build_options);
        a740_mutex_destroy(&p->lock);
        a740_clReleaseContext(p->context);
        p->magic = 0;
        free(p);
    }
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clBuildProgram(cl_program p, cl_uint num_devices, const cl_device_id *device_list,
                                       const char *options,
                                       void (CL_API_CALL *pfn_notify)(cl_program, void *), void *user_data) {
    (void)num_devices; (void)device_list;
    if (!p || p->magic != A740_CL_MAGIC_PROGRAM) return CL_INVALID_PROGRAM;

    a740_mutex_lock(&p->lock);
    free(p->build_options);
    p->build_options = options ? strdup(options) : strdup("");

    cl_int rc = CL_SUCCESS;
    if (p->source) {
        a740_cl_compiled_program_free(&p->compiled);
        if (a740_cl_compile_source(p->source, options, &p->compiled) != 0) {
            p->build_status = CL_BUILD_ERROR;
            rc = CL_BUILD_PROGRAM_FAILURE;
        } else if (program_upload_kernels(p) != 0) {
            p->build_status = CL_BUILD_ERROR;
            rc = CL_OUT_OF_RESOURCES;
        } else {
            p->build_status = CL_BUILD_SUCCESS;
            p->binary_type = CL_PROGRAM_BINARY_TYPE_EXECUTABLE;
        }
    } else if (p->il) {
        a740_cl_compiled_program_free(&p->compiled);
        if (a740_cl_compile_spirv(p->il, p->il_len, options, &p->compiled) != 0) {
            p->build_status = CL_BUILD_ERROR;
            rc = CL_BUILD_PROGRAM_FAILURE;
        } else if (program_upload_kernels(p) != 0) {
            p->build_status = CL_BUILD_ERROR;
            rc = CL_OUT_OF_RESOURCES;
        } else {
            p->build_status = CL_BUILD_SUCCESS;
            p->binary_type = CL_PROGRAM_BINARY_TYPE_EXECUTABLE;
        }
    } else if (p->binary_type == CL_PROGRAM_BINARY_TYPE_EXECUTABLE) {
        p->build_status = CL_BUILD_SUCCESS;
    } else {
        p->build_status = CL_BUILD_ERROR;
        rc = CL_INVALID_PROGRAM;
    }
    a740_mutex_unlock(&p->lock);

    if (pfn_notify) pfn_notify(p, user_data);
    return rc;
}

cl_int CL_API_CALL a740_clCompileProgram(cl_program p, cl_uint num_devices, const cl_device_id *device_list,
                                         const char *options, cl_uint num_input_headers, const cl_program *input_headers,
                                         const char **header_include_names,
                                         void (CL_API_CALL *pfn_notify)(cl_program, void *), void *user_data) {
    (void)num_input_headers; (void)input_headers; (void)header_include_names;
    cl_int rc = a740_clBuildProgram(p, num_devices, device_list, options, pfn_notify, user_data);
    if (rc == CL_SUCCESS) p->binary_type = CL_PROGRAM_BINARY_TYPE_COMPILED_OBJECT;
    return rc == CL_BUILD_PROGRAM_FAILURE ? CL_COMPILE_PROGRAM_FAILURE : rc;
}

cl_program CL_API_CALL a740_clLinkProgram(cl_context context, cl_uint num_devices, const cl_device_id *device_list,
                                          const char *options, cl_uint num_input_programs, const cl_program *input_programs,
                                          void (CL_API_CALL *pfn_notify)(cl_program, void *), void *user_data, cl_int *errcode_ret) {
    (void)num_devices; (void)device_list; (void)options;
    if (!context || context->magic != A740_CL_MAGIC_CONTEXT) {
        if (errcode_ret) *errcode_ret = CL_INVALID_CONTEXT;
        return NULL;
    }
    if (num_input_programs == 0 || !input_programs || !input_programs[0]) {
        if (errcode_ret) *errcode_ret = CL_INVALID_VALUE;
        return NULL;
    }
    uint8_t *bin = NULL;
    size_t bin_sz = 0;
    if (a740_cl_serialize_program(&input_programs[0]->compiled, &bin, &bin_sz) != 0) {
        if (errcode_ret) *errcode_ret = CL_LINK_PROGRAM_FAILURE;
        return NULL;
    }
    const unsigned char *bins[1] = { bin };
    cl_program out = a740_clCreateProgramWithBinary(context, 1, &context->device, &bin_sz, bins, NULL, errcode_ret);
    free(bin);
    if (out && pfn_notify) pfn_notify(out, user_data);
    return out;
}

cl_int CL_API_CALL a740_clGetProgramInfo(cl_program p, cl_program_info param, size_t sz, void *val, size_t *ret) {
    if (!p || p->magic != A740_CL_MAGIC_PROGRAM) return CL_INVALID_PROGRAM;
    switch (param) {
        case CL_PROGRAM_REFERENCE_COUNT: return ret_u32((cl_uint)atomic_load(&p->refcnt), sz, val, ret);
        case CL_PROGRAM_CONTEXT:         return ret_ptr(p->context, sz, val, ret);
        case CL_PROGRAM_NUM_DEVICES:     return ret_u32(1u, sz, val, ret);
        case CL_PROGRAM_DEVICES:         return ret_ptr(p->device, sz, val, ret);
        case CL_PROGRAM_SOURCE:          return ret_str(p->source ? p->source : "", sz, val, ret);
        case CL_PROGRAM_IL:              return ret_info(p->il, p->il_len, sz, val, ret);
        case CL_PROGRAM_NUM_KERNELS:     return ret_sz(p->compiled.num_kernels, sz, val, ret);
        case CL_PROGRAM_KERNEL_NAMES: {
            char names[4096];
            names[0] = '\0';
            size_t pos = 0;
            for (uint32_t i = 0; i < p->compiled.num_kernels; i++) {
                int n = snprintf(names + pos, sizeof(names) - pos, "%s%s", i ? ";" : "", p->compiled.kernels[i].name);
                if (n > 0 && pos + (size_t)n < sizeof(names)) pos += (size_t)n;
            }
            return ret_str(names, sz, val, ret);
        }
        case CL_PROGRAM_BINARY_SIZES: {
            uint8_t *bin = NULL; size_t bsz = 0;
            if (p->build_status == CL_BUILD_SUCCESS && a740_cl_serialize_program(&p->compiled, &bin, &bsz) == 0) {
                free(bin);
            }
            return ret_sz(bsz, sz, val, ret);
        }
        case CL_PROGRAM_BINARIES: {
            if (ret) *ret = sizeof(unsigned char *);
            if (val && sz >= sizeof(unsigned char *)) {
                unsigned char **ptrs = (unsigned char **)val;
                if (ptrs[0]) {
                    uint8_t *bin = NULL; size_t bsz = 0;
                    if (a740_cl_serialize_program(&p->compiled, &bin, &bsz) == 0) {
                        memcpy(ptrs[0], bin, bsz);
                        free(bin);
                    }
                }
            }
            return CL_SUCCESS;
        }
        default: return CL_INVALID_VALUE;
    }
}

cl_int CL_API_CALL a740_clGetProgramBuildInfo(cl_program p, cl_device_id dev, cl_program_build_info param,
                                              size_t sz, void *val, size_t *ret) {
    if (!p || p->magic != A740_CL_MAGIC_PROGRAM) return CL_INVALID_PROGRAM;
    if (!dev || dev != p->device) return CL_INVALID_DEVICE;
    switch (param) {
        case CL_PROGRAM_BUILD_STATUS:  return ret_info(&p->build_status, sizeof(p->build_status), sz, val, ret);
        case CL_PROGRAM_BUILD_OPTIONS: return ret_str(p->build_options ? p->build_options : "", sz, val, ret);
        case CL_PROGRAM_BUILD_LOG:     return ret_str(p->compiled.build_log ? p->compiled.build_log : "", sz, val, ret);
        case CL_PROGRAM_BINARY_TYPE:   return ret_u32(p->binary_type, sz, val, ret);
        default: return CL_INVALID_VALUE;
    }
}

/* =========================================================================
 * Kernel API
 * ========================================================================= */

cl_kernel CL_API_CALL a740_clCreateKernel(cl_program p, const char *kernel_name, cl_int *errcode_ret) {
    if (!p || p->magic != A740_CL_MAGIC_PROGRAM) {
        if (errcode_ret) *errcode_ret = CL_INVALID_PROGRAM;
        return NULL;
    }
    if (p->build_status != CL_BUILD_SUCCESS) {
        if (errcode_ret) *errcode_ret = CL_INVALID_PROGRAM_EXECUTABLE;
        return NULL;
    }
    if (!kernel_name) {
        if (errcode_ret) *errcode_ret = CL_INVALID_VALUE;
        return NULL;
    }
    uint32_t found = UINT32_MAX;
    for (uint32_t i = 0; i < p->compiled.num_kernels; i++) {
        if (strcmp(p->compiled.kernels[i].name, kernel_name) == 0) {
            found = i;
            break;
        }
    }
    if (found == UINT32_MAX) {
        if (errcode_ret) *errcode_ret = CL_INVALID_KERNEL_NAME;
        return NULL;
    }
    cl_kernel k = (cl_kernel)calloc(1, sizeof(*k));
    if (!k) {
        if (errcode_ret) *errcode_ret = CL_OUT_OF_HOST_MEMORY;
        return NULL;
    }
    k->dispatch = &g_a740_icd_dispatch;
    k->magic = A740_CL_MAGIC_KERNEL;
    atomic_init(&k->refcnt, 1);
    k->program = p;
    atomic_fetch_add(&p->refcnt, 1);
    k->kernel_index = found;
    a740_mutex_init(&k->lock);
    if (errcode_ret) *errcode_ret = CL_SUCCESS;
    return k;
}

cl_int CL_API_CALL a740_clCreateKernelsInProgram(cl_program p, cl_uint num_kernels, cl_kernel *kernels, cl_uint *num_kernels_ret) {
    if (!p || p->magic != A740_CL_MAGIC_PROGRAM) return CL_INVALID_PROGRAM;
    if (p->build_status != CL_BUILD_SUCCESS) return CL_INVALID_PROGRAM_EXECUTABLE;
    if (num_kernels_ret) *num_kernels_ret = p->compiled.num_kernels;
    if (kernels) {
        if (num_kernels < p->compiled.num_kernels) return CL_INVALID_VALUE;
        for (uint32_t i = 0; i < p->compiled.num_kernels; i++) {
            cl_int err = CL_SUCCESS;
            kernels[i] = a740_clCreateKernel(p, p->compiled.kernels[i].name, &err);
            if (!kernels[i]) return err;
        }
    }
    return CL_SUCCESS;
}

cl_kernel CL_API_CALL a740_clCloneKernel(cl_kernel src, cl_int *err) {
    if (!src || src->magic != A740_CL_MAGIC_KERNEL) {
        if (err) *err = CL_INVALID_KERNEL;
        return NULL;
    }
    const char *name = src->program->compiled.kernels[src->kernel_index].name;
    cl_kernel dst = a740_clCreateKernel(src->program, name, err);
    if (!dst) return NULL;
    a740_mutex_lock(&src->lock);
    memcpy(dst->arg_vals, src->arg_vals, sizeof(dst->arg_vals));
    a740_mutex_unlock(&src->lock);
    return dst;
}

cl_int CL_API_CALL a740_clRetainKernel(cl_kernel k) {
    if (!k || k->magic != A740_CL_MAGIC_KERNEL) return CL_INVALID_KERNEL;
    atomic_fetch_add(&k->refcnt, 1);
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clReleaseKernel(cl_kernel k) {
    if (!k || k->magic != A740_CL_MAGIC_KERNEL) return CL_INVALID_KERNEL;
    if (atomic_fetch_sub(&k->refcnt, 1) == 1) {
        a740_mutex_destroy(&k->lock);
        a740_clReleaseProgram(k->program);
        k->magic = 0;
        free(k);
    }
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clSetKernelArg(cl_kernel k, cl_uint arg_index, size_t arg_size, const void *arg_value) {
    if (!k || k->magic != A740_CL_MAGIC_KERNEL) return CL_INVALID_KERNEL;
    const a740_cl_compiled_kernel_t *ck = &k->program->compiled.kernels[k->kernel_index];
    if (arg_index >= ck->num_args) return CL_INVALID_ARG_INDEX;

    const a740_cl_arg_meta_t *am = &ck->args[arg_index];
    a740_mutex_lock(&k->lock);
    a740_kernel_arg_val_t *av = &k->arg_vals[arg_index];
    memset(av, 0, sizeof(*av));

    if (am->kind == A740_ARG_LOCAL_PTR) {
        if (arg_value != NULL || arg_size == 0) {
            a740_mutex_unlock(&k->lock);
            return CL_INVALID_ARG_VALUE;
        }
        av->local_size = arg_size;
        av->is_set = true;
    } else if (am->kind == A740_ARG_GLOBAL_PTR || am->kind == A740_ARG_CONSTANT_PTR || am->kind == A740_ARG_IMAGE) {
        if (arg_size != sizeof(cl_mem)) {
            a740_mutex_unlock(&k->lock);
            return CL_INVALID_ARG_SIZE;
        }
        cl_mem mem = arg_value ? *(const cl_mem *)arg_value : NULL;
        if (mem && mem->magic != A740_CL_MAGIC_MEM) {
            a740_mutex_unlock(&k->lock);
            return CL_INVALID_MEM_OBJECT;
        }
        av->mem_obj = mem;
        av->is_set = true;
    } else if (am->kind == A740_ARG_SAMPLER) {
        if (arg_size != sizeof(cl_sampler) || !arg_value) {
            a740_mutex_unlock(&k->lock);
            return CL_INVALID_ARG_SIZE;
        }
        av->sampler = *(const cl_sampler *)arg_value;
        av->is_set = true;
    } else {
        if (!arg_value || arg_size == 0 || arg_size > sizeof(av->scalar_bytes)) {
            a740_mutex_unlock(&k->lock);
            return CL_INVALID_ARG_SIZE;
        }
        memcpy(av->scalar_bytes, arg_value, arg_size);
        av->scalar_size = arg_size;
        av->is_set = true;
    }
    a740_mutex_unlock(&k->lock);
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clSetKernelArgSVMPointer(cl_kernel k, cl_uint arg_index, const void *arg_value) {
    if (!k || k->magic != A740_CL_MAGIC_KERNEL) return CL_INVALID_KERNEL;
    const a740_cl_compiled_kernel_t *ck = &k->program->compiled.kernels[k->kernel_index];
    if (arg_index >= ck->num_args) return CL_INVALID_ARG_INDEX;
    a740_mutex_lock(&k->lock);
    a740_kernel_arg_val_t *av = &k->arg_vals[arg_index];
    memset(av, 0, sizeof(*av));
    av->svm_ptr = (uint64_t)(uintptr_t)arg_value;
    av->is_set = true;
    a740_mutex_unlock(&k->lock);
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clGetKernelInfo(cl_kernel k, cl_kernel_info param, size_t sz, void *val, size_t *ret) {
    if (!k || k->magic != A740_CL_MAGIC_KERNEL) return CL_INVALID_KERNEL;
    const a740_cl_compiled_kernel_t *ck = &k->program->compiled.kernels[k->kernel_index];
    switch (param) {
        case CL_KERNEL_FUNCTION_NAME:   return ret_str(ck->name, sz, val, ret);
        case CL_KERNEL_NUM_ARGS:        return ret_u32(ck->num_args, sz, val, ret);
        case CL_KERNEL_REFERENCE_COUNT: return ret_u32((cl_uint)atomic_load(&k->refcnt), sz, val, ret);
        case CL_KERNEL_CONTEXT:         return ret_ptr(k->program->context, sz, val, ret);
        case CL_KERNEL_PROGRAM:         return ret_ptr(k->program, sz, val, ret);
        case CL_KERNEL_ATTRIBUTES:      return ret_str("", sz, val, ret);
        default: return CL_INVALID_VALUE;
    }
}

cl_int CL_API_CALL a740_clGetKernelArgInfo(cl_kernel k, cl_uint idx, cl_kernel_arg_info param, size_t sz, void *val, size_t *ret) {
    if (!k || k->magic != A740_CL_MAGIC_KERNEL) return CL_INVALID_KERNEL;
    const a740_cl_compiled_kernel_t *ck = &k->program->compiled.kernels[k->kernel_index];
    if (idx >= ck->num_args) return CL_INVALID_ARG_INDEX;
    const a740_cl_arg_meta_t *am = &ck->args[idx];
    switch (param) {
        case CL_KERNEL_ARG_ADDRESS_QUALIFIER: return ret_u32(am->addr_qual, sz, val, ret);
        case CL_KERNEL_ARG_ACCESS_QUALIFIER:  return ret_u32(am->access_qual, sz, val, ret);
        case CL_KERNEL_ARG_TYPE_NAME:         return ret_str(am->type_name, sz, val, ret);
        case CL_KERNEL_ARG_TYPE_QUALIFIER:    return ret_u64(am->type_qual, sz, val, ret);
        case CL_KERNEL_ARG_NAME:              return ret_str(am->name, sz, val, ret);
        default: return CL_INVALID_VALUE;
    }
}

cl_int CL_API_CALL a740_clGetKernelWorkGroupInfo(cl_kernel k, cl_device_id dev, cl_kernel_work_group_info param,
                                                 size_t sz, void *val, size_t *ret) {
    (void)dev;
    if (!k || k->magic != A740_CL_MAGIC_KERNEL) return CL_INVALID_KERNEL;
    const a740_cl_compiled_kernel_t *ck = &k->program->compiled.kernels[k->kernel_index];
    switch (param) {
        case CL_KERNEL_WORK_GROUP_SIZE: return ret_sz(1024u, sz, val, ret);
        case CL_KERNEL_COMPILE_WORK_GROUP_SIZE: {
            size_t r[3] = { ck->reqd_wg_size[0], ck->reqd_wg_size[1], ck->reqd_wg_size[2] };
            return ret_info(r, sizeof(r), sz, val, ret);
        }
        case CL_KERNEL_LOCAL_MEM_SIZE: return ret_u64(ck->static_local_bytes, sz, val, ret);
        case CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE: return ret_sz(64u, sz, val, ret);
        case CL_KERNEL_PRIVATE_MEM_SIZE: return ret_u64(0ULL, sz, val, ret);
        default: return CL_INVALID_VALUE;
    }
}

/* =========================================================================
 * Enqueue Operations (Buffer/Image Transfers, Map/Unmap, NDRangeKernel!)
 * ========================================================================= */

cl_int CL_API_CALL a740_clEnqueueReadBuffer(cl_command_queue q, cl_mem buffer, cl_bool blocking_read,
                                            size_t offset, size_t size, void *ptr,
                                            cl_uint n_wait, const cl_event *wait_list, cl_event *event) {
    (void)blocking_read;
    if (!q || q->magic != A740_CL_MAGIC_QUEUE) return CL_INVALID_COMMAND_QUEUE;
    if (!buffer || buffer->magic != A740_CL_MAGIC_MEM) return CL_INVALID_MEM_OBJECT;
    if (!ptr || offset + size > buffer->size) return CL_INVALID_VALUE;
    cl_int wrc = wait_event_list(n_wait, wait_list);
    if (wrc != CL_SUCCESS) return wrc;
    a740_clFinish(q);

    cl_event ev = event ? event_create(q->context, q, CL_COMMAND_READ_BUFFER, false) : NULL;
    size_t root_off = 0;
    a740_kmd_bo_t *bo = mem_root_bo(buffer, &root_off);
    a740_kmd_bo_cpu_prep(q->device->kmd, bo, A740_MSM_PREP_READ, 30000ULL);
    memcpy(ptr, (const uint8_t *)bo->cpu_ptr + root_off + offset, size);
    a740_kmd_bo_cpu_fini(q->device->kmd, bo);

    if (ev) { event_complete(ev, CL_COMPLETE); *event = ev; }
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clEnqueueWriteBuffer(cl_command_queue q, cl_mem buffer, cl_bool blocking_write,
                                             size_t offset, size_t size, const void *ptr,
                                             cl_uint n_wait, const cl_event *wait_list, cl_event *event) {
    (void)blocking_write;
    if (!q || q->magic != A740_CL_MAGIC_QUEUE) return CL_INVALID_COMMAND_QUEUE;
    if (!buffer || buffer->magic != A740_CL_MAGIC_MEM) return CL_INVALID_MEM_OBJECT;
    if (!ptr || offset + size > buffer->size) return CL_INVALID_VALUE;
    cl_int wrc = wait_event_list(n_wait, wait_list);
    if (wrc != CL_SUCCESS) return wrc;
    a740_clFinish(q);

    cl_event ev = event ? event_create(q->context, q, CL_COMMAND_WRITE_BUFFER, false) : NULL;
    size_t root_off = 0;
    a740_kmd_bo_t *bo = mem_root_bo(buffer, &root_off);
    a740_kmd_bo_cpu_prep(q->device->kmd, bo, A740_MSM_PREP_WRITE, 30000ULL);
    memcpy((uint8_t *)bo->cpu_ptr + root_off + offset, ptr, size);
    a740_kmd_bo_cpu_fini(q->device->kmd, bo);

    if (ev) { event_complete(ev, CL_COMPLETE); *event = ev; }
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clEnqueueCopyBuffer(cl_command_queue q, cl_mem src_buffer, cl_mem dst_buffer,
                                            size_t src_offset, size_t dst_offset, size_t size,
                                            cl_uint n_wait, const cl_event *wait_list, cl_event *event) {
    if (!q || q->magic != A740_CL_MAGIC_QUEUE) return CL_INVALID_COMMAND_QUEUE;
    if (!src_buffer || src_buffer->magic != A740_CL_MAGIC_MEM || !dst_buffer || dst_buffer->magic != A740_CL_MAGIC_MEM)
        return CL_INVALID_MEM_OBJECT;
    if (src_offset + size > src_buffer->size || dst_offset + size > dst_buffer->size) return CL_INVALID_VALUE;
    cl_int wrc = wait_event_list(n_wait, wait_list);
    if (wrc != CL_SUCCESS) return wrc;
    a740_clFinish(q);

    cl_event ev = event ? event_create(q->context, q, CL_COMMAND_COPY_BUFFER, false) : NULL;
    size_t soff = 0, doff = 0;
    a740_kmd_bo_t *sbo = mem_root_bo(src_buffer, &soff);
    a740_kmd_bo_t *dbo = mem_root_bo(dst_buffer, &doff);
    a740_kmd_bo_cpu_prep(q->device->kmd, sbo, A740_MSM_PREP_READ, 30000ULL);
    a740_kmd_bo_cpu_prep(q->device->kmd, dbo, A740_MSM_PREP_WRITE, 30000ULL);
    memmove((uint8_t *)dbo->cpu_ptr + doff + dst_offset,
            (const uint8_t *)sbo->cpu_ptr + soff + src_offset, size);
    a740_kmd_bo_cpu_fini(q->device->kmd, dbo);
    a740_kmd_bo_cpu_fini(q->device->kmd, sbo);

    if (ev) { event_complete(ev, CL_COMPLETE); *event = ev; }
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clEnqueueFillBuffer(cl_command_queue q, cl_mem buffer, const void *pattern,
                                            size_t pattern_size, size_t offset, size_t size,
                                            cl_uint n_wait, const cl_event *wait_list, cl_event *event) {
    if (!q || q->magic != A740_CL_MAGIC_QUEUE) return CL_INVALID_COMMAND_QUEUE;
    if (!buffer || buffer->magic != A740_CL_MAGIC_MEM) return CL_INVALID_MEM_OBJECT;
    if (!pattern || pattern_size == 0 || (size % pattern_size) != 0 || offset + size > buffer->size)
        return CL_INVALID_VALUE;
    cl_int wrc = wait_event_list(n_wait, wait_list);
    if (wrc != CL_SUCCESS) return wrc;
    a740_clFinish(q);

    cl_event ev = event ? event_create(q->context, q, CL_COMMAND_FILL_BUFFER, false) : NULL;
    size_t roff = 0;
    a740_kmd_bo_t *bo = mem_root_bo(buffer, &roff);
    a740_kmd_bo_cpu_prep(q->device->kmd, bo, A740_MSM_PREP_WRITE, 30000ULL);
    uint8_t *dst = (uint8_t *)bo->cpu_ptr + roff + offset;
    for (size_t i = 0; i < size; i += pattern_size) {
        memcpy(dst + i, pattern, pattern_size);
    }
    a740_kmd_bo_cpu_fini(q->device->kmd, bo);

    if (ev) { event_complete(ev, CL_COMPLETE); *event = ev; }
    return CL_SUCCESS;
}

void *CL_API_CALL a740_clEnqueueMapBuffer(cl_command_queue q, cl_mem buffer, cl_bool blocking_map,
                                          cl_map_flags map_flags, size_t offset, size_t size,
                                          cl_uint n_wait, const cl_event *wait_list, cl_event *event, cl_int *errcode_ret) {
    (void)blocking_map;
    if (!q || q->magic != A740_CL_MAGIC_QUEUE) { if (errcode_ret) *errcode_ret = CL_INVALID_COMMAND_QUEUE; return NULL; }
    if (!buffer || buffer->magic != A740_CL_MAGIC_MEM) { if (errcode_ret) *errcode_ret = CL_INVALID_MEM_OBJECT; return NULL; }
    if (offset + size > buffer->size) { if (errcode_ret) *errcode_ret = CL_INVALID_VALUE; return NULL; }
    cl_int wrc = wait_event_list(n_wait, wait_list);
    if (wrc != CL_SUCCESS) { if (errcode_ret) *errcode_ret = wrc; return NULL; }
    a740_clFinish(q);

    cl_event ev = event ? event_create(q->context, q, CL_COMMAND_MAP_BUFFER, false) : NULL;
    size_t roff = 0;
    a740_kmd_bo_t *bo = mem_root_bo(buffer, &roff);
    uint32_t op = ((map_flags & CL_MAP_READ) ? A740_MSM_PREP_READ : 0u) |
                  ((map_flags & (CL_MAP_WRITE | CL_MAP_WRITE_INVALIDATE_REGION)) ? A740_MSM_PREP_WRITE : 0u);
    a740_kmd_bo_cpu_prep(q->device->kmd, bo, op ? op : A740_MSM_PREP_READ, 30000ULL);
    buffer->map_count++;
    void *mapped = (uint8_t *)bo->cpu_ptr + roff + offset;
    if (ev) { event_complete(ev, CL_COMPLETE); *event = ev; }
    if (errcode_ret) *errcode_ret = CL_SUCCESS;
    return mapped;
}

cl_int CL_API_CALL a740_clEnqueueUnmapMemObject(cl_command_queue q, cl_mem memobj, void *mapped_ptr,
                                                cl_uint n_wait, const cl_event *wait_list, cl_event *event) {
    (void)mapped_ptr;
    if (!q || q->magic != A740_CL_MAGIC_QUEUE) return CL_INVALID_COMMAND_QUEUE;
    if (!memobj || memobj->magic != A740_CL_MAGIC_MEM) return CL_INVALID_MEM_OBJECT;
    cl_int wrc = wait_event_list(n_wait, wait_list);
    if (wrc != CL_SUCCESS) return wrc;

    cl_event ev = event ? event_create(q->context, q, CL_COMMAND_UNMAP_MEM_OBJECT, false) : NULL;
    size_t roff = 0;
    a740_kmd_bo_t *bo = mem_root_bo(memobj, &roff);
    if (memobj->map_count > 0) memobj->map_count--;
    a740_kmd_bo_cpu_fini(q->device->kmd, bo);
    if (ev) { event_complete(ev, CL_COMPLETE); *event = ev; }
    return CL_SUCCESS;
}

static uint32_t cl_image_fmt_to_a740_fmt6(const cl_image_format *fmt) {
    if (!fmt) return A740_FMT6_8_8_8_8_UNORM;
    cl_channel_order ord = fmt->image_channel_order;
    cl_channel_type dt = fmt->image_channel_data_type;
    if (ord == CL_R || ord == CL_A || ord == CL_INTENSITY || ord == CL_LUMINANCE) {
        if (dt == CL_FLOAT) return A740_FMT6_32_FLOAT;
        if (dt == CL_UNSIGNED_INT32) return A740_FMT6_32_UINT;
        if (dt == CL_SIGNED_INT32) return A740_FMT6_32_SINT;
        if (dt == CL_HALF_FLOAT) return A740_FMT6_16_FLOAT;
        return A740_FMT6_8_UNORM;
    }
    if (ord == CL_RG) {
        if (dt == CL_FLOAT) return A740_FMT6_32_32_FLOAT;
        if (dt == CL_HALF_FLOAT) return A740_FMT6_16_16_FLOAT;
        return A740_FMT6_8_8_UNORM;
    }
    /* CL_RGBA / CL_BGRA / CL_ARGB */
    if (dt == CL_FLOAT) return A740_FMT6_32_32_32_32_FLOAT;
    if (dt == CL_UNSIGNED_INT32) return A740_FMT6_32_32_32_32_UINT;
    if (dt == CL_SIGNED_INT32) return A740_FMT6_32_32_32_32_SINT;
    if (dt == CL_HALF_FLOAT) return A740_FMT6_16_16_16_16_FLOAT;
    if (dt == CL_UNSIGNED_INT8) return A740_FMT6_8_8_8_8_UINT;
    if (dt == CL_SIGNED_INT8) return A740_FMT6_8_8_8_8_SINT;
    return A740_FMT6_8_8_8_8_UNORM;
}

/* Native Adreno 740 PM4 Compute Dispatch (Zero Vulkan!) */
cl_int CL_API_CALL a740_clEnqueueNDRangeKernel(cl_command_queue q, cl_kernel k, cl_uint work_dim,
                                               const size_t *global_work_offset,
                                               const size_t *global_work_size,
                                               const size_t *local_work_size,
                                               cl_uint n_wait, const cl_event *wait_list, cl_event *event) {
    if (!q || q->magic != A740_CL_MAGIC_QUEUE) return CL_INVALID_COMMAND_QUEUE;
    if (!k || k->magic != A740_CL_MAGIC_KERNEL) return CL_INVALID_KERNEL;
    if (work_dim < 1u || work_dim > 3u || !global_work_size) return CL_INVALID_WORK_DIMENSION;
    cl_int wrc = wait_event_list(n_wait, wait_list);
    if (wrc != CL_SUCCESS) return wrc;

    const a740_cl_compiled_kernel_t *ck = &k->program->compiled.kernels[k->kernel_index];
    if (k->kernel_index >= k->program->num_kernel_bos) return CL_INVALID_PROGRAM_EXECUTABLE;

    uint32_t gsz[3] = { 1u, 1u, 1u };
    uint32_t lsz[3] = { 1u, 1u, 1u };
    uint32_t goff[3] = { 0u, 0u, 0u };
    for (cl_uint d = 0; d < work_dim; d++) {
        if (global_work_size[d] == 0) return CL_INVALID_GLOBAL_WORK_SIZE;
        gsz[d] = (uint32_t)global_work_size[d];
        if (global_work_offset) goff[d] = (uint32_t)global_work_offset[d];
        if (local_work_size) {
            if (local_work_size[d] == 0 || (gsz[d] % (uint32_t)local_work_size[d]) != 0)
                return CL_INVALID_WORK_GROUP_SIZE;
            lsz[d] = (uint32_t)local_work_size[d];
        } else if (ck->reqd_wg_size[d] > 0) {
            lsz[d] = ck->reqd_wg_size[d];
        } else {
            uint32_t lim = (d == 0) ? 64u : 1u;
            uint32_t best = 1u;
            for (uint32_t t = lim; t >= 1u; t--) {
                if ((gsz[d] % t) == 0) { best = t; break; }
            }
            lsz[d] = best;
        }
    }
    if ((uint64_t)lsz[0] * lsz[1] * lsz[2] > 1024ULL) return CL_INVALID_WORK_GROUP_SIZE;

    uint32_t ngroups[3] = { gsz[0] / lsz[0], gsz[1] / lsz[1], gsz[2] / lsz[2] };

    uint32_t const_dwords[256];
    memset(const_dwords, 0, sizeof(const_dwords));
    const_dwords[A740_C_LOCAL_SIZE_X]  = lsz[0];
    const_dwords[A740_C_LOCAL_SIZE_Y]  = lsz[1];
    const_dwords[A740_C_LOCAL_SIZE_Z]  = lsz[2];
    const_dwords[A740_C_WORK_DIM]      = work_dim;
    const_dwords[A740_C_GLOBAL_OFF_X]  = goff[0];
    const_dwords[A740_C_GLOBAL_OFF_Y]  = goff[1];
    const_dwords[A740_C_GLOBAL_OFF_Z]  = goff[2];
    const_dwords[A740_C_GLOBAL_SIZE_X] = gsz[0];
    const_dwords[A740_C_GLOBAL_SIZE_Y] = gsz[1];
    const_dwords[A740_C_GLOBAL_SIZE_Z] = gsz[2];
    const_dwords[A740_C_NUM_GROUPS_X]  = ngroups[0];
    const_dwords[A740_C_NUM_GROUPS_Y]  = ngroups[1];
    const_dwords[A740_C_NUM_GROUPS_Z]  = ngroups[2];

    a740_kmd_bo_ref_t bo_refs[A740_CL_MAX_ARGS + 4u];
    uint32_t nr_refs = 0;

    const a740_kmd_bo_t *shader_bo = &k->program->kernel_bos[k->kernel_index];
    bo_refs[nr_refs].handle = shader_bo->handle;
    bo_refs[nr_refs].gpu_va = shader_bo->gpu_va;
    bo_refs[nr_refs].flags = A740_MSM_SUBMIT_BO_READ;
    nr_refs++;

    /* Optional hardware Texture / Sampler / UAV descriptor BO for OpenCL images */
    bool has_descs = (ck->num_tex > 0 || ck->num_samp > 0 || ck->num_uav > 0);
    a740_kmd_bo_t desc_bo;
    memset(&desc_bo, 0, sizeof(desc_bo));
    if (has_descs) {
        if (a740_kmd_bo_alloc(q->device->kmd, 4096u, A740_MSM_BO_CACHED_COHERENT, &desc_bo) != 0)
            return CL_OUT_OF_RESOURCES;
        a740_kmd_bo_cpu_prep(q->device->kmd, &desc_bo, A740_MSM_PREP_WRITE, 5000ULL);
        memset(desc_bo.cpu_ptr, 0, 4096u);
        bo_refs[nr_refs].handle = desc_bo.handle;
        bo_refs[nr_refs].gpu_va = desc_bo.gpu_va;
        bo_refs[nr_refs].flags = A740_MSM_SUBMIT_BO_READ;
        nr_refs++;
    }

    uint32_t max_const_scalar = A740_C_ARG_BASE_SCALAR;
    uint32_t total_local_bytes = ck->static_local_bytes;

    a740_mutex_lock(&k->lock);
    for (uint32_t i = 0; i < ck->num_args; i++) {
        const a740_cl_arg_meta_t *am = &ck->args[i];
        const a740_kernel_arg_val_t *av = &k->arg_vals[i];
        if (!av->is_set) {
            a740_mutex_unlock(&k->lock);
            if (has_descs) { a740_kmd_bo_cpu_fini(q->device->kmd, &desc_bo); a740_kmd_bo_free(q->device->kmd, &desc_bo); }
            return CL_INVALID_KERNEL_ARGS;
        }
        uint32_t cidx = am->const_scalar;
        if (am->kind == A740_ARG_LOCAL_PTR) {
            uint32_t aligned_off = (total_local_bytes + 15u) & ~15u;
            if (cidx < 256u) const_dwords[cidx] = aligned_off;
            total_local_bytes = aligned_off + (uint32_t)av->local_size;
        } else if (am->kind == A740_ARG_IMAGE) {
            if (av->mem_obj) {
                size_t roff = 0;
                a740_kmd_bo_t *mbo = mem_root_bo(av->mem_obj, &roff);
                uint64_t va = mbo->gpu_va + roff;
                bo_refs[nr_refs].handle = mbo->handle;
                bo_refs[nr_refs].gpu_va = mbo->gpu_va;
                bo_refs[nr_refs].flags = A740_MSM_SUBMIT_BO_READ | (am->is_image_write ? A740_MSM_SUBMIT_BO_WRITE : 0u);
                nr_refs++;
                uint32_t w = (uint32_t)(av->mem_obj->img_desc.image_width ? av->mem_obj->img_desc.image_width : 1u);
                uint32_t h = (uint32_t)(av->mem_obj->img_desc.image_height ? av->mem_obj->img_desc.image_height : 1u);
                uint32_t dp = (uint32_t)(av->mem_obj->img_desc.image_depth ? av->mem_obj->img_desc.image_depth : 1u);
                uint32_t rp = (uint32_t)(av->mem_obj->img_desc.image_row_pitch ? av->mem_obj->img_desc.image_row_pitch : (w * av->mem_obj->element_size));
                uint32_t sp = (uint32_t)(av->mem_obj->img_desc.image_slice_pitch ? av->mem_obj->img_desc.image_slice_pitch : (rp * h));
                if (cidx + 3u < 256u) {
                    const_dwords[cidx + 0u] = w;
                    const_dwords[cidx + 1u] = h;
                    const_dwords[cidx + 2u] = dp;
                    const_dwords[cidx + 3u] = rp;
                }
                if (has_descs && am->hw_slot < 16u) {
                    uint32_t *slot_ptr = am->is_image_write
                        ? ((uint32_t *)((uint8_t *)desc_bo.cpu_ptr + 1024u) + am->hw_slot * 16u)
                        : ((uint32_t *)desc_bo.cpu_ptr + am->hw_slot * 16u);
                    a740_pack_tex_memobj_desc(slot_ptr, va, cl_image_fmt_to_a740_fmt6(&av->mem_obj->img_format),
                                              w, h, dp, rp, sp, am->is_image_3d);
                }
            }
        } else if (am->kind == A740_ARG_SAMPLER) {
            if (has_descs && av->sampler && am->hw_slot < 16u) {
                uint32_t *slot_ptr = (uint32_t *)((uint8_t *)desc_bo.cpu_ptr + 2048u) + am->hw_slot * 4u;
                a740_pack_tex_sampler_desc(slot_ptr, av->sampler->normalized_coords != 0,
                                           av->sampler->addressing_mode, av->sampler->filter_mode);
            }
        } else if (am->kind == A740_ARG_GLOBAL_PTR || am->kind == A740_ARG_CONSTANT_PTR) {
            uint64_t va = av->svm_ptr;
            if (av->mem_obj) {
                size_t roff = 0;
                a740_kmd_bo_t *mbo = mem_root_bo(av->mem_obj, &roff);
                va = mbo->gpu_va + roff;
                bo_refs[nr_refs].handle = mbo->handle;
                bo_refs[nr_refs].gpu_va = mbo->gpu_va;
                bo_refs[nr_refs].flags = A740_MSM_SUBMIT_BO_READ | A740_MSM_SUBMIT_BO_WRITE;
                nr_refs++;
            }
            if (cidx + 1u < 256u) {
                const_dwords[cidx] = (uint32_t)(va & 0xFFFFFFFFULL);
                const_dwords[cidx + 1u] = (uint32_t)(va >> 32);
            }
        } else {
            uint32_t nbytes = (uint32_t)av->scalar_size;
            if (cidx * 4u + nbytes <= sizeof(const_dwords)) {
                memcpy(&const_dwords[cidx], av->scalar_bytes, nbytes);
            }
        }
        if (cidx + am->const_dwords > max_const_scalar) max_const_scalar = cidx + am->const_dwords;
    }
    a740_mutex_unlock(&k->lock);
    if (has_descs) a740_kmd_bo_cpu_fini(q->device->kmd, &desc_bo);

    if (total_local_bytes > 32768u) {
        if (has_descs) a740_kmd_bo_free(q->device->kmd, &desc_bo);
        return CL_OUT_OF_RESOURCES;
    }

    a740_kmd_bo_t cmd_bo;
    if (a740_kmd_bo_alloc(q->device->kmd, 4096u, A740_MSM_BO_CACHED_COHERENT, &cmd_bo) != 0) {
        if (has_descs) a740_kmd_bo_free(q->device->kmd, &desc_bo);
        return CL_OUT_OF_RESOURCES;
    }

    a740_mutex_lock(&q->lock);
    bool need_cold = !q->cold_start_emitted;
    q->cold_start_emitted = true;
    a740_mutex_unlock(&q->lock);

    a740_cs_dispatch_desc_t desc;
    memset(&desc, 0, sizeof(desc));
    desc.emit_cold_start = need_cold;
    desc.shader_va = shader_bo->gpu_va;
    desc.shader_size_bytes = ck->isa_word_count * (uint32_t)sizeof(uint64_t);
    desc.full_regs = ck->full_regs;
    desc.half_regs = ck->half_regs;
    desc.branchstack = ck->branchstack;
    desc.local_mem_bytes = total_local_bytes;
    desc.constlen_vec4s = (max_const_scalar + 3u) / 4u;
    desc.thread128 = (ck->full_regs <= 12u);
    if (has_descs) {
        desc.tex_desc_va = desc_bo.gpu_va;
        desc.num_tex = ck->num_tex;
        desc.uav_desc_va = desc_bo.gpu_va + 1024u;
        desc.num_uav = ck->num_uav;
        desc.samp_desc_va = desc_bo.gpu_va + 2048u;
        /* Mesa fd6_texture.cc: emit 1 dummy zeroed sampler when num_tex > 0 && num_samp == 0 */
        desc.num_samp = (ck->num_samp == 0 && ck->num_tex > 0) ? 1u : ck->num_samp;
    }
    desc.work_dim = work_dim;
    desc.num_groups[0] = ngroups[0]; desc.num_groups[1] = ngroups[1]; desc.num_groups[2] = ngroups[2];
    desc.local_size[0] = lsz[0];     desc.local_size[1] = lsz[1];     desc.local_size[2] = lsz[2];
    desc.global_offset[0] = goff[0]; desc.global_offset[1] = goff[1]; desc.global_offset[2] = goff[2];
    desc.const_dwords = const_dwords;
    desc.const_dword_count = desc.constlen_vec4s * 4u;

    a740_pm4_buf_t pm4 = { (uint32_t *)cmd_bo.cpu_ptr, 1024u, 0u };
    a740_kmd_bo_cpu_prep(q->device->kmd, &cmd_bo, A740_MSM_PREP_WRITE, 5000ULL);
    int em_rc = a740_pm4_emit_compute_dispatch(&pm4, &desc);
    a740_kmd_bo_cpu_fini(q->device->kmd, &cmd_bo);
    if (em_rc != 0) {
        a740_kmd_bo_free(q->device->kmd, &cmd_bo);
        if (has_descs) a740_kmd_bo_free(q->device->kmd, &desc_bo);
        return CL_OUT_OF_RESOURCES;
    }

    cl_event ev = event ? event_create(q->context, q, CL_COMMAND_NDRANGE_KERNEL, false) : NULL;
    if (ev) ev->t_submit = a740_cl_now_ns();

    uint32_t fence = 0;
    int sub_rc = a740_kmd_submit_ib(q->device->kmd, &cmd_bo, 0u, pm4.len * 4u, bo_refs, nr_refs, &fence);
    if (sub_rc != 0) {
        a740_kmd_bo_free(q->device->kmd, &cmd_bo);
        if (has_descs) a740_kmd_bo_free(q->device->kmd, &desc_bo);
        if (ev) { event_complete(ev, CL_OUT_OF_RESOURCES); *event = ev; }
        return CL_OUT_OF_RESOURCES;
    }

    a740_kmd_wait_fence(q->device->kmd, fence, 30000ULL);
    a740_kmd_bo_free(q->device->kmd, &cmd_bo);
    if (has_descs) a740_kmd_bo_free(q->device->kmd, &desc_bo);

    a740_mutex_lock(&q->lock);
    q->last_fence = fence;
    a740_mutex_unlock(&q->lock);

    if (ev) {
        event_complete(ev, CL_COMPLETE);
        *event = ev;
    }
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clEnqueueTask(cl_command_queue q, cl_kernel k,
                                      cl_uint n_wait, const cl_event *wait_list, cl_event *event) {
    const size_t one[1] = { 1u };
    return a740_clEnqueueNDRangeKernel(q, k, 1u, NULL, one, one, n_wait, wait_list, event);
}

cl_int CL_API_CALL a740_clEnqueueMarkerWithWaitList(cl_command_queue q, cl_uint n_wait, const cl_event *wait_list, cl_event *event) {
    if (!q || q->magic != A740_CL_MAGIC_QUEUE) return CL_INVALID_COMMAND_QUEUE;
    cl_int wrc = wait_event_list(n_wait, wait_list);
    if (wrc != CL_SUCCESS) return wrc;
    if (event) {
        cl_event ev = event_create(q->context, q, CL_COMMAND_MARKER, false);
        event_complete(ev, CL_COMPLETE);
        *event = ev;
    }
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clEnqueueBarrierWithWaitList(cl_command_queue q, cl_uint n_wait, const cl_event *wait_list, cl_event *event) {
    if (!q || q->magic != A740_CL_MAGIC_QUEUE) return CL_INVALID_COMMAND_QUEUE;
    cl_int wrc = wait_event_list(n_wait, wait_list);
    if (wrc != CL_SUCCESS) return wrc;
    a740_clFinish(q);
    if (event) {
        cl_event ev = event_create(q->context, q, CL_COMMAND_BARRIER, false);
        event_complete(ev, CL_COMPLETE);
        *event = ev;
    }
    return CL_SUCCESS;
}

/* =========================================================================
 * Event & Profiling API
 * ========================================================================= */

cl_event CL_API_CALL a740_clCreateUserEvent(cl_context context, cl_int *errcode_ret) {
    if (!context || context->magic != A740_CL_MAGIC_CONTEXT) {
        if (errcode_ret) *errcode_ret = CL_INVALID_CONTEXT;
        return NULL;
    }
    cl_event ev = event_create(context, NULL, CL_COMMAND_USER, true);
    if (errcode_ret) *errcode_ret = ev ? CL_SUCCESS : CL_OUT_OF_HOST_MEMORY;
    return ev;
}

cl_int CL_API_CALL a740_clSetUserEventStatus(cl_event ev, cl_int status) {
    if (!ev || ev->magic != A740_CL_MAGIC_EVENT || !ev->is_user_event) return CL_INVALID_EVENT;
    if (status > CL_COMPLETE) return CL_INVALID_VALUE;
    event_complete(ev, status);
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clWaitForEvents(cl_uint num_events, const cl_event *event_list) {
    if (num_events == 0 || !event_list) return CL_INVALID_VALUE;
    return wait_event_list(num_events, event_list);
}

cl_int CL_API_CALL a740_clRetainEvent(cl_event ev) {
    if (!ev || ev->magic != A740_CL_MAGIC_EVENT) return CL_INVALID_EVENT;
    atomic_fetch_add(&ev->refcnt, 1);
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clReleaseEvent(cl_event ev) {
    if (!ev || ev->magic != A740_CL_MAGIC_EVENT) return CL_INVALID_EVENT;
    if (atomic_fetch_sub(&ev->refcnt, 1) == 1) {
        a740_event_cb_t *cb = ev->callbacks;
        while (cb) { a740_event_cb_t *n = cb->next; free(cb); cb = n; }
        a740_mutex_destroy(&ev->lock);
        if (ev->queue) a740_clReleaseCommandQueue(ev->queue);
        if (ev->context) a740_clReleaseContext(ev->context);
        ev->magic = 0;
        free(ev);
    }
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clGetEventInfo(cl_event ev, cl_event_info param, size_t sz, void *val, size_t *ret) {
    if (!ev || ev->magic != A740_CL_MAGIC_EVENT) return CL_INVALID_EVENT;
    switch (param) {
        case CL_EVENT_COMMAND_QUEUE:            return ret_ptr(ev->queue, sz, val, ret);
        case CL_EVENT_CONTEXT:                  return ret_ptr(ev->context, sz, val, ret);
        case CL_EVENT_COMMAND_TYPE:             return ret_u32(ev->cmd_type, sz, val, ret);
        case CL_EVENT_COMMAND_EXECUTION_STATUS: {
            cl_int st = atomic_load(&ev->status);
            return ret_info(&st, sizeof(st), sz, val, ret);
        }
        case CL_EVENT_REFERENCE_COUNT:          return ret_u32((cl_uint)atomic_load(&ev->refcnt), sz, val, ret);
        default: return CL_INVALID_VALUE;
    }
}

cl_int CL_API_CALL a740_clGetEventProfilingInfo(cl_event ev, cl_profiling_info param, size_t sz, void *val, size_t *ret) {
    if (!ev || ev->magic != A740_CL_MAGIC_EVENT) return CL_INVALID_EVENT;
    if (!ev->queue || !(ev->queue->properties & CL_QUEUE_PROFILING_ENABLE))
        return CL_PROFILING_INFO_NOT_AVAILABLE;
    switch (param) {
        case CL_PROFILING_COMMAND_QUEUED:   return ret_u64(ev->t_queued, sz, val, ret);
        case CL_PROFILING_COMMAND_SUBMIT:   return ret_u64(ev->t_submit, sz, val, ret);
        case CL_PROFILING_COMMAND_START:    return ret_u64(ev->t_start, sz, val, ret);
        case CL_PROFILING_COMMAND_END:
        case CL_PROFILING_COMMAND_COMPLETE: return ret_u64(ev->t_end, sz, val, ret);
        default: return CL_INVALID_VALUE;
    }
}

cl_int CL_API_CALL a740_clSetEventCallback(cl_event ev, cl_int type,
                                           void (CL_API_CALL *pfn)(cl_event, cl_int, void *), void *ud) {
    if (!ev || ev->magic != A740_CL_MAGIC_EVENT) return CL_INVALID_EVENT;
    if (!pfn) return CL_INVALID_VALUE;
    a740_mutex_lock(&ev->lock);
    cl_int cur = atomic_load(&ev->status);
    if (cur <= type) {
        a740_mutex_unlock(&ev->lock);
        pfn(ev, cur, ud);
        return CL_SUCCESS;
    }
    a740_event_cb_t *cb = (a740_event_cb_t *)malloc(sizeof(*cb));
    if (!cb) { a740_mutex_unlock(&ev->lock); return CL_OUT_OF_HOST_MEMORY; }
    cb->exec_status = type;
    cb->pfn = pfn;
    cb->user_data = ud;
    cb->next = ev->callbacks;
    ev->callbacks = cb;
    a740_mutex_unlock(&ev->lock);
    return CL_SUCCESS;
}

/* Timers & Miscellaneous */
cl_int CL_API_CALL a740_clGetHostTimer(cl_device_id dev, cl_ulong *host_timestamp) {
    if (!dev || dev->magic != A740_CL_MAGIC_DEVICE) return CL_INVALID_DEVICE;
    if (!host_timestamp) return CL_INVALID_VALUE;
    *host_timestamp = a740_cl_now_ns();
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clGetDeviceAndHostTimer(cl_device_id dev, cl_ulong *dev_ts, cl_ulong *host_ts) {
    if (!dev || dev->magic != A740_CL_MAGIC_DEVICE) return CL_INVALID_DEVICE;
    if (!dev_ts || !host_ts) return CL_INVALID_VALUE;
    *dev_ts = a740_kmd_get_timestamp_ns(dev->kmd);
    *host_ts = a740_cl_now_ns();
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clUnloadCompiler(void) { return CL_SUCCESS; }
cl_int CL_API_CALL a740_clUnloadPlatformCompiler(cl_platform_id p) { (void)p; return CL_SUCCESS; }

/* Buffer Rect & Image Enqueue Helpers */
cl_int CL_API_CALL a740_clEnqueueReadBufferRect(cl_command_queue q, cl_mem buf, cl_bool blk,
                                                const size_t *boff, const size_t *hoff, const size_t *reg,
                                                size_t brp, size_t bsp, size_t hrp, size_t hsp, void *ptr,
                                                cl_uint nw, const cl_event *wl, cl_event *ev) {
    (void)blk;
    if (!q || q->magic != A740_CL_MAGIC_QUEUE) return CL_INVALID_COMMAND_QUEUE;
    if (!buf || buf->magic != A740_CL_MAGIC_MEM) return CL_INVALID_MEM_OBJECT;
    if (!boff || !hoff || !reg || !ptr) return CL_INVALID_VALUE;
    cl_int wrc = wait_event_list(nw, wl);
    if (wrc != CL_SUCCESS) return wrc;
    a740_clFinish(q);
    if (brp == 0) brp = reg[0];
    if (bsp == 0) bsp = reg[1] * brp;
    if (hrp == 0) hrp = reg[0];
    if (hsp == 0) hsp = reg[1] * hrp;
    size_t roff = 0;
    a740_kmd_bo_t *bo = mem_root_bo(buf, &roff);
    a740_kmd_bo_cpu_prep(q->device->kmd, bo, A740_MSM_PREP_READ, 30000ULL);
    for (size_t z = 0; z < reg[2]; z++) {
        for (size_t y = 0; y < reg[1]; y++) {
            size_t so = (boff[2] + z) * bsp + (boff[1] + y) * brp + boff[0];
            size_t ho = (hoff[2] + z) * hsp + (hoff[1] + y) * hrp + hoff[0];
            if (so + reg[0] <= buf->size)
                memcpy((uint8_t *)ptr + ho, (const uint8_t *)bo->cpu_ptr + roff + so, reg[0]);
        }
    }
    a740_kmd_bo_cpu_fini(q->device->kmd, bo);
    if (ev) { cl_event e = event_create(q->context, q, CL_COMMAND_READ_BUFFER_RECT, false); event_complete(e, CL_COMPLETE); *ev = e; }
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clEnqueueWriteBufferRect(cl_command_queue q, cl_mem buf, cl_bool blk,
                                                 const size_t *boff, const size_t *hoff, const size_t *reg,
                                                 size_t brp, size_t bsp, size_t hrp, size_t hsp, const void *ptr,
                                                 cl_uint nw, const cl_event *wl, cl_event *ev) {
    (void)blk;
    if (!q || q->magic != A740_CL_MAGIC_QUEUE) return CL_INVALID_COMMAND_QUEUE;
    if (!buf || buf->magic != A740_CL_MAGIC_MEM) return CL_INVALID_MEM_OBJECT;
    if (!boff || !hoff || !reg || !ptr) return CL_INVALID_VALUE;
    cl_int wrc = wait_event_list(nw, wl);
    if (wrc != CL_SUCCESS) return wrc;
    a740_clFinish(q);
    if (brp == 0) brp = reg[0];
    if (bsp == 0) bsp = reg[1] * brp;
    if (hrp == 0) hrp = reg[0];
    if (hsp == 0) hsp = reg[1] * hrp;
    size_t roff = 0;
    a740_kmd_bo_t *bo = mem_root_bo(buf, &roff);
    a740_kmd_bo_cpu_prep(q->device->kmd, bo, A740_MSM_PREP_WRITE, 30000ULL);
    for (size_t z = 0; z < reg[2]; z++) {
        for (size_t y = 0; y < reg[1]; y++) {
            size_t doff = (boff[2] + z) * bsp + (boff[1] + y) * brp + boff[0];
            size_t ho = (hoff[2] + z) * hsp + (hoff[1] + y) * hrp + hoff[0];
            if (doff + reg[0] <= buf->size)
                memcpy((uint8_t *)bo->cpu_ptr + roff + doff, (const uint8_t *)ptr + ho, reg[0]);
        }
    }
    a740_kmd_bo_cpu_fini(q->device->kmd, bo);
    if (ev) { cl_event e = event_create(q->context, q, CL_COMMAND_WRITE_BUFFER_RECT, false); event_complete(e, CL_COMPLETE); *ev = e; }
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clEnqueueReadImage(cl_command_queue q, cl_mem img, cl_bool blk,
                                           const size_t *origin, const size_t *region,
                                           size_t rp, size_t sp, void *ptr,
                                           cl_uint nw, const cl_event *wl, cl_event *ev) {
    if (!img || img->magic != A740_CL_MAGIC_MEM) return CL_INVALID_MEM_OBJECT;
    size_t esz = img->element_size ? img->element_size : 4u;
    size_t boff[3] = { origin[0] * esz, origin[1], origin[2] };
    size_t hoff[3] = { 0, 0, 0 };
    size_t breg[3] = { region[0] * esz, region[1], region[2] };
    return a740_clEnqueueReadBufferRect(q, img, blk, boff, hoff, breg,
                                        img->img_desc.image_row_pitch, img->img_desc.image_slice_pitch,
                                        rp, sp, ptr, nw, wl, ev);
}

cl_int CL_API_CALL a740_clEnqueueWriteImage(cl_command_queue q, cl_mem img, cl_bool blk,
                                            const size_t *origin, const size_t *region,
                                            size_t rp, size_t sp, const void *ptr,
                                            cl_uint nw, const cl_event *wl, cl_event *ev) {
    if (!img || img->magic != A740_CL_MAGIC_MEM) return CL_INVALID_MEM_OBJECT;
    size_t esz = img->element_size ? img->element_size : 4u;
    size_t boff[3] = { origin[0] * esz, origin[1], origin[2] };
    size_t hoff[3] = { 0, 0, 0 };
    size_t breg[3] = { region[0] * esz, region[1], region[2] };
    return a740_clEnqueueWriteBufferRect(q, img, blk, boff, hoff, breg,
                                         img->img_desc.image_row_pitch, img->img_desc.image_slice_pitch,
                                         rp, sp, ptr, nw, wl, ev);
}

void *CL_API_CALL a740_clGetExtensionFunctionAddressForPlatform(cl_platform_id p, const char *func_name) {
    (void)p;
    if (!func_name) return NULL;
    if (strcmp(func_name, "clIcdGetPlatformIDsKHR") == 0) return (void *)a740_clIcdGetPlatformIDsKHR;
    if (strcmp(func_name, "clGetPlatformInfo") == 0)      return (void *)a740_clGetPlatformInfo;
    return NULL;
}

void *CL_API_CALL a740_clGetExtensionFunctionAddress(const char *func_name) {
    return a740_clGetExtensionFunctionAddressForPlatform(NULL, func_name);
}
