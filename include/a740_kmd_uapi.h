/* SPDX-License-Identifier: MIT */
/*
 * a740_kmd_uapi.h - Wire-compatible Adreno740-KMD (Adreno740.sys) WDDM Escape + MSM DRM UAPI
 *
 * Talks directly to Adreno740.sys via GDI32 D3DKMTEscape (zero Vulkan, zero translation).
 */
#ifndef A740_KMD_UAPI_H
#define A740_KMD_UAPI_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- TopazGPU / Adreno740 WDDM Escape ABI ---- */
#define TOPAZGPU_ESC_MAGIC               0x55504754u /* 'TGPU' */
#define TOPAZGPU_ESC_MAX_DATA            1024u

#define TOPAZGPU_NR_GEM_CLOSE            0x09u
#define TOPAZGPU_NR_GEM_FLINK            0x0Au
#define TOPAZGPU_NR_GEM_OPEN             0x0Bu
#define TOPAZGPU_NR_GET_CAP              0x0Cu
#define TOPAZGPU_NR_VERSION              0x1000u
#define TOPAZGPU_NR_MMAP                 0x1001u
#define TOPAZGPU_NR_MUNMAP               0x1002u
#define TOPAZGPU_NR_GET_MEM_STATS        0x1006u

/* Adreno740.sys msm.c GemNew: limit per allocation, independent of UMA budget. */
#define A740_GEM_MAX_BYTES               0x20000000ULL

#define A740_DRM_COMMAND_BASE            0x40u
#define A740_DRM_MSM_GET_PARAM           0x00u
#define A740_DRM_MSM_SET_PARAM           0x01u
#define A740_DRM_MSM_GEM_NEW             0x02u
#define A740_DRM_MSM_GEM_INFO            0x03u
#define A740_DRM_MSM_GEM_CPU_PREP        0x04u
#define A740_DRM_MSM_GEM_CPU_FINI        0x05u
#define A740_DRM_MSM_GEM_SUBMIT          0x06u
#define A740_DRM_MSM_WAIT_FENCE          0x07u
#define A740_DRM_MSM_GEM_MADVISE         0x08u
#define A740_DRM_MSM_SUBMITQUEUE_NEW     0x0Au
#define A740_DRM_MSM_SUBMITQUEUE_CLOSE   0x0Bu

#define A740_MSM_PIPE_3D0                0x10u

#define A740_MSM_PARAM_GPU_ID            0x01u
#define A740_MSM_PARAM_GMEM_SIZE         0x02u
#define A740_MSM_PARAM_CHIP_ID           0x03u
#define A740_MSM_PARAM_MAX_FREQ          0x04u
#define A740_MSM_PARAM_TIMESTAMP         0x05u
#define A740_MSM_PARAM_GMEM_BASE         0x06u
#define A740_MSM_PARAM_PRIORITIES        0x07u
#define A740_MSM_PARAM_VA_START          0x0Eu
#define A740_MSM_PARAM_VA_SIZE           0x0Fu

#define A740_MSM_BO_CACHED               0x00010000u
#define A740_MSM_BO_WC                   0x00020000u
#define A740_MSM_BO_UNCACHED             0x00040000u
#define A740_MSM_BO_CACHED_COHERENT      0x00080000u

#define A740_MSM_INFO_GET_OFFSET         0x00u
#define A740_MSM_INFO_GET_IOVA           0x01u

#define A740_MSM_INFO_SET_IOVA           0x04u
/* Two GEM objects at adjacent addresses. Limit the tail to 64 MiB. */
#define A740_CL_MAX_BUFFER_BYTES         (A740_GEM_MAX_BYTES + (64ULL << 20))

#define A740_MSM_PREP_READ               0x01u
#define A740_MSM_PREP_WRITE              0x02u
#define A740_MSM_PREP_NOSYNC             0x04u

#define A740_MSM_SUBMIT_CMD_BUF          0x0001u
#define A740_MSM_SUBMIT_BO_READ          0x0001u
#define A740_MSM_SUBMIT_BO_WRITE         0x0002u
#define A740_MSM_SUBMIT_NO_IMPLICIT      0x80000000u

struct a740_topazgpu_version {
    int32_t major;
    int32_t minor;
    int32_t patch;
    char    name[16];
};

struct a740_topazgpu_mmap {
    uint64_t offset;
    uint64_t size;
    uint64_t addr;
};

struct a740_topazgpu_escape {
    uint32_t magic;
    uint32_t nr;
    uint32_t size;
    int32_t  ret;
    uint8_t  data[TOPAZGPU_ESC_MAX_DATA];
};

struct a740_drm_gem_close {
    uint32_t handle;
    uint32_t pad;
};

struct a740_drm_msm_timespec {
    int64_t tv_sec;
    int64_t tv_nsec;
};

/* MSM ComputeWaitMs expects an absolute performance-counter deadline. */
static inline struct a740_drm_msm_timespec a740_msm_deadline(uint64_t now_ns, uint64_t timeout_ms) {
    struct a740_drm_msm_timespec ts;
    ts.tv_sec = (int64_t)(now_ns / 1000000000ULL + timeout_ms / 1000ULL);
    ts.tv_nsec = (int64_t)(now_ns % 1000000000ULL + (timeout_ms % 1000ULL) * 1000000ULL);
    if (ts.tv_nsec >= 1000000000LL) {
        ts.tv_sec++;
        ts.tv_nsec -= 1000000000LL;
    }
    return ts;
}

struct a740_drm_msm_param {
    uint32_t pipe;
    uint32_t param;
    uint64_t value;
    uint32_t len;
    uint32_t pad;
};

struct a740_drm_msm_gem_new {
    uint64_t size;
    uint32_t flags;
    uint32_t handle;
};

struct a740_drm_msm_gem_info {
    uint32_t handle;
    uint32_t info;
    uint64_t value;
    uint32_t len;
    uint32_t pad;
};

struct a740_drm_msm_gem_cpu_prep {
    uint32_t handle;
    uint32_t op;
    struct a740_drm_msm_timespec timeout;
};

struct a740_drm_msm_gem_cpu_fini {
    uint32_t handle;
};

struct a740_drm_msm_gem_submit_cmd {
    uint32_t type;
    uint32_t submit_idx;
    uint32_t submit_offset;
    uint32_t size;
    uint32_t pad;
    uint32_t nr_relocs;
    uint64_t relocs;
};

struct a740_drm_msm_gem_submit_bo {
    uint32_t flags;
    uint32_t handle;
    uint64_t presumed;
};

struct a740_drm_msm_gem_submit {
    uint32_t flags;
    uint32_t fence;
    uint32_t nr_bos;
    uint32_t nr_cmds;
    uint64_t bos;
    uint64_t cmds;
    int32_t  fence_fd;
    uint32_t queueid;
    uint64_t in_syncobjs;
    uint64_t out_syncobjs;
    uint32_t nr_in_syncobjs;
    uint32_t nr_out_syncobjs;
    uint32_t syncobj_stride;
    uint32_t pad;
};

struct a740_drm_msm_wait_fence {
    uint32_t fence;
    uint32_t flags;
    struct a740_drm_msm_timespec timeout;
    uint32_t queueid;
};

struct a740_drm_msm_submitqueue {
    uint32_t flags;
    uint32_t prio;
    uint32_t id;
};

/* ---- High-level KMD Device & BO Interface ---- */

typedef struct a740_kmd_dev a740_kmd_dev_t;

typedef struct a740_kmd_info {
    uint32_t gpu_id;
    uint64_t chip_id;
    uint64_t gmem_size;
    uint64_t max_freq_hz;
    uint64_t va_start;
    uint64_t va_size;
    uint32_t num_compute_units;
    bool     is_mock;
} a740_kmd_info_t;

typedef struct a740_kmd_bo {
    uint32_t handle;
    uint64_t size;
    uint64_t gpu_va;
    uint64_t mmap_offset;
    void    *cpu_ptr;
    uint32_t flags;
} a740_kmd_bo_t;

typedef struct a740_kmd_bo_ref {
    uint32_t handle;
    uint64_t gpu_va;
    uint32_t flags; /* A740_MSM_SUBMIT_BO_READ | WRITE */
} a740_kmd_bo_ref_t;

a740_kmd_dev_t *a740_kmd_open(void);
void            a740_kmd_close(a740_kmd_dev_t *dev);
int             a740_kmd_get_info(a740_kmd_dev_t *dev, a740_kmd_info_t *out);
uint64_t        a740_kmd_get_timestamp_ns(a740_kmd_dev_t *dev);

int  a740_kmd_bo_alloc(a740_kmd_dev_t *dev, uint64_t size, uint32_t flags, a740_kmd_bo_t *out_bo);
int  a740_kmd_bo_alloc_at(a740_kmd_dev_t *dev, uint64_t size, uint32_t flags, uint64_t va, a740_kmd_bo_t *out_bo);
void a740_kmd_bo_free(a740_kmd_dev_t *dev, a740_kmd_bo_t *bo);
int  a740_kmd_bo_cpu_prep(a740_kmd_dev_t *dev, a740_kmd_bo_t *bo, uint32_t op, uint64_t timeout_ms);
int  a740_kmd_bo_cpu_fini(a740_kmd_dev_t *dev, a740_kmd_bo_t *bo);

int  a740_kmd_submit_ib(a740_kmd_dev_t *dev,
                        const a740_kmd_bo_t *cmd_bo,
                        uint32_t cmd_offset_bytes,
                        uint32_t cmd_size_bytes,
                        const a740_kmd_bo_ref_t *bo_refs,
                        uint32_t nr_bo_refs,
                        uint32_t *out_fence);

int  a740_kmd_wait_fence(a740_kmd_dev_t *dev, uint32_t fence, uint64_t timeout_ms);

#ifdef A740_CL_MOCK_KMD
/* Host test inspection hooks for verifying submitted PM4 IBs */
typedef struct a740_mock_submit_record {
    uint32_t *ib_dwords;
    uint32_t  ib_len;
    uint32_t  nr_bos;
    uint32_t  priority;
    uint32_t  fence;
} a740_mock_submit_record_t;

void a740_mock_fail_next_wait(a740_kmd_dev_t *dev, int error);
const a740_mock_submit_record_t *a740_mock_last_submit(const a740_kmd_dev_t *dev);
uint32_t                         a740_mock_submit_count(const a740_kmd_dev_t *dev);
#endif

#ifdef __cplusplus
}
#endif

#endif /* A740_KMD_UAPI_H */
