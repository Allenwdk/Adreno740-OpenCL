/* SPDX-License-Identifier: MIT */
/*
 * a740_kmd_wddm.c - Native Adreno740-KMD (Adreno740.sys) WDDM Escape Backend
 *
 * Talks directly to Adreno740.sys via GDI32 D3DKMTEscape (zero Vulkan).
 * When compiled with -DA740_CL_MOCK_KMD (Linux host CI tests), provides a
 * full in-memory KMD emulator that records submitted PM4 IBs for verification.
 */
#include "a740_kmd_uapi.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>

/* The KMD selects the first nonempty ring, without time slicing between
 * priorities. A stream of compute jobs on ring 1 can starve an earlier
 * graphics fence on ring 2 until the watchdog resets a busy GPU. Keep a
 * dedicated submitqueue, but join the normal FIFO behind existing work.
 * Ring 0 is still available for high-priority desktop composition. */
static struct a740_drm_msm_submitqueue compute_queue_request(void) {
    struct a740_drm_msm_submitqueue sq = {0};
    sq.prio = 2u;
    return sq;
}

#ifdef A740_CL_MOCK_KMD

#include <time.h>
#ifdef _WIN32
#include <malloc.h>
#endif

struct a740_kmd_dev {
    a740_kmd_info_t           info;
    uint32_t                  next_handle;
    uint64_t                  next_va;
    uint32_t                  next_fence;
    int                       next_wait_error;
    uint32_t                  submit_count;
    a740_mock_submit_record_t last_submit;
};

a740_kmd_dev_t *a740_kmd_open(void) {
    a740_kmd_dev_t *dev = (a740_kmd_dev_t *)calloc(1, sizeof(*dev));
    if (!dev) return NULL;
    dev->info.gpu_id = 740u;
    dev->info.chip_id = 0x43050a01ULL; /* SM8550 Adreno 740 */
    dev->info.gmem_size = 12ULL * 1024ULL * 1024ULL;
    dev->info.max_freq_hz = 680000000ULL;
    dev->info.va_start = 0x0000000100000000ULL;
    dev->info.va_size = 0x0000000F00000000ULL;
    dev->info.num_compute_units = 6u; /* 6 SPs on A740 */
    dev->info.is_mock = true;
    dev->last_submit.priority = compute_queue_request().prio;
    dev->next_handle = 1u;
    dev->next_va = 0x0000000100000000ULL;
    dev->next_fence = 1u;
    return dev;
}

void a740_kmd_close(a740_kmd_dev_t *dev) {
    if (!dev) return;
    free(dev->last_submit.ib_dwords);
    free(dev);
}

int a740_kmd_get_info(a740_kmd_dev_t *dev, a740_kmd_info_t *out) {
    if (!dev || !out) return -1;
    *out = dev->info;
    return 0;
}

uint64_t a740_kmd_get_timestamp_ns(a740_kmd_dev_t *dev) {
    (void)dev;
    struct timespec ts;
#ifdef _WIN32
    timespec_get(&ts, TIME_UTC);
#else
    clock_gettime(CLOCK_MONOTONIC, &ts);
#endif
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

int a740_kmd_bo_alloc(a740_kmd_dev_t *dev, uint64_t size, uint32_t flags, a740_kmd_bo_t *out_bo) {
    if (!dev || !out_bo || size == 0) return -1;
    uint64_t aligned = (size + 4095ULL) & ~4095ULL;
    void *ptr = NULL;
#ifdef _WIN32
    ptr = _aligned_malloc((size_t)aligned, 4096);
    if (!ptr) return -1;
#else
    if (posix_memalign(&ptr, 4096, (size_t)aligned) != 0 || !ptr) return -1;
#endif
    memset(ptr, 0, (size_t)aligned);
    memset(out_bo, 0, sizeof(*out_bo));
    out_bo->handle = dev->next_handle++;
    out_bo->size = aligned;
    out_bo->gpu_va = dev->next_va;
    dev->next_va += aligned + 4096ULL;
    out_bo->cpu_ptr = ptr;
    out_bo->flags = flags;
    return 0;
}

int a740_kmd_bo_alloc_at(a740_kmd_dev_t *dev, uint64_t size, uint32_t flags, uint64_t va, a740_kmd_bo_t *out_bo) {
    if (!dev || !va || va + 4096ULL != dev->next_va) return -1;
    if (a740_kmd_bo_alloc(dev, size, flags, out_bo)) return -1;
    out_bo->gpu_va = va;
    return 0;
}

void a740_kmd_bo_free(a740_kmd_dev_t *dev, a740_kmd_bo_t *bo) {
    (void)dev;
    if (!bo) return;
#ifdef _WIN32
    _aligned_free(bo->cpu_ptr);
#else
    free(bo->cpu_ptr);
#endif
    memset(bo, 0, sizeof(*bo));
}

int a740_kmd_bo_cpu_prep(a740_kmd_dev_t *dev, a740_kmd_bo_t *bo, uint32_t op, uint64_t timeout_ms) {
    (void)dev; (void)bo; (void)op; (void)timeout_ms;
    return 0;
}

int a740_kmd_bo_cpu_fini(a740_kmd_dev_t *dev, a740_kmd_bo_t *bo) {
    (void)dev; (void)bo;
    return 0;
}

int a740_kmd_submit_ib(a740_kmd_dev_t *dev,
                       const a740_kmd_bo_t *cmd_bo,
                       uint32_t cmd_offset_bytes,
                       uint32_t cmd_size_bytes,
                       const a740_kmd_bo_ref_t *bo_refs,
                       uint32_t nr_bo_refs,
                       uint32_t *out_fence) {
    if (!dev || !cmd_bo || !cmd_bo->cpu_ptr || (cmd_size_bytes & 3u) != 0) return -1;
    if ((uint64_t)cmd_offset_bytes + (uint64_t)cmd_size_bytes > cmd_bo->size) return -1;
    (void)bo_refs;

    free(dev->last_submit.ib_dwords);
    dev->last_submit.ib_dwords = NULL;
    dev->last_submit.ib_len = 0;

    uint32_t dwords = cmd_size_bytes / 4u;
    if (dwords > 0) {
        dev->last_submit.ib_dwords = (uint32_t *)malloc(cmd_size_bytes);
        if (!dev->last_submit.ib_dwords) return -1;
        memcpy(dev->last_submit.ib_dwords,
               (const uint8_t *)cmd_bo->cpu_ptr + cmd_offset_bytes,
               cmd_size_bytes);
        dev->last_submit.ib_len = dwords;
    }
    dev->last_submit.nr_bos = nr_bo_refs;
    dev->last_submit.fence = dev->next_fence++;
    dev->submit_count++;
    if (out_fence) *out_fence = dev->last_submit.fence;
    return 0;
}

int a740_kmd_wait_fence(a740_kmd_dev_t *dev, uint32_t fence, uint64_t timeout_ms) {
    (void)fence; (void)timeout_ms;
    int error = dev->next_wait_error;
    dev->next_wait_error = 0;
    return error;
}

void a740_mock_fail_next_wait(a740_kmd_dev_t *dev, int error) {
    dev->next_wait_error = error;
}

const a740_mock_submit_record_t *a740_mock_last_submit(const a740_kmd_dev_t *dev) {
    return dev ? &dev->last_submit : NULL;
}

uint32_t a740_mock_submit_count(const a740_kmd_dev_t *dev) {
    return dev ? dev->submit_count : 0u;
}

#else /* Real Windows WDDM D3DKMTEscape backend */

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

typedef LONG NTSTATUS;
#ifndef NT_SUCCESS
#define NT_SUCCESS(Status) (((NTSTATUS)(Status)) >= 0)
#endif
typedef UINT D3DKMT_HANDLE;

typedef struct _A740_KMT_ADAPTERINFO {
    D3DKMT_HANDLE hAdapter;
    LUID          AdapterLuid;
    ULONG         NumOfSources;
    BOOL          bPresentMoveRegionsPreferred;
} A740_KMT_ADAPTERINFO;

typedef struct _A740_KMT_ENUMADAPTERS2 {
    ULONG                 NumAdapters;
    A740_KMT_ADAPTERINFO *pAdapters;
} A740_KMT_ENUMADAPTERS2;

typedef struct _A740_KMT_OPENADAPTERFROMHDC {
    HDC           hDc;
    D3DKMT_HANDLE hAdapter;
    LUID          AdapterLuid;
    UINT          VidPnSourceId;
} A740_KMT_OPENADAPTERFROMHDC;

typedef struct _A740_KMT_CREATEDEVICE {
    union {
        D3DKMT_HANDLE hAdapter;
        VOID         *pAdapter;
    };
    UINT          Flags;
    D3DKMT_HANDLE hDevice;
    VOID         *pCommandBuffer;
    UINT          CommandBufferSize;
    VOID         *pAllocationList;
    UINT          AllocationListSize;
    VOID         *pPatchLocationList;
    UINT          PatchLocationListSize;
} A740_KMT_CREATEDEVICE;

_Static_assert(offsetof(A740_KMT_CREATEDEVICE, Flags) == sizeof(void *), "D3DKMT_CREATEDEVICE.Flags");
_Static_assert(offsetof(A740_KMT_CREATEDEVICE, hDevice) == sizeof(void *) + sizeof(UINT), "D3DKMT_CREATEDEVICE.hDevice");
_Static_assert(sizeof(A740_KMT_CREATEDEVICE) == (sizeof(void *) == 8 ? 64 : 36), "D3DKMT_CREATEDEVICE size");

typedef struct _A740_KMT_DESTROYDEVICE {
    D3DKMT_HANDLE hDevice;
} A740_KMT_DESTROYDEVICE;

typedef struct _A740_KMT_CLOSEADAPTER {
    D3DKMT_HANDLE hAdapter;
} A740_KMT_CLOSEADAPTER;

typedef struct _A740_KMT_ESCAPE {
    D3DKMT_HANDLE hAdapter;
    D3DKMT_HANDLE hDevice;
    UINT          Type; /* 0 = D3DKMT_ESCAPE_DRIVERPRIVATE */
    UINT          Flags;
    VOID         *pPrivateDriverData;
    UINT          PrivateDriverDataSize;
    D3DKMT_HANDLE hContext;
} A740_KMT_ESCAPE;

typedef NTSTATUS (APIENTRY *PFN_D3DKMT_ENUMADAPTERS2)(A740_KMT_ENUMADAPTERS2 *);
typedef NTSTATUS (APIENTRY *PFN_D3DKMT_OPENADAPTERFROMHDC)(A740_KMT_OPENADAPTERFROMHDC *);
typedef NTSTATUS (APIENTRY *PFN_D3DKMT_CREATEDEVICE)(A740_KMT_CREATEDEVICE *);
typedef NTSTATUS (APIENTRY *PFN_D3DKMT_DESTROYDEVICE)(const A740_KMT_DESTROYDEVICE *);
typedef NTSTATUS (APIENTRY *PFN_D3DKMT_CLOSEADAPTER)(const A740_KMT_CLOSEADAPTER *);
typedef NTSTATUS (APIENTRY *PFN_D3DKMT_ESCAPE)(const A740_KMT_ESCAPE *);

struct a740_kmd_dev {
    HMODULE                  gdi32;
    D3DKMT_HANDLE            hAdapter;
    D3DKMT_HANDLE            hDevice;
    PFN_D3DKMT_ESCAPE        pfnEscape;
    PFN_D3DKMT_DESTROYDEVICE pfnDestroyDev;
    PFN_D3DKMT_CLOSEADAPTER  pfnCloseAdapter;
    uint32_t                 submitqueue_id;
    a740_kmd_info_t          info;
    CRITICAL_SECTION         lock;
};

static int kmd_escape_raw(PFN_D3DKMT_ESCAPE pfnEscape,
                          D3DKMT_HANDLE hAdapter,
                          D3DKMT_HANDLE hDevice,
                          uint32_t nr,
                          void *payload,
                          uint32_t size) {
    if (size > TOPAZGPU_ESC_MAX_DATA) return -1;
    struct a740_topazgpu_escape pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.magic = TOPAZGPU_ESC_MAGIC;
    pkt.nr = nr;
    pkt.size = size;
    if (payload && size > 0) memcpy(pkt.data, payload, size);

    A740_KMT_ESCAPE esc;
    memset(&esc, 0, sizeof(esc));
    esc.hAdapter = hAdapter;
    esc.hDevice = hDevice;
    esc.Type = 0u; /* D3DKMT_ESCAPE_DRIVERPRIVATE */
    esc.pPrivateDriverData = &pkt;
    esc.PrivateDriverDataSize = (UINT)sizeof(pkt);

    NTSTATUS st = pfnEscape(&esc);
    if (!NT_SUCCESS(st)) return -1;
    if (payload && size > 0) memcpy(payload, pkt.data, size);
    return pkt.ret;
}

static int kmd_escape(a740_kmd_dev_t *dev, uint32_t nr, void *payload, uint32_t size) {
    EnterCriticalSection(&dev->lock);
    int rc = kmd_escape_raw(dev->pfnEscape, dev->hAdapter, dev->hDevice, nr, payload, size);
    LeaveCriticalSection(&dev->lock);
    return rc;
}

static int kmd_get_param(a740_kmd_dev_t *dev, uint32_t param, uint64_t *out) {
    struct a740_drm_msm_param p;
    memset(&p, 0, sizeof(p));
    p.pipe = A740_MSM_PIPE_3D0;
    p.param = param;
    int rc = kmd_escape(dev, A740_DRM_COMMAND_BASE + A740_DRM_MSM_GET_PARAM, &p, sizeof(p));
    if (rc == 0 && out) *out = p.value;
    return rc;
}

static bool probe_msm_adapter(PFN_D3DKMT_ESCAPE pfnEscape, D3DKMT_HANDLE ha, D3DKMT_HANDLE hd) {
    struct a740_topazgpu_version ver;
    memset(&ver, 0, sizeof(ver));
    if (kmd_escape_raw(pfnEscape, ha, hd, TOPAZGPU_NR_VERSION, &ver, sizeof(ver)) != 0)
        return false;
    return strncmp(ver.name, "msm", 3) == 0;
}

a740_kmd_dev_t *a740_kmd_open(void) {
    HMODULE gdi32 = LoadLibraryA("gdi32.dll");
    if (!gdi32) return NULL;

    PFN_D3DKMT_ENUMADAPTERS2 pfnEnum2 =
        (PFN_D3DKMT_ENUMADAPTERS2)(void *)GetProcAddress(gdi32, "D3DKMTEnumAdapters2");
    PFN_D3DKMT_OPENADAPTERFROMHDC pfnOpenHdc =
        (PFN_D3DKMT_OPENADAPTERFROMHDC)(void *)GetProcAddress(gdi32, "D3DKMTOpenAdapterFromHdc");
    PFN_D3DKMT_CREATEDEVICE pfnCreateDev =
        (PFN_D3DKMT_CREATEDEVICE)(void *)GetProcAddress(gdi32, "D3DKMTCreateDevice");
    PFN_D3DKMT_DESTROYDEVICE pfnDestroyDev =
        (PFN_D3DKMT_DESTROYDEVICE)(void *)GetProcAddress(gdi32, "D3DKMTDestroyDevice");
    PFN_D3DKMT_CLOSEADAPTER pfnCloseAdapter =
        (PFN_D3DKMT_CLOSEADAPTER)(void *)GetProcAddress(gdi32, "D3DKMTCloseAdapter");
    PFN_D3DKMT_ESCAPE pfnEscape =
        (PFN_D3DKMT_ESCAPE)(void *)GetProcAddress(gdi32, "D3DKMTEscape");

    if (!pfnCreateDev || !pfnDestroyDev || !pfnCloseAdapter || !pfnEscape) {
        FreeLibrary(gdi32);
        return NULL;
    }

    D3DKMT_HANDLE matchedAdapter = 0;
    D3DKMT_HANDLE matchedDevice = 0;

    if (pfnEnum2) {
        A740_KMT_ENUMADAPTERS2 ea;
        memset(&ea, 0, sizeof(ea));
        if (NT_SUCCESS(pfnEnum2(&ea)) && ea.NumAdapters > 0) {
            A740_KMT_ADAPTERINFO *infos =
                (A740_KMT_ADAPTERINFO *)calloc(ea.NumAdapters, sizeof(A740_KMT_ADAPTERINFO));
            if (infos) {
                ea.pAdapters = infos;
                if (NT_SUCCESS(pfnEnum2(&ea))) {
                    for (ULONG i = 0; i < ea.NumAdapters; i++) {
                        D3DKMT_HANDLE ha = infos[i].hAdapter;
                        if (!ha) continue;
                        if (!matchedAdapter) {
                            A740_KMT_CREATEDEVICE cd;
                            memset(&cd, 0, sizeof(cd));
                            cd.hAdapter = ha;
                            if (NT_SUCCESS(pfnCreateDev(&cd))) {
                                if (probe_msm_adapter(pfnEscape, ha, cd.hDevice)) {
                                    matchedAdapter = ha;
                                    matchedDevice = cd.hDevice;
                                    continue;
                                }
                                A740_KMT_DESTROYDEVICE dd = { cd.hDevice };
                                pfnDestroyDev(&dd);
                            }
                        }
                        A740_KMT_CLOSEADAPTER ca = { ha };
                        pfnCloseAdapter(&ca);
                    }
                }
                free(infos);
            }
        }
    }

    if (!matchedAdapter && pfnOpenHdc) {
        HDC hdc = GetDC(NULL);
        if (hdc) {
            A740_KMT_OPENADAPTERFROMHDC oa;
            memset(&oa, 0, sizeof(oa));
            oa.hDc = hdc;
            if (NT_SUCCESS(pfnOpenHdc(&oa))) {
                A740_KMT_CREATEDEVICE cd;
                memset(&cd, 0, sizeof(cd));
                cd.hAdapter = oa.hAdapter;
                if (NT_SUCCESS(pfnCreateDev(&cd))) {
                    if (probe_msm_adapter(pfnEscape, oa.hAdapter, cd.hDevice)) {
                        matchedAdapter = oa.hAdapter;
                        matchedDevice = cd.hDevice;
                    } else {
                        A740_KMT_DESTROYDEVICE dd = { cd.hDevice };
                        pfnDestroyDev(&dd);
                        A740_KMT_CLOSEADAPTER ca = { oa.hAdapter };
                        pfnCloseAdapter(&ca);
                    }
                } else {
                    A740_KMT_CLOSEADAPTER ca = { oa.hAdapter };
                    pfnCloseAdapter(&ca);
                }
            }
            ReleaseDC(NULL, hdc);
        }
    }

    if (!matchedAdapter || !matchedDevice) {
        FreeLibrary(gdi32);
        return NULL;
    }

    a740_kmd_dev_t *dev = (a740_kmd_dev_t *)calloc(1, sizeof(*dev));
    if (!dev) {
        A740_KMT_DESTROYDEVICE dd = { matchedDevice };
        A740_KMT_CLOSEADAPTER ca = { matchedAdapter };
        pfnDestroyDev(&dd);
        pfnCloseAdapter(&ca);
        FreeLibrary(gdi32);
        return NULL;
    }

    dev->gdi32 = gdi32;
    dev->hAdapter = matchedAdapter;
    dev->hDevice = matchedDevice;
    dev->pfnEscape = pfnEscape;
    dev->pfnDestroyDev = pfnDestroyDev;
    dev->pfnCloseAdapter = pfnCloseAdapter;
    InitializeCriticalSection(&dev->lock);

    /* Query hardware parameters from Adreno740.sys */
    uint64_t val = 0;
    dev->info.gpu_id = (kmd_get_param(dev, A740_MSM_PARAM_GPU_ID, &val) == 0) ? (uint32_t)val : 740u;
    dev->info.chip_id = (kmd_get_param(dev, A740_MSM_PARAM_CHIP_ID, &val) == 0) ? val : 0x43050a01ULL;
    dev->info.gmem_size = (kmd_get_param(dev, A740_MSM_PARAM_GMEM_SIZE, &val) == 0) ? val : (12ULL * 1024ULL * 1024ULL);
    dev->info.max_freq_hz = (kmd_get_param(dev, A740_MSM_PARAM_MAX_FREQ, &val) == 0 && val > 0) ? val : 680000000ULL;
    dev->info.va_start = (kmd_get_param(dev, A740_MSM_PARAM_VA_START, &val) == 0) ? val : 0x100000000ULL;
    dev->info.va_size = (kmd_get_param(dev, A740_MSM_PARAM_VA_SIZE, &val) == 0) ? val : 0xF00000000ULL;
    dev->info.num_compute_units = 6u;
    dev->info.is_mock = false;

    struct a740_drm_msm_submitqueue sq = compute_queue_request();
    if (kmd_escape(dev, A740_DRM_COMMAND_BASE + A740_DRM_MSM_SUBMITQUEUE_NEW, &sq, sizeof(sq)) == 0) {
        dev->submitqueue_id = sq.id;
    }
    return dev;
}

void a740_kmd_close(a740_kmd_dev_t *dev) {
    if (!dev) return;
    if (dev->submitqueue_id) {
        uint32_t id = dev->submitqueue_id;
        kmd_escape(dev, A740_DRM_COMMAND_BASE + A740_DRM_MSM_SUBMITQUEUE_CLOSE, &id, sizeof(id));
    }
    DeleteCriticalSection(&dev->lock);
    if (dev->hDevice) {
        A740_KMT_DESTROYDEVICE dd = { dev->hDevice };
        dev->pfnDestroyDev(&dd);
    }
    if (dev->hAdapter) {
        A740_KMT_CLOSEADAPTER ca = { dev->hAdapter };
        dev->pfnCloseAdapter(&ca);
    }
    if (dev->gdi32) FreeLibrary(dev->gdi32);
    free(dev);
}

int a740_kmd_get_info(a740_kmd_dev_t *dev, a740_kmd_info_t *out) {
    if (!dev || !out) return -1;
    *out = dev->info;
    return 0;
}

/* Match KeQueryPerformanceCounter in the KMD, not the GPU timestamp domain. */
static uint64_t qpc_now_ns(void) {
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    if (freq.QuadPart <= 0) return 0;
    return (uint64_t)((double)cnt.QuadPart * 1e9 / (double)freq.QuadPart);
}

uint64_t a740_kmd_get_timestamp_ns(a740_kmd_dev_t *dev) {
    uint64_t ticks = 0;
    if (dev && kmd_get_param(dev, A740_MSM_PARAM_TIMESTAMP, &ticks) == 0 && ticks > 0) {
        /* SM8550 always-on QTimer runs at 19.2 MHz -> ns = ticks * 1000 / 19.2 */
        return (ticks * 125ULL) / 24ULL * 10ULL;
    }
    return qpc_now_ns();
}

int a740_kmd_bo_alloc(a740_kmd_dev_t *dev, uint64_t size, uint32_t flags, a740_kmd_bo_t *out_bo) {
    return a740_kmd_bo_alloc_at(dev, size, flags, 0, out_bo);
}

int a740_kmd_bo_alloc_at(a740_kmd_dev_t *dev, uint64_t size, uint32_t flags, uint64_t va, a740_kmd_bo_t *out_bo) {
    if (!dev || !out_bo || size == 0 || size > A740_GEM_MAX_BYTES || (va & 4095ULL)) return -1;
    uint64_t aligned = (size + 4095ULL) & ~4095ULL;
    memset(out_bo, 0, sizeof(*out_bo));

    struct a740_drm_msm_gem_new gn;
    memset(&gn, 0, sizeof(gn));
    gn.size = aligned;
    gn.flags = flags ? flags : A740_MSM_BO_CACHED_COHERENT;
    if (kmd_escape(dev, A740_DRM_COMMAND_BASE + A740_DRM_MSM_GEM_NEW, &gn, sizeof(gn)) != 0 || !gn.handle) {
        /* Fallback to WC if cached-coherent rejected */
        gn.flags = A740_MSM_BO_WC;
        gn.handle = 0;
        if (kmd_escape(dev, A740_DRM_COMMAND_BASE + A740_DRM_MSM_GEM_NEW, &gn, sizeof(gn)) != 0 || !gn.handle)
            return -1;
    }

    struct a740_drm_msm_gem_info gi;
    memset(&gi, 0, sizeof(gi));
    gi.handle = gn.handle;
    /* Only softpin a newly created object, before mapping or submitting it.
     * A collision fails the allocation. Never use an unverified adjacency. */
    if (va) {
        gi.info = A740_MSM_INFO_SET_IOVA;
        gi.value = va;
        if (kmd_escape(dev, A740_DRM_COMMAND_BASE + A740_DRM_MSM_GEM_INFO, &gi, sizeof(gi)) != 0) {
            struct a740_drm_gem_close gc = { gn.handle, 0 };
            kmd_escape(dev, TOPAZGPU_NR_GEM_CLOSE, &gc, sizeof(gc));
            return -1;
        }
        gi.value = 0;
    }
    gi.info = A740_MSM_INFO_GET_IOVA;
    if (kmd_escape(dev, A740_DRM_COMMAND_BASE + A740_DRM_MSM_GEM_INFO, &gi, sizeof(gi)) != 0 || !gi.value || (va && gi.value != va)) {
        struct a740_drm_gem_close gc = { gn.handle, 0 };
        kmd_escape(dev, TOPAZGPU_NR_GEM_CLOSE, &gc, sizeof(gc));
        return -1;
    }
    uint64_t gpu_va = gi.value;

    memset(&gi, 0, sizeof(gi));
    gi.handle = gn.handle;
    gi.info = A740_MSM_INFO_GET_OFFSET;
    if (kmd_escape(dev, A740_DRM_COMMAND_BASE + A740_DRM_MSM_GEM_INFO, &gi, sizeof(gi)) != 0) {
        struct a740_drm_gem_close gc = { gn.handle, 0 };
        kmd_escape(dev, TOPAZGPU_NR_GEM_CLOSE, &gc, sizeof(gc));
        return -1;
    }
    uint64_t mmap_off = gi.value;

    struct a740_topazgpu_mmap mm;
    memset(&mm, 0, sizeof(mm));
    mm.offset = mmap_off;
    mm.size = aligned;
    if (kmd_escape(dev, TOPAZGPU_NR_MMAP, &mm, sizeof(mm)) != 0 || !mm.addr) {
        struct a740_drm_gem_close gc = { gn.handle, 0 };
        kmd_escape(dev, TOPAZGPU_NR_GEM_CLOSE, &gc, sizeof(gc));
        return -1;
    }

    out_bo->handle = gn.handle;
    out_bo->size = aligned;
    out_bo->gpu_va = gpu_va;
    out_bo->mmap_offset = mmap_off;
    out_bo->cpu_ptr = (void *)(uintptr_t)mm.addr;
    out_bo->flags = gn.flags;
    return 0;
}

void a740_kmd_bo_free(a740_kmd_dev_t *dev, a740_kmd_bo_t *bo) {
    if (!dev || !bo || !bo->handle) return;
    if (bo->cpu_ptr) {
        struct a740_topazgpu_mmap mm;
        memset(&mm, 0, sizeof(mm));
        mm.offset = bo->mmap_offset;
        mm.size = bo->size;
        mm.addr = (uint64_t)(uintptr_t)bo->cpu_ptr;
        kmd_escape(dev, TOPAZGPU_NR_MUNMAP, &mm, sizeof(mm));
    }
    struct a740_drm_gem_close gc = { bo->handle, 0 };
    kmd_escape(dev, TOPAZGPU_NR_GEM_CLOSE, &gc, sizeof(gc));
    memset(bo, 0, sizeof(*bo));
}

int a740_kmd_bo_cpu_prep(a740_kmd_dev_t *dev, a740_kmd_bo_t *bo, uint32_t op, uint64_t timeout_ms) {
    if (!dev || !bo || !bo->handle) return -1;
    struct a740_drm_msm_gem_cpu_prep cp;
    memset(&cp, 0, sizeof(cp));
    cp.handle = bo->handle;
    cp.op = op;
    cp.timeout = a740_msm_deadline(qpc_now_ns(), timeout_ms);
    return kmd_escape(dev, A740_DRM_COMMAND_BASE + A740_DRM_MSM_GEM_CPU_PREP, &cp, sizeof(cp));
}

int a740_kmd_bo_cpu_fini(a740_kmd_dev_t *dev, a740_kmd_bo_t *bo) {
    if (!dev || !bo || !bo->handle) return -1;
    struct a740_drm_msm_gem_cpu_fini cf;
    cf.handle = bo->handle;
    return kmd_escape(dev, A740_DRM_COMMAND_BASE + A740_DRM_MSM_GEM_CPU_FINI, &cf, sizeof(cf));
}

int a740_kmd_submit_ib(a740_kmd_dev_t *dev,
                       const a740_kmd_bo_t *cmd_bo,
                       uint32_t cmd_offset_bytes,
                       uint32_t cmd_size_bytes,
                       const a740_kmd_bo_ref_t *bo_refs,
                       uint32_t nr_bo_refs,
                       uint32_t *out_fence) {
    if (!dev || !cmd_bo || !cmd_bo->handle || cmd_size_bytes == 0) return -1;

    uint32_t total_bos = 1u + nr_bo_refs;
    struct a740_drm_msm_gem_submit_bo *bos =
        (struct a740_drm_msm_gem_submit_bo *)calloc(total_bos, sizeof(*bos));
    if (!bos) return -12; /* local allocation failure, not a failed escape */

    bos[0].handle = cmd_bo->handle;
    bos[0].flags = A740_MSM_SUBMIT_BO_READ;
    bos[0].presumed = cmd_bo->gpu_va;
    for (uint32_t i = 0; i < nr_bo_refs; i++) {
        bos[1u + i].handle = bo_refs[i].handle;
        bos[1u + i].flags = bo_refs[i].flags;
        bos[1u + i].presumed = bo_refs[i].gpu_va;
    }

    struct a740_drm_msm_gem_submit_cmd cmd;
    memset(&cmd, 0, sizeof(cmd));
    cmd.type = A740_MSM_SUBMIT_CMD_BUF;
    cmd.submit_idx = 0u;
    cmd.submit_offset = cmd_offset_bytes;
    cmd.size = cmd_size_bytes;

    struct a740_drm_msm_gem_submit sub;
    memset(&sub, 0, sizeof(sub));
    sub.flags = A740_MSM_PIPE_3D0 | A740_MSM_SUBMIT_NO_IMPLICIT;
    sub.nr_bos = total_bos;
    sub.nr_cmds = 1u;
    sub.bos = (uint64_t)(uintptr_t)bos;
    sub.cmds = (uint64_t)(uintptr_t)&cmd;
    sub.queueid = dev->submitqueue_id;

    int rc = kmd_escape(dev, A740_DRM_COMMAND_BASE + A740_DRM_MSM_GEM_SUBMIT, &sub, sizeof(sub));
    free(bos);
    if (rc == 0 && out_fence) *out_fence = sub.fence;
    return rc;
}

int a740_kmd_wait_fence(a740_kmd_dev_t *dev, uint32_t fence, uint64_t timeout_ms) {
    if (!dev) return -1;
    if (fence == 0) return 0;
    struct a740_drm_msm_wait_fence wf;
    memset(&wf, 0, sizeof(wf));
    wf.fence = fence;
    wf.queueid = dev->submitqueue_id;
    wf.timeout = a740_msm_deadline(qpc_now_ns(), timeout_ms);
    return kmd_escape(dev, A740_DRM_COMMAND_BASE + A740_DRM_MSM_WAIT_FENCE, &wf, sizeof(wf));
}

#endif /* A740_CL_MOCK_KMD */
