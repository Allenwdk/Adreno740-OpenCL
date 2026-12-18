/* SPDX-License-Identifier: MIT */
/*
 * a740_cl_runtime.h - Internal OpenCL 3.0 / 1.2 Runtime Objects & Synchronisation
 */
#ifndef A740_CL_RUNTIME_H
#define A740_CL_RUNTIME_H

#include "a740_cl_icd.h"
#include "a740_kmd_uapi.h"
#include "a740_cl_compiler.h"
#include <stdatomic.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
typedef CRITICAL_SECTION a740_mutex_t;
static inline void a740_mutex_init(a740_mutex_t *m)    { InitializeCriticalSection(m); }
static inline void a740_mutex_destroy(a740_mutex_t *m) { DeleteCriticalSection(m); }
static inline void a740_mutex_lock(a740_mutex_t *m)    { EnterCriticalSection(m); }
static inline void a740_mutex_unlock(a740_mutex_t *m)  { LeaveCriticalSection(m); }
#else
#include <pthread.h>
typedef pthread_mutex_t a740_mutex_t;
static inline void a740_mutex_init(a740_mutex_t *m)    { pthread_mutex_init(m, NULL); }
static inline void a740_mutex_destroy(a740_mutex_t *m) { pthread_mutex_destroy(m); }
static inline void a740_mutex_lock(a740_mutex_t *m)    { pthread_mutex_lock(m); }
static inline void a740_mutex_unlock(a740_mutex_t *m)  { pthread_mutex_unlock(m); }
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define A740_CL_MAGIC_PLATFORM  0x504C4341u
#define A740_CL_MAGIC_DEVICE    0x444C4341u
#define A740_CL_MAGIC_CONTEXT   0x434C4341u
#define A740_CL_MAGIC_QUEUE     0x514C4341u
#define A740_CL_MAGIC_MEM       0x4D4C4341u
#define A740_CL_MAGIC_PROGRAM   0x524C4341u
#define A740_CL_MAGIC_KERNEL    0x4B4C4341u
#define A740_CL_MAGIC_EVENT     0x454C4341u
#define A740_CL_MAGIC_SAMPLER   0x534C4341u

typedef struct a740_dtor_cb {
    void (CL_API_CALL *pfn)(void *obj, void *user_data);
    void                *user_data;
    struct a740_dtor_cb *next;
} a740_dtor_cb_t;

typedef struct a740_event_cb {
    cl_int              exec_status;
    void (CL_API_CALL *pfn)(cl_event ev, cl_int status, void *user_data);
    void               *user_data;
    struct a740_event_cb *next;
} a740_event_cb_t;

struct _cl_platform_id {
    const a740_cl_icd_dispatch_t *dispatch;
    uint32_t                      magic;
    cl_device_id                  device;
};

struct _cl_device_id {
    const a740_cl_icd_dispatch_t *dispatch;
    uint32_t                      magic;
    cl_platform_id                platform;
    a740_kmd_dev_t               *kmd;
    a740_kmd_info_t               kmd_info;
    a740_mutex_t                  lock;
    uint32_t                      active_contexts; /* protected by lock */
    _Atomic bool                  lost; /* queues share one WDDM device */
    uint64_t                      global_mem_size;
    uint64_t                      max_alloc_size;
};

struct _cl_context {
    const a740_cl_icd_dispatch_t *dispatch;
    uint32_t                      magic;
    _Atomic int32_t               refcnt;
    cl_device_id                  device;
    cl_context_properties        *properties;
    size_t                        num_properties;
    void (CL_API_CALL *pfn_notify)(const char *, const void *, size_t, void *);
    void                         *user_data;
    a740_mutex_t                  lock;
    a740_dtor_cb_t               *dtors;
};

struct _cl_command_queue {
    const a740_cl_icd_dispatch_t *dispatch;
    uint32_t                      magic;
    _Atomic int32_t               refcnt;
    cl_context                    context;
    cl_device_id                  device;
    cl_command_queue_properties   properties;
    a740_mutex_t                  lock;
    cl_int                        dispatch_error; /* sticky after failed fence wait */
    bool                          cold_start_emitted;
};

struct _cl_mem {
    const a740_cl_icd_dispatch_t *dispatch;
    uint32_t                      magic;
    _Atomic int32_t               refcnt;
    cl_context                    context;
    cl_mem_object_type            type;
    cl_mem_flags                  flags;
    size_t                        size;
    void                         *host_ptr;
    cl_mem                        parent;     /* non-NULL for sub-buffer */
    size_t                        offset;     /* byte offset into parent */
    a740_kmd_bo_t                 bo;         /* GPU BO (for root buffers/images) */
    a740_kmd_bo_t                 tail;       /* optional contiguous GPU extension */
    struct a740_map              *maps;
    bool                          owns_bo;
    cl_uint                       map_count;
    /* Image metadata (when type != CL_MEM_OBJECT_BUFFER) */
    cl_image_format               img_format;
    cl_image_desc                 img_desc;
    size_t                        element_size;
    a740_mutex_t                  lock;
    a740_dtor_cb_t               *dtors;
};

struct _cl_sampler {
    const a740_cl_icd_dispatch_t *dispatch;
    uint32_t                      magic;
    _Atomic int32_t               refcnt;
    cl_context                    context;
    cl_bool                       normalized_coords;
    cl_addressing_mode            addressing_mode;
    cl_filter_mode                filter_mode;
};

struct _cl_program {
    const a740_cl_icd_dispatch_t *dispatch;
    uint32_t                      magic;
    _Atomic int32_t               refcnt;
    cl_context                    context;
    cl_device_id                  device;
    char                         *source;
    size_t                        source_len;
    uint8_t                      *il;
    size_t                        il_len;
    char                         *build_options;
    cl_build_status               build_status;
    cl_program_binary_type        binary_type;
    a740_cl_compiled_program_t    compiled;
    a740_kmd_bo_t                *kernel_bos; /* GPU BOs holding each kernel's A740 ISA */
    uint32_t                      num_kernel_bos;
    a740_mutex_t                  lock;
};

typedef struct a740_kernel_arg_val {
    bool        is_set;
    cl_mem      mem_obj;
    cl_sampler  sampler;
    size_t      local_size;
    uint8_t     scalar_bytes[64];
    size_t      scalar_size;
} a740_kernel_arg_val_t;

struct _cl_kernel {
    const a740_cl_icd_dispatch_t *dispatch;
    uint32_t                      magic;
    _Atomic int32_t               refcnt;
    cl_program                    program;
    uint32_t                      kernel_index;
    _Atomic bool                  traced_group;
    a740_kernel_arg_val_t         arg_vals[A740_CL_MAX_ARGS];
    a740_mutex_t                  lock;
};

struct _cl_event {
    const a740_cl_icd_dispatch_t *dispatch;
    uint32_t                      magic;
    _Atomic int32_t               refcnt;
    cl_context                    context;
    cl_command_queue              queue;
    cl_command_type               cmd_type;
    _Atomic cl_int                status;
    bool                          is_user_event;
    uint64_t                      t_queued;
    uint64_t                      t_submit;
    uint64_t                      t_start;
    uint64_t                      t_end;
    a740_mutex_t                  lock;
    a740_event_cb_t              *callbacks;
};

/* Global platform singleton */
cl_platform_id a740_cl_get_platform(void);
uint64_t       a740_cl_now_ns(void);

#ifdef __cplusplus
}
#endif

#endif /* A740_CL_RUNTIME_H */
