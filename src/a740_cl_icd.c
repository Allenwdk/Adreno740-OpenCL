/* SPDX-License-Identifier: MIT */
/*
 * a740_cl_icd.c - Khronos cl_khr_icd Dispatch Table & Direct OpenCL API Exports
 */
#include "a740_cl_runtime.h"
#include <string.h>

/* Forward declarations of runtime implementations in a740_cl_runtime.c */
cl_int CL_API_CALL a740_clGetPlatformIDs(cl_uint, cl_platform_id *, cl_uint *);
cl_int CL_API_CALL a740_clIcdGetPlatformIDsKHR(cl_uint, cl_platform_id *, cl_uint *);
cl_int CL_API_CALL a740_clGetPlatformInfo(cl_platform_id, cl_platform_info, size_t, void *, size_t *);
cl_int CL_API_CALL a740_clGetDeviceIDs(cl_platform_id, cl_device_type, cl_uint, cl_device_id *, cl_uint *);
cl_int CL_API_CALL a740_clGetDeviceInfo(cl_device_id, cl_device_info, size_t, void *, size_t *);
cl_int CL_API_CALL a740_clRetainDevice(cl_device_id);
cl_int CL_API_CALL a740_clReleaseDevice(cl_device_id);
cl_int CL_API_CALL a740_clCreateSubDevices(cl_device_id, const cl_device_partition_property *, cl_uint, cl_device_id *, cl_uint *);
cl_context CL_API_CALL a740_clCreateContext(const cl_context_properties *, cl_uint, const cl_device_id *, void (CL_API_CALL *)(const char *, const void *, size_t, void *), void *, cl_int *);
cl_context CL_API_CALL a740_clCreateContextFromType(const cl_context_properties *, cl_device_type, void (CL_API_CALL *)(const char *, const void *, size_t, void *), void *, cl_int *);
cl_int CL_API_CALL a740_clRetainContext(cl_context);
cl_int CL_API_CALL a740_clReleaseContext(cl_context);
cl_int CL_API_CALL a740_clGetContextInfo(cl_context, cl_context_info, size_t, void *, size_t *);
cl_int CL_API_CALL a740_clSetContextDestructorCallback(cl_context, void (CL_API_CALL *)(cl_context, void *), void *);
cl_command_queue CL_API_CALL a740_clCreateCommandQueue(cl_context, cl_device_id, cl_command_queue_properties, cl_int *);
cl_command_queue CL_API_CALL a740_clCreateCommandQueueWithProperties(cl_context, cl_device_id, const cl_queue_properties *, cl_int *);
cl_int CL_API_CALL a740_clRetainCommandQueue(cl_command_queue);
cl_int CL_API_CALL a740_clReleaseCommandQueue(cl_command_queue);
cl_int CL_API_CALL a740_clGetCommandQueueInfo(cl_command_queue, cl_command_queue_info, size_t, void *, size_t *);
cl_int CL_API_CALL a740_clFlush(cl_command_queue);
cl_int CL_API_CALL a740_clFinish(cl_command_queue);
cl_mem CL_API_CALL a740_clCreateBuffer(cl_context, cl_mem_flags, size_t, void *, cl_int *);
cl_mem CL_API_CALL a740_clCreateBufferWithProperties(cl_context, const cl_mem_properties *, cl_mem_flags, size_t, void *, cl_int *);
cl_mem CL_API_CALL a740_clCreateSubBuffer(cl_mem, cl_mem_flags, cl_buffer_create_type, const void *, cl_int *);
cl_mem CL_API_CALL a740_clCreateImage(cl_context, cl_mem_flags, const cl_image_format *, const cl_image_desc *, void *, cl_int *);
cl_mem CL_API_CALL a740_clCreateImageWithProperties(cl_context, const cl_mem_properties *, cl_mem_flags, const cl_image_format *, const cl_image_desc *, void *, cl_int *);
cl_mem CL_API_CALL a740_clCreateImage2D(cl_context, cl_mem_flags, const cl_image_format *, size_t, size_t, size_t, void *, cl_int *);
cl_mem CL_API_CALL a740_clCreateImage3D(cl_context, cl_mem_flags, const cl_image_format *, size_t, size_t, size_t, size_t, size_t, void *, cl_int *);
cl_int CL_API_CALL a740_clRetainMemObject(cl_mem);
cl_int CL_API_CALL a740_clReleaseMemObject(cl_mem);
cl_int CL_API_CALL a740_clGetSupportedImageFormats(cl_context, cl_mem_flags, cl_mem_object_type, cl_uint, cl_image_format *, cl_uint *);
cl_int CL_API_CALL a740_clGetMemObjectInfo(cl_mem, cl_mem_info, size_t, void *, size_t *);
cl_int CL_API_CALL a740_clGetImageInfo(cl_mem, cl_image_info, size_t, void *, size_t *);
cl_int CL_API_CALL a740_clSetMemObjectDestructorCallback(cl_mem, void (CL_API_CALL *)(cl_mem, void *), void *);
void *CL_API_CALL a740_clSVMAlloc(cl_context, cl_svm_mem_flags, size_t, cl_uint);
void CL_API_CALL a740_clSVMFree(cl_context, void *);
cl_sampler CL_API_CALL a740_clCreateSampler(cl_context, cl_bool, cl_addressing_mode, cl_filter_mode, cl_int *);
cl_sampler CL_API_CALL a740_clCreateSamplerWithProperties(cl_context, const cl_sampler_properties *, cl_int *);
cl_int CL_API_CALL a740_clRetainSampler(cl_sampler);
cl_int CL_API_CALL a740_clReleaseSampler(cl_sampler);
cl_int CL_API_CALL a740_clGetSamplerInfo(cl_sampler, cl_sampler_info, size_t, void *, size_t *);
cl_program CL_API_CALL a740_clCreateProgramWithSource(cl_context, cl_uint, const char **, const size_t *, cl_int *);
cl_program CL_API_CALL a740_clCreateProgramWithIL(cl_context, const void *, size_t, cl_int *);
cl_program CL_API_CALL a740_clCreateProgramWithBinary(cl_context, cl_uint, const cl_device_id *, const size_t *, const unsigned char **, cl_int *, cl_int *);
cl_int CL_API_CALL a740_clRetainProgram(cl_program);
cl_int CL_API_CALL a740_clReleaseProgram(cl_program);
cl_int CL_API_CALL a740_clBuildProgram(cl_program, cl_uint, const cl_device_id *, const char *, void (CL_API_CALL *)(cl_program, void *), void *);
cl_int CL_API_CALL a740_clCompileProgram(cl_program, cl_uint, const cl_device_id *, const char *, cl_uint, const cl_program *, const char **, void (CL_API_CALL *)(cl_program, void *), void *);
cl_program CL_API_CALL a740_clLinkProgram(cl_context, cl_uint, const cl_device_id *, const char *, cl_uint, const cl_program *, void (CL_API_CALL *)(cl_program, void *), void *, cl_int *);
cl_int CL_API_CALL a740_clGetProgramInfo(cl_program, cl_program_info, size_t, void *, size_t *);
cl_int CL_API_CALL a740_clGetProgramBuildInfo(cl_program, cl_device_id, cl_program_build_info, size_t, void *, size_t *);
cl_kernel CL_API_CALL a740_clCreateKernel(cl_program, const char *, cl_int *);
cl_int CL_API_CALL a740_clCreateKernelsInProgram(cl_program, cl_uint, cl_kernel *, cl_uint *);
cl_kernel CL_API_CALL a740_clCloneKernel(cl_kernel, cl_int *);
cl_int CL_API_CALL a740_clRetainKernel(cl_kernel);
cl_int CL_API_CALL a740_clReleaseKernel(cl_kernel);
cl_int CL_API_CALL a740_clSetKernelArg(cl_kernel, cl_uint, size_t, const void *);
cl_int CL_API_CALL a740_clSetKernelArgSVMPointer(cl_kernel, cl_uint, const void *);
cl_int CL_API_CALL a740_clGetKernelInfo(cl_kernel, cl_kernel_info, size_t, void *, size_t *);
cl_int CL_API_CALL a740_clGetKernelArgInfo(cl_kernel, cl_uint, cl_kernel_arg_info, size_t, void *, size_t *);
cl_int CL_API_CALL a740_clGetKernelWorkGroupInfo(cl_kernel, cl_device_id, cl_kernel_work_group_info, size_t, void *, size_t *);
cl_int CL_API_CALL a740_clEnqueueReadBuffer(cl_command_queue, cl_mem, cl_bool, size_t, size_t, void *, cl_uint, const cl_event *, cl_event *);
cl_int CL_API_CALL a740_clEnqueueWriteBuffer(cl_command_queue, cl_mem, cl_bool, size_t, size_t, const void *, cl_uint, const cl_event *, cl_event *);
cl_int CL_API_CALL a740_clEnqueueCopyBuffer(cl_command_queue, cl_mem, cl_mem, size_t, size_t, size_t, cl_uint, const cl_event *, cl_event *);
cl_int CL_API_CALL a740_clEnqueueFillBuffer(cl_command_queue, cl_mem, const void *, size_t, size_t, size_t, cl_uint, const cl_event *, cl_event *);
void *CL_API_CALL a740_clEnqueueMapBuffer(cl_command_queue, cl_mem, cl_bool, cl_map_flags, size_t, size_t, cl_uint, const cl_event *, cl_event *, cl_int *);
cl_int CL_API_CALL a740_clEnqueueUnmapMemObject(cl_command_queue, cl_mem, void *, cl_uint, const cl_event *, cl_event *);
cl_int CL_API_CALL a740_clEnqueueNDRangeKernel(cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *, const size_t *, cl_uint, const cl_event *, cl_event *);
cl_int CL_API_CALL a740_clEnqueueTask(cl_command_queue, cl_kernel, cl_uint, const cl_event *, cl_event *);
cl_int CL_API_CALL a740_clEnqueueMarkerWithWaitList(cl_command_queue, cl_uint, const cl_event *, cl_event *);
cl_int CL_API_CALL a740_clEnqueueBarrierWithWaitList(cl_command_queue, cl_uint, const cl_event *, cl_event *);
cl_int CL_API_CALL a740_clEnqueueReadBufferRect(cl_command_queue, cl_mem, cl_bool, const size_t *, const size_t *, const size_t *, size_t, size_t, size_t, size_t, void *, cl_uint, const cl_event *, cl_event *);
cl_int CL_API_CALL a740_clEnqueueWriteBufferRect(cl_command_queue, cl_mem, cl_bool, const size_t *, const size_t *, const size_t *, size_t, size_t, size_t, size_t, const void *, cl_uint, const cl_event *, cl_event *);
cl_int CL_API_CALL a740_clEnqueueReadImage(cl_command_queue, cl_mem, cl_bool, const size_t *, const size_t *, size_t, size_t, void *, cl_uint, const cl_event *, cl_event *);
cl_int CL_API_CALL a740_clEnqueueWriteImage(cl_command_queue, cl_mem, cl_bool, const size_t *, const size_t *, size_t, size_t, const void *, cl_uint, const cl_event *, cl_event *);
cl_event CL_API_CALL a740_clCreateUserEvent(cl_context, cl_int *);
cl_int CL_API_CALL a740_clSetUserEventStatus(cl_event, cl_int);
cl_int CL_API_CALL a740_clWaitForEvents(cl_uint, const cl_event *);
cl_int CL_API_CALL a740_clRetainEvent(cl_event);
cl_int CL_API_CALL a740_clReleaseEvent(cl_event);
cl_int CL_API_CALL a740_clGetEventInfo(cl_event, cl_event_info, size_t, void *, size_t *);
cl_int CL_API_CALL a740_clGetEventProfilingInfo(cl_event, cl_profiling_info, size_t, void *, size_t *);
cl_int CL_API_CALL a740_clSetEventCallback(cl_event, cl_int, void (CL_API_CALL *)(cl_event, cl_int, void *), void *);
cl_int CL_API_CALL a740_clGetHostTimer(cl_device_id, cl_ulong *);
cl_int CL_API_CALL a740_clGetDeviceAndHostTimer(cl_device_id, cl_ulong *, cl_ulong *);
cl_int CL_API_CALL a740_clUnloadCompiler(void);
cl_int CL_API_CALL a740_clUnloadPlatformCompiler(cl_platform_id);
void *CL_API_CALL a740_clGetExtensionFunctionAddress(const char *);
void *CL_API_CALL a740_clGetExtensionFunctionAddressForPlatform(cl_platform_id, const char *);

static cl_int CL_API_CALL a740_clEnqueueMarker(cl_command_queue q, cl_event *ev) {
    return a740_clEnqueueMarkerWithWaitList(q, 0, NULL, ev);
}
static cl_int CL_API_CALL a740_clEnqueueBarrier(cl_command_queue q) {
    return a740_clEnqueueBarrierWithWaitList(q, 0, NULL, NULL);
}
static cl_int CL_API_CALL a740_clEnqueueWaitForEvents(cl_command_queue q, cl_uint n, const cl_event *wl) {
    return a740_clEnqueueBarrierWithWaitList(q, n, wl, NULL);
}
static cl_int CL_API_CALL a740_clEnqueueMigrateMemObjects(cl_command_queue q, cl_uint n, const cl_mem *m,
                                                         cl_mem_migration_flags f, cl_uint nw, const cl_event *wl, cl_event *ev) {
    (void)n; (void)m; (void)f;
    return a740_clEnqueueMarkerWithWaitList(q, nw, wl, ev);
}

const a740_cl_icd_dispatch_t g_a740_icd_dispatch = {
    .clGetPlatformIDs = (void *)a740_clGetPlatformIDs,
    .clGetPlatformInfo = (void *)a740_clGetPlatformInfo,
    .clGetDeviceIDs = (void *)a740_clGetDeviceIDs,
    .clGetDeviceInfo = (void *)a740_clGetDeviceInfo,
    .clCreateContext = (void *)a740_clCreateContext,
    .clCreateContextFromType = (void *)a740_clCreateContextFromType,
    .clRetainContext = (void *)a740_clRetainContext,
    .clReleaseContext = (void *)a740_clReleaseContext,
    .clGetContextInfo = (void *)a740_clGetContextInfo,
    .clCreateCommandQueue = (void *)a740_clCreateCommandQueue,
    .clRetainCommandQueue = (void *)a740_clRetainCommandQueue,
    .clReleaseCommandQueue = (void *)a740_clReleaseCommandQueue,
    .clGetCommandQueueInfo = (void *)a740_clGetCommandQueueInfo,
    .clCreateBuffer = (void *)a740_clCreateBuffer,
    .clCreateImage2D = (void *)a740_clCreateImage2D,
    .clCreateImage3D = (void *)a740_clCreateImage3D,
    .clRetainMemObject = (void *)a740_clRetainMemObject,
    .clReleaseMemObject = (void *)a740_clReleaseMemObject,
    .clGetSupportedImageFormats = (void *)a740_clGetSupportedImageFormats,
    .clGetMemObjectInfo = (void *)a740_clGetMemObjectInfo,
    .clGetImageInfo = (void *)a740_clGetImageInfo,
    .clCreateSampler = (void *)a740_clCreateSampler,
    .clRetainSampler = (void *)a740_clRetainSampler,
    .clReleaseSampler = (void *)a740_clReleaseSampler,
    .clGetSamplerInfo = (void *)a740_clGetSamplerInfo,
    .clCreateProgramWithSource = (void *)a740_clCreateProgramWithSource,
    .clCreateProgramWithBinary = (void *)a740_clCreateProgramWithBinary,
    .clRetainProgram = (void *)a740_clRetainProgram,
    .clReleaseProgram = (void *)a740_clReleaseProgram,
    .clBuildProgram = (void *)a740_clBuildProgram,
    .clUnloadCompiler = (void *)a740_clUnloadCompiler,
    .clGetProgramInfo = (void *)a740_clGetProgramInfo,
    .clGetProgramBuildInfo = (void *)a740_clGetProgramBuildInfo,
    .clCreateKernel = (void *)a740_clCreateKernel,
    .clCreateKernelsInProgram = (void *)a740_clCreateKernelsInProgram,
    .clRetainKernel = (void *)a740_clRetainKernel,
    .clReleaseKernel = (void *)a740_clReleaseKernel,
    .clSetKernelArg = (void *)a740_clSetKernelArg,
    .clGetKernelInfo = (void *)a740_clGetKernelInfo,
    .clGetKernelWorkGroupInfo = (void *)a740_clGetKernelWorkGroupInfo,
    .clWaitForEvents = (void *)a740_clWaitForEvents,
    .clGetEventInfo = (void *)a740_clGetEventInfo,
    .clRetainEvent = (void *)a740_clRetainEvent,
    .clReleaseEvent = (void *)a740_clReleaseEvent,
    .clGetEventProfilingInfo = (void *)a740_clGetEventProfilingInfo,
    .clFlush = (void *)a740_clFlush,
    .clFinish = (void *)a740_clFinish,
    .clEnqueueReadBuffer = (void *)a740_clEnqueueReadBuffer,
    .clEnqueueWriteBuffer = (void *)a740_clEnqueueWriteBuffer,
    .clEnqueueCopyBuffer = (void *)a740_clEnqueueCopyBuffer,
    .clEnqueueReadImage = (void *)a740_clEnqueueReadImage,
    .clEnqueueWriteImage = (void *)a740_clEnqueueWriteImage,
    .clEnqueueMapBuffer = (void *)a740_clEnqueueMapBuffer,
    .clEnqueueUnmapMemObject = (void *)a740_clEnqueueUnmapMemObject,
    .clEnqueueNDRangeKernel = (void *)a740_clEnqueueNDRangeKernel,
    .clEnqueueTask = (void *)a740_clEnqueueTask,
    .clEnqueueMarker = (void *)a740_clEnqueueMarker,
    .clEnqueueWaitForEvents = (void *)a740_clEnqueueWaitForEvents,
    .clEnqueueBarrier = (void *)a740_clEnqueueBarrier,
    .clGetExtensionFunctionAddress = (void *)a740_clGetExtensionFunctionAddress,
    .clSetEventCallback = (void *)a740_clSetEventCallback,
    .clCreateSubBuffer = (void *)a740_clCreateSubBuffer,
    .clSetMemObjectDestructorCallback = (void *)a740_clSetMemObjectDestructorCallback,
    .clCreateUserEvent = (void *)a740_clCreateUserEvent,
    .clSetUserEventStatus = (void *)a740_clSetUserEventStatus,
    .clEnqueueReadBufferRect = (void *)a740_clEnqueueReadBufferRect,
    .clEnqueueWriteBufferRect = (void *)a740_clEnqueueWriteBufferRect,
    .clCreateSubDevices = (void *)a740_clCreateSubDevices,
    .clRetainDevice = (void *)a740_clRetainDevice,
    .clReleaseDevice = (void *)a740_clReleaseDevice,
    .clCreateImage = (void *)a740_clCreateImage,
    .clCompileProgram = (void *)a740_clCompileProgram,
    .clLinkProgram = (void *)a740_clLinkProgram,
    .clUnloadPlatformCompiler = (void *)a740_clUnloadPlatformCompiler,
    .clGetKernelArgInfo = (void *)a740_clGetKernelArgInfo,
    .clEnqueueFillBuffer = (void *)a740_clEnqueueFillBuffer,
    .clEnqueueMigrateMemObjects = (void *)a740_clEnqueueMigrateMemObjects,
    .clEnqueueMarkerWithWaitList = (void *)a740_clEnqueueMarkerWithWaitList,
    .clEnqueueBarrierWithWaitList = (void *)a740_clEnqueueBarrierWithWaitList,
    .clGetExtensionFunctionAddressForPlatform = (void *)a740_clGetExtensionFunctionAddressForPlatform,
    .clCreateCommandQueueWithProperties = (void *)a740_clCreateCommandQueueWithProperties,
    .clSVMAlloc = (void *)a740_clSVMAlloc,
    .clSVMFree = (void *)a740_clSVMFree,
    .clCreateSamplerWithProperties = (void *)a740_clCreateSamplerWithProperties,
    .clSetKernelArgSVMPointer = (void *)a740_clSetKernelArgSVMPointer,
    .clCloneKernel = (void *)a740_clCloneKernel,
    .clCreateProgramWithIL = (void *)a740_clCreateProgramWithIL,
    .clGetDeviceAndHostTimer = (void *)a740_clGetDeviceAndHostTimer,
    .clGetHostTimer = (void *)a740_clGetHostTimer,
    .clCreateBufferWithProperties = (void *)a740_clCreateBufferWithProperties,
    .clCreateImageWithProperties = (void *)a740_clCreateImageWithProperties,
    .clSetContextDestructorCallback = (void *)a740_clSetContextDestructorCallback,
};

/* ---- Mandatory Khronos ICD Entrypoints ---- */
cl_int CL_API_CALL clIcdGetPlatformIDsKHR(cl_uint n, cl_platform_id *p, cl_uint *ret) {
    return a740_clIcdGetPlatformIDsKHR(n, p, ret);
}
cl_int CL_API_CALL clGetPlatformInfo(cl_platform_id p, cl_platform_info name, size_t sz, void *v, size_t *ret) {
    return a740_clGetPlatformInfo(p, name, sz, v, ret);
}
void *CL_API_CALL clGetExtensionFunctionAddress(const char *func_name) {
    return a740_clGetExtensionFunctionAddress(func_name);
}
void *CL_API_CALL clGetExtensionFunctionAddressForPlatform(cl_platform_id p, const char *func_name) {
    return a740_clGetExtensionFunctionAddressForPlatform(p, func_name);
}

/* ---- Direct OpenCL API Exports (for direct linkage without ICD loader) ---- */
cl_int CL_API_CALL clGetPlatformIDs(cl_uint n, cl_platform_id *p, cl_uint *r) { return a740_clGetPlatformIDs(n, p, r); }
cl_int CL_API_CALL clGetDeviceIDs(cl_platform_id p, cl_device_type t, cl_uint n, cl_device_id *d, cl_uint *r) { return a740_clGetDeviceIDs(p, t, n, d, r); }
cl_int CL_API_CALL clGetDeviceInfo(cl_device_id d, cl_device_info n, size_t s, void *v, size_t *r) { return a740_clGetDeviceInfo(d, n, s, v, r); }
cl_context CL_API_CALL clCreateContext(const cl_context_properties *pr, cl_uint nd, const cl_device_id *d, void (CL_API_CALL *cb)(const char *, const void *, size_t, void *), void *u, cl_int *e) { return a740_clCreateContext(pr, nd, d, cb, u, e); }
cl_context CL_API_CALL clCreateContextFromType(const cl_context_properties *pr, cl_device_type t, void (CL_API_CALL *cb)(const char *, const void *, size_t, void *), void *u, cl_int *e) { return a740_clCreateContextFromType(pr, t, cb, u, e); }
cl_int CL_API_CALL clRetainContext(cl_context c) { return a740_clRetainContext(c); }
cl_int CL_API_CALL clReleaseContext(cl_context c) { return a740_clReleaseContext(c); }
cl_int CL_API_CALL clGetContextInfo(cl_context c, cl_context_info n, size_t s, void *v, size_t *r) { return a740_clGetContextInfo(c, n, s, v, r); }
cl_command_queue CL_API_CALL clCreateCommandQueue(cl_context c, cl_device_id d, cl_command_queue_properties pr, cl_int *e) { return a740_clCreateCommandQueue(c, d, pr, e); }
cl_command_queue CL_API_CALL clCreateCommandQueueWithProperties(cl_context c, cl_device_id d, const cl_queue_properties *pr, cl_int *e) { return a740_clCreateCommandQueueWithProperties(c, d, pr, e); }
cl_int CL_API_CALL clRetainCommandQueue(cl_command_queue q) { return a740_clRetainCommandQueue(q); }
cl_int CL_API_CALL clReleaseCommandQueue(cl_command_queue q) { return a740_clReleaseCommandQueue(q); }
cl_int CL_API_CALL clGetCommandQueueInfo(cl_command_queue q, cl_command_queue_info n, size_t s, void *v, size_t *r) { return a740_clGetCommandQueueInfo(q, n, s, v, r); }
cl_int CL_API_CALL clFlush(cl_command_queue q) { return a740_clFlush(q); }
cl_int CL_API_CALL clFinish(cl_command_queue q) { return a740_clFinish(q); }
cl_mem CL_API_CALL clCreateBuffer(cl_context c, cl_mem_flags f, size_t s, void *hp, cl_int *e) { return a740_clCreateBuffer(c, f, s, hp, e); }
cl_int CL_API_CALL clReleaseMemObject(cl_mem m) { return a740_clReleaseMemObject(m); }
cl_program CL_API_CALL clCreateProgramWithSource(cl_context c, cl_uint n, const char **s, const size_t *l, cl_int *e) { return a740_clCreateProgramWithSource(c, n, s, l, e); }
cl_program CL_API_CALL clCreateProgramWithIL(cl_context c, const void *il, size_t l, cl_int *e) { return a740_clCreateProgramWithIL(c, il, l, e); }
cl_program CL_API_CALL clCreateProgramWithBinary(cl_context c, cl_uint nd, const cl_device_id *d, const size_t *l, const unsigned char **b, cl_int *bs, cl_int *e) { return a740_clCreateProgramWithBinary(c, nd, d, l, b, bs, e); }
cl_int CL_API_CALL clBuildProgram(cl_program p, cl_uint nd, const cl_device_id *d, const char *o, void (CL_API_CALL *cb)(cl_program, void *), void *u) { return a740_clBuildProgram(p, nd, d, o, cb, u); }
cl_int CL_API_CALL clReleaseProgram(cl_program p) { return a740_clReleaseProgram(p); }
cl_kernel CL_API_CALL clCreateKernel(cl_program p, const char *n, cl_int *e) { return a740_clCreateKernel(p, n, e); }
cl_int CL_API_CALL clSetKernelArg(cl_kernel k, cl_uint i, size_t s, const void *v) { return a740_clSetKernelArg(k, i, s, v); }
cl_int CL_API_CALL clReleaseKernel(cl_kernel k) { return a740_clReleaseKernel(k); }
cl_int CL_API_CALL clEnqueueReadBuffer(cl_command_queue q, cl_mem b, cl_bool blk, size_t o, size_t s, void *p, cl_uint nw, const cl_event *wl, cl_event *ev) { return a740_clEnqueueReadBuffer(q, b, blk, o, s, p, nw, wl, ev); }
cl_int CL_API_CALL clEnqueueWriteBuffer(cl_command_queue q, cl_mem b, cl_bool blk, size_t o, size_t s, const void *p, cl_uint nw, const cl_event *wl, cl_event *ev) { return a740_clEnqueueWriteBuffer(q, b, blk, o, s, p, nw, wl, ev); }
cl_int CL_API_CALL clEnqueueNDRangeKernel(cl_command_queue q, cl_kernel k, cl_uint d, const size_t *go, const size_t *gs, const size_t *ls, cl_uint nw, const cl_event *wl, cl_event *ev) { return a740_clEnqueueNDRangeKernel(q, k, d, go, gs, ls, nw, wl, ev); }
cl_int CL_API_CALL clWaitForEvents(cl_uint n, const cl_event *l) { return a740_clWaitForEvents(n, l); }
cl_int CL_API_CALL clReleaseEvent(cl_event e) { return a740_clReleaseEvent(e); }

#ifdef _WIN32
BOOL WINAPI DllMain(HINSTANCE hinstDLL, DWORD fdwReason, LPVOID lpReserved) {
    (void)lpReserved;
    if (fdwReason == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(hinstDLL);
    }
    return TRUE;
}
#endif
