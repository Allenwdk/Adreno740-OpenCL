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

static void test_packed_vectors(void) {
    a740_cl_compiled_program_t prog = {0};
    const char *src =
        "kernel void packed(global uint *out) {"
        " uint i = get_global_id(0); short2 x = as_short2(i);"
        " ushort2 u = as_ushort2(i); char4 b = as_char4(as_int(x));"
        " uchar4 c = as_uchar4(as_uint(u)); short2 y = x*x+x;"
        " out[i] = as_uint(y) ^ as_uint(b) ^ as_uint(c); }";
    assert(a740_cl_compile_source(src, "", &prog) == 0);
    assert(prog.num_kernels == 1 && prog.kernels[0].isa_word_count > 0);
    a740_cl_compiled_program_free(&prog);
    memset(&prog, 0, sizeof(prog));
    assert(a740_cl_compile_source("kernel void bad() { short2 x = as_short2((ulong)1); }", "", &prog) != 0);
    a740_cl_compiled_program_free(&prog);
    puts("[PASS] Packed byte/short vector compilation and width checks");
}

static void test_register_indexing(void) {
    const char *src =
        "kernel void reg(global uint *out) { uint i=get_global_id(0);"
        " uint4 lanes=(uint4)(0,0,i,7); uint temp[2];"
        " temp[0]=lanes[0]; temp[1]=lanes[2]; lanes[1]=temp[1]+7;"
        " temp[i&1]=lanes[i&3]; out[i]=temp[i&1]+lanes[1]; }";
    a740_cl_compiled_program_t prog = {0};
    assert(a740_cl_compile_source(src, "", &prog) == 0);
    const a740_cl_compiled_kernel_t *k = &prog.kernels[0];
    unsigned stores = 0;
    for (uint32_t i = 0; i < k->isa_word_count; ++i) {
        uint64_t word = k->isa_words[i];
        if ((word >> 61) != 6u) continue;
        unsigned op = (word >> 54) & 31u;
        assert(op != 0); /* no LDG, even though lanes[0:1] are zero */
        if (op == 3u) ++stores;
    }
    assert(stores == 1);
    a740_cl_compiled_program_free(&prog);
    const char *bad[] = {
        "kernel void bad(global uint *o){uint x=0; o[0]=x[0];}",
        "kernel void bad(global uint *o){uint4 x=(uint4)(0); o[0]=x[4];}",
        "kernel void bad(global uint *o){uint x[65]; o[0]=x[get_local_id(0)];}",
        "kernel void bad(global uint *o){uint x[512]; o[0]=x[0];}",
        "kernel void bad(){local float a[8193];}",
        "kernel void bad(global uint *o){o[0]=missing_builtin(1);}"
    };
    for (unsigned i = 0; i < sizeof(bad)/sizeof(bad[0]); ++i) {
        memset(&prog, 0, sizeof(prog));
        assert(a740_cl_compile_source(bad[i], "", &prog) != 0);
        assert(prog.build_log && *prog.build_log);
        a740_cl_compiled_program_free(&prog);
    }
    char many[4096] = "kernel void many(global uint *o){uint x=0;";
    for (int i = 0; i < 200; i++) strcat(many, "x=x+1;");
    strcat(many, "o[0]=x;}");
    memset(&prog, 0, sizeof(prog));
    assert(a740_cl_compile_source(many, "", &prog) == 0);
    assert(prog.kernels[0].full_regs < 10);
    a740_cl_compiled_program_free(&prog);
    puts("[PASS] Register indexing, invalid operands and temporary register reuse");
}

static void test_compute_features(void) {
    const char *src =
        "uint fetch(global uint *p){return p[0];}"
        "kernel void conv(global uint *out){ uint i=get_global_id(0);"
        "global uint *p=(global uint*)out+i; uint x=fetch(p+1);"
        "uint a[2][2]={{1,2},{3}}; uint b[2]={9};"
        "float4 f=convert_float4((uint4)(a[0][i&1],b[1],3,4)); out[i]=convert_uint(f.x); }"
        "kernel void tile(global float *out){ local float tmp[8][16];"
        "uint i=get_local_id(0); tmp[i][1]=1.0f; out[i]=tmp[i][1]; }"
        "kernel void img(read_only image2d_t src, sampler_t given, global float4 *out){"
        "const sampler_t smp=CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;"
        "out[0]=read_imagef(src,smp,(int2)(1,2)); }";
    a740_cl_compiled_program_t p = {0}, copy = {0};
    int rc = a740_cl_compile_source(src, "", &p);
    if (rc) fprintf(stderr, "%s\n", p.build_log);
    assert(!rc && p.num_kernels == 3);
    assert(p.kernels[1].static_local_bytes == 512);
    assert(p.kernels[2].num_samp == 2 && p.kernels[2].num_args == 3);
    assert(!p.kernels[2].inline_samplers[0].filter);
    uint8_t *binary = NULL; size_t bytes = 0;
    assert(!a740_cl_serialize_program(&p, &binary, &bytes));
    assert(!a740_cl_deserialize_program(binary, bytes, &copy));
    assert(!copy.kernels[2].inline_samplers[1].normalized);
    assert(copy.kernels[2].inline_samplers[1].address == CL_ADDRESS_CLAMP_TO_EDGE);
    assert(copy.kernels[2].inline_samplers[1].filter == CL_FILTER_NEAREST);
    free(binary);
    a740_cl_compiled_program_free(&p);
    a740_cl_compiled_program_free(&copy);
    const char *bad[] = {
        "kernel void bad(global uint *p){global uint *q=(global uint*)0;}",
        "kernel void bad(local uint *p){global uint *q=(global uint*)p;}",
        "kernel void bad(){uint t[2]={1,2,3};}",
        "kernel void bad(){uint t[1][2]={{1,2,3}};}",
        "kernel void bad(){local float t[64][256];}",
        "kernel void bad(){float4 t=convert_float4(1);}",
        "kernel void bad(){sampler_t s=CLK_NORMALIZED_COORDS_FALSE|CLK_ADDRESS_REPEAT|CLK_FILTER_NEAREST;}"
    };
    for (unsigned i=0; i<sizeof(bad)/sizeof(bad[0]); ++i) {
        assert(a740_cl_compile_source(bad[i], "", &p) != 0);
        a740_cl_compiled_program_free(&p);
    }
    puts("[PASS] Vector conversions, rectangular arrays, initializers and inline samplers");
}

static void test_compiler_regressions(void) {
    const char *src =
        "constant int steps[]={-1,0,1,2}; void add(private int *p,int v){*p+=v;}"
        "kernel void calc(global uchar4 *dst, global uint *count, global const float4 *src){"
        " uint i=get_global_id(0); int v=steps[i&3]; add(&v,1);"
        " float4 x=tanh(src[i].wxyz); int4 y=convert_int4(clamp(x,0.0f,1.0f));"
        " dst[i]=convert_uchar4(y); uint n=atomic_inc(&count[0]); count[i+1]=n+v; }";
    a740_cl_compiled_program_t p = {0};
    assert(a740_cl_compile_source(src, "", &p) == 0);
    const a740_cl_compiled_kernel_t *k = &p.kernels[0];
    unsigned stores = 0, adds = 0;
    for (uint32_t i = 0; i < k->isa_word_count; i++) {
        uint64_t w = k->isa_words[i];
        if ((w >> 61) != 6) continue;
        unsigned op = (w >> 54) & 31;
        if (op == 16) ++adds;
        if (op != 3) continue;
        ++stores;
        assert(i+1 < k->isa_word_count);
        assert((k->isa_words[i+1] & (1ULL << 44)) != 0); /* (ss) before reuse */
    }
    assert(stores == 2 && adds == 1);
    a740_cl_compiled_program_free(&p);
    const char *bad[] = {
        "kernel void k(global uint *p){atomic_inc(p,1);}",
        "kernel void k(global uint *p){atomic_unknown(p,1);}",
        "kernel void k(constant uint *p){atomic_inc(&p[0]);}",
        "kernel void k(global const uint *p){atomic_inc(p);}",
        "constant int a[2]={1,2}; kernel void k(){a[0]=1;}",
        "constant int a[2]={1,2}; kernel void k(){int x=a[2];}",
        "void f(global uint *p){*p=2;} kernel void k(){uint a=0; f(&a);}",
        "kernel void k(){int4 x=convert_int4(1);}",
        "kernel void k(){int2 x=(int2)(1); int y=x.z;}"
    };
    for (size_t i = 0; i < sizeof(bad)/sizeof(bad[0]); ++i) {
        assert(a740_cl_compile_source(bad[i], "", &p) != 0);
        assert(p.build_log && *p.build_log);
        a740_cl_compiled_program_free(&p);
    }
    puts("[PASS] Array, private pointer, vector, atomic and store synchronization checks");
}

static a740_cl_compiled_program_t compile_one_kernel(const char *src) {
    a740_cl_compiled_program_t p = {0};
    int rc = a740_cl_compile_source(src, "", &p);
    if (rc) fprintf(stderr, "%s\n%s\n", src, p.build_log ? p.build_log : "No build log");
    assert(!rc && p.num_kernels == 1);
    assert(p.kernels[0].isa_words && p.kernels[0].isa_word_count);
    return p;
}

static void test_vector_arguments_and_temporaries(void) {
    a740_cl_compiled_program_t p = compile_one_kernel(
        "kernel void blend(global uint *dst, uchar3 rgb, float8 v, short3 offsets) {"
        " dst[0]=rgb.z+convert_uint(v.s6)+offsets.y; }");
    const a740_cl_compiled_kernel_t *k = &p.kernels[0];
    assert(k->num_args == 4);
    assert(k->args[1].kind == A740_ARG_VECTOR && k->args[1].size_bytes == 4);
    assert(k->args[2].kind == A740_ARG_VECTOR && k->args[2].size_bytes == 32);
    assert(k->args[3].kind == A740_ARG_VECTOR && k->args[3].size_bytes == 8);
    a740_cl_compiled_program_free(&p);

    /* Reuse dead temporaries inside one expression to stay below the register limit. */
    char chain[256] = "kernel void lut(global uint *p){uint i=get_global_id(0);uint4 c=(uint4)(i);uint4 y=c";
    for (unsigned i = 0; i < 24; ++i) strcat(chain, "+c*2u");
    strcat(chain, ";p[i]=y.x;}");
    p = compile_one_kernel(chain);
    assert(p.kernels[0].full_regs < 48);
    a740_cl_compiled_program_free(&p);

    assert(a740_cl_compile_source("kernel void bad(unknown_type x){}", "", &p) != 0);
    assert(p.build_log && strstr(p.build_log, "invalid parameter type") && strstr(p.build_log, "#1 near 'unknown_type'"));
    a740_cl_compiled_program_free(&p);
    puts("[PASS] Vector argument sizes, parameter diagnostics and long vector expressions");
}

static void test_kernel_language_features(void) {
    const char *good[] = {
        "uint get(global const uint p[], uint i);kernel void arr(global uint *p){p[0]=get(p,1u);}"
        "uint get(global const uint p[], uint i){return p[i];}",
        "typedef struct {uint a;uint b;} Pair;kernel void arg(Pair pair,global uint *p){p[0]=pair.b;}",
        "kernel void wide(float16 a,global uint *p){uint16 b=convert_uint16(a);p[0]=b.sF;}",
        "uint adjust(uint x); kernel void face(global uint *p){p[0]=adjust(1);}"
        "uint adjust(uint x){return x+3;}",
        "typedef struct {float theta; float rho;} Line;"
        "kernel void lines(global float *p){Line l;l.theta=1.25f;p[0]=l.theta;}",
        "typedef struct {uint rho; uint theta;} Line;"
        "void bump(Line *p){p->theta+=3u;} Line copy(Line l){bump(&l);return l;}"
        "kernel void lines(global Line *p){Line l=p[0];p[1]=copy(l);}",
        "constant int2 table[]={(int2)(3,4),(int2)(-1,0)};"
        "kernel void circle(global int *p){uint i=get_global_id(0);p[i]=table[i&1u].y;}",
        "constant short grid[][2]={{-19,5},{7},{0,-4},{6,8},};"
        "constant int2 pairs[4]={{0,-3},(int2)(4),(int2){5,6}};"
        "int2 fetch(uint i){return pairs[i&3u];}"
        "kernel void grid_read(global int *p){uint i=get_global_id(0);int2 t=fetch(i);"
        " p[i]=grid[i&3u][i&1u]+t.x+t.y+sizeof(grid);}",
        "kernel void brightness(global float *p){p[0]=native_powr(2.0f,0.5f);}",
        "kernel void rays(global float *p){p[0]=tan(1.0f);}",
        "kernel void speed(global float *p){p[0]=length((float3)(1,2,3));}",
        "kernel void angles(global float2 *p){float2 a=p[0];float2 b=tan(a);"
        " p[1]=native_powr(a,b);p[2]=(float2)(powr(a.x,0.5f),distance(a,b));}"
    };
    for (size_t i = 0; i < sizeof(good)/sizeof(good[0]); ++i) {
        a740_cl_compiled_program_t p = compile_one_kernel(good[i]);
        a740_cl_compiled_program_free(&p);
    }
    const char *bad[] = {
        "typedef struct {uint theta;} Line; kernel void k(global Line *p){p[0].phi=1;}",
        "typedef struct {uint theta;} Line; kernel void k(global const Line *p){p[1].theta=1;}",
        "typedef struct {uint theta;} Line; kernel void k(global const Line *p){p[1]=p[0];}",
        "typedef struct {uint theta;} Line; kernel void k(){Line l={1,2};}",
        "typedef struct {uint theta;} Line; kernel void k(){const Line l={1};l.theta=2;}",
        "typedef struct {uint theta;} Line; typedef struct {uint theta;} Other;"
        "kernel void k(global Line *p){Other o;p[0]=o;}",
        "typedef struct {uint theta;} Line; void f(const Line *p){p->theta=8;}"
        "kernel void k(){Line l={1};f(&l);}",
        "constant int2 a[1]={{1,2},{3,4}}; kernel void k(){}",
        "constant short a[][2]={{1,2,3}}; kernel void k(){}",
        "constant int2 a[]={{1,2}}; kernel void k(){int x=a[1].x;}",
        "kernel void k(global uint *p){",
        "kernel void k(global uint **p){}",
        "kernel void k(global uint8 *p){uint8 q=p[0];}",
        "kernel void k(global uint8 *p,uint8 q){p[0]=q;}",
        "kernel void k(uint8 v){uint s=v.s8;}",
        "kernel void k(){tan();}",
        "kernel void k(){length();}",
        "kernel void k(){powr(1.0f);}",
        "kernel void k(){float4 x=(float4)(1);float2 y=(float2)(1);float4 z=native_powr(x,y);}",
        "kernel void k(global float *x){float y=length(x);}",
        "kernel void k(){float4 x=(float4)(1);float2 y=(float2)(1);float z=distance(x,y);}"
    };
    for (size_t i = 0; i < sizeof(bad)/sizeof(bad[0]); ++i) {
        a740_cl_compiled_program_t p = {0};
        int rc = a740_cl_compile_source(bad[i], "", &p);
        if (!rc) fprintf(stderr, "Unexpectedly compiled %s\n", bad[i]);
        assert(rc && p.build_log && *p.build_log);
        a740_cl_compiled_program_free(&p);
    }
    puts("[PASS] Forward declarations, structure fields, constant tables and math builtins");
}

static void test_program_declarations(void) {
    a740_cl_compiled_program_t p = compile_one_kernel(
        "enum Op { ZERO, MASK=1<<2, NEXT, }; typedef enum { NEG=-2, INC } Mode;"
        "kernel void apply(global int *out, int a, int b, int c, int d, int e, int f,"
        "                  const enum Op op, Mode mode){out[0]=(op==NEXT && mode==INC) ? a : b;}");
    const a740_cl_compiled_kernel_t *k = &p.kernels[0];
    assert(k->num_args == 9);
    for (unsigned i = 7; i < 9; ++i) {
        assert(k->args[i].kind == A740_ARG_SCALAR_32 && k->args[i].size_bytes == 4);
        assert(k->args[i].const_dwords == 1 && k->args[i].const_scalar == k->args[i-1].const_scalar + 1);
    }
    assert(!strcmp(k->args[7].type_name, "enum Op") && !strcmp(k->args[8].type_name, "Mode"));
    assert(k->args[7].type_qual & CL_KERNEL_ARG_TYPE_CONST);
    a740_cl_compiled_program_free(&p);

    p = compile_one_kernel(
        "struct Sample {uint2 points[3]; uint weight;};"
        "struct Sample adjust(struct Sample s){s.points[2].y+=s.weight;return s;}"
        "kernel void update(struct Sample arg, global uint *out){"
        " struct Sample r=adjust(arg);out[0]=r.points[2].y;}");
    /* The uint2 array aligns to 8 bytes, and the 4-byte tail requires padding. */
    assert(p.kernels[0].args[0].size_bytes == 32 && p.kernels[0].args[0].const_dwords == 8);
    a740_cl_compiled_program_free(&p);

    p = compile_one_kernel(
        "const sampler_t edge=CLK_NORMALIZED_COORDS_FALSE|CLK_ADDRESS_CLAMP_TO_EDGE|CLK_FILTER_NEAREST;"
        "kernel void sample(read_only image2d_t img, sampler_t given, global float4 *out){"
        " out[0]=read_imagef(img,edge,(int2)(1,1));}");
    k = &p.kernels[0];
    assert(k->num_samp == 2 && !k->inline_samplers[0].filter);
    assert(!k->inline_samplers[1].normalized && k->inline_samplers[1].address == CL_ADDRESS_CLAMP_TO_EDGE);
    assert(k->inline_samplers[1].filter == CL_FILTER_NEAREST);
    a740_cl_compiled_program_free(&p);
    puts("[PASS] Enum ABI, record array layout, struct returns and program samplers");
}

static void test_vector_math_and_subscripts(void) {
    const char *good[] = {
        "constant int val[1]={5};int getv(){return val[0];}kernel void k(global int *p){int val=7;p[0]=getv();}",
        "const sampler_t s=CLK_NORMALIZED_COORDS_FALSE|CLK_ADDRESS_CLAMP_TO_EDGE|CLK_FILTER_NEAREST;"
        "float4 sample_at(read_only image2d_t img){return read_imagef(img,s,(int2)(0));}"
        "kernel void k(read_only image2d_t img,global float4 *p){uint s=3;p[0]=sample_at(img);}",
        "float4 scale(float4 v,float4 weight){return v*weight;}"
        "kernel void k(global float4 *out){float4 v=scale((float4)(3.0f),0.25f);out[0]=v;}",
        "kernel void k(global float4 *p){float4 a=p[0],b=p[1];a.yzw=a.xyz;"
        " float3 c=normalize(cross(a.xyz,b.xyz));p[2].xyz=select(c,b.zyx,c<0.0f);}",
        "kernel void k(global float *p){float x=p[0],y=p[1];p[2]=select(atan2(x,y),acos(y),x<y);}",
        "kernel void k(global float2 *p){float2 v=mix(p[0],p[1],0.5f);"
        " p[2]=ldexp(pow(v,2.0f),(int2)(-1,2));}",
        "kernel void k(global float2 *p){uint i=get_local_id(0);float2 pair[2]={p[0],p[1]};"
        " p[i+2]=fast_normalize(pair[i&1u]);}",
        "kernel void k(global const uchar *p,global int *out){uint i=get_local_id(0);"
        " int values[64]={0};values[i&63u]=(int)p[i];out[i]=values[i&63u];}",
        "kernel void k(global const short *a,global char *b){uint i=get_global_id(0);"
        " global const short *s=&a[i+1];b[i]=(char)((int)s[-1]>>1);}"
    };
    for (size_t i = 0; i < sizeof(good)/sizeof(good[0]); ++i) {
        a740_cl_compiled_program_t p = compile_one_kernel(good[i]);
        a740_cl_compiled_program_free(&p);
    }
    const char *bad[] = {
        "int getv(){return caller;}kernel void k(global int *p){int caller=42;p[0]=getv();}",
        "float4 getv(float2 x){return x;}kernel void k(global float4 *p){p[0]=getv((float2)(1.0f));}",
        "kernel void k(enum Missing x){}",
        "enum A { DUP, DUP };kernel void k(){}",
        "enum A { FIRST=2147483647, NEXT };kernel void k(){}",
        "enum A { FIRST=1<<32 };kernel void k(){}",
        "enum A { FIRST };kernel void k(){FIRST=42;}",
        "struct S{int x[2];};kernel void k(global struct S *p){p[0].x[2]=3;}",
        "struct S{int x[2];};kernel void k(global struct S *p,uint i){p[0].x[i]=3;}",
        "const sampler_t s=CLK_NORMALIZED_COORDS_FALSE|CLK_ADDRESS_REPEAT|CLK_FILTER_NEAREST;kernel void k(){}",
        "float one(float4 x){return x.x;} kernel void k(float2 q){one(q);}",
        "kernel void k(float4 a,float3 b){cross(a,b);}",
        "kernel void k(int4 x){normalize(x);}",
        "kernel void k(float3 x){select(x,x,1);}",
        "kernel void k(){select(1,2,0.5f);}",
        "kernel void k(){atan2(1.0f);}",
        "kernel void k(){acos();}",
        "kernel void k(){ldexp(1.0f,0.5f);}",
        "kernel void k(float2 x,float4 y){mix(x,y,0.5f);}",
        "kernel void k(float2 x,float4 y){pow(x,y);}",
        "kernel void k(){float4 v=(float4)(1.0f);v.xx=(float2)(2.0f);}",
        "kernel void k(uint i){float2 a[17];float2 x=a[i];}",
        "kernel void k(){uint a[64];int x=(int)a[64];}"
    };
    for (size_t i = 0; i < sizeof(bad)/sizeof(bad[0]); ++i) {
        a740_cl_compiled_program_t p = {0};
        int rc = a740_cl_compile_source(bad[i], "", &p);
        if (!rc || !p.build_log || !*p.build_log) fprintf(stderr, "Expected diagnostic for %s\n", bad[i]);
        assert(rc && p.build_log && *p.build_log);
        a740_cl_compiled_program_free(&p);
    }
    puts("[PASS] Vector math, swizzles, scalar broadcasts, cast precedence and subscript bounds");
}

int main(int argc, char **argv) {
    test_program_declarations();
    test_vector_math_and_subscripts();
    test_vector_arguments_and_temporaries();
    test_kernel_language_features();
    test_compiler_regressions();
    test_compute_features();
    test_register_indexing();
    test_packed_vectors();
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
    cl_ulong max_alloc = 0;
    assert(((pfn_get_dev_info)dev->dispatch->clGetDeviceInfo)(dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE,
           sizeof(max_alloc), &max_alloc, NULL) == CL_SUCCESS);
    assert(max_alloc == (576ULL << 20));
    assert(((pfn_create_buf)ctx->dispatch->clCreateBuffer)(ctx, CL_MEM_READ_WRITE,
           (size_t)max_alloc + 1u, NULL, &err) == NULL && err == CL_INVALID_BUFFER_SIZE);
    puts("[PASS] OpenCL allocation ceiling (512 MiB head + 64 MiB tail)");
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
    pfn_ndrange enqueue = (pfn_ndrange)q->dispatch->clEnqueueNDRangeKernel;
    pfn_set_arg bind_arg = (pfn_set_arg)k_add->dispatch->clSetKernelArg;
    assert(bind_arg(k_add, 0, sizeof(cl_mem), &img) == CL_INVALID_MEM_OBJECT);
    assert(bind_arg(k_add, 3, 1, &n_val) == CL_INVALID_ARG_SIZE);
    assert(k_add->arg_vals[0].mem_obj == buf_a && k_add->arg_vals[3].scalar_size == sizeof(n_val));
    size_t wrong = 32, huge = SIZE_MAX;
    assert(enqueue(q, k_add, 1, NULL, gws, &wrong, 0, NULL, NULL) == CL_INVALID_WORK_GROUP_SIZE);
    assert(enqueue(q, k_add, 1, NULL, gws, &huge, 0, NULL, NULL) == CL_INVALID_WORK_ITEM_SIZE);
    assert(enqueue(q, k_add, 1, &huge, gws, lws, 0, NULL, NULL) == CL_INVALID_GLOBAL_OFFSET);
    uint64_t va = buf_a->bo.gpu_va;
    buf_a->bo.gpu_va = 0;
    assert(enqueue(q, k_add, 1, NULL, gws, lws, 0, NULL, NULL) == CL_INVALID_MEM_OBJECT);
    buf_a->bo.gpu_va = va;
    cl_ulong caps = 1;
    assert(((pfn_get_dev_info)dev->dispatch->clGetDeviceInfo)(dev, CL_DEVICE_SVM_CAPABILITIES, sizeof(caps), &caps, NULL) == CL_SUCCESS && !caps);
    typedef cl_int (CL_API_CALL *pfn_svm_arg)(cl_kernel, cl_uint, const void *);
    assert(((pfn_svm_arg)k_add->dispatch->clSetKernelArgSVMPointer)(k_add, 0, host_a) == CL_INVALID_OPERATION);
    assert(a740_mock_submit_count(dev->kmd) == 0u);
    puts("[PASS] Invalid arguments, missing mappings and work sizes rejected before submit");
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
    assert(a740_mock_last_submit(dev->kmd)->priority == 2u);
    puts("[PASS] Compute uses the normal graphics FIFO below the compositor");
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

    /* Same group geometry as the fault report, using a bounded test kernel. */
    cl_kernel hist = ((pfn_create_k)prog->dispatch->clCreateKernel)(prog, "atomic_hist", &err);
    assert(err == CL_SUCCESS && hist);
    size_t items = 33u * 512u, group = 512;
    assert(bind_arg(hist, 0, sizeof(buf_a), &buf_a) == CL_SUCCESS);
    assert(bind_arg(hist, 1, sizeof(buf_c), &buf_c) == CL_SUCCESS);
    assert(bind_arg(hist, 2, SIZE_MAX, NULL) == CL_SUCCESS);
    assert(bind_arg(hist, 3, sizeof(n_val), &n_val) == CL_SUCCESS);
    assert(enqueue(q, hist, 1, NULL, &items, &group, 0, NULL, NULL) == CL_OUT_OF_RESOURCES);
    assert(a740_mock_submit_count(dev->kmd) == 2u);
    assert(bind_arg(hist, 2, 2048, NULL) == CL_SUCCESS);
    typedef cl_int (CL_API_CALL *pfn_wg)(cl_kernel, cl_device_id, cl_kernel_work_group_info, size_t, void *, size_t *);
    pfn_wg query_wg = (pfn_wg)hist->dispatch->clGetKernelWorkGroupInfo;
    a740_cl_compiled_kernel_t *meta = &hist->program->compiled.kernels[hist->kernel_index];
    a740_cl_compiled_kernel_t saved = *meta;
    size_t max_group, max_device, dims[3], rejected = 1024u, total = 17u * 1024u;
    pfn_get_dev_info get_info = (pfn_get_dev_info)dev->dispatch->clGetDeviceInfo;
    assert(get_info(dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(max_device), &max_device, NULL) == CL_SUCCESS && max_device == 512u);
    assert(get_info(dev, CL_DEVICE_MAX_WORK_ITEM_SIZES, sizeof(dims), dims, NULL) == CL_SUCCESS && dims[0] == 512u && dims[1] == 512u && dims[2] == 64u);
    meta->uses_barrier = true;
    meta->full_regs = 22u;
    meta->branchstack = 2u;
    assert(query_wg(hist, dev, CL_KERNEL_WORK_GROUP_SIZE, sizeof(max_group), &max_group, NULL) == CL_SUCCESS && max_group == 512u);
    assert(enqueue(q, hist, 1, NULL, &total, &rejected, 0, NULL, NULL) == CL_INVALID_WORK_ITEM_SIZE);
    size_t both[2] = {32, 32};
    assert(enqueue(q, hist, 2, NULL, both, both, 0, NULL, NULL) == CL_INVALID_WORK_GROUP_SIZE);
    meta->full_regs = 25u;
    assert(query_wg(hist, dev, CL_KERNEL_WORK_GROUP_SIZE, sizeof(max_group), &max_group, NULL) == CL_SUCCESS && max_group == 256u);
    assert(enqueue(q, hist, 1, NULL, &items, &group, 0, NULL, NULL) == CL_INVALID_WORK_GROUP_SIZE);
    meta->full_regs = 22u;
    meta->branchstack = 63u;
    assert(query_wg(hist, dev, CL_KERNEL_WORK_GROUP_SIZE, sizeof(max_group), &max_group, NULL) == CL_SUCCESS && max_group == 256u);
    assert(a740_mock_submit_count(dev->kmd) == 2u);
    *meta = saved;
    puts("[PASS] Barrier occupancy, 17 x 1024 and multidimensional oversize rejected before submit");
    assert(enqueue(q, hist, 1, NULL, &items, &group, 0, NULL, NULL) == CL_SUCCESS);
    const a740_mock_submit_record_t *record = a740_mock_last_submit(dev->kmd);
    verify_pm4_compute_ib(record);
    bool found_geometry = false;
    for (uint32_t i = 2; i + 4 < record->ib_len; ++i) {
        const uint32_t *dw = record->ib_dwords + i;
        if (dw[0] == 0x70b30004u && dw[2] == 33u && dw[3] == 1u && dw[4] == 1u &&
            dw[-2] == 0x40a9df01u && dw[-1] == 0x7fcu) found_geometry = true;
    }
    assert(found_geometry);
    ((pfn_rel_k2)hist->dispatch->clReleaseKernel)(hist);
    puts("[PASS] Mock PM4 33 groups x 512 items and local allocation bound");

    /* A failed wait must not return a completed event or allow stale readback. */
    typedef cl_int (CL_API_CALL *pfn_finish)(cl_command_queue);
    typedef void *(CL_API_CALL *pfn_map_buffer)(cl_command_queue, cl_mem, cl_bool, cl_map_flags,
                                                size_t, size_t, cl_uint, const cl_event *, cl_event *, cl_int *);
    cl_event failed_event = NULL;
    cl_command_queue peer = ((pfn_create_q)ctx->dispatch->clCreateCommandQueueWithProperties)(ctx, dev, qprops, &err);
    assert(err == CL_SUCCESS && peer);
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
    assert(a740_mock_submit_count(dev->kmd) == 4u);
    printf("[PASS] 7c. Fence timeout propagates through enqueue, finish, read and map\n");

    assert(((pfn_finish)peer->dispatch->clFinish)(peer) == CL_OUT_OF_RESOURCES);
    assert(((pfn_read)peer->dispatch->clEnqueueReadBuffer)(peer, buf_c, CL_TRUE, 0, sizeof(host_out), host_out, 0, NULL, NULL) == CL_OUT_OF_RESOURCES);
    assert(!((pfn_create_buf)ctx->dispatch->clCreateBuffer)(ctx, CL_MEM_READ_WRITE, 120u, NULL, &err) && err == CL_OUT_OF_RESOURCES);
    assert(!((pfn_prog_bin)ctx->dispatch->clCreateProgramWithBinary)(ctx, 1, &dev, &bin_sz, (const unsigned char **)bins_arr, &bin_status, &err) && err == CL_OUT_OF_RESOURCES);
    assert(!((pfn_create_ctx)plat->dispatch->clCreateContext)(cprops, 1, &dev, NULL, NULL, &err) && err == CL_DEVICE_NOT_AVAILABLE);
    free(bin_buf);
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
    ((pfn_rel_q)peer->dispatch->clReleaseCommandQueue)(peer);
    ((pfn_rel_q)q->dispatch->clReleaseCommandQueue)(q);
    ((pfn_rel_c)ctx->dispatch->clReleaseContext)(ctx);
    assert(!dev->active_contexts && atomic_load(&dev->lost));
    ctx = ((pfn_create_ctx)plat->dispatch->clCreateContext)(cprops, 1, &dev, NULL, NULL, &err);
    assert(ctx && err == CL_SUCCESS && !atomic_load(&dev->lost) && !a740_mock_submit_count(dev->kmd));
    cl_mem fresh = ((pfn_create_buf)ctx->dispatch->clCreateBuffer)(ctx, CL_MEM_READ_WRITE, 120u, NULL, &err);
    assert(fresh && err == CL_SUCCESS);
    ((pfn_rel_m)fresh->dispatch->clReleaseMemObject)(fresh);
    ((pfn_rel_c)ctx->dispatch->clReleaseContext)(ctx);
    puts("[PASS] Device loss rejects peer queue, new BO and binary upload until all old contexts drain");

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
