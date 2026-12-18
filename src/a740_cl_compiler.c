/* SPDX-License-Identifier: MIT */
/*
 * a740_cl_compiler.c - Native OpenCL C 1.2/3.0 & SPIR-V -> Adreno 740 (A7xx ir3) Compiler
 *
 * Compiles OpenCL C kernels directly to native 64-bit Adreno 740 shader ISA (zero Vulkan,
 * zero LLVM runtime dependency). Also supports SPIR-V binary ingestion (clCreateProgramWithIL)
 * and A7CL binary serialization/deserialization (clCreateProgramWithBinary).
 */
#include "a740_cl_compiler.h"
#include "a740_cl_icd.h"
#include "a740_isa.h"

#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Build Log Helper ---- */
typedef struct log_buf {
    char  *data;
    size_t len;
    size_t cap;
} log_buf_t;

static void log_appendf(log_buf_t *lb, const char *fmt, ...) {
    char tmp[512];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    if (n <= 0) return;
    size_t sn = (size_t)n;
    if (sn >= sizeof(tmp)) sn = sizeof(tmp) - 1u;
    if (lb->len + sn + 1u > lb->cap) {
        size_t ncap = lb->cap ? lb->cap * 2u : 1024u;
        while (ncap < lb->len + sn + 1u) ncap *= 2u;
        char *p = (char *)realloc(lb->data, ncap);
        if (!p) return;
        lb->data = p;
        lb->cap = ncap;
    }
    memcpy(lb->data + lb->len, tmp, sn);
    lb->len += sn;
    lb->data[lb->len] = '\0';
}

/* ---- Lexer ---- */
typedef enum tok_kind {
    TOK_EOF = 0,
    TOK_IDENT,
    TOK_INT,
    TOK_FLOAT,
    TOK_LPAREN, TOK_RPAREN,
    TOK_LBRACE, TOK_RBRACE,
    TOK_LBRACKET, TOK_RBRACKET,
    TOK_SEMI, TOK_COMMA, TOK_DOT, TOK_COLON, TOK_QUESTION,
    TOK_PLUS, TOK_MINUS, TOK_STAR, TOK_SLASH, TOK_PERCENT,
    TOK_AMP, TOK_PIPE, TOK_CARET, TOK_TILDE, TOK_BANG,
    TOK_ASSIGN, TOK_PLUS_EQ, TOK_MINUS_EQ, TOK_STAR_EQ, TOK_SLASH_EQ,
    TOK_AMP_EQ, TOK_PIPE_EQ, TOK_CARET_EQ, TOK_SHL_EQ, TOK_SHR_EQ,
    TOK_INC, TOK_DEC,
    TOK_EQ, TOK_NE, TOK_LT, TOK_LE, TOK_GT, TOK_GE,
    TOK_LAND, TOK_LOR,
    TOK_SHL, TOK_SHR,
    TOK_ARROW,
} tok_kind_t;

typedef struct token {
    tok_kind_t kind;
    const char *start;
    size_t      len;
    int         line;
    uint64_t    ival;
    double      fval;
    bool        is_unsigned;
} token_t;

typedef struct lexer {
    const char *src;
    const char *p;
    int         line;
    token_t     cur;
    token_t     peek;
    bool        has_peek;
} lexer_t;

static token_t lex_next_raw(lexer_t *L) {
    token_t t;
    memset(&t, 0, sizeof(t));
    while (*L->p) {
        if (*L->p == '\n') { L->line++; L->p++; continue; }
        if (isspace((unsigned char)*L->p)) { L->p++; continue; }
        break;
    }
    t.start = L->p;
    t.line = L->line;
    if (!*L->p) { t.kind = TOK_EOF; return t; }

    char c = *L->p;
    if (isalpha((unsigned char)c) || c == '_') {
        while (isalnum((unsigned char)*L->p) || *L->p == '_') L->p++;
        t.kind = TOK_IDENT;
        t.len = (size_t)(L->p - t.start);
        return t;
    }
    if (isdigit((unsigned char)c) || (c == '.' && isdigit((unsigned char)L->p[1]))) {
        const char *s = L->p;
        bool is_hex = (s[0] == '0' && (s[1] == 'x' || s[1] == 'X'));
        bool is_flt = false;
        if (is_hex) {
            L->p += 2;
            while (isxdigit((unsigned char)*L->p)) L->p++;
        } else {
            while (isdigit((unsigned char)*L->p)) L->p++;
            if (*L->p == '.') {
                is_flt = true;
                L->p++;
                while (isdigit((unsigned char)*L->p)) L->p++;
            }
            if (*L->p == 'e' || *L->p == 'E') {
                is_flt = true;
                L->p++;
                if (*L->p == '+' || *L->p == '-') L->p++;
                while (isdigit((unsigned char)*L->p)) L->p++;
            }
        }
        while (*L->p == 'f' || *L->p == 'F' || *L->p == 'u' || *L->p == 'U' || *L->p == 'l' || *L->p == 'L' || *L->p == 'h' || *L->p == 'H') {
            if (*L->p == 'f' || *L->p == 'F' || *L->p == 'h' || *L->p == 'H') is_flt = true;
            if (*L->p == 'u' || *L->p == 'U') t.is_unsigned = true;
            L->p++;
        }
        t.len = (size_t)(L->p - s);
        if (is_flt) {
            t.kind = TOK_FLOAT;
            t.fval = strtod(s, NULL);
        } else {
            t.kind = TOK_INT;
            t.ival = strtoull(s, NULL, is_hex ? 16 : 10);
        }
        return t;
    }

    L->p++;
    t.len = 1;
    switch (c) {
        case '(': t.kind = TOK_LPAREN; return t;
        case ')': t.kind = TOK_RPAREN; return t;
        case '{': t.kind = TOK_LBRACE; return t;
        case '}': t.kind = TOK_RBRACE; return t;
        case '[': t.kind = TOK_LBRACKET; return t;
        case ']': t.kind = TOK_RBRACKET; return t;
        case ';': t.kind = TOK_SEMI; return t;
        case ',': t.kind = TOK_COMMA; return t;
        case '.': t.kind = TOK_DOT; return t;
        case ':': t.kind = TOK_COLON; return t;
        case '?': t.kind = TOK_QUESTION; return t;
        case '~': t.kind = TOK_TILDE; return t;
        case '+':
            if (*L->p == '+') { L->p++; t.len = 2; t.kind = TOK_INC; }
            else if (*L->p == '=') { L->p++; t.len = 2; t.kind = TOK_PLUS_EQ; }
            else t.kind = TOK_PLUS;
            return t;
        case '-':
            if (*L->p == '-') { L->p++; t.len = 2; t.kind = TOK_DEC; }
            else if (*L->p == '=') { L->p++; t.len = 2; t.kind = TOK_MINUS_EQ; }
            else if (*L->p == '>') { L->p++; t.len = 2; t.kind = TOK_ARROW; }
            else t.kind = TOK_MINUS;
            return t;
        case '*':
            if (*L->p == '=') { L->p++; t.len = 2; t.kind = TOK_STAR_EQ; }
            else t.kind = TOK_STAR;
            return t;
        case '/':
            if (*L->p == '=') { L->p++; t.len = 2; t.kind = TOK_SLASH_EQ; }
            else t.kind = TOK_SLASH;
            return t;
        case '%': t.kind = TOK_PERCENT; return t;
        case '&':
            if (*L->p == '&') { L->p++; t.len = 2; t.kind = TOK_LAND; }
            else if (*L->p == '=') { L->p++; t.len = 2; t.kind = TOK_AMP_EQ; }
            else t.kind = TOK_AMP;
            return t;
        case '|':
            if (*L->p == '|') { L->p++; t.len = 2; t.kind = TOK_LOR; }
            else if (*L->p == '=') { L->p++; t.len = 2; t.kind = TOK_PIPE_EQ; }
            else t.kind = TOK_PIPE;
            return t;
        case '^':
            if (*L->p == '=') { L->p++; t.len = 2; t.kind = TOK_CARET_EQ; }
            else t.kind = TOK_CARET;
            return t;
        case '!':
            if (*L->p == '=') { L->p++; t.len = 2; t.kind = TOK_NE; }
            else t.kind = TOK_BANG;
            return t;
        case '=':
            if (*L->p == '=') { L->p++; t.len = 2; t.kind = TOK_EQ; }
            else t.kind = TOK_ASSIGN;
            return t;
        case '<':
            if (*L->p == '<') {
                L->p++;
                if (*L->p == '=') { L->p++; t.len = 3; t.kind = TOK_SHL_EQ; }
                else { t.len = 2; t.kind = TOK_SHL; }
            } else if (*L->p == '=') { L->p++; t.len = 2; t.kind = TOK_LE; }
            else t.kind = TOK_LT;
            return t;
        case '>':
            if (*L->p == '>') {
                L->p++;
                if (*L->p == '=') { L->p++; t.len = 3; t.kind = TOK_SHR_EQ; }
                else { t.len = 2; t.kind = TOK_SHR; }
            } else if (*L->p == '=') { L->p++; t.len = 2; t.kind = TOK_GE; }
            else t.kind = TOK_GT;
            return t;
        default:
            return lex_next_raw(L);
    }
}

static void lex_advance(lexer_t *L) {
    if (L->has_peek) {
        L->cur = L->peek;
        L->has_peek = false;
    } else {
        L->cur = lex_next_raw(L);
    }
}

static token_t lex_peek(lexer_t *L) {
    if (!L->has_peek) {
        L->peek = lex_next_raw(L);
        L->has_peek = true;
    }
    return L->peek;
}

static bool tok_eq(token_t t, const char *s) {
    return t.kind == TOK_IDENT && strlen(s) == t.len && memcmp(t.start, s, t.len) == 0;
}

/* ---- Compiler Type & Symbol System ---- */
typedef enum val_type {
    VT_VOID = 0,
    VT_INT,
    VT_UINT,
    VT_LONG,
    VT_ULONG,
    VT_FLOAT,
    VT_DOUBLE,
    VT_GLOBAL_PTR,
    VT_LOCAL_PTR,
    VT_PRIVATE_PTR, /* register alias, never an address in GPU memory */
    VT_STRUCT,
    VT_IMAGE,
    VT_SAMPLER,
} val_type_t;

static inline bool vt_is_64(val_type_t t) {
    return t == VT_LONG || t == VT_ULONG || t == VT_DOUBLE || t == VT_GLOBAL_PTR;
}

static inline uint32_t vt_reg_slots(val_type_t t, uint32_t vec_w) {
    uint32_t w = vec_w ? vec_w : 1u;
    /* vec_w describes the pointee, not a vector of addresses. */
    if (t == VT_GLOBAL_PTR) return 2u;
    if (t == VT_LOCAL_PTR) return 1u;
    if (vt_is_64(t)) return 2u * w;
    return w;
}

/* A private aggregate has one full register per 32-bit word, including
 * padding. Pointer variables still occupy only their address registers. */
static uint32_t cg_value_slots(val_type_t type, uint32_t width, uint32_t bytes) {
    return type == VT_STRUCT ? (bytes + 3u) / 4u : vt_reg_slots(type, width);
}

#define CG_MAX_STRUCTS       32u
#define CG_MAX_STRUCT_FIELDS 32u
#define CG_MAX_TYPEDEFS      64u
#define CG_MAX_ENUM_TAGS     64u
#define CG_MAX_ENUM_VALUES   512u
#define CG_MAX_HELPERS       64u
#define CG_MAX_HELPER_PARAMS 16u
#define CG_MAX_TABLES        64u
#define CG_MAX_TABLE_WORDS   256u
#define CG_MAX_TABLE_MUX     64u

/* Immutable program-scope scalar and vector tables. Only the values actually referenced
 * by a kernel are materialized, never a host or synthetic GPU pointer. */
typedef struct cl_const_table {
    token_t name;
    val_type_t type;
    uint32_t elem_bytes, count, vec_width, columns;
    uint32_t words[CG_MAX_TABLE_WORDS];
} cl_const_table_t;

typedef struct cl_struct_field {
    char       name[64];
    val_type_t type;
    uint32_t   elem_bytes;
    uint32_t   vec_width;
    uint32_t   offset;
    uint32_t   size_bytes;
    uint32_t   array_len;
    int32_t    struct_idx;
} cl_struct_field_t;

typedef struct cl_struct_def {
    char              name[64];
    bool              is_union;
    cl_struct_field_t fields[CG_MAX_STRUCT_FIELDS];
    uint32_t          num_fields;
    uint32_t          total_bytes;
    uint32_t          alignment;
    bool              invalid_layout;
} cl_struct_def_t;

typedef struct cl_enum_value {
    token_t name;
    int32_t value;
} cl_enum_value_t;

typedef struct cl_typedef {
    char       alias[64];
    val_type_t type;
    uint32_t   elem_bytes;
    uint32_t   vec_width;
    int32_t    struct_idx;
} cl_typedef_t;

typedef struct cl_helper_param {
    char       name[64];
    val_type_t type;
    val_type_t elem_type;
    uint32_t   elem_bytes;
    uint32_t   vec_width;
    int32_t    struct_idx;
    bool       is_ptr;
    bool       read_only;
    uint32_t   addr_qual;
} cl_helper_param_t;

typedef struct cl_helper_fn {
    char              name[64];
    val_type_t        ret_type;
    uint32_t          ret_bytes;
    uint32_t          ret_vec;
    int32_t           ret_struct_idx;
    cl_helper_param_t params[CG_MAX_HELPER_PARAMS];
    uint32_t          num_params;
    lexer_t           body_lex; /* positioned at '{' */
} cl_helper_fn_t;

typedef struct cl_var {
    char       name[64];
    val_type_t type;
    val_type_t elem_type;    /* for pointers */
    uint32_t   elem_bytes;   /* 1, 2, 4, 8, or struct size */
    uint32_t   vec_width;    /* 1, 2, 3, 4, 8 or 16 */
    int32_t    struct_idx;   /* >= 0 if struct or pointer to struct */
    uint32_t   reg;          /* GPR scalar id (or reg_lo for 64-bit) */
    uint32_t   const_scalar; /* non-zero if backed by constant RAM */
    uint32_t   local_offset; /* for static __local arrays */
    uint32_t   hw_slot;      /* tex/samp/uav slot for images & samplers */
    bool       is_image_write;
    bool       is_image_3d;
    bool       is_const_backed;
    bool       is_static_local;
    bool       is_private_alias;
    bool       is_constant_ptr;
    bool       read_only;
    uint32_t   columns; /* second dimension for rectangular arrays */
    uint32_t   private_count; /* fixed-length array in consecutive registers */
} cl_var_t;

typedef struct expr_val {
    val_type_t type;
    val_type_t elem_type;
    uint32_t   elem_bytes;
    uint32_t   vec_width;
    int32_t    struct_idx;
    uint32_t   reg;      /* scalar GPR (or base of vec_width consecutive GPRs, or lo of 64-bit) */
    uint32_t   hw_slot;
    uint32_t   const_scalar;
    bool       is_image_write;
    bool       is_image_3d;
    uint32_t   indexed_count; /* dynamic scalar array/vector selection */
    uint32_t   index_reg;
    bool       is_constant_ptr;
    bool       read_only;
    bool       is_reg_element; /* assign to reg, not the whole variable */
    bool       is_table_element;
    bool       is_lval_mem;
    bool       is_local_mem;
    uint32_t   mem_base_reg; /* lo reg of global ptr, or local offset reg */
    uint32_t   mem_off_reg;  /* byte offset reg */
    cl_var_t  *lval_var;     /* non-NULL if assignable scalar variable */
} expr_val_t;

#define CG_MAX_VARS   192u
#define CG_MAX_BREAKS 64u
#define CG_MAX_RETS   32u

typedef struct cg_ctx {
    lexer_t                    L;
    log_buf_t                 *log;
    a740_isa_stream_t          isa;
    a740_cl_compiled_kernel_t *kern;
    cl_var_t                   vars[CG_MAX_VARS];
    uint32_t                   num_vars;
    uint32_t                   scope_floor; /* first local of current inline function */
    /* Program-wide structs, typedefs, and helper functions */
    cl_struct_def_t            structs[CG_MAX_STRUCTS];
    uint32_t                   num_structs;
    cl_typedef_t               typedefs[CG_MAX_TYPEDEFS];
    uint32_t                   num_typedefs;
    token_t                    enum_tags[CG_MAX_ENUM_TAGS];
    uint32_t                   num_enum_tags;
    cl_enum_value_t            enum_values[CG_MAX_ENUM_VALUES];
    uint32_t                   num_enum_values;
    cl_helper_fn_t             helpers[CG_MAX_HELPERS];
    uint32_t                   num_helpers;
    cl_const_table_t           tables[CG_MAX_TABLES];
    uint32_t                   num_tables;
    token_t sampler_names[16];
    lexer_t sampler_values[16];
    uint32_t sampler_count;
    /* Inline helper return tracking */
    uint32_t                   inline_depth;
    uint32_t                   inline_ret_reg;
    val_type_t                 inline_ret_type;
    uint32_t                   inline_ret_vec;
    int32_t                    inline_ret_struct;
    uint32_t                   inline_ret_sites[CG_MAX_RETS];
    uint32_t                   num_inline_rets;
    /* Register allocator: r0.x/y/z reserved for local_id; r1.x..r45.w allocatable; r46..r47 scratch */
    uint32_t                   next_scalar_reg;
    uint32_t                   max_scalar_reg;
    uint32_t                   branch_depth;
    uint32_t                   max_branch_depth;
    bool                       has_error;
    /* Break/continue patch stacks for current loop/switch */
    uint32_t                   break_sites[CG_MAX_BREAKS];
    uint32_t                   num_breaks;
    uint32_t                   cont_sites[CG_MAX_BREAKS];
    uint32_t                   num_conts;
} cg_ctx_t;

static uint32_t cg_alloc_reg(cg_ctx_t *C, uint32_t count) {
    /* Align multi-component / 64-bit pairs cleanly */
    if (count > 1u && (C->next_scalar_reg & 1u)) C->next_scalar_reg++;
    if (count > 180u - C->next_scalar_reg) {
        /* No spill backing is configured. Never overwrite a live address. */
        if (!C->has_error) log_appendf(C->log, "line %d: register limit exceeded (%u live, %u requested)\n",
                                       C->L.cur.line, C->next_scalar_reg, count);
        C->has_error = true;
        return 0; /* this stream is discarded */
    }
    uint32_t r = C->next_scalar_reg;
    C->next_scalar_reg += count;
    if (C->next_scalar_reg > C->max_scalar_reg) C->max_scalar_reg = C->next_scalar_reg;
    return r;
}

/* Only the result of a completed expression survives to its parent. Keep
 * registers below mark (including sibling operands and pointer targets)
 * live. A downward, forward copy is safe even for overlapping vectors. */
static expr_val_t cg_compact_value(cg_ctx_t *C, uint32_t mark, expr_val_t v) {
    if (C->has_error || v.lval_var || v.is_lval_mem || v.indexed_count ||
        v.type == VT_PRIVATE_PTR || v.type == VT_IMAGE || v.type == VT_SAMPLER) return v;
    if (v.type == VT_VOID) {
        C->next_scalar_reg = mark;
        return v;
    }
    uint32_t n = cg_value_slots(v.type, v.vec_width, v.elem_bytes);
    if (n > 1) mark = (mark + 1u) & ~1u;
    if (!n || v.reg < mark || v.reg + n > C->next_scalar_reg) return v;
    if (v.reg != mark) {
        for (uint32_t i = 0; i < n; ++i)
            a740_isa_emit(&C->isa, a740_enc_mov_gpr(mark + i, A740_TYPE_U32, v.reg + i, A740_TYPE_U32, A740_FLAG_NONE));
        v.reg = mark;
    }
    C->next_scalar_reg = mark + n;
    return v;
}

static cl_var_t *cg_find_var(cg_ctx_t *C, const char *name, size_t len) {
    /* An inlined function only sees its own variables and file-scope
     * samplers. Caller registers may already have been reclaimed. */
    for (int i = (int)C->num_vars - 1; i >= 0; i--) {
        if ((uint32_t)i < C->scope_floor && (uint32_t)i >= C->sampler_count) continue;
        if (strlen(C->vars[i].name) == len && memcmp(C->vars[i].name, name, len) == 0)
            return &C->vars[i];
    }
    return NULL;
}

static int32_t cg_find_struct(const cg_ctx_t *C, const char *name, size_t len) {
    for (uint32_t i = 0; i < C->num_structs; i++) {
        if (strlen(C->structs[i].name) == len && memcmp(C->structs[i].name, name, len) == 0)
            return (int32_t)i;
    }
    return -1;
}

static const cl_typedef_t *cg_find_typedef(const cg_ctx_t *C, const char *name, size_t len) {
    for (uint32_t i = 0; i < C->num_typedefs; i++) {
        if (strlen(C->typedefs[i].alias) == len && memcmp(C->typedefs[i].alias, name, len) == 0)
            return &C->typedefs[i];
    }
    return NULL;
}

static const cl_helper_fn_t *cg_find_helper(const cg_ctx_t *C, const char *name, size_t len) {
    for (uint32_t i = 0; i < C->num_helpers; i++) {
        if (strlen(C->helpers[i].name) == len && memcmp(C->helpers[i].name, name, len) == 0)
            return &C->helpers[i];
    }
    return NULL;
}

static cl_var_t *cg_add_var(cg_ctx_t *C, const char *name, size_t len, val_type_t type, uint32_t vec_w) {
    if (C->num_vars >= CG_MAX_VARS) {
        log_appendf(C->log, "line %d: too many variables\n", C->L.cur.line);
        C->has_error = true;
        return NULL;
    }
    cl_var_t *v = &C->vars[C->num_vars++];
    memset(v, 0, sizeof(*v));
    size_t clen = len < sizeof(v->name) - 1u ? len : sizeof(v->name) - 1u;
    memcpy(v->name, name, clen);
    v->name[clen] = '\0';
    v->type = type;
    v->vec_width = vec_w ? vec_w : 1u;
    v->elem_type = type;
    v->elem_bytes = vt_is_64(type) ? 8u : 4u;
    v->struct_idx = -1;
    return v;
}

static uint32_t float_to_u32(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, 4);
    return u;
}

static expr_val_t cg_expr(cg_ctx_t *C);
static expr_val_t cg_unary(cg_ctx_t *C);
static void cg_stmt(cg_ctx_t *C);
static void cg_block(cg_ctx_t *C);

static void cg_cast_to(cg_ctx_t *C, expr_val_t *v, val_type_t dst_t) {
    if (v->type == dst_t || dst_t == VT_VOID || dst_t == VT_STRUCT || dst_t == VT_IMAGE || dst_t == VT_SAMPLER) return;
    /* Convert all lanes before the scalar cases below. Narrow integer
     * operands have already been extended to full registers by the load. */
    if (v->vec_width > 1 && ((v->type == VT_FLOAT && (dst_t == VT_INT || dst_t == VT_UINT)) ||
                            (dst_t == VT_FLOAT && (v->type == VT_INT || v->type == VT_UINT)))) {
        a740_type_t from = v->type == VT_FLOAT ? A740_TYPE_F32 : v->type == VT_INT ? A740_TYPE_S32 : A740_TYPE_U32;
        a740_type_t to = dst_t == VT_FLOAT ? A740_TYPE_F32 : dst_t == VT_INT ? A740_TYPE_S32 : A740_TYPE_U32;
        uint32_t dst = cg_alloc_reg(C, v->vec_width);
        for (uint32_t i = 0; i < v->vec_width; ++i)
            a740_isa_emit(&C->isa, a740_enc_mov_gpr(dst + i, to, v->reg + i, from, A740_FLAG_NONE));
        v->reg = dst;
        v->type = v->elem_type = dst_t;
        v->elem_bytes = 4;
        return;
    }
    /* 64-bit double conversions */
    if (dst_t == VT_DOUBLE) {
        uint32_t pair = cg_alloc_reg(C, 2);
        uint32_t t0 = cg_alloc_reg(C, 1), t1 = cg_alloc_reg(C, 1), t2 = cg_alloc_reg(C, 1);
        if (v->type == VT_FLOAT) {
            a740_emit_f64_from_f32(&C->isa, pair, pair + 1u, v->reg, t0, t1, t2);
        } else if (v->type == VT_INT || v->type == VT_UINT || v->type == VT_LONG || v->type == VT_ULONG) {
            uint32_t f = cg_alloc_reg(C, 1);
            a740_type_t st = (v->type == VT_UINT || v->type == VT_ULONG) ? A740_TYPE_U32 : A740_TYPE_S32;
            a740_isa_emit(&C->isa, a740_enc_mov_gpr(f, A740_TYPE_F32, v->reg, st, A740_FLAG_NONE));
            a740_emit_f64_from_f32(&C->isa, pair, pair + 1u, f, t0, t1, t2);
        }
        v->reg = pair;
        v->type = VT_DOUBLE;
        v->elem_bytes = 8u;
        return;
    }
    if (v->type == VT_DOUBLE) {
        uint32_t f = cg_alloc_reg(C, 1);
        uint32_t t0 = cg_alloc_reg(C, 1), t1 = cg_alloc_reg(C, 1), t2 = cg_alloc_reg(C, 1);
        a740_emit_f32_from_f64(&C->isa, f, v->reg, v->reg + 1u, t0, t1, t2);
        v->reg = f;
        v->type = VT_FLOAT;
        v->elem_bytes = 4u;
        if (dst_t == VT_FLOAT) return;
    }
    /* 32-bit <-> 64-bit integer conversions */
    if ((dst_t == VT_LONG || dst_t == VT_ULONG) && (v->type == VT_INT || v->type == VT_UINT || v->type == VT_FLOAT)) {
        if (v->type == VT_FLOAT) cg_cast_to(C, v, dst_t == VT_ULONG ? VT_UINT : VT_INT);
        uint32_t pair = cg_alloc_reg(C, 2);
        a740_isa_emit(&C->isa, a740_enc_mov_gpr(pair, A740_TYPE_U32, v->reg, A740_TYPE_U32, A740_FLAG_NONE));
        if (v->type == VT_INT) {
            a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_ASHR_B, pair + 1u, a740_gpr(v->reg), a740_imm_src(31u), A740_FLAG_NONE));
        } else {
            a740_isa_emit(&C->isa, a740_enc_mov_imm(pair + 1u, A740_TYPE_U32, 0u, A740_FLAG_NONE));
        }
        v->reg = pair;
        v->type = dst_t;
        v->elem_bytes = 8u;
        return;
    }
    if ((v->type == VT_LONG || v->type == VT_ULONG) && (dst_t == VT_INT || dst_t == VT_UINT || dst_t == VT_FLOAT)) {
        v->type = (v->type == VT_ULONG) ? VT_UINT : VT_INT;
        v->elem_bytes = 4u;
        if (dst_t != VT_FLOAT) { v->type = dst_t; return; }
    }
    if (v->type == VT_FLOAT && (dst_t == VT_INT || dst_t == VT_UINT)) {
        uint32_t r = cg_alloc_reg(C, 1);
        a740_type_t dt = (dst_t == VT_UINT) ? A740_TYPE_U32 : A740_TYPE_S32;
        a740_isa_emit(&C->isa, a740_enc_mov_gpr(r, dt, v->reg, A740_TYPE_F32, A740_FLAG_NONE));
        v->reg = r;
        v->type = dst_t;
    } else if ((v->type == VT_INT || v->type == VT_UINT) && dst_t == VT_FLOAT) {
        uint32_t r = cg_alloc_reg(C, 1);
        a740_type_t st = (v->type == VT_UINT) ? A740_TYPE_U32 : A740_TYPE_S32;
        a740_isa_emit(&C->isa, a740_enc_mov_gpr(r, A740_TYPE_F32, v->reg, st, A740_FLAG_NONE));
        v->reg = r;
        v->type = VT_FLOAT;
    } else {
        v->type = dst_t;
    }
}

static a740_type_t vt_to_isa_type(val_type_t t, uint32_t elem_bytes) {
    if (t == VT_FLOAT) return A740_TYPE_F32;
    if (t == VT_LONG || t == VT_ULONG || t == VT_DOUBLE) return A740_TYPE_U32;
    if (elem_bytes == 1u) return (t == VT_UINT) ? A740_TYPE_U8 : A740_TYPE_S8;
    if (elem_bytes == 2u) return (t == VT_UINT) ? A740_TYPE_U16 : A740_TYPE_S16;
    return (t == VT_UINT) ? A740_TYPE_U32 : A740_TYPE_S32;
}

/* Narrow vector lanes live in separate full registers. Sign-extend signed
 * lanes after truncation, including when reinterpreting a packed word. */
static void cg_extract_lane(cg_ctx_t *C, uint32_t dst, uint32_t src, uint32_t bits,
                            uint32_t lane, bool sign) {
    uint32_t left = 32u - bits * (lane + 1u);
    if (left) {
        a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_SHL_B, dst, a740_gpr(src), a740_imm_src(left), A740_FLAG_NONE));
        src = dst;
    }
    a740_isa_emit(&C->isa, a740_enc_cat2_2(sign ? A740_OPC_ASHR_B : A740_OPC_SHR_B,
                  dst, a740_gpr(src), a740_imm_src(32u - bits), A740_FLAG_NONE));
}

static uint32_t cg_pack_word(cg_ctx_t *C, expr_val_t in) {
    uint32_t word = in.reg;
    if (in.vec_width > 1u) {
        uint32_t bits = in.elem_bytes * 8u;
        word = cg_alloc_reg(C, 1);
        uint32_t tmp = cg_alloc_reg(C, 1);
        cg_extract_lane(C, word, in.reg, bits, 0, false);
        for (uint32_t i = 1; i < in.vec_width; i++) {
            cg_extract_lane(C, tmp, in.reg + i, bits, 0, false);
            a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_SHL_B, tmp, a740_gpr(tmp), a740_imm_src(i * bits), A740_FLAG_NONE));
            a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_OR_B, word, a740_gpr(word), a740_gpr(tmp), A740_FLAG_NONE));
        }
    }
    return word;
}

/* In merged mode hr1.z is the low half of reserved r0.w. Keep narrow
 * accesses at their exact byte width, even at the end of a buffer. Each
 * use completes before the scratch half-register can be reused. */
#define CG_NARROW_HREG (2u * A740_REG(0, 3))

static expr_val_t cg_load_if_mem(cg_ctx_t *C, expr_val_t v) {
    if (v.type == VT_PRIVATE_PTR) {
        log_appendf(C->log, "line %d: private pointer requires a dereference or inline helper\n", C->L.cur.line);
        C->has_error = true;
        return v;
    }
    if (v.indexed_count) {
        /* A small private array has no address in the GPU page tables.
         * Use a bounded mux of register values for a runtime subscript. */
        uint32_t dst = cg_alloc_reg(C, 1), cond = cg_alloc_reg(C, 1);
        a740_isa_emit(&C->isa, a740_enc_mov_gpr(dst, A740_TYPE_U32, v.reg, A740_TYPE_U32, A740_FLAG_NONE));
        for (uint32_t i = 1; i < v.indexed_count; i++) {
            a740_isa_emit(&C->isa, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_EQ, cond,
                           a740_gpr(v.index_reg), a740_imm_src(i), A740_FLAG_NONE));
            a740_isa_emit(&C->isa, a740_enc_cat3(A740_OPC_SEL_B32, dst, a740_gpr(v.reg + i),
                           a740_gpr(cond), a740_gpr(dst), A740_FLAG_NONE));
        }
        v.reg = dst;
        v.indexed_count = 0;
        v.lval_var = NULL;
    }
    if (!v.is_lval_mem) return v;
    if (v.elem_type == VT_STRUCT) return v; /* keep struct memory reference for .field access */
    uint32_t w = v.vec_width ? v.vec_width : 1u;
    uint32_t slots = vt_is_64(v.elem_type) ? (2u * w) : w;
    if (slots > 4 || (w > 1 && v.elem_bytes < 4 && w * v.elem_bytes != 4)) {
        log_appendf(C->log, "line %d: unsupported vector memory load (%u x %u bytes)\n", C->L.cur.line, w, v.elem_bytes);
        C->has_error = true;
        return v;
    }
    uint32_t dst = cg_alloc_reg(C, slots);
    a740_type_t it = vt_to_isa_type(v.elem_type, v.elem_bytes);
    /* A7xx byte/half memory instructions use half-register operands.
     * Read aligned packed words into a full register and unpack explicitly. */
    bool packed = v.elem_bytes < 4 && v.elem_bytes * w == 4;
    if (packed) { it = A740_TYPE_U32; slots = 1; }
    bool narrow = w == 1 && v.elem_bytes < 4 && (v.elem_type == VT_UINT || v.elem_type == VT_INT);
    uint32_t target = narrow ? CG_NARROW_HREG : dst;
    if (narrow) it = v.elem_bytes == 1 ? A740_TYPE_U8 : A740_TYPE_U16;
    if (v.is_local_mem) {
        a740_isa_emit(&C->isa, a740_enc_ldl(target, v.mem_off_reg, 0, it, slots, A740_FLAG_NONE));
    } else {
        a740_isa_emit(&C->isa, a740_enc_ldg_a(target, v.mem_base_reg, v.mem_off_reg, it, slots, A740_FLAG_NONE));
    }
    a740_isa_emit(&C->isa, a740_enc_nop(0, A740_FLAG_SY | A740_FLAG_SS));
    if (narrow) {
        a740_isa_emit(&C->isa, a740_enc_mov_gpr(dst, A740_TYPE_U32, target, A740_TYPE_U16, A740_FLAG_NONE));
        if (v.elem_type == VT_INT) cg_extract_lane(C, dst, dst, v.elem_bytes * 8u, 0, true);
    } else if (packed) {
        for (uint32_t i = w; i-- > 0; )
            cg_extract_lane(C, dst+i, dst, v.elem_bytes*8, i, v.elem_type == VT_INT);
    }
    v.reg = dst;
    v.type = v.elem_type;
    v.is_lval_mem = false;
    v.lval_var = NULL;
    return v;
}

/* A whole-struct transfer may require several LDG/STG instructions. Never
 * feed a register-backed aggregate to the memory-address lowering. */
static uint32_t cg_struct_offset(cg_ctx_t *C, uint32_t base, uint32_t bytes) {
    if (!bytes) return base;
    uint32_t t = cg_alloc_reg(C, 1);
    a740_isa_emit(&C->isa, a740_enc_mov_imm(t, A740_TYPE_U32, bytes, A740_FLAG_NONE));
    a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_ADD_U, t, a740_gpr(base), a740_gpr(t), A740_FLAG_NONE));
    return t;
}

static void cg_copy_struct(cg_ctx_t *C, int32_t idx, uint32_t dst, const expr_val_t *mem_dst, expr_val_t rhs) {
    if (idx < 0 || (uint32_t)idx >= C->num_structs || C->structs[idx].invalid_layout ||
        C->structs[idx].alignment < 4 || rhs.type != VT_STRUCT || rhs.struct_idx != idx || rhs.indexed_count ||
        rhs.elem_bytes != C->structs[idx].total_bytes || (rhs.elem_bytes & 3u) || rhs.elem_bytes > 720u) {
        log_appendf(C->log, "line %d: incompatible or unsupported aggregate copy\n", C->L.cur.line);
        C->has_error = true;
        return;
    }
    uint32_t words = rhs.elem_bytes / 4;
    if (mem_dst) dst = rhs.is_lval_mem ? cg_alloc_reg(C, words) : rhs.reg;
    if (C->has_error) return;
    uint32_t live = C->next_scalar_reg;
    if (rhs.is_lval_mem) {
        for (uint32_t i = 0; i < words; i += 4) {
            uint32_t n = words - i < 4 ? words - i : 4;
            uint32_t off = cg_struct_offset(C, rhs.mem_off_reg, i * 4);
            a740_isa_emit(&C->isa, rhs.is_local_mem ? a740_enc_ldl(dst+i, off, 0, A740_TYPE_U32, n, A740_FLAG_NONE)
                : a740_enc_ldg_a(dst+i, rhs.mem_base_reg, off, A740_TYPE_U32, n, A740_FLAG_NONE));
            a740_isa_emit(&C->isa, a740_enc_nop(0, A740_FLAG_SY | A740_FLAG_SS));
            C->next_scalar_reg = live;
        }
    } else if (dst != rhs.reg) {
        for (uint32_t i = 0; i < words; ++i)
            a740_isa_emit(&C->isa, a740_enc_mov_gpr(dst+i, A740_TYPE_U32, rhs.reg+i, A740_TYPE_U32, A740_FLAG_NONE));
    }
    if (mem_dst) {
        for (uint32_t i = 0; i < words; i += 4) {
            uint32_t n = words - i < 4 ? words - i : 4;
            uint32_t off = cg_struct_offset(C, mem_dst->mem_off_reg, i * 4);
            a740_isa_emit(&C->isa, mem_dst->is_local_mem ? a740_enc_stl(off, 0, dst+i, A740_TYPE_U32, n, A740_FLAG_NONE)
                : a740_enc_stg_a(mem_dst->mem_base_reg, off, dst+i, A740_TYPE_U32, n, A740_FLAG_NONE));
            a740_isa_emit(&C->isa, a740_enc_nop(0, A740_FLAG_SY | A740_FLAG_SS));
            C->next_scalar_reg = live;
        }
    }
}

static void cg_store_lval(cg_ctx_t *C, expr_val_t lhs, expr_val_t rhs) {
    if ((lhs.is_reg_element && lhs.read_only) || lhs.is_table_element || lhs.type == VT_PRIVATE_PTR || (lhs.is_lval_mem && (lhs.is_constant_ptr || lhs.read_only))) {
        log_appendf(C->log, "line %d: invalid private pointer or constant memory assignment\n", C->L.cur.line);
        C->has_error = true;
        return;
    }
    if (lhs.type == VT_STRUCT || rhs.type == VT_STRUCT) {
        if (lhs.type != VT_STRUCT || (!lhs.is_lval_mem && !lhs.lval_var) || lhs.read_only || lhs.indexed_count) {
            log_appendf(C->log, "line %d: invalid aggregate assignment\n", C->L.cur.line);
            C->has_error = true;
            return;
        }
        cg_copy_struct(C, lhs.struct_idx, lhs.reg, lhs.is_lval_mem ? &lhs : NULL, rhs);
        return;
    }
    rhs = cg_load_if_mem(C, rhs);
    if (lhs.is_lval_mem) {
        cg_cast_to(C, &rhs, lhs.elem_type);
        uint32_t w = lhs.vec_width ? lhs.vec_width : 1u;
        uint32_t slots = vt_is_64(lhs.elem_type) ? (2u * w) : w;
        if (slots > 4 || (w > 1 && lhs.elem_bytes < 4 && w * lhs.elem_bytes != 4) || w != rhs.vec_width) {
            log_appendf(C->log, "line %d: unsupported vector memory store (%u x %u bytes)\n", C->L.cur.line, w, lhs.elem_bytes);
            C->has_error = true;
            return;
        }
        a740_type_t it = vt_to_isa_type(lhs.elem_type, lhs.elem_bytes);
        if (lhs.elem_bytes < 4 && lhs.elem_bytes * w == 4) {
            rhs.elem_bytes = lhs.elem_bytes;
            rhs.reg = cg_pack_word(C, rhs);
            it = A740_TYPE_U32;
            slots = 1;
        } else if (w == 1 && lhs.elem_bytes < 4 && (lhs.elem_type == VT_UINT || lhs.elem_type == VT_INT)) {
            it = lhs.elem_bytes == 1 ? A740_TYPE_U8 : A740_TYPE_U16;
            a740_isa_emit(&C->isa, a740_enc_mov_gpr(CG_NARROW_HREG, A740_TYPE_U16, rhs.reg, A740_TYPE_U32, A740_FLAG_NONE));
            rhs.reg = CG_NARROW_HREG;
        }
        if (lhs.is_local_mem) {
            a740_isa_emit(&C->isa, a740_enc_stl(lhs.mem_off_reg, 0, rhs.reg, it, slots, A740_FLAG_NONE));
        } else {
            a740_isa_emit(&C->isa, a740_enc_stg_a(lhs.mem_base_reg, lhs.mem_off_reg, rhs.reg, it, slots, A740_FLAG_NONE));
        }
        /* Store sources remain live asynchronously. Do not recycle the
         * address, offset or value for the next statement until consumed. */
        a740_isa_emit(&C->isa, a740_enc_nop(0, A740_FLAG_SY | A740_FLAG_SS));
    } else if (lhs.lval_var) {
        if (((lhs.type == VT_GLOBAL_PTR || lhs.type == VT_LOCAL_PTR) && rhs.type != lhs.type) ||
            (lhs.type == VT_GLOBAL_PTR && lhs.lval_var->is_constant_ptr != rhs.is_constant_ptr)) {
            log_appendf(C->log, "line %d: incompatible pointer assignment\n", C->L.cur.line);
            C->has_error = true;
            return;
        }
        if ((lhs.type == VT_GLOBAL_PTR || lhs.type == VT_LOCAL_PTR) && rhs.read_only)
            lhs.lval_var->read_only = true;
        cg_cast_to(C, &rhs, lhs.type);
        if (lhs.indexed_count) {
            uint32_t cond = cg_alloc_reg(C, 1), src = rhs.reg;
            if (lhs.elem_bytes < 4u) {
                src = cg_alloc_reg(C, 1);
                cg_extract_lane(C, src, rhs.reg, lhs.elem_bytes * 8u, 0, lhs.type == VT_INT);
            }
            for (uint32_t i = 0; i < lhs.indexed_count; i++) {
                a740_isa_emit(&C->isa, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_EQ, cond,
                               a740_gpr(lhs.index_reg), a740_imm_src(i), A740_FLAG_NONE));
                a740_isa_emit(&C->isa, a740_enc_cat3(A740_OPC_SEL_B32, lhs.reg + i, a740_gpr(src),
                               a740_gpr(cond), a740_gpr(lhs.reg + i), A740_FLAG_NONE));
            }
            return;
        }
        uint32_t slots = vt_reg_slots(lhs.type, lhs.vec_width);
        uint32_t rslots = vt_reg_slots(rhs.type, rhs.vec_width);
        a740_type_t it = (lhs.type == VT_FLOAT) ? A740_TYPE_F32 : A740_TYPE_U32;
        /* Respect overlapping contiguous swizzles such as v.yzw = v.xyz. */
        bool reverse = lhs.is_reg_element && lhs.reg > rhs.reg && lhs.reg < rhs.reg + rslots;
        for (uint32_t j = 0; j < slots; j++) {
            uint32_t i = reverse ? slots - 1u - j : j;
            uint32_t src = rhs.reg + (i < rslots ? i : 0);
            uint32_t dst = (lhs.is_reg_element ? lhs.reg : lhs.lval_var->reg) + i;
            if ((lhs.type == VT_INT || lhs.type == VT_UINT) && (slots > 1 || lhs.is_reg_element) &&
                (lhs.lval_var->elem_bytes == 1 || lhs.lval_var->elem_bytes == 2)) {
                cg_extract_lane(C, dst, src, lhs.lval_var->elem_bytes * 8u, 0, lhs.type == VT_INT);
            } else {
                a740_isa_emit(&C->isa, a740_enc_mov_gpr(dst, it, src, it, A740_FLAG_NONE));
            }
        }
    }
}

static bool cg_enum_has_tag(const cg_ctx_t *C, token_t id) {
    for (uint32_t i = 0; i < C->num_enum_tags; ++i) {
        token_t t = C->enum_tags[i];
        if (t.len == id.len && !memcmp(t.start, id.start, t.len)) return true;
    }
    return false;
}

static const cl_enum_value_t *cg_find_enumerator(const cg_ctx_t *C, token_t id) {
    for (uint32_t i = 0; i < C->num_enum_values; ++i) {
        const cl_enum_value_t *e = &C->enum_values[i];
        if (e->name.len == id.len && !memcmp(e->name.start, id.start, id.len)) return e;
    }
    return NULL;
}

static bool parse_type_spec_ex(cg_ctx_t *C, val_type_t *out_t, uint32_t *out_bytes, uint32_t *out_vec,
                               int32_t *out_struct_idx, uint32_t *out_addr_qual, uint32_t *out_access_qual,
                               uint64_t *out_type_qual, bool *out_img_3d, char *type_name_out, size_t tn_cap) {
    *out_t = VT_INT;
    *out_bytes = 4u;
    *out_vec = 1u;
    if (out_struct_idx) *out_struct_idx = -1;
    if (out_addr_qual) *out_addr_qual = CL_KERNEL_ARG_ADDRESS_PRIVATE;
    if (out_access_qual) *out_access_qual = CL_KERNEL_ARG_ACCESS_NONE;
    if (out_type_qual) *out_type_qual = CL_KERNEL_ARG_TYPE_NONE;
    if (out_img_3d) *out_img_3d = false;
    if (type_name_out && tn_cap) type_name_out[0] = '\0';

    bool saw_type = false, have_base = false;
    bool is_unsigned = false;

    while (C->L.cur.kind == TOK_IDENT) {
        token_t t = C->L.cur;
        if (tok_eq(t, "__global") || tok_eq(t, "global")) {
            if (out_addr_qual) *out_addr_qual = CL_KERNEL_ARG_ADDRESS_GLOBAL;
            lex_advance(&C->L); continue;
        }
        if (tok_eq(t, "__local") || tok_eq(t, "local")) {
            if (out_addr_qual) *out_addr_qual = CL_KERNEL_ARG_ADDRESS_LOCAL;
            lex_advance(&C->L); continue;
        }
        if (tok_eq(t, "__constant") || tok_eq(t, "constant")) {
            if (out_addr_qual) *out_addr_qual = CL_KERNEL_ARG_ADDRESS_CONSTANT;
            lex_advance(&C->L); continue;
        }
        if (tok_eq(t, "__private") || tok_eq(t, "private")) {
            if (out_addr_qual) *out_addr_qual = CL_KERNEL_ARG_ADDRESS_PRIVATE;
            lex_advance(&C->L); continue;
        }
        if (tok_eq(t, "const") || tok_eq(t, "__const") || tok_eq(t, "__const__")) {
            if (out_type_qual) *out_type_qual |= CL_KERNEL_ARG_TYPE_CONST;
            lex_advance(&C->L); continue;
        }
        if (tok_eq(t, "restrict") || tok_eq(t, "__restrict") || tok_eq(t, "__restrict__")) {
            if (out_type_qual) *out_type_qual |= CL_KERNEL_ARG_TYPE_RESTRICT;
            lex_advance(&C->L); continue;
        }
        if (tok_eq(t, "volatile") || tok_eq(t, "__volatile__")) {
            if (out_type_qual) *out_type_qual |= CL_KERNEL_ARG_TYPE_VOLATILE;
            lex_advance(&C->L); continue;
        }
        if (tok_eq(t, "__read_only") || tok_eq(t, "read_only")) {
            if (out_access_qual) *out_access_qual = CL_KERNEL_ARG_ACCESS_READ_ONLY;
            lex_advance(&C->L); continue;
        }
        if (tok_eq(t, "__write_only") || tok_eq(t, "write_only")) {
            if (out_access_qual) *out_access_qual = CL_KERNEL_ARG_ACCESS_WRITE_ONLY;
            lex_advance(&C->L); continue;
        }
        if (tok_eq(t, "__read_write") || tok_eq(t, "read_write")) {
            if (out_access_qual) *out_access_qual = CL_KERNEL_ARG_ACCESS_READ_WRITE;
            lex_advance(&C->L); continue;
        }
        if (tok_eq(t, "static") || tok_eq(t, "inline") || tok_eq(t, "__inline") || tok_eq(t, "__inline__") || tok_eq(t, "extern")) {
            lex_advance(&C->L); continue;
        }
        if (have_base) break;
        if (tok_eq(t, "enum")) {
            token_t tag = lex_peek(&C->L);
            if (tag.kind != TOK_IDENT || !cg_enum_has_tag(C, tag)) return false;
            if (type_name_out && tn_cap) snprintf(type_name_out, tn_cap, "enum %.*s", (int)tag.len, tag.start);
            *out_t = VT_INT;
            saw_type = have_base = true;
            lex_advance(&C->L);
            lex_advance(&C->L);
            continue;
        }
        if (tok_eq(t, "struct") || tok_eq(t, "union")) {
            lex_advance(&C->L);
            if (C->L.cur.kind == TOK_IDENT) {
                int32_t sidx = cg_find_struct(C, C->L.cur.start, C->L.cur.len);
                if (sidx >= 0) {
                    *out_t = VT_STRUCT;
                    *out_bytes = C->structs[sidx].total_bytes;
                    *out_vec = 1u;
                    if (out_struct_idx) *out_struct_idx = sidx;
                    if (type_name_out && tn_cap) snprintf(type_name_out, tn_cap, "%s", C->structs[sidx].name);
                    saw_type = true;
                    lex_advance(&C->L);
                    break;
                }
            }
            break;
        }
        if (tok_eq(t, "unsigned")) {
            is_unsigned = true; saw_type = true; *out_t = VT_UINT;
            lex_advance(&C->L); continue;
        }
        if (tok_eq(t, "signed")) {
            is_unsigned = false; saw_type = true; *out_t = VT_INT;
            lex_advance(&C->L); continue;
        }

        /* Typedef lookup */
        const cl_typedef_t *td = cg_find_typedef(C, t.start, t.len);
        if (td) {
            *out_t = td->type;
            *out_bytes = td->elem_bytes;
            *out_vec = td->vec_width;
            if (out_struct_idx) *out_struct_idx = td->struct_idx;
            if (type_name_out && tn_cap) snprintf(type_name_out, tn_cap, "%s", td->alias);
            saw_type = true;
            lex_advance(&C->L);
            break;
        }
        /* Direct struct name (without 'struct' keyword) */
        int32_t sidx = cg_find_struct(C, t.start, t.len);
        if (sidx >= 0) {
            *out_t = VT_STRUCT;
            *out_bytes = C->structs[sidx].total_bytes;
            *out_vec = 1u;
            if (out_struct_idx) *out_struct_idx = sidx;
            if (type_name_out && tn_cap) snprintf(type_name_out, tn_cap, "%s", C->structs[sidx].name);
            saw_type = true;
            lex_advance(&C->L);
            break;
        }

        /* Scalar, vector, 64-bit, and image/sampler base types */
        static const struct { const char *n; val_type_t vt; uint32_t b; uint32_t w; } tbl[] = {
            {"void", VT_VOID, 0, 1}, {"bool", VT_UINT, 4, 1},
            {"char", VT_INT, 1, 1}, {"uchar", VT_UINT, 1, 1},
            {"short", VT_INT, 2, 1}, {"ushort", VT_UINT, 2, 1},
            {"int", VT_INT, 4, 1}, {"uint", VT_UINT, 4, 1},
            {"long", VT_LONG, 8, 1}, {"ulong", VT_ULONG, 8, 1},
            {"size_t", VT_ULONG, 8, 1}, {"ptrdiff_t", VT_LONG, 8, 1},
            {"intptr_t", VT_LONG, 8, 1}, {"uintptr_t", VT_ULONG, 8, 1},
            {"half", VT_FLOAT, 2, 1}, {"float", VT_FLOAT, 4, 1}, {"double", VT_DOUBLE, 8, 1},
            {"float2", VT_FLOAT, 4, 2}, {"float3", VT_FLOAT, 4, 3}, {"float4", VT_FLOAT, 4, 4},
            {"double2", VT_DOUBLE, 8, 2}, {"double4", VT_DOUBLE, 8, 4},
            {"int2", VT_INT, 4, 2}, {"int3", VT_INT, 4, 3}, {"int4", VT_INT, 4, 4},
            {"uint2", VT_UINT, 4, 2}, {"uint3", VT_UINT, 4, 3}, {"uint4", VT_UINT, 4, 4},
            {"long2", VT_LONG, 8, 2}, {"ulong2", VT_ULONG, 8, 2},
            {"uchar4", VT_UINT, 1, 4}, {"char4", VT_INT, 1, 4},
            {"short2", VT_INT, 2, 2}, {"ushort2", VT_UINT, 2, 2},
            {"short4", VT_INT, 2, 4}, {"ushort4", VT_UINT, 2, 4},
            {"uchar2", VT_UINT, 1, 2}, {"char2", VT_INT, 1, 2},
            {"uchar3", VT_UINT, 1, 3}, {"char3", VT_INT, 1, 3},
            {"short3", VT_INT, 2, 3}, {"ushort3", VT_UINT, 2, 3},
            {"float8", VT_FLOAT, 4, 8}, {"float16", VT_FLOAT, 4, 16},
            {"uint8", VT_UINT, 4, 8}, {"uint16", VT_UINT, 4, 16},
            {"int8", VT_INT, 4, 8}, {"int16", VT_INT, 4, 16},
            {"uchar8", VT_UINT, 1, 8}, {"uchar16", VT_UINT, 1, 16},
            {"char8", VT_INT, 1, 8}, {"char16", VT_INT, 1, 16},
            {"short8", VT_INT, 2, 8}, {"short16", VT_INT, 2, 16},
            {"ushort8", VT_UINT, 2, 8}, {"ushort16", VT_UINT, 2, 16},
            {"image1d_t", VT_IMAGE, 4, 1}, {"image2d_t", VT_IMAGE, 4, 1}, {"image3d_t", VT_IMAGE, 4, 1},
            {"image1d_buffer_t", VT_IMAGE, 4, 1}, {"image2d_array_t", VT_IMAGE, 4, 1},
            {"sampler_t", VT_SAMPLER, 4, 1},
        };
        bool matched = false;
        for (size_t i = 0; i < sizeof(tbl) / sizeof(tbl[0]); i++) {
            if (tok_eq(t, tbl[i].n)) {
                val_type_t vt = tbl[i].vt;
                if (is_unsigned && vt == VT_INT) vt = VT_UINT;
                else if (is_unsigned && vt == VT_LONG) vt = VT_ULONG;
                *out_t = vt;
                *out_bytes = tbl[i].b;
                *out_vec = tbl[i].w;
                if (out_img_3d && tok_eq(t, "image3d_t")) *out_img_3d = true;
                if (type_name_out && tn_cap) snprintf(type_name_out, tn_cap, "%s", tbl[i].n);
                saw_type = true;
                matched = true;
                lex_advance(&C->L);
                break;
            }
        }
        if (!matched) break;
        have_base = true;
    }
    return saw_type;
}

static bool parse_type_spec(cg_ctx_t *C, val_type_t *out_t, uint32_t *out_bytes, uint32_t *out_vec,
                            uint32_t *out_addr_qual, uint64_t *out_type_qual, char *type_name_out, size_t tn_cap) {
    return parse_type_spec_ex(C, out_t, out_bytes, out_vec, NULL, out_addr_qual, NULL, out_type_qual, NULL, type_name_out, tn_cap);
}

static const char *cg_ptr_space(val_type_t type, bool is_const) {
    if (type == VT_GLOBAL_PTR) return is_const ? "constant" : "global";
    if (type == VT_LOCAL_PTR) return "local";
    if (type == VT_PRIVATE_PTR) return "private";
    return "value";
}

static const char *cg_ptr_element(val_type_t type, uint32_t bytes) {
    switch (type) {
    case VT_INT: return bytes == 1 ? "char" : bytes == 2 ? "short" : "int";
    case VT_UINT: return bytes == 1 ? "uchar" : bytes == 2 ? "ushort" : "uint";
    case VT_LONG: return "long";
    case VT_ULONG: return "ulong";
    case VT_FLOAT: return bytes == 2 ? "half" : "float";
    case VT_DOUBLE: return "double";
    case VT_STRUCT: return "struct";
    default: return "other";
    }
}

/* A private pointer can alias an entire register-backed object or the suffix
 * beginning at a literal array index. It cannot escape into a GPU address. */
static uint32_t cg_alias_count(expr_val_t v) {
    const cl_var_t *var = v.lval_var;
    if (var && var->type == VT_STRUCT && !var->is_const_backed && !var->is_static_local &&
        !v.is_lval_mem && !v.indexed_count && v.reg >= var->reg && v.elem_type != VT_GLOBAL_PTR &&
        v.elem_type != VT_LOCAL_PTR && v.elem_type != VT_PRIVATE_PTR && v.elem_bytes >= 4 &&
        v.reg - var->reg + cg_value_slots(v.elem_type, v.vec_width, v.elem_bytes) <= var->elem_bytes / 4u) return 1;
    if (!var || var->is_const_backed || var->is_static_local || var->columns ||
        v.is_lval_mem || v.indexed_count || var->vec_width != v.vec_width ||
        var->type != v.elem_type || var->type < VT_INT || var->type > VT_DOUBLE ||
        v.reg < var->reg) return 0;
    uint32_t slots = cg_value_slots(var->type, var->vec_width, var->elem_bytes), offset = v.reg - var->reg;
    uint32_t count = var->private_count ? var->private_count : 1;
    if (offset % slots || offset / slots >= count) return 0;
    return count - offset / slots;
}

/* Compute the magnitude on the SFU. Determine parity in float space:
 * for an integral exponent, y/2 is fractional exactly when y is odd.
 * This also works beyond the range of a signed int conversion. */
static void cg_pow_lane(cg_ctx_t *C, uint32_t dst, uint32_t x, uint32_t y) {
    uint32_t live = C->next_scalar_reg;
    uint32_t ax = cg_alloc_reg(C, 1), ay = cg_alloc_reg(C, 1), mask = cg_alloc_reg(C, 1);
    uint32_t one = cg_alloc_reg(C, 1), inf = cg_alloc_reg(C, 1), zero = cg_alloc_reg(C, 1);
    uint32_t whole = cg_alloc_reg(C, 1), t = cg_alloc_reg(C, 1), u = cg_alloc_reg(C, 1);
    a740_isa_stream_t *s = &C->isa;
    a740_isa_emit(s, a740_enc_mov_imm(mask, A740_TYPE_U32, 0x7fffffffu, A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_mov_imm(one, A740_TYPE_U32, 0x3f800000u, A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_mov_imm(inf, A740_TYPE_U32, 0x7f800000u, A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_mov_imm(zero, A740_TYPE_U32, 0, A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_AND_B, ax, a740_gpr(x), a740_gpr(mask), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_AND_B, ay, a740_gpr(y), a740_gpr(mask), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat4(A740_OPC_LOG2, t, a740_gpr(ax), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MUL_F, t, a740_gpr(t), a740_gpr(y), A740_FLAG_SS));
    a740_isa_emit(s, a740_enc_cat4(A740_OPC_EXP2, dst, a740_gpr(t), A740_FLAG_NONE));
    /* Explicitly handle zero bases, even on devices that clamp log2(0). */
    a740_isa_emit(s, a740_enc_cat2_cmp(A740_OPC_CMPS_F, A740_COND_LT, t, a740_gpr(y), a740_gpr(zero), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat3(A740_OPC_SEL_B32, u, a740_gpr(inf), a740_gpr(t), a740_gpr(zero), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_EQ, t, a740_gpr(ax), a740_gpr(zero), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat3(A740_OPC_SEL_B32, dst, a740_gpr(u), a740_gpr(t), a740_gpr(dst), A740_FLAG_SS));
    a740_isa_emit(s, a740_enc_cat2_1(A740_OPC_TRUNC_F, whole, a740_gpr(y), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_cmp(A740_OPC_CMPS_F, A740_COND_EQ, whole, a740_gpr(whole), a740_gpr(y), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_mov_imm(t, A740_TYPE_U32, 0x3f000000u, A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MUL_F, t, a740_gpr(y), a740_gpr(t), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_1(A740_OPC_TRUNC_F, u, a740_gpr(t), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_cmp(A740_OPC_CMPS_F, A740_COND_NE, t, a740_gpr(t), a740_gpr(u), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_AND_B, t, a740_gpr(t), a740_gpr(whole), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_XOR_B, u, a740_gpr(ax), a740_gpr(x), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_XOR_B, u, a740_gpr(dst), a740_gpr(u), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat3(A740_OPC_SEL_B32, dst, a740_gpr(u), a740_gpr(t), a740_gpr(dst), A740_FLAG_NONE));
    /* A finite negative base with a fractional exponent returns NaN. */
    a740_isa_emit(s, a740_enc_cat2_cmp(A740_OPC_CMPS_F, A740_COND_LT, t, a740_gpr(x), a740_gpr(zero), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_LT, u, a740_gpr(ax), a740_gpr(inf), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_AND_B, t, a740_gpr(t), a740_gpr(u), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat3(A740_OPC_SEL_B32, t, a740_gpr(zero), a740_gpr(whole), a740_gpr(t), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MAX_U, u, a740_gpr(ax), a740_gpr(ay), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_GT, u, a740_gpr(u), a740_gpr(inf), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_OR_B, t, a740_gpr(t), a740_gpr(u), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_mov_imm(u, A740_TYPE_U32, 0x7fc00000u, A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat3(A740_OPC_SEL_B32, dst, a740_gpr(u), a740_gpr(t), a740_gpr(dst), A740_FLAG_NONE));
    /* pow(+1,y), pow(x,+/-0) and pow(-1,+/-infinity) are exactly one. */
    a740_isa_emit(s, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_EQ, t, a740_gpr(ax), a740_gpr(one), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_EQ, u, a740_gpr(ay), a740_gpr(inf), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_AND_B, t, a740_gpr(t), a740_gpr(u), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_EQ, u, a740_gpr(x), a740_gpr(one), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_OR_B, t, a740_gpr(t), a740_gpr(u), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_EQ, u, a740_gpr(ay), a740_gpr(zero), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_OR_B, t, a740_gpr(t), a740_gpr(u), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat3(A740_OPC_SEL_B32, dst, a740_gpr(one), a740_gpr(t), a740_gpr(dst), A740_FLAG_NONE));
    C->next_scalar_reg = live;
}

/* Emit OpenCL built-in function call */
/* By-value parameters may reuse their caller's registers when read only.
 * Reject overlapping private output aliases, address taking, mutations
 * through a component, and any ambiguous use of the parameter. */
static bool cg_can_borrow(const cl_helper_fn_t *fn, uint32_t param, const expr_val_t *args) {
    const expr_val_t *v = &args[param];
    if (v->is_lval_mem || v->indexed_count || !v->reg || v->type != fn->params[param].type) return false;
    uint32_t end = v->reg + cg_value_slots(v->type, v->vec_width, v->elem_bytes);
    for (uint32_t j = 0; j < fn->num_params; ++j) {
        if (fn->params[j].type != VT_PRIVATE_PTR) continue;
        const cl_var_t *root = args[j].lval_var;
        if (!root) return false;
        uint32_t size = cg_value_slots(root->type, root->vec_width, root->elem_bytes) *
                        (root->private_count ? root->private_count : 1u);
        if (v->reg < root->reg + size && root->reg < end) return false;
    }
    lexer_t L = fn->body_lex;
    int depth = 0;
    do {
        if (L.cur.kind == TOK_LBRACE) ++depth;
        if (L.cur.kind == TOK_RBRACE) --depth;
        if (L.cur.kind == TOK_AMP || L.cur.kind == TOK_INC || L.cur.kind == TOK_DEC) return false;
        if (tok_eq(L.cur, fn->params[param].name)) {
            lexer_t use = L;
            lex_advance(&use);
            while (use.cur.kind == TOK_DOT) {
                lex_advance(&use);
                if (use.cur.kind != TOK_IDENT) return false;
                lex_advance(&use);
            }
            while (use.cur.kind == TOK_RPAREN) lex_advance(&use);
            if (use.cur.kind == TOK_LBRACKET || use.cur.kind == TOK_DOT ||
                (use.cur.kind >= TOK_ASSIGN && use.cur.kind <= TOK_DEC)) return false;
        }
        lex_advance(&L);
    } while (depth > 0 && L.cur.kind != TOK_EOF);
    return depth == 0;
}

static expr_val_t cg_builtin_call(cg_ctx_t *C, const char *fname, size_t flen, expr_val_t *args, int nargs) {
    expr_val_t res;
    memset(&res, 0, sizeof(res));
    res.type = VT_UINT;
    res.vec_width = 1u;
    res.elem_bytes = 4u;

#define is_fn(s) (strlen(s) == flen && memcmp(fname, (s), flen) == 0)

    /* Work-item built-ins */
    if (is_fn("get_local_id") || is_fn("get_group_id") || is_fn("get_local_size") ||
        is_fn("get_global_size") || is_fn("get_num_groups") || is_fn("get_global_offset") ||
        is_fn("get_global_id")) {
        uint32_t dim = 0;
        /* Dim argument is usually 0, 1, or 2; evaluate static 0/1/2 if possible */
        (void)args; (void)nargs;
        /* In our AST-less direct emitter, check last emitted mov_imm if available */
        if (nargs >= 1 && C->isa.len > 0) {
            uint64_t prev = C->isa.insns[C->isa.len - 1u];
            if (((prev >> 61) == 1u) && (((prev >> 53) & 3u) == 2u)) {
                uint32_t imm = (uint32_t)(prev & 0xFFFFFFFFULL);
                if (imm <= 2u) dim = imm;
            }
        }
        uint32_t dst = cg_alloc_reg(C, 1);
        res.reg = dst;
        if (is_fn("get_local_id")) {
            a740_isa_emit(&C->isa, a740_enc_mov_gpr(dst, A740_TYPE_U32, A740_LOCAL_ID_X + dim, A740_TYPE_U32, A740_FLAG_NONE));
        } else if (is_fn("get_group_id")) {
            a740_isa_emit(&C->isa, a740_enc_mov_gpr(dst, A740_TYPE_U32, A740_SHARED_WGID_X + dim, A740_TYPE_U32, A740_FLAG_NONE));
        } else if (is_fn("get_local_size")) {
            a740_isa_emit(&C->isa, a740_enc_mov_const(dst, A740_TYPE_U32, A740_C_LOCAL_SIZE_X + dim, A740_TYPE_U32, A740_FLAG_NONE));
        } else if (is_fn("get_global_size")) {
            a740_isa_emit(&C->isa, a740_enc_mov_const(dst, A740_TYPE_U32, A740_C_GLOBAL_SIZE_X + dim, A740_TYPE_U32, A740_FLAG_NONE));
        } else if (is_fn("get_num_groups")) {
            a740_isa_emit(&C->isa, a740_enc_mov_const(dst, A740_TYPE_U32, A740_C_NUM_GROUPS_X + dim, A740_TYPE_U32, A740_FLAG_NONE));
        } else if (is_fn("get_global_offset")) {
            a740_isa_emit(&C->isa, a740_enc_mov_const(dst, A740_TYPE_U32, A740_C_GLOBAL_OFF_X + dim, A740_TYPE_U32, A740_FLAG_NONE));
        } else {
            /* get_global_id(d) = get_group_id(d) * get_local_size(d) + get_local_id(d) + get_global_offset(d) */
            uint32_t tmp_ls = cg_alloc_reg(C, 1);
            uint32_t tmp_gid = cg_alloc_reg(C, 1);
            a740_isa_emit(&C->isa, a740_enc_mov_const(tmp_ls, A740_TYPE_U32, A740_C_LOCAL_SIZE_X + dim, A740_TYPE_U32, A740_FLAG_NONE));
            a740_isa_emit(&C->isa, a740_enc_cat3(A740_OPC_MAD_U24, tmp_gid,
                                                 a740_gpr(A740_SHARED_WGID_X + dim),
                                                 a740_gpr(tmp_ls),
                                                 a740_gpr(A740_LOCAL_ID_X + dim),
                                                 A740_FLAG_NONE));
            a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_ADD_U, dst,
                                                   a740_gpr(tmp_gid),
                                                   a740_const_src(A740_C_GLOBAL_OFF_X + dim),
                                                   A740_FLAG_NONE));
        }
        return res;
    }

    if (is_fn("atan2") || is_fn("acos")) {
        bool acos_op = is_fn("acos");
        bool valid = nargs == (acos_op ? 1 : 2);
        for (int i = 0; valid && i < nargs; ++i)
            valid = args[i].vec_width == 1u && (args[i].type == VT_FLOAT || args[i].type == VT_INT || args[i].type == VT_UINT);
        if (!valid) {
            log_appendf(C->log, "line %d: invalid scalar argument to %.*s\n", C->L.cur.line, (int)flen, fname);
            C->has_error = true;
            return res;
        }
        res.type = res.elem_type = VT_FLOAT;
        res.reg = cg_alloc_reg(C, 1);
        uint32_t live = C->next_scalar_reg;
        expr_val_t x = cg_load_if_mem(C, args[acos_op ? 0 : 1]);
        cg_cast_to(C, &x, VT_FLOAT);
        uint32_t y, dst = res.reg;
        a740_isa_stream_t *s = &C->isa;
        uint32_t t = cg_alloc_reg(C, 1), u = cg_alloc_reg(C, 1), v = cg_alloc_reg(C, 1);
        if (acos_op) {
            /* acos(x) = atan2(sqrt((1-x)(1+x)), x). The factored product
             * preserves the residual for inputs adjacent to either endpoint. */
            y = cg_alloc_reg(C, 1);
            a740_isa_emit(s, a740_enc_mov_imm(t, A740_TYPE_F32, float_to_u32(1.0f), A740_FLAG_NONE));
            a740_src_t neg = a740_gpr(x.reg);
            neg.neg = true;
            a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_ADD_F, u, a740_gpr(t), neg, A740_FLAG_NONE));
            a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_ADD_F, v, a740_gpr(t), a740_gpr(x.reg), A740_FLAG_NONE));
            a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MUL_F, u, a740_gpr(u), a740_gpr(v), A740_FLAG_NONE));
            a740_isa_emit(s, a740_enc_cat4(A740_OPC_SQRT, y, a740_gpr(u), A740_FLAG_NONE));
        } else {
            expr_val_t ay = cg_load_if_mem(C, args[0]);
            cg_cast_to(C, &ay, VT_FLOAT);
            y = ay.reg;
        }
        uint32_t hi = cg_alloc_reg(C, 1), lo = cg_alloc_reg(C, 1), swap = cg_alloc_reg(C, 1);
        uint32_t r = cg_alloc_reg(C, 1), z = cg_alloc_reg(C, 1);
        a740_isa_emit(s, a740_enc_mov_imm(t, A740_TYPE_U32, 0x7fffffffu, A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_AND_B, u, a740_gpr(y), a740_gpr(t), A740_FLAG_SS));
        a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_AND_B, v, a740_gpr(x.reg), a740_gpr(t), A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_GT, swap, a740_gpr(u), a740_gpr(v), A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MAX_U, hi, a740_gpr(u), a740_gpr(v), A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MIN_U, lo, a740_gpr(u), a740_gpr(v), A740_FLAG_NONE));
        /* Scale by a shared exact power of two to avoid overflowing the
         * reciprocal or flushing it to zero for large finite magnitudes. */
        a740_isa_emit(s, a740_enc_mov_imm(t, A740_TYPE_U32, 0x7f800000u, A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_AND_B, u, a740_gpr(hi), a740_gpr(t), A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_mov_imm(t, A740_TYPE_U32, 1u << 23, A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MAX_U, u, a740_gpr(u), a740_gpr(t), A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_mov_imm(t, A740_TYPE_U32, 253u << 23, A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MIN_U, u, a740_gpr(u), a740_gpr(t), A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_mov_imm(t, A740_TYPE_U32, 254u << 23, A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_SUB_U, u, a740_gpr(t), a740_gpr(u), A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MUL_F, v, a740_gpr(hi), a740_gpr(u), A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MUL_F, t, a740_gpr(lo), a740_gpr(u), A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_cat4(A740_OPC_RCP, u, a740_gpr(v), A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MUL_F, r, a740_gpr(t), a740_gpr(u), A740_FLAG_SS));
        /* For two infinite magnitudes the diagonal ratio is 1. For a zero
         * numerator (including atan2(0,0)) the unsigned angle starts at 0. */
        a740_isa_emit(s, a740_enc_mov_imm(t, A740_TYPE_U32, 0x7f800000u, A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_mov_imm(v, A740_TYPE_U32, 0, A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_EQ, u, a740_gpr(hi), a740_gpr(t), A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_cat3(A740_OPC_SEL_B32, r, a740_gpr(v), a740_gpr(u), a740_gpr(r), A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_EQ, u, a740_gpr(lo), a740_gpr(t), A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_mov_imm(t, A740_TYPE_F32, float_to_u32(1.0f), A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_cat3(A740_OPC_SEL_B32, r, a740_gpr(t), a740_gpr(u), a740_gpr(r), A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_EQ, u, a740_gpr(lo), a740_gpr(v), A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_cat3(A740_OPC_SEL_B32, r, a740_gpr(v), a740_gpr(u), a740_gpr(r), A740_FLAG_NONE));
        /* Chebyshev interpolation of (atan(sqrt(z))-sqrt(z))/z^(3/2)
         * on [0,1] at the ten roots of T10(2z-1), in descending powers. */
        static const float coeff[] = {
            0.001488691855f, -0.0091446293584f, 0.026305000297f, -0.048960513121f,
            0.070319141892f, -0.089318267522f, 0.11088261622f, -0.14284003794f,
            0.19999949321f, -0.33333333081f
        };
        a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MUL_F, z, a740_gpr(r), a740_gpr(r), A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_mov_imm(dst, A740_TYPE_F32, float_to_u32(coeff[0]), A740_FLAG_NONE));
        for (size_t i = 1; i < sizeof(coeff)/sizeof(coeff[0]); ++i) {
            a740_isa_emit(s, a740_enc_mov_imm(t, A740_TYPE_F32, float_to_u32(coeff[i]), A740_FLAG_NONE));
            a740_isa_emit(s, a740_enc_cat3(A740_OPC_MAD_F32, dst, a740_gpr(dst), a740_gpr(z), a740_gpr(t), A740_FLAG_NONE));
        }
        a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MUL_F, dst, a740_gpr(dst), a740_gpr(z), A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_cat3(A740_OPC_MAD_F32, dst, a740_gpr(dst), a740_gpr(r), a740_gpr(r), A740_FLAG_NONE));
        /* Restore the octant, quadrant and y sign, including signed zeros. */
        a740_src_t neg = a740_gpr(dst);
        neg.neg = true;
        a740_isa_emit(s, a740_enc_mov_imm(t, A740_TYPE_F32, float_to_u32(1.5707963267948966f), A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_ADD_F, u, a740_gpr(t), neg, A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_cat3(A740_OPC_SEL_B32, dst, a740_gpr(u), a740_gpr(swap), a740_gpr(dst), A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_mov_imm(t, A740_TYPE_F32, float_to_u32(3.1415926535897932f), A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_ADD_F, u, a740_gpr(t), neg, A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_SHR_B, v, a740_gpr(x.reg), a740_imm_src(31), A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_cat3(A740_OPC_SEL_B32, dst, a740_gpr(u), a740_gpr(v), a740_gpr(dst), A740_FLAG_NONE));
        if (!acos_op) {
            a740_isa_emit(s, a740_enc_mov_imm(t, A740_TYPE_U32, 0x80000000u, A740_FLAG_NONE));
            a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_AND_B, u, a740_gpr(y), a740_gpr(t), A740_FLAG_NONE));
            a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_OR_B, dst, a740_gpr(dst), a740_gpr(u), A740_FLAG_NONE));
        }
        a740_isa_emit(s, a740_enc_mov_imm(t, A740_TYPE_U32, acos_op ? 0x3f800000u : 0x7f800000u, A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_GT, u, a740_gpr(hi), a740_gpr(t), A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_mov_imm(t, A740_TYPE_U32, 0x7fc00000u, A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_cat3(A740_OPC_SEL_B32, dst, a740_gpr(t), a740_gpr(u), a740_gpr(dst), A740_FLAG_NONE));
        C->next_scalar_reg = live;
        return res;
    }

    if (is_fn("get_work_dim")) {
        res.reg = cg_alloc_reg(C, 1);
        a740_isa_emit(&C->isa, a740_enc_mov_const(res.reg, A740_TYPE_U32, A740_C_WORK_DIM, A740_TYPE_U32, A740_FLAG_NONE));
        return res;
    }

    if (is_fn("barrier") || is_fn("work_group_barrier")) {
        C->kern->uses_barrier = true;
        a740_isa_emit(&C->isa, a740_enc_bar(true, true, true, true, A740_FLAG_NONE));
        a740_isa_emit(&C->isa, a740_enc_nop(0, A740_FLAG_SY | A740_FLAG_SS));
        res.type = VT_VOID;
        return res;
    }

    if (is_fn("mem_fence") || is_fn("read_mem_fence") || is_fn("write_mem_fence")) {
        C->kern->uses_barrier = true;
        a740_isa_emit(&C->isa, a740_enc_fence(true, true, true, true, A740_FLAG_NONE));
        a740_isa_emit(&C->isa, a740_enc_nop(0, A740_FLAG_SY | A740_FLAG_SS));
        res.type = VT_VOID;
        return res;
    }

    /* OpenCL Image Built-ins (A740 cat5 sam/isam & cat6 stib.b + constant RAM dims) */
    if (nargs >= 1 && (is_fn("get_image_width") || is_fn("get_image_height") || is_fn("get_image_depth"))) {
        uint32_t off = is_fn("get_image_height") ? 1u : (is_fn("get_image_depth") ? 2u : 0u);
        res.type = VT_INT;
        res.reg = cg_alloc_reg(C, 1);
        a740_isa_emit(&C->isa, a740_enc_mov_const(res.reg, A740_TYPE_U32, args[0].const_scalar + off, A740_TYPE_U32, A740_FLAG_NONE));
        return res;
    }
    if (nargs >= 3 && (is_fn("read_imagef") || is_fn("read_imagei") || is_fn("read_imageui"))) {
        expr_val_t img = args[0];
        expr_val_t smp = args[1];
        expr_val_t coord = cg_load_if_mem(C, args[2]);
        a740_type_t it = is_fn("read_imagef") ? A740_TYPE_F32 : (is_fn("read_imagei") ? A740_TYPE_S32 : A740_TYPE_U32);
        res.type = is_fn("read_imagef") ? VT_FLOAT : (is_fn("read_imagei") ? VT_INT : VT_UINT);
        res.elem_type = res.type;
        res.vec_width = 4u;
        res.reg = cg_alloc_reg(C, 4);
        if (coord.type == VT_FLOAT) {
            a740_isa_emit(&C->isa, a740_enc_sam(res.reg, coord.reg, img.hw_slot, smp.hw_slot, it, 0xFu, img.is_image_3d, A740_FLAG_NONE));
        } else {
            a740_isa_emit(&C->isa, a740_enc_isam(res.reg, coord.reg, img.hw_slot, smp.hw_slot, it, 0xFu, img.is_image_3d, A740_FLAG_NONE));
        }
        a740_isa_emit(&C->isa, a740_enc_nop(0, A740_FLAG_SY | A740_FLAG_SS));
        return res;
    }
    if (nargs >= 3 && (is_fn("write_imagef") || is_fn("write_imagei") || is_fn("write_imageui"))) {
        expr_val_t img = args[0];
        expr_val_t coord = cg_load_if_mem(C, args[1]);
        expr_val_t val = cg_load_if_mem(C, args[2]);
        a740_type_t it = is_fn("write_imagef") ? A740_TYPE_F32 : (is_fn("write_imagei") ? A740_TYPE_S32 : A740_TYPE_U32);
        a740_isa_emit(&C->isa, a740_enc_stib(img.hw_slot, coord.reg, val.reg, it, img.is_image_3d ? 3u : 2u, 4u, A740_FLAG_NONE));
        a740_isa_emit(&C->isa, a740_enc_nop(0, A740_FLAG_SY | A740_FLAG_SS));
        res.type = VT_VOID;
        return res;
    }

    /* Keep one full register per component, including uchar and short. */
    if (flen > 8 && !memcmp(fname, "convert_", 8)) {
        static const struct { const char *name; val_type_t type; unsigned bytes; } dest[] = {
            {"float", VT_FLOAT, 4}, {"uint", VT_UINT, 4}, {"int", VT_INT, 4},
            {"uchar", VT_UINT, 1}, {"char", VT_INT, 1}, {"ushort", VT_UINT, 2}, {"short", VT_INT, 2}
        };
        unsigned width = 1, bytes = 0;
        val_type_t type = VT_VOID;
        size_t at = 8;
        for (size_t i = 0; i < sizeof(dest)/sizeof(dest[0]); ++i) {
            size_t n = strlen(dest[i].name);
            if (flen >= at+n && !memcmp(fname+at, dest[i].name, n)) {
                type = dest[i].type; bytes = dest[i].bytes; at += n; break;
            }
        }
        if (at + 2 <= flen && !memcmp(fname + at, "16", 2)) { width = 16; at += 2; }
        else if (at < flen && ((fname[at] >= '2' && fname[at] <= '4') || fname[at] == '8'))
            width = (unsigned)(fname[at++]-'0');
        bool sat = flen >= at+4 && !memcmp(fname+at, "_sat", 4);
        if (sat) at += 4;
        bool rte = flen == at+4 && !memcmp(fname+at, "_rte", 4);
        bool rtz = flen == at+4 && !memcmp(fname+at, "_rtz", 4);
        if (nargs != 1 || args[0].vec_width != width || !bytes || (at != flen && !rte && !rtz) ||
            (sat && bytes == 4) || (rtz && type == VT_FLOAT) ||
            (args[0].type != VT_UINT && args[0].type != VT_INT && args[0].type != VT_FLOAT)) {
            log_appendf(C->log, "line %d: invalid operand or mode for %.*s (width %u, got %u)\n",
                        C->L.cur.line, (int)flen, fname, width, nargs ? args[0].vec_width : 0u);
            C->has_error = true;
            return res;
        }
        expr_val_t in = cg_load_if_mem(C, args[0]);
        res.type = res.elem_type = type;
        res.vec_width = width;
        res.elem_bytes = bytes;
        res.reg = cg_alloc_reg(C, width);
        uint32_t live = C->next_scalar_reg;
        for (unsigned i = 0; i < width; ++i) {
            expr_val_t lane = in;
            lane.vec_width = 1; lane.reg += i;
            if (sat) {
                bool fp = in.type == VT_FLOAT, u = in.type == VT_UINT;
                int32_t low = type == VT_UINT || u ? 0 : -(1 << (bytes*8-1));
                int32_t high = (1 << (bytes*8-(type==VT_INT))) - 1;
                uint32_t l = cg_alloc_reg(C, 1), h = cg_alloc_reg(C, 1), t = cg_alloc_reg(C, 1);
                a740_isa_emit(&C->isa, a740_enc_mov_imm(l, A740_TYPE_U32, fp ? float_to_u32((float)low) : (uint32_t)low, A740_FLAG_NONE));
                a740_isa_emit(&C->isa, a740_enc_mov_imm(h, A740_TYPE_U32, fp ? float_to_u32((float)high) : (uint32_t)high, A740_FLAG_NONE));
                if (fp) {
                    uint32_t test = cg_alloc_reg(C, 1);
                    a740_isa_emit(&C->isa, a740_enc_cat2_cmp(A740_OPC_CMPS_F, A740_COND_EQ, test, a740_gpr(lane.reg), a740_gpr(lane.reg), A740_FLAG_NONE));
                    a740_isa_emit(&C->isa, a740_enc_mov_imm(t, A740_TYPE_U32, 0, A740_FLAG_NONE));
                    a740_isa_emit(&C->isa, a740_enc_cat3(A740_OPC_SEL_B32, t, a740_gpr(lane.reg), a740_gpr(test), a740_gpr(t), A740_FLAG_NONE));
                    lane.reg = t;
                }
                a740_isa_emit(&C->isa, a740_enc_cat2_2(fp ? A740_OPC_MAX_F : u ? A740_OPC_MAX_U : A740_OPC_MAX_S, t, a740_gpr(lane.reg), a740_gpr(l), A740_FLAG_NONE));
                a740_isa_emit(&C->isa, a740_enc_cat2_2(fp ? A740_OPC_MIN_F : u ? A740_OPC_MIN_U : A740_OPC_MIN_S, t, a740_gpr(t), a740_gpr(h), A740_FLAG_NONE));
                lane.reg = t;
            }
            if (lane.type == VT_FLOAT && type != VT_FLOAT) {
                uint32_t t = cg_alloc_reg(C, 1);
                a740_isa_emit(&C->isa, a740_enc_cat2_1(rte ? A740_OPC_RNDNE_F : A740_OPC_TRUNC_F, t, a740_gpr(lane.reg), A740_FLAG_NONE));
                lane.reg = t;
            }
            cg_cast_to(C, &lane, type);
            if (bytes < 4) cg_extract_lane(C, res.reg+i, lane.reg, bytes*8, 0, type == VT_INT);
            else a740_isa_emit(&C->isa, a740_enc_mov_gpr(res.reg+i, A740_TYPE_U32, lane.reg, A740_TYPE_U32, A740_FLAG_NONE));
            C->next_scalar_reg = live;
        }
        return res;
    }

    /* Scalar lowering for component-wise math. Compute each lane before
     * recycling temporaries, with scalar bounds broadcast across the vector. */
    if (nargs >= 1 && nargs <= 3 && (args[0].vec_width > 1 ||
        (nargs == 2 && args[1].vec_width > 1 &&
         (is_fn("min") || is_fn("max") || is_fn("fmin") || is_fn("fmax")))) &&
        (is_fn("clamp") || is_fn("min") || is_fn("max") || is_fn("fmin") || is_fn("fmax") ||
         is_fn("fma") || is_fn("mad") || is_fn("round") || is_fn("floor") || is_fn("ceil") ||
         is_fn("trunc") || is_fn("fabs") || is_fn("sqrt") || is_fn("rsqrt") || is_fn("exp") ||
         is_fn("exp2") || is_fn("log") || is_fn("log2") || is_fn("sin") || is_fn("cos"))) {
        unsigned w = args[0].vec_width > 1 ? args[0].vec_width : args[1].vec_width;
        expr_val_t input[3];
        for (int j = 0; j < nargs; ++j) {
            input[j] = cg_load_if_mem(C, args[j]);
            if ((input[j].vec_width != 1 && input[j].vec_width != w) ||
                (input[j].type != VT_FLOAT && input[j].type != VT_UINT && input[j].type != VT_INT)) {
                log_appendf(C->log, "line %d: incompatible vector for %.*s\n", C->L.cur.line, (int)flen, fname);
                C->has_error = true;
                return res;
            }
        }
        res.reg = cg_alloc_reg(C, w); res.vec_width = w;
        uint32_t live = C->next_scalar_reg;
        for (unsigned i = 0; i < w; ++i) {
            expr_val_t lane[3];
            for (int j = 0; j < nargs; ++j) {
                lane[j] = input[j];
                if (lane[j].vec_width > 1) lane[j].reg += i;
                lane[j].vec_width = 1;
            }
            expr_val_t y = cg_builtin_call(C, fname, flen, lane, nargs);
            if (C->has_error) return res;
            res.type = res.elem_type = y.type;
            a740_isa_emit(&C->isa, a740_enc_mov_gpr(res.reg+i, A740_TYPE_U32, y.reg, A740_TYPE_U32, A740_FLAG_NONE));
            C->next_scalar_reg = live;
        }
        return res;
    }

    /* Extra integer/bit/vector OpenCL built-ins */
    if (nargs >= 1 && (is_fn("clz") || is_fn("popcount"))) {
        expr_val_t a0 = cg_load_if_mem(C, args[0]);
        res.type = a0.type;
        res.reg = cg_alloc_reg(C, 1);
        a740_isa_emit(&C->isa, a740_enc_cat2_1(is_fn("clz") ? A740_OPC_CLZ_B : A740_OPC_CBITS_B,
                                               res.reg, a740_gpr(a0.reg), A740_FLAG_NONE));
        return res;
    }
    if (nargs >= 2 && is_fn("dot")) {
        expr_val_t a0 = cg_load_if_mem(C, args[0]);
        expr_val_t a1 = cg_load_if_mem(C, args[1]);
        uint32_t w = a0.vec_width > 1u ? a0.vec_width : 1u;
        res.type = VT_FLOAT;
        res.reg = cg_alloc_reg(C, 1);
        a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_MUL_F, res.reg, a740_gpr(a0.reg), a740_gpr(a1.reg), A740_FLAG_NONE));
        for (uint32_t k = 1; k < w; k++) {
            a740_isa_emit(&C->isa, a740_enc_cat3(A740_OPC_MAD_F32, res.reg,
                                                 a740_gpr(a0.reg + k), a740_gpr(a1.reg + k), a740_gpr(res.reg), A740_FLAG_NONE));
        }
        return res;
    }
    if (nargs >= 2 && is_fn("mul24")) {
        expr_val_t a0 = cg_load_if_mem(C, args[0]);
        expr_val_t a1 = cg_load_if_mem(C, args[1]);
        res.type = a0.type;
        res.reg = cg_alloc_reg(C, 1);
        a740_isa_emit(&C->isa, a740_enc_cat2_2(a0.type == VT_UINT ? A740_OPC_MUL_U24 : A740_OPC_MUL_S24,
                                               res.reg, a740_gpr(a0.reg), a740_gpr(a1.reg), A740_FLAG_NONE));
        return res;
    }
    if (nargs >= 3 && is_fn("mad24")) {
        expr_val_t a0 = cg_load_if_mem(C, args[0]);
        expr_val_t a1 = cg_load_if_mem(C, args[1]);
        expr_val_t a2 = cg_load_if_mem(C, args[2]);
        res.type = a0.type;
        res.reg = cg_alloc_reg(C, 1);
        a740_isa_emit(&C->isa, a740_enc_cat3(a0.type == VT_UINT ? A740_OPC_MAD_U24 : A740_OPC_MAD_S24,
                                             res.reg, a740_gpr(a0.reg), a740_gpr(a1.reg), a740_gpr(a2.reg), A740_FLAG_NONE));
        return res;
    }

    if (is_fn("mix") || is_fn("ldexp") || is_fn("pow")) {
        const bool mix = is_fn("mix"), scale = is_fn("ldexp");
        unsigned w = nargs ? args[0].vec_width : 0u;
        bool ok = w && w <= 16 && nargs == (mix ? 3 : 2);
        for (int i = 0; ok && i < nargs; ++i) {
            bool integer = args[i].type == VT_INT || args[i].type == VT_UINT;
            ok = (args[i].vec_width == w || (i == nargs-1 && args[i].vec_width == 1)) &&
                 (scale && i == 1 ? integer : ((args[i].type == VT_FLOAT && args[i].elem_bytes == 4) ||
                                               (integer && args[i].vec_width == 1)));
        }
        if (!ok) {
            log_appendf(C->log, "line %d: incompatible operands for %.*s\n", C->L.cur.line, (int)flen, fname);
            C->has_error = true;
            return res;
        }
        res.type = res.elem_type = VT_FLOAT;
        res.vec_width = w;
        res.reg = cg_alloc_reg(C, w);
        uint32_t live = C->next_scalar_reg;
        expr_val_t in[3];
        for (int i = 0; i < nargs; ++i) {
            in[i] = cg_load_if_mem(C, args[i]);
            if (!scale || i != 1) cg_cast_to(C, &in[i], VT_FLOAT);
        }
        uint32_t mark = C->next_scalar_reg;
        a740_isa_stream_t *s = &C->isa;
        for (unsigned i = 0; i < w; ++i) {
            uint32_t x = in[0].reg+i, y = in[1].reg+(in[1].vec_width == 1 ? 0 : i), dst = res.reg+i;
            if (mix) {
                uint32_t factor = in[2].reg+(in[2].vec_width == 1 ? 0 : i);
                a740_src_t neg = a740_gpr(x);
                neg.neg = true;
                a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_ADD_F, dst, a740_gpr(y), neg, A740_FLAG_NONE));
                a740_isa_emit(s, a740_enc_cat3(A740_OPC_MAD_F32, dst, a740_gpr(dst), a740_gpr(factor), a740_gpr(x), A740_FLAG_NONE));
            } else if (scale) {
                /* A normal power-of-two factor has exponent [-126,127].
                 * Three exact stages cover the entire binary32 range. */
                uint32_t low = cg_alloc_reg(C, 1), high = cg_alloc_reg(C, 1);
                uint32_t part = cg_alloc_reg(C, 1), rest = cg_alloc_reg(C, 1);
                a740_isa_emit(s, a740_enc_mov_imm(low, A740_TYPE_U32, (uint32_t)-126, A740_FLAG_NONE));
                a740_isa_emit(s, a740_enc_mov_imm(high, A740_TYPE_U32, 127, A740_FLAG_NONE));
                for (unsigned j = 0; j < 3; ++j) {
                    uint32_t exponent = j ? rest : y;
                    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MAX_S, part, a740_gpr(exponent), a740_gpr(low), A740_FLAG_NONE));
                    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MIN_S, part, a740_gpr(part), a740_gpr(high), A740_FLAG_NONE));
                    if (j < 2) a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_SUB_U, rest, a740_gpr(exponent), a740_gpr(part), A740_FLAG_NONE));
                    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_ADD_U, part, a740_gpr(part), a740_gpr(high), A740_FLAG_NONE));
                    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_SHL_B, part, a740_gpr(part), a740_imm_src(23), A740_FLAG_NONE));
                    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MUL_F, dst, a740_gpr(j ? dst : x), a740_gpr(part), A740_FLAG_NONE));
                }
            } else cg_pow_lane(C, dst, x, y);
            C->next_scalar_reg = mark;
        }
        C->next_scalar_reg = live;
        return res;
    }
    if (is_fn("select")) {
        /* OpenCL tests the most significant bit of each vector mask lane,
         * but any nonzero scalar mask selects the second value. */
        if (nargs != 3 || !args[0].vec_width || args[0].vec_width != args[1].vec_width ||
            args[0].vec_width != args[2].vec_width || args[0].type != args[1].type ||
            (args[0].type != VT_INT && args[0].type != VT_UINT && args[0].type != VT_FLOAT) ||
            (args[2].type != VT_INT && args[2].type != VT_UINT) ||
            args[0].elem_bytes != args[1].elem_bytes || args[0].elem_bytes != args[2].elem_bytes ||
            (args[0].elem_bytes != 1 && args[0].elem_bytes != 2 && args[0].elem_bytes != 4) ||
            (args[0].type == VT_FLOAT && args[0].elem_bytes != 4)) {
            log_appendf(C->log, "line %d: incompatible select values or integer mask\n", C->L.cur.line);
            C->has_error = true;
            return res;
        }
        res.type = res.elem_type = args[0].type;
        res.vec_width = args[0].vec_width;
        res.elem_bytes = args[0].elem_bytes;
        res.reg = cg_alloc_reg(C, res.vec_width);
        uint32_t live = C->next_scalar_reg;
        expr_val_t a = cg_load_if_mem(C, args[0]), b = cg_load_if_mem(C, args[1]), m = cg_load_if_mem(C, args[2]);
        uint32_t cond = cg_alloc_reg(C, 1);
        for (uint32_t i = 0; i < res.vec_width; ++i) {
            if (res.vec_width == 1)
                a740_isa_emit(&C->isa, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_NE, cond,
                              a740_gpr(m.reg), a740_imm_src(0), A740_FLAG_NONE));
            else {
                a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_SHR_B, cond, a740_gpr(m.reg+i),
                              a740_imm_src(8u * res.elem_bytes - 1u), A740_FLAG_NONE));
                if (res.elem_bytes < 4u)
                    a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_AND_B, cond, a740_gpr(cond), a740_imm_src(1), A740_FLAG_NONE));
            }
            a740_isa_emit(&C->isa, a740_enc_cat3(A740_OPC_SEL_B32, res.reg+i, a740_gpr(b.reg+i),
                          a740_gpr(cond), a740_gpr(a.reg+i), A740_FLAG_NONE));
        }
        C->next_scalar_reg = live;
        return res;
    }
    if (is_fn("cross")) {
        if (nargs != 2 || (args[0].vec_width != 3 && args[0].vec_width != 4) ||
            args[0].vec_width != args[1].vec_width || args[0].type != VT_FLOAT || args[1].type != VT_FLOAT ||
            args[0].elem_bytes != 4 || args[1].elem_bytes != 4) {
            log_appendf(C->log, "line %d: cross requires two matching float3 or float4 values\n", C->L.cur.line);
            C->has_error = true;
            return res;
        }
        res.type = res.elem_type = VT_FLOAT;
        res.vec_width = args[0].vec_width;
        res.reg = cg_alloc_reg(C, res.vec_width);
        uint32_t live = C->next_scalar_reg;
        expr_val_t a = cg_load_if_mem(C, args[0]), b = cg_load_if_mem(C, args[1]);
        uint32_t t = cg_alloc_reg(C, 1);
        for (unsigned i = 0; i < 3; ++i) {
            unsigned j = (i+1) % 3, k = (i+2) % 3;
            a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_MUL_F, t, a740_gpr(a.reg+k), a740_gpr(b.reg+j), A740_FLAG_NONE));
            a740_src_t neg = a740_gpr(t);
            neg.neg = true;
            a740_isa_emit(&C->isa, a740_enc_cat3(A740_OPC_MAD_F32, res.reg+i, a740_gpr(a.reg+j), a740_gpr(b.reg+k), neg, A740_FLAG_NONE));
        }
        if (res.vec_width == 4)
            a740_isa_emit(&C->isa, a740_enc_mov_imm(res.reg+3, A740_TYPE_F32, 0u, A740_FLAG_NONE));
        C->next_scalar_reg = live;
        return res;
    }
    if (is_fn("normalize") || is_fn("fast_normalize") ||
        is_fn("tan") || is_fn("native_tan") || is_fn("powr") || is_fn("native_powr") ||
        is_fn("length") || is_fn("fast_length") || is_fn("distance") || is_fn("fast_distance")) {
        const bool power = is_fn("powr") || is_fn("native_powr");
        const bool distance = is_fn("distance") || is_fn("fast_distance");
        const bool unit = is_fn("normalize") || is_fn("fast_normalize");
        const bool norm = unit || distance || is_fn("length") || is_fn("fast_length");
        unsigned w = nargs ? args[0].vec_width : 0u;
        bool ok = w >= 1 && w <= 4 && nargs == (power || distance ? 2 : 1);
        for (int i = 0; ok && i < nargs; ++i) {
            bool scalar = args[i].vec_width == 1u;
            ok = (args[i].vec_width == w || (power && i == 1 && scalar)) &&
                 (args[i].type == VT_FLOAT || (scalar && (args[i].type == VT_INT || args[i].type == VT_UINT)));
        }
        if (!ok) {
            log_appendf(C->log, "line %d: invalid floating operand or width for %.*s\n",
                        C->L.cur.line, (int)flen, fname);
            C->has_error = true;
            return res;
        }
        res.type = res.elem_type = VT_FLOAT;
        res.vec_width = norm && !unit ? 1u : w;
        res.reg = cg_alloc_reg(C, res.vec_width);
        uint32_t live = C->next_scalar_reg;
        expr_val_t x = cg_load_if_mem(C, args[0]), y = {0};
        cg_cast_to(C, &x, VT_FLOAT);
        if (nargs > 1) {
            y = cg_load_if_mem(C, args[1]);
            cg_cast_to(C, &y, VT_FLOAT);
        }
        a740_isa_stream_t *s = &C->isa;
        uint32_t t = cg_alloc_reg(C, 1);
        if (norm) {
            if (distance) {
                uint32_t delta = cg_alloc_reg(C, w);
                for (unsigned i = 0; i < w; ++i) {
                    a740_src_t neg = a740_gpr(y.reg+i);
                    neg.neg = true;
                    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_ADD_F, delta+i, a740_gpr(x.reg+i), neg, A740_FLAG_NONE));
                }
                x.reg = delta;
            }
            uint32_t dst = unit ? cg_alloc_reg(C, 1) : res.reg;
            a740_isa_emit(s, a740_enc_mov_imm(t, A740_TYPE_U32, 0x7fffffffu, A740_FLAG_NONE));
            a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_AND_B, dst, a740_gpr(x.reg), a740_gpr(t), A740_FLAG_NONE));
            if (w > 1 || unit) {
                /* Shift the largest magnitude into [1, 4) before squaring.
                 * Clamping the unbiased exponent to [-126,126] keeps both
                 * powers of two normal for zeros, tiny and huge inputs. */
                uint32_t mag = cg_alloc_reg(C, 1), scale = cg_alloc_reg(C, 1), undo = cg_alloc_reg(C, 1);
                for (unsigned i = 1; i < w; ++i) {
                    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_AND_B, mag, a740_gpr(x.reg+i), a740_gpr(t), A740_FLAG_NONE));
                    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MAX_U, dst, a740_gpr(dst), a740_gpr(mag), A740_FLAG_NONE));
                }
                a740_isa_emit(s, a740_enc_mov_imm(t, A740_TYPE_U32, 0x7f800000u, A740_FLAG_NONE));
                a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_AND_B, undo, a740_gpr(dst), a740_gpr(t), A740_FLAG_NONE));
                a740_isa_emit(s, a740_enc_mov_imm(t, A740_TYPE_U32, 1u << 23, A740_FLAG_NONE));
                a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MAX_U, undo, a740_gpr(undo), a740_gpr(t), A740_FLAG_NONE));
                a740_isa_emit(s, a740_enc_mov_imm(t, A740_TYPE_U32, 253u << 23, A740_FLAG_NONE));
                a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MIN_U, undo, a740_gpr(undo), a740_gpr(t), A740_FLAG_NONE));
                a740_isa_emit(s, a740_enc_mov_imm(t, A740_TYPE_U32, 254u << 23, A740_FLAG_NONE));
                a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_SUB_U, scale, a740_gpr(t), a740_gpr(undo), A740_FLAG_NONE));
                /* Normalize in the scaled domain so that the length of a
                 * vector near FLT_MAX need never be represented as a float.
                 * With infinities, first reduce infinite lanes to signed one
                 * and finite lanes to signed zero. A NaN propagates normally. */
                uint32_t inf = 0, sign = 0, mask = 0, one = 0;
                if (unit) {
                    inf = cg_alloc_reg(C, 1); sign = cg_alloc_reg(C, 1); mask = cg_alloc_reg(C, 1);
                    one = cg_alloc_reg(C, 1);
                    a740_isa_emit(s, a740_enc_mov_imm(one, A740_TYPE_U32, 0x3f800000u, A740_FLAG_NONE));
                    a740_isa_emit(s, a740_enc_mov_imm(mask, A740_TYPE_U32, 0x7f800000u, A740_FLAG_NONE));
                    a740_isa_emit(s, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_EQ, inf,
                                  a740_gpr(dst), a740_gpr(mask), A740_FLAG_NONE));
                    a740_isa_emit(s, a740_enc_mov_imm(undo, A740_TYPE_U32, 0x80000000u, A740_FLAG_NONE));
                }
                for (unsigned i = 0; i < w; ++i) {
                    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MUL_F, mag, a740_gpr(x.reg+i), a740_gpr(scale), A740_FLAG_NONE));
                    if (unit) {
                        a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_AND_B, sign, a740_gpr(x.reg+i), a740_gpr(undo), A740_FLAG_NONE));
                        a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_XOR_B, t, a740_gpr(x.reg+i), a740_gpr(sign), A740_FLAG_NONE));
                        a740_isa_emit(s, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_EQ, t, a740_gpr(t), a740_gpr(mask), A740_FLAG_NONE));
                        a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_OR_B, res.reg+i, a740_gpr(one), a740_gpr(sign), A740_FLAG_NONE));
                        a740_isa_emit(s, a740_enc_cat3(A740_OPC_SEL_B32, t, a740_gpr(res.reg+i), a740_gpr(t), a740_gpr(sign), A740_FLAG_NONE));
                        a740_isa_emit(s, a740_enc_cat3(A740_OPC_SEL_B32, mag, a740_gpr(t), a740_gpr(inf), a740_gpr(mag), A740_FLAG_NONE));
                        a740_isa_emit(s, a740_enc_mov_gpr(res.reg+i, A740_TYPE_U32, mag, A740_TYPE_U32, A740_FLAG_NONE));
                    }
                    if (!i) a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MUL_F, dst, a740_gpr(mag), a740_gpr(mag), A740_FLAG_NONE));
                    else a740_isa_emit(s, a740_enc_cat3(A740_OPC_MAD_F32, dst, a740_gpr(mag), a740_gpr(mag), a740_gpr(dst), A740_FLAG_NONE));
                }
                if (unit) {
                    /* rsqrt(1) for a zero sum keeps signed zeros intact. */
                    a740_isa_emit(s, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_EQ, t, a740_gpr(dst), a740_imm_src(0), A740_FLAG_NONE));
                    a740_isa_emit(s, a740_enc_cat3(A740_OPC_SEL_B32, dst, a740_gpr(one), a740_gpr(t), a740_gpr(dst), A740_FLAG_NONE));
                    a740_isa_emit(s, a740_enc_cat4(A740_OPC_RSQ, dst, a740_gpr(dst), A740_FLAG_NONE));
                    for (unsigned i = 0; i < w; ++i)
                        a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MUL_F, res.reg+i, a740_gpr(res.reg+i), a740_gpr(dst),
                                      i ? A740_FLAG_NONE : A740_FLAG_SS));
                } else {
                    a740_isa_emit(s, a740_enc_cat4(A740_OPC_SQRT, dst, a740_gpr(dst), A740_FLAG_NONE));
                    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MUL_F, dst, a740_gpr(dst), a740_gpr(undo), A740_FLAG_SS));
                }
            }
        } else if (power) {
            /* OpenCL powr has a nonnegative base. For x=0 and y>0
             * explicitly select +0, including a -0 input. */
            uint32_t zero = cg_alloc_reg(C, 1), test = cg_alloc_reg(C, 1);
            a740_isa_emit(s, a740_enc_mov_imm(zero, A740_TYPE_U32, 0, A740_FLAG_NONE));
            for (unsigned i = 0; i < w; ++i) {
                uint32_t dst = res.reg+i, exponent = y.reg + (y.vec_width == 1 ? 0 : i);
                a740_isa_emit(s, a740_enc_cat4(A740_OPC_LOG2, t, a740_gpr(x.reg+i), A740_FLAG_NONE));
                a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MUL_F, t, a740_gpr(t), a740_gpr(exponent), A740_FLAG_SS));
                a740_isa_emit(s, a740_enc_cat4(A740_OPC_EXP2, dst, a740_gpr(t), A740_FLAG_NONE));
                a740_isa_emit(s, a740_enc_cat2_cmp(A740_OPC_CMPS_F, A740_COND_EQ, test, a740_gpr(x.reg+i), a740_gpr(zero), A740_FLAG_NONE));
                a740_isa_emit(s, a740_enc_cat2_cmp(A740_OPC_CMPS_F, A740_COND_GT, t, a740_gpr(exponent), a740_gpr(zero), A740_FLAG_NONE));
                a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_AND_B, test, a740_gpr(test), a740_gpr(t), A740_FLAG_NONE));
                a740_isa_emit(s, a740_enc_cat3(A740_OPC_SEL_B32, dst, a740_gpr(zero), a740_gpr(test), a740_gpr(dst), A740_FLAG_SS));
            }
        } else {
            /* A7xx sine/cosine take radians in a reduced interval. Split
             * pi/2 so cancellation near a pole preserves the residual.
             * For odd quadrants tan(x) = -cos(r)/sin(r). */
            const float parts[] = {-1.5703125f, -0.0004837512969970703125f, -7.549789415861596e-8f};
            uint32_t n = cg_alloc_reg(C, 1), odd = cg_alloc_reg(C, 1);
            uint32_t r = cg_alloc_reg(C, 1), sn = cg_alloc_reg(C, 1), cs = cg_alloc_reg(C, 1);
            for (unsigned i = 0; i < w; ++i) {
                uint32_t src = x.reg+i, dst = res.reg+i;
                a740_isa_emit(s, a740_enc_mov_imm(t, A740_TYPE_F32, float_to_u32(0.6366197723675813f), A740_FLAG_NONE));
                a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MUL_F, n, a740_gpr(src), a740_gpr(t), A740_FLAG_NONE));
                a740_isa_emit(s, a740_enc_cat2_1(A740_OPC_RNDNE_F, n, a740_gpr(n), A740_FLAG_NONE));
                a740_isa_emit(s, a740_enc_mov_gpr(odd, A740_TYPE_S32, n, A740_TYPE_F32, A740_FLAG_NONE));
                a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_AND_B, odd, a740_gpr(odd), a740_imm_src(1), A740_FLAG_NONE));
                for (unsigned j = 0; j < sizeof(parts)/sizeof(parts[0]); ++j) {
                    a740_isa_emit(s, a740_enc_mov_imm(t, A740_TYPE_F32, float_to_u32(parts[j]), A740_FLAG_NONE));
                    a740_isa_emit(s, a740_enc_cat3(A740_OPC_MAD_F32, r, a740_gpr(n), a740_gpr(t), a740_gpr(j ? r : src), A740_FLAG_NONE));
                }
                a740_isa_emit(s, a740_enc_cat4(A740_OPC_SIN, sn, a740_gpr(r), A740_FLAG_NONE));
                a740_isa_emit(s, a740_enc_cat4(A740_OPC_COS, cs, a740_gpr(r), A740_FLAG_NONE));
                a740_isa_emit(s, a740_enc_cat3(A740_OPC_SEL_B32, t, a740_gpr(sn), a740_gpr(odd), a740_gpr(cs), A740_FLAG_SS));
                a740_src_t neg_cos = a740_gpr(cs);
                neg_cos.neg = true;
                a740_isa_emit(s, a740_enc_cat2_1(A740_OPC_ABSNEG_F, cs, neg_cos, A740_FLAG_NONE));
                a740_isa_emit(s, a740_enc_cat3(A740_OPC_SEL_B32, dst, a740_gpr(cs), a740_gpr(odd), a740_gpr(sn), A740_FLAG_NONE));
                a740_isa_emit(s, a740_enc_cat4(A740_OPC_RCP, t, a740_gpr(t), A740_FLAG_NONE));
                a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MUL_F, dst, a740_gpr(dst), a740_gpr(t), A740_FLAG_SS));
                /* Preserve subnormals and signed zeros exactly. */
                a740_isa_emit(s, a740_enc_mov_imm(t, A740_TYPE_U32, 0x7fffffffu, A740_FLAG_NONE));
                a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_AND_B, r, a740_gpr(src), a740_gpr(t), A740_FLAG_NONE));
                a740_isa_emit(s, a740_enc_mov_imm(t, A740_TYPE_U32, float_to_u32(0x1p-12f), A740_FLAG_NONE));
                a740_isa_emit(s, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_LT, t, a740_gpr(r), a740_gpr(t), A740_FLAG_NONE));
                a740_isa_emit(s, a740_enc_cat3(A740_OPC_SEL_B32, dst, a740_gpr(src), a740_gpr(t), a740_gpr(dst), A740_FLAG_NONE));
            }
        }
        C->next_scalar_reg = live;
        return res;
    }

    if (is_fn("tanh")) {
        if (nargs != 1 || !args[0].vec_width || args[0].vec_width > 4u ||
            (args[0].type != VT_FLOAT && !(args[0].vec_width == 1u &&
             (args[0].type == VT_INT || args[0].type == VT_UINT)))) {
            log_appendf(C->log, "line %d: tanh expects a float scalar or vector\n", C->L.cur.line);
            C->has_error = true;
            return res;
        }
        expr_val_t x = cg_load_if_mem(C, args[0]);
        cg_cast_to(C, &x, VT_FLOAT);
        res.type = res.elem_type = VT_FLOAT;
        res.vec_width = x.vec_width;
        res.reg = cg_alloc_reg(C, res.vec_width);
        uint32_t live = C->next_scalar_reg;
        uint32_t mask = cg_alloc_reg(C, 1), one = cg_alloc_reg(C, 1);
        uint32_t mag = cg_alloc_reg(C, 1), t = cg_alloc_reg(C, 1);
        uint32_t tmp = cg_alloc_reg(C, 1), p = cg_alloc_reg(C, 1);
        a740_isa_stream_t *s = &C->isa;
        a740_isa_emit(s, a740_enc_mov_imm(mask, A740_TYPE_U32, 0x7fffffffu, A740_FLAG_NONE));
        a740_isa_emit(s, a740_enc_mov_imm(one, A740_TYPE_F32, float_to_u32(1.0f), A740_FLAG_NONE));
        for (uint32_t i = 0; i < res.vec_width; ++i) {
            uint32_t src = x.reg + i, dst = res.reg + i;
            /* For m = |x|, (1 - exp(-2m)) / (1 + exp(-2m)) stays finite
             * even for infinite m. Restore the sign after choosing the magnitude. */
            a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_AND_B, mag, a740_gpr(src), a740_gpr(mask), A740_FLAG_NONE));
            a740_isa_emit(s, a740_enc_mov_imm(t, A740_TYPE_F32, float_to_u32(-2.88539008178f), A740_FLAG_NONE));
            a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MUL_F, t, a740_gpr(mag), a740_gpr(t), A740_FLAG_NONE));
            a740_isa_emit(s, a740_enc_cat4(A740_OPC_EXP2, t, a740_gpr(t), A740_FLAG_NONE));
            a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_ADD_F, tmp, a740_gpr(one), a740_gpr(t), A740_FLAG_SS));
            a740_src_t neg_exp = a740_gpr(t);
            neg_exp.neg = true;
            a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_ADD_F, dst, a740_gpr(one), neg_exp, A740_FLAG_NONE));
            a740_isa_emit(s, a740_enc_cat4(A740_OPC_RCP, tmp, a740_gpr(tmp), A740_FLAG_NONE));
            a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MUL_F, dst, a740_gpr(dst), a740_gpr(tmp), A740_FLAG_SS));

            /* Avoid cancellation for m < 1/4. The next term of the odd
             * Taylor series is bounded in magnitude by 2.2e-9 here. */
            static const float coeff[] = {-17.0f/315.0f, 2.0f/15.0f, -1.0f/3.0f};
            a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MUL_F, t, a740_gpr(mag), a740_gpr(mag), A740_FLAG_NONE));
            a740_isa_emit(s, a740_enc_mov_imm(p, A740_TYPE_F32, float_to_u32(62.0f/2835.0f), A740_FLAG_NONE));
            for (size_t j = 0; j < sizeof(coeff)/sizeof(coeff[0]); ++j) {
                a740_isa_emit(s, a740_enc_mov_imm(tmp, A740_TYPE_F32, float_to_u32(coeff[j]), A740_FLAG_NONE));
                a740_isa_emit(s, a740_enc_cat3(A740_OPC_MAD_F32, p, a740_gpr(p), a740_gpr(t), a740_gpr(tmp), A740_FLAG_NONE));
            }
            a740_isa_emit(s, a740_enc_cat3(A740_OPC_MAD_F32, p, a740_gpr(p), a740_gpr(t), a740_gpr(one), A740_FLAG_NONE));
            a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MUL_F, p, a740_gpr(p), a740_gpr(mag), A740_FLAG_NONE));
            a740_isa_emit(s, a740_enc_mov_imm(tmp, A740_TYPE_U32, float_to_u32(0.25f), A740_FLAG_NONE));
            a740_isa_emit(s, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_LT, tmp, a740_gpr(mag), a740_gpr(tmp), A740_FLAG_NONE));
            a740_isa_emit(s, a740_enc_cat3(A740_OPC_SEL_B32, dst, a740_gpr(p), a740_gpr(tmp), a740_gpr(dst), A740_FLAG_NONE));
            a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_XOR_B, tmp, a740_gpr(src), a740_gpr(mag), A740_FLAG_NONE));
            a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_OR_B, dst, a740_gpr(dst), a740_gpr(tmp), A740_FLAG_NONE));
            /* Return tiny inputs bit-for-bit, including signed zero and subnormals. */
            a740_isa_emit(s, a740_enc_mov_imm(tmp, A740_TYPE_U32, float_to_u32(0x1p-12f), A740_FLAG_NONE));
            a740_isa_emit(s, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_LT, tmp, a740_gpr(mag), a740_gpr(tmp), A740_FLAG_NONE));
            a740_isa_emit(s, a740_enc_cat3(A740_OPC_SEL_B32, dst, a740_gpr(src), a740_gpr(tmp), a740_gpr(dst), A740_FLAG_NONE));
        }
        C->next_scalar_reg = live;
        return res;
    }

    /* Cat4 SFU math built-ins */
    if (nargs >= 1 && (is_fn("sqrt") || is_fn("native_sqrt") || is_fn("rsqrt") || is_fn("native_rsqrt") ||
                       is_fn("sin") || is_fn("native_sin") || is_fn("cos") || is_fn("native_cos") ||
                       is_fn("exp2") || is_fn("native_exp2") || is_fn("log2") || is_fn("native_log2") ||
                       is_fn("native_recip"))) {
        expr_val_t a0 = cg_load_if_mem(C, args[0]);
        cg_cast_to(C, &a0, VT_FLOAT);
        a740_cat4_opc_t op = A740_OPC_SQRT;
        if (is_fn("rsqrt") || is_fn("native_rsqrt")) op = A740_OPC_RSQ;
        else if (is_fn("sin") || is_fn("native_sin")) op = A740_OPC_SIN;
        else if (is_fn("cos") || is_fn("native_cos")) op = A740_OPC_COS;
        else if (is_fn("exp2") || is_fn("native_exp2")) op = A740_OPC_EXP2;
        else if (is_fn("log2") || is_fn("native_log2")) op = A740_OPC_LOG2;
        else if (is_fn("native_recip")) op = A740_OPC_RCP;
        res.type = VT_FLOAT;
        res.reg = cg_alloc_reg(C, 1);
        a740_isa_emit(&C->isa, a740_enc_cat4(op, res.reg, a740_gpr(a0.reg), A740_FLAG_NONE));
        a740_isa_emit(&C->isa, a740_enc_nop(0, A740_FLAG_SS));
        return res;
    }

    /* exp(x) = exp2(x * log2(e)), log(x) = log2(x) * ln(2) */
    if (nargs >= 1 && (is_fn("exp") || is_fn("log"))) {
        expr_val_t a0 = cg_load_if_mem(C, args[0]);
        cg_cast_to(C, &a0, VT_FLOAT);
        uint32_t k = cg_alloc_reg(C, 1);
        uint32_t t = cg_alloc_reg(C, 1);
        res.type = VT_FLOAT;
        res.reg = cg_alloc_reg(C, 1);
        if (is_fn("exp")) {
            a740_isa_emit(&C->isa, a740_enc_mov_imm(k, A740_TYPE_F32, float_to_u32(1.44269504089f), A740_FLAG_NONE));
            a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_MUL_F, t, a740_gpr(a0.reg), a740_gpr(k), A740_FLAG_NONE));
            a740_isa_emit(&C->isa, a740_enc_cat4(A740_OPC_EXP2, res.reg, a740_gpr(t), A740_FLAG_NONE));
            a740_isa_emit(&C->isa, a740_enc_nop(0, A740_FLAG_SS));
        } else {
            a740_isa_emit(&C->isa, a740_enc_cat4(A740_OPC_LOG2, t, a740_gpr(a0.reg), A740_FLAG_NONE));
            a740_isa_emit(&C->isa, a740_enc_mov_imm(k, A740_TYPE_F32, float_to_u32(0.69314718056f), A740_FLAG_SS));
            a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_MUL_F, res.reg, a740_gpr(t), a740_gpr(k), A740_FLAG_NONE));
        }
        return res;
    }

    /* fabs, floor, ceil, trunc, round */
    if (nargs >= 1 && (is_fn("fabs") || is_fn("floor") || is_fn("ceil") || is_fn("trunc") || is_fn("round"))) {
        expr_val_t a0 = cg_load_if_mem(C, args[0]);
        cg_cast_to(C, &a0, VT_FLOAT);
        res.type = VT_FLOAT;
        res.reg = cg_alloc_reg(C, 1);
        if (is_fn("fabs")) {
            a740_src_t s = a740_gpr(a0.reg);
            s.abs = true;
            a740_isa_emit(&C->isa, a740_enc_cat2_1(A740_OPC_ABSNEG_F, res.reg, s, A740_FLAG_NONE));
        } else {
            a740_cat2_opc_t op = A740_OPC_FLOOR_F;
            if (is_fn("ceil")) op = A740_OPC_CEIL_F;
            else if (is_fn("trunc")) op = A740_OPC_TRUNC_F;
            else if (is_fn("round")) op = A740_OPC_RNDAZ_F;
            a740_isa_emit(&C->isa, a740_enc_cat2_1(op, res.reg, a740_gpr(a0.reg), A740_FLAG_NONE));
        }
        return res;
    }

    /* fmin, fmax, min, max, fma, mad, clamp */
    if (nargs >= 2 && (is_fn("fmin") || is_fn("fmax") || is_fn("min") || is_fn("max"))) {
        expr_val_t a0 = cg_load_if_mem(C, args[0]);
        expr_val_t a1 = cg_load_if_mem(C, args[1]);
        bool flt = is_fn("fmin") || is_fn("fmax") || a0.type == VT_FLOAT || a1.type == VT_FLOAT;
        res.type = flt ? VT_FLOAT : a0.type;
        res.reg = cg_alloc_reg(C, 1);
        if (flt) {
            cg_cast_to(C, &a0, VT_FLOAT);
            cg_cast_to(C, &a1, VT_FLOAT);
            a740_isa_emit(&C->isa, a740_enc_cat2_2((is_fn("fmin") || is_fn("min")) ? A740_OPC_MIN_F : A740_OPC_MAX_F,
                                                   res.reg, a740_gpr(a0.reg), a740_gpr(a1.reg), A740_FLAG_NONE));
        } else {
            a740_cat2_opc_t op = is_fn("min") ? (a0.type == VT_UINT ? A740_OPC_MIN_U : A740_OPC_MIN_S)
                                              : (a0.type == VT_UINT ? A740_OPC_MAX_U : A740_OPC_MAX_S);
            a740_isa_emit(&C->isa, a740_enc_cat2_2(op, res.reg, a740_gpr(a0.reg), a740_gpr(a1.reg), A740_FLAG_NONE));
        }
        return res;
    }

    if (nargs >= 3 && (is_fn("fma") || is_fn("mad"))) {
        expr_val_t a0 = cg_load_if_mem(C, args[0]);
        expr_val_t a1 = cg_load_if_mem(C, args[1]);
        expr_val_t a2 = cg_load_if_mem(C, args[2]);
        cg_cast_to(C, &a0, VT_FLOAT);
        cg_cast_to(C, &a1, VT_FLOAT);
        cg_cast_to(C, &a2, VT_FLOAT);
        res.type = VT_FLOAT;
        res.reg = cg_alloc_reg(C, 1);
        a740_isa_emit(&C->isa, a740_enc_cat3(A740_OPC_MAD_F32, res.reg,
                                             a740_gpr(a0.reg), a740_gpr(a1.reg), a740_gpr(a2.reg), A740_FLAG_NONE));
        return res;
    }

    if (nargs >= 3 && is_fn("clamp")) {
        expr_val_t a0 = cg_load_if_mem(C, args[0]);
        expr_val_t a1 = cg_load_if_mem(C, args[1]);
        expr_val_t a2 = cg_load_if_mem(C, args[2]);
        uint32_t t = cg_alloc_reg(C, 1);
        res.type = a0.type;
        res.reg = cg_alloc_reg(C, 1);
        if (a0.type == VT_FLOAT) {
            cg_cast_to(C, &a1, VT_FLOAT);
            cg_cast_to(C, &a2, VT_FLOAT);
            a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_MAX_F, t, a740_gpr(a0.reg), a740_gpr(a1.reg), A740_FLAG_NONE));
            a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_MIN_F, res.reg, a740_gpr(t), a740_gpr(a2.reg), A740_FLAG_NONE));
        } else {
            a740_isa_emit(&C->isa, a740_enc_cat2_2(a0.type == VT_UINT ? A740_OPC_MAX_U : A740_OPC_MAX_S, t, a740_gpr(a0.reg), a740_gpr(a1.reg), A740_FLAG_NONE));
            a740_isa_emit(&C->isa, a740_enc_cat2_2(a0.type == VT_UINT ? A740_OPC_MIN_U : A740_OPC_MIN_S, res.reg, a740_gpr(t), a740_gpr(a2.reg), A740_FLAG_NONE));
        }
        return res;
    }

    /* Legacy OpenCL 32-bit integer atomics and their extension aliases.
     * Only recognize complete names. Unknown operations must never become
     * an ADD with an unrelated operand count. */
#define IS_ATOMIC(s) (is_fn("atomic_" s) || is_fn("atom_" s))
    if ((flen >= 7 && !memcmp(fname, "atomic_", 7)) ||
        (flen >= 5 && !memcmp(fname, "atom_", 5))) {
        bool inc = IS_ATOMIC("inc"), dec = IS_ATOMIC("dec");
        a740_atomic_op_t aop;
        if (inc || dec || IS_ATOMIC("add")) aop = A740_ATOMIC_ADD;
        else if (IS_ATOMIC("sub")) aop = A740_ATOMIC_SUB;
        else if (IS_ATOMIC("xchg")) aop = A740_ATOMIC_XCHG;
        else if (IS_ATOMIC("min")) aop = A740_ATOMIC_MIN;
        else if (IS_ATOMIC("max")) aop = A740_ATOMIC_MAX;
        else if (IS_ATOMIC("and")) aop = A740_ATOMIC_AND;
        else if (IS_ATOMIC("or")) aop = A740_ATOMIC_OR;
        else if (IS_ATOMIC("xor")) aop = A740_ATOMIC_XOR;
        else {
            log_appendf(C->log, "line %d: unsupported atomic operation '%.*s'\n",
                        C->L.cur.line, (int)flen, fname);
            C->has_error = true;
            return res;
        }
        if (nargs != (inc || dec ? 1 : 2)) {
            log_appendf(C->log, "line %d: wrong argument count for %.*s\n",
                        C->L.cur.line, (int)flen, fname);
            C->has_error = true;
            return res;
        }
        expr_val_t ptr = args[0];
        if ((ptr.type != VT_GLOBAL_PTR && ptr.type != VT_LOCAL_PTR) ||
            (ptr.elem_type != VT_UINT && ptr.elem_type != VT_INT) ||
            ptr.vec_width != 1 || ptr.elem_bytes != 4 || ptr.is_lval_mem || ptr.is_constant_ptr || ptr.read_only) {
            log_appendf(C->log, "line %d: %.*s requires a global or local int/uint pointer\n",
                        C->L.cur.line, (int)flen, fname);
            C->has_error = true;
            return res;
        }
        uint32_t data;
        if (inc || dec) {
            /* Atomic ADD returns the original value. +/-1 as U32 also
             * implements OpenCL's wraparound for signed counters. */
            data = cg_alloc_reg(C, 1);
            a740_isa_emit(&C->isa, a740_enc_mov_imm(data, A740_TYPE_U32,
                          inc ? 1u : UINT32_MAX, A740_FLAG_NONE));
        } else {
            expr_val_t val = cg_load_if_mem(C, args[1]);
            if (val.vec_width != 1 || (val.type != VT_UINT && val.type != VT_INT)) {
                log_appendf(C->log, "line %d: non-integer atomic operand\n", C->L.cur.line);
                C->has_error = true;
                return res;
            }
            data = val.reg;
        }
        res.type = ptr.elem_type;
        res.reg = cg_alloc_reg(C, 1);
        a740_type_t type = res.type == VT_INT && (aop == A740_ATOMIC_MIN || aop == A740_ATOMIC_MAX)
                         ? A740_TYPE_S32 : A740_TYPE_U32;
        if (ptr.type == VT_LOCAL_PTR) {
            a740_isa_emit(&C->isa, a740_enc_atomic_l(aop, res.reg, ptr.reg, data, type, A740_FLAG_NONE));
        } else {
            a740_isa_emit(&C->isa, a740_enc_atomic_g(aop, res.reg, ptr.reg, data, type, A740_FLAG_NONE));
        }
        a740_isa_emit(&C->isa, a740_enc_nop(0, A740_FLAG_SY | A740_FLAG_SS));
        return res;
    }
#undef IS_ATOMIC

    /* OpenCL as_type: little-endian 32-bit scalar <-> short2 / char4.
     * Preserve the bit pattern, even when the destination is float. */
    if (is_fn("as_short2") || is_fn("as_ushort2") || is_fn("as_char4") || is_fn("as_uchar4") ||
        is_fn("as_float") || is_fn("as_uint") || is_fn("as_int")) {
        expr_val_t in = {0};
        if (nargs == 1) in = cg_load_if_mem(C, args[0]);
        if (nargs != 1 || (in.type != VT_INT && in.type != VT_UINT && in.type != VT_FLOAT) ||
            in.elem_bytes * in.vec_width != 4u) {
            log_appendf(C->log, "%.*s requires one 32-bit input\n", (int)flen, fname);
            C->has_error = true;
            return res;
        }
        uint32_t word = cg_pack_word(C, in);
        res.vec_width = (is_fn("as_short2") || is_fn("as_ushort2")) ? 2u :
                        (is_fn("as_char4") || is_fn("as_uchar4")) ? 4u : 1u;
        res.elem_bytes = 4u / res.vec_width;
        res.type = res.elem_type = is_fn("as_float") ? VT_FLOAT :
            (is_fn("as_int") || is_fn("as_short2") || is_fn("as_char4")) ? VT_INT : VT_UINT;
        res.reg = word;
        if (res.vec_width > 1u) {
            res.reg = cg_alloc_reg(C, res.vec_width);
            for (uint32_t i = 0; i < res.vec_width; i++)
                cg_extract_lane(C, res.reg + i, word, res.elem_bytes * 8u, i, res.type == VT_INT);
        }
        return res;
    }

    /* User-defined helper function inline expansion (aligned with Mesa nir_inline_functions) */
    const cl_helper_fn_t *hfn = cg_find_helper(C, fname, flen);
    if (hfn && C->inline_depth < 8u) {
        if ((uint32_t)nargs != hfn->num_params) {
            log_appendf(C->log, "line %d: helper '%s' expects %u arguments, got %d\n",
                        C->L.cur.line, hfn->name, hfn->num_params, nargs);
            C->has_error = true;
            return res;
        }
        lexer_t saved_lex = C->L;
        uint32_t saved_vars = C->num_vars;
        uint32_t saved_floor = C->scope_floor;
        C->scope_floor = saved_vars;
        uint32_t saved_ret_reg = C->inline_ret_reg;
        val_type_t saved_ret_type = C->inline_ret_type;
        uint32_t saved_ret_vec = C->inline_ret_vec;
        int32_t saved_ret_struct = C->inline_ret_struct;
        uint32_t saved_num_rets = C->num_inline_rets;

        uint32_t ret_slots = (hfn->ret_type == VT_VOID) ? 0u : cg_value_slots(hfn->ret_type, hfn->ret_vec, hfn->ret_bytes);
        uint32_t ret_reg = ret_slots ? cg_alloc_reg(C, ret_slots) : 0u;
        uint32_t ret_end = C->next_scalar_reg;
        C->inline_depth++;
        C->inline_ret_reg = ret_reg;
        C->inline_ret_type = hfn->ret_type;
        C->inline_ret_struct = hfn->ret_struct_idx;
        C->inline_ret_vec = hfn->ret_vec ? hfn->ret_vec : 1u;


        for (uint32_t pi = 0; pi < hfn->num_params && (int)pi < nargs; pi++) {
            const cl_helper_param_t *p = &hfn->params[pi];
            expr_val_t av = args[pi];
            if (!p->is_ptr) av = cg_load_if_mem(C, av);
            cl_var_t *pv = cg_add_var(C, p->name, strlen(p->name), p->type, p->vec_width);
            if (pv) {
                pv->elem_type = p->elem_type;
                pv->elem_bytes = p->elem_bytes;
                pv->struct_idx = p->struct_idx;
                if (p->type == VT_IMAGE || p->type == VT_SAMPLER) {
                    if (av.type != p->type) {
                        log_appendf(C->log, "line %d: invalid helper resource '%s' #%u\n", C->L.cur.line, hfn->name, pi + 1);
                        C->has_error = true;
                        break;
                    }
                    pv->hw_slot = av.hw_slot;
                    pv->const_scalar = av.const_scalar;
                    pv->is_image_3d = av.is_image_3d;
                    pv->is_image_write = av.is_image_write;
                } else if (p->is_ptr) {
                    if (av.lval_var && av.lval_var->private_count && !av.is_reg_element && !av.is_lval_mem)
                        av.type = VT_PRIVATE_PTR; /* array-to-pointer decay */
                    uint32_t count = av.type == VT_PRIVATE_PTR ? cg_alias_count(av) : 0;
                    bool constant = p->addr_qual == CL_KERNEL_ARG_ADDRESS_CONSTANT;
                    if (av.type != p->type || av.is_constant_ptr != constant ||
                        av.elem_type != p->elem_type || av.elem_bytes != p->elem_bytes ||
                        av.vec_width != p->vec_width || (av.type == VT_PRIVATE_PTR && !count) ||
                        (p->elem_type == VT_STRUCT && p->struct_idx != av.struct_idx)) {
                        bool ptr = av.type == VT_GLOBAL_PTR || av.type == VT_LOCAL_PTR || av.type == VT_PRIVATE_PTR;
                        log_appendf(C->log, "line %d: incompatible helper pointer argument '%s' #%u: "
                                    "expected %s %s x%u, got %s %s x%u\n", C->L.cur.line, hfn->name, pi + 1,
                                    cg_ptr_space(p->type, constant), cg_ptr_element(p->elem_type, p->elem_bytes), p->vec_width,
                                    cg_ptr_space(av.type, av.is_constant_ptr), cg_ptr_element(ptr ? av.elem_type : av.type, av.elem_bytes), av.vec_width);
                        C->has_error = true;
                        break;
                    }
                    pv->reg = av.reg;
                    pv->is_constant_ptr = constant;
                    pv->read_only = p->read_only || av.read_only;
                    if (av.type == VT_PRIVATE_PTR) {
                        pv->type = p->elem_type;
                        pv->private_count = count;
                        pv->is_private_alias = true;
                    } else if (av.lval_var && av.reg == av.lval_var->reg) {
                        /* Pass the address by value. Reassigning the formal
                         * must not change a pointer stored in the caller. */
                        uint32_t slots = vt_reg_slots(av.type, 1u);
                        pv->reg = cg_alloc_reg(C, slots);
                        for (uint32_t k = 0; k < slots; ++k)
                            a740_isa_emit(&C->isa, a740_enc_mov_gpr(pv->reg+k, A740_TYPE_U32,
                                          av.reg+k, A740_TYPE_U32, A740_FLAG_NONE));
                    }
                } else if (p->type == VT_STRUCT) {
                    if (p->struct_idx == av.struct_idx && p->elem_bytes == av.elem_bytes && cg_can_borrow(hfn, pi, args)) {
                        pv->reg = av.reg;
                        continue;
                    }
                    pv->reg = cg_alloc_reg(C, cg_value_slots(p->type, p->vec_width, p->elem_bytes));
                    cg_copy_struct(C, p->struct_idx, pv->reg, NULL, av);
                } else {
                    bool splat = av.vec_width == 1u && p->vec_width > 1u &&
                                 (av.type == VT_FLOAT || av.type == VT_INT || av.type == VT_UINT) &&
                                 (p->type == VT_FLOAT || p->type == VT_INT || p->type == VT_UINT);
                    if ((!splat && av.vec_width != p->vec_width) || av.type < VT_INT || av.type > VT_DOUBLE) {
                        log_appendf(C->log, "line %d: invalid helper value '%s' #%u (expected width %u, got %u)\n",
                                    C->L.cur.line, hfn->name, pi + 1, p->vec_width, av.vec_width);
                        C->has_error = true;
                        break;
                    }
                    cg_cast_to(C, &av, p->type);
                    uint32_t pslots = vt_reg_slots(p->type, p->vec_width);
                    if (!splat && cg_can_borrow(hfn, pi, args) && av.elem_bytes == p->elem_bytes && p->elem_bytes >= 4 &&
                        !av.is_lval_mem && !av.indexed_count && av.reg + pslots <= C->next_scalar_reg) {
                        pv->reg = av.reg;
                        continue;
                    }
                    pv->reg = cg_alloc_reg(C, pslots);
                    a740_type_t it = (p->type == VT_FLOAT) ? A740_TYPE_F32 : A740_TYPE_U32;
                    for (uint32_t k = 0; k < pslots; k++) {
                        a740_isa_emit(&C->isa, a740_enc_mov_gpr(pv->reg + k, it, av.reg + (splat ? 0u : k), it, A740_FLAG_NONE));
                    }
                }
            }
        }

        C->L = hfn->body_lex;
        cg_block(C);

        uint32_t end_pc = C->isa.len;
        for (uint32_t ri = saved_num_rets; ri < C->num_inline_rets; ri++) {
            a740_patch_branch(&C->isa, C->inline_ret_sites[ri], (int32_t)end_pc - (int32_t)C->inline_ret_sites[ri]);
        }
        if (C->num_inline_rets > saved_num_rets) {
            a740_isa_emit(&C->isa, a740_enc_nop(0, A740_FLAG_JP));
        }

        C->num_inline_rets = saved_num_rets;
        C->scope_floor = saved_floor;
        C->inline_ret_reg = saved_ret_reg;
        C->inline_ret_type = saved_ret_type;
        C->inline_ret_struct = saved_ret_struct;
        C->inline_ret_vec = saved_ret_vec;
        C->next_scalar_reg = ret_end;
        C->inline_depth--;
        C->num_vars = saved_vars;
        C->L = saved_lex;

        res.type = hfn->ret_type;
        res.elem_type = hfn->ret_type;
        res.elem_bytes = hfn->ret_bytes ? hfn->ret_bytes : 4u;
        res.vec_width = hfn->ret_vec ? hfn->ret_vec : 1u;
        res.struct_idx = hfn->ret_struct_idx;
        res.reg = ret_reg;
        return res;
    }

    log_appendf(C->log, "line %d: unsupported call '%.*s'\n", C->L.cur.line, (int)flen, fname);
    C->has_error = true;
    return res;
}

static const cl_const_table_t *cg_find_table(const cg_ctx_t *C, token_t name) {
    for (uint32_t i = 0; i < C->num_tables; i++) {
        const cl_const_table_t *t = &C->tables[i];
        if (t->name.len == name.len && !memcmp(t->name.start, name.start, name.len)) return t;
    }
    return NULL;
}

/* Literal dimensions may have parentheses from a preprocessor macro. */
static bool cg_table_bound(lexer_t *L, uint32_t *bound, bool infer) {
    if (L->cur.kind != TOK_LBRACKET) return false;
    lex_advance(L);
    if (L->cur.kind != TOK_RBRACKET || !infer) {
        unsigned depth = 0;
        while (L->cur.kind == TOK_LPAREN) { ++depth; lex_advance(L); }
        if (L->cur.kind != TOK_INT || !L->cur.ival || L->cur.ival > CG_MAX_TABLE_WORDS) return false;
        *bound = (uint32_t)L->cur.ival;
        lex_advance(L);
        while (depth) {
            if (L->cur.kind != TOK_RPAREN) return false;
            lex_advance(L);
            --depth;
        }
    }
    if (L->cur.kind != TOK_RBRACKET) return false;
    lex_advance(L);
    return true;
}

static bool cg_table_literal(lexer_t *L, const cl_const_table_t *t, uint32_t *word) {
    unsigned depth = 0;
    bool neg = false;
    while (L->cur.kind == TOK_LPAREN || L->cur.kind == TOK_MINUS || L->cur.kind == TOK_PLUS) {
        if (L->cur.kind == TOK_LPAREN) ++depth;
        if (L->cur.kind == TOK_MINUS) neg = !neg;
        lex_advance(L);
    }
    if (t->type == VT_FLOAT) {
        if (L->cur.kind != TOK_FLOAT && L->cur.kind != TOK_INT) return false;
        float x = L->cur.kind == TOK_FLOAT ? (float)L->cur.fval : (float)L->cur.ival;
        *word = float_to_u32(neg ? -x : x);
    } else {
        if (L->cur.kind != TOK_INT) return false;
        uint32_t x = (uint32_t)L->cur.ival;
        if (neg) x = 0u - x;
        if (t->elem_bytes < 4) {
            uint32_t mask = (1u << (t->elem_bytes * 8u)) - 1u;
            x &= mask;
            if (t->type == VT_INT && x > mask / 2u) x |= ~mask;
        }
        *word = x;
    }
    lex_advance(L);
    while (depth) {
        if (L->cur.kind != TOK_RPAREN) return false;
        lex_advance(L);
        --depth;
    }
    return true;
}

/* Scalars, vectors and rows are kept in logical lane order. A three-lane
 * vector's unused alignment lane only counts toward sizeof, never indexing. */
static bool cg_parse_table(cg_ctx_t *C, val_type_t type, uint32_t bytes, uint32_t width) {
    lexer_t *L = &C->L;
    if (!width || width > 4 || (type != VT_INT && type != VT_UINT && !(type == VT_FLOAT && bytes == 4))) return false;
    for (;;) {
        if (L->cur.kind != TOK_IDENT || C->num_tables >= CG_MAX_TABLES || cg_find_table(C, L->cur)) return false;
        cl_const_table_t *t = &C->tables[C->num_tables]; /* calloc provides tail zeros */
        t->name = L->cur; t->type = type; t->elem_bytes = bytes; t->vec_width = width;
        lex_advance(L);
        if (!cg_table_bound(L, &t->count, true)) return false;
        if (L->cur.kind == TOK_LBRACKET && (width != 1 || !cg_table_bound(L, &t->columns, false))) return false;
        uint32_t stride = t->columns ? t->columns : width;
        if (t->count > CG_MAX_TABLE_WORDS / stride || L->cur.kind != TOK_ASSIGN) return false;
        uint32_t cap = (t->count ? t->count : CG_MAX_TABLE_WORDS / stride) * stride;
        lex_advance(L);
        if (L->cur.kind != TOK_LBRACE) return false;
        lex_advance(L);
        uint32_t n = 0;
        while (L->cur.kind != TOK_RBRACE) {
            if (n >= cap) return false;
            /* Accept both (int2)(x,y) constructors and (int2){x,y} literals. */
            bool cast = width > 1 && L->cur.kind == TOK_LPAREN && lex_peek(L).kind == TOK_IDENT;
            if (cast) {
                val_type_t vt; uint32_t vb, vw;
                lex_advance(L);
                if (!parse_type_spec(C, &vt, &vb, &vw, NULL, NULL, NULL, 0) ||
                    vt != type || vb != bytes || vw != width || L->cur.kind != TOK_RPAREN) return false;
                lex_advance(L);
            }
            if (L->cur.kind == TOK_LBRACE || cast) {
                bool ctor = L->cur.kind == TOK_LPAREN;
                if (n % stride || (!ctor && L->cur.kind != TOK_LBRACE)) return false;
                tok_kind_t close = ctor ? TOK_RPAREN : TOK_RBRACE;
                lex_advance(L);
                uint32_t j = 0;
                while (L->cur.kind != close) {
                    if (j == stride || !cg_table_literal(L, t, &t->words[n+j])) return false;
                    ++j;
                    if (L->cur.kind != TOK_COMMA) break;
                    lex_advance(L);
                    if (ctor && L->cur.kind == close) return false;
                }
                if (L->cur.kind != close || (ctor && j != 1 && j != stride)) return false;
                if (ctor && j == 1) for (; j < stride; ++j) t->words[n+j] = t->words[n];
                n += stride;
                lex_advance(L);
            } else {
                if (!cg_table_literal(L, t, &t->words[n])) return false;
                ++n;
            }
            if (L->cur.kind == TOK_COMMA) lex_advance(L);
            else if (L->cur.kind != TOK_RBRACE) return false;
        }
        if (!t->count) t->count = (n + stride - 1) / stride;
        if (!t->count) return false;
        ++C->num_tables;
        lex_advance(L);
        if (L->cur.kind != TOK_COMMA) break;
        lex_advance(L);
    }
    if (L->cur.kind != TOK_SEMI) return false;
    lex_advance(L);
    return true;
}

typedef struct cg_table_index {
    uint32_t start, end, reg;
    bool dynamic;
} cg_table_index_t;

static bool cg_table_subscript(cg_ctx_t *C, uint32_t bound, cg_table_index_t *idx) {
    lexer_t *L = &C->L;
    if (L->cur.kind != TOK_LBRACKET) return false;
    lex_advance(L);
    if (L->cur.kind == TOK_INT && lex_peek(L).kind == TOK_RBRACKET) {
        if (L->cur.ival >= bound) return false;
        idx->start = (uint32_t)L->cur.ival;
        idx->end = idx->start + 1;
        lex_advance(L);
    } else {
        if (bound > CG_MAX_TABLE_MUX) return false;
        if (L->cur.kind == TOK_MINUS) {
            lexer_t probe = *L;
            lex_advance(&probe);
            if (probe.cur.kind == TOK_INT && probe.cur.ival && lex_peek(&probe).kind == TOK_RBRACKET) return false;
        }
        expr_val_t index = cg_load_if_mem(C, cg_expr(C));
        if (C->has_error || L->cur.kind != TOK_RBRACKET || index.vec_width != 1 ||
            (index.type != VT_INT && index.type != VT_UINT && index.type != VT_LONG && index.type != VT_ULONG))
            return false;
        idx->dynamic = true;
        idx->end = bound;
        idx->reg = cg_alloc_reg(C, 1);
        if (vt_is_64(index.type)) {
            /* Any nonzero high word forces a miss in the bounded mux. */
            uint32_t test = cg_alloc_reg(C, 1);
            a740_isa_emit(&C->isa, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_EQ, test,
                           a740_gpr(index.reg+1), a740_imm_src(0), A740_FLAG_NONE));
            a740_isa_emit(&C->isa, a740_enc_mov_imm(idx->reg, A740_TYPE_U32, UINT32_MAX, A740_FLAG_NONE));
            a740_isa_emit(&C->isa, a740_enc_cat3(A740_OPC_SEL_B32, idx->reg, a740_gpr(index.reg),
                           a740_gpr(test), a740_gpr(idx->reg), A740_FLAG_NONE));
        } else {
            a740_isa_emit(&C->isa, a740_enc_mov_gpr(idx->reg, A740_TYPE_U32, index.reg, A740_TYPE_U32, A740_FLAG_NONE));
        }
    }
    lex_advance(L);
    return true;
}

static expr_val_t cg_table_read(cg_ctx_t *C, const cl_const_table_t *t) {
    expr_val_t v = {0};
    v.vec_width = t->vec_width; v.type = v.elem_type = t->type; v.elem_bytes = t->elem_bytes;
    v.struct_idx = -1; v.is_table_element = true;
    v.reg = cg_alloc_reg(C, v.vec_width);
    uint32_t live = C->next_scalar_reg;
    cg_table_index_t row = {0}, col = {0};
    col.end = t->vec_width;
    if (!cg_table_subscript(C, t->count, &row) ||
        (t->columns && !cg_table_subscript(C, t->columns, &col))) {
        log_appendf(C->log, "line %d: invalid or unsupported constant array index for '%.*s'\n",
                    C->L.cur.line, (int)t->name.len, t->name.start);
        C->has_error = true;
        return v;
    }
    /* Compare both dimensions separately. Even negative or oversized dynamic
     * subscripts cannot wrap into another row or trigger a memory operation. */
    bool dynamic = row.dynamic || col.dynamic;
    uint32_t stride = t->columns ? t->columns : t->vec_width;
    uint32_t rmatch = row.dynamic ? cg_alloc_reg(C, 1) : 0;
    uint32_t cmatch = col.dynamic ? cg_alloc_reg(C, 1) : 0;
    uint32_t value = dynamic ? cg_alloc_reg(C, 1) : 0;
    if (dynamic) for (uint32_t j = 0; j < v.vec_width; ++j)
        a740_isa_emit(&C->isa, a740_enc_mov_imm(v.reg+j, A740_TYPE_U32, 0, A740_FLAG_NONE));
    for (uint32_t i = row.start; i < row.end; ++i) {
        if (row.dynamic)
            a740_isa_emit(&C->isa, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_EQ, rmatch,
                           a740_gpr(row.reg), a740_imm_src(i), A740_FLAG_NONE));
        for (uint32_t j = col.start; j < col.end; ++j) {
            uint32_t word = t->words[i*stride + j];
            uint32_t dst = v.reg + (t->columns ? 0 : j);
            if (!dynamic) {
                a740_isa_emit(&C->isa, a740_enc_mov_imm(dst, A740_TYPE_U32, word, A740_FLAG_NONE));
                continue;
            }
            if (!word) continue;
            if (col.dynamic) {
                a740_isa_emit(&C->isa, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_EQ, cmatch,
                               a740_gpr(col.reg), a740_imm_src(j), A740_FLAG_NONE));
                if (row.dynamic)
                    a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_AND_B, cmatch,
                                   a740_gpr(cmatch), a740_gpr(rmatch), A740_FLAG_NONE));
            }
            a740_isa_emit(&C->isa, a740_enc_mov_imm(value, A740_TYPE_U32, word, A740_FLAG_NONE));
            a740_isa_emit(&C->isa, a740_enc_cat3(A740_OPC_SEL_B32, dst, a740_gpr(value),
                           a740_gpr(col.dynamic ? cmatch : rmatch), a740_gpr(dst), A740_FLAG_NONE));
        }
    }
    C->next_scalar_reg = live;
    return v;
}

static expr_val_t cg_primary(cg_ctx_t *C) {
    expr_val_t v;
    memset(&v, 0, sizeof(v));
    v.vec_width = 1u;
    v.elem_bytes = 4u;

    if (tok_eq(C->L.cur, "true") || tok_eq(C->L.cur, "false")) {
        v.type = v.elem_type = VT_UINT;
        v.reg = cg_alloc_reg(C, 1);
        a740_isa_emit(&C->isa, a740_enc_mov_imm(v.reg, A740_TYPE_U32, tok_eq(C->L.cur, "true"), A740_FLAG_NONE));
        lex_advance(&C->L);
        return v;
    }
    if (C->L.cur.kind == TOK_INT) {
        v.type = C->L.cur.is_unsigned ? VT_UINT : VT_INT;
        v.reg = cg_alloc_reg(C, 1);
        a740_isa_emit(&C->isa, a740_enc_mov_imm(v.reg, A740_TYPE_U32, (uint32_t)C->L.cur.ival, A740_FLAG_NONE));
        lex_advance(&C->L);
        return v;
    }
    if (C->L.cur.kind == TOK_FLOAT) {
        v.type = VT_FLOAT;
        v.reg = cg_alloc_reg(C, 1);
        a740_isa_emit(&C->isa, a740_enc_mov_imm(v.reg, A740_TYPE_F32, float_to_u32((float)C->L.cur.fval), A740_FLAG_NONE));
        lex_advance(&C->L);
        return v;
    }
    if (C->L.cur.kind == TOK_LPAREN) {
        lex_advance(&C->L);
        /* Check for C-style cast or OpenCL vector constructor (float4)(...) */
        val_type_t ct; uint32_t cb, cw;
        token_t save_cur = C->L.cur;
        const char *save_p = C->L.p;
        int save_line = C->L.line;
        bool save_hp = C->L.has_peek;
        token_t save_pk = C->L.peek;
        uint32_t cast_space;
        if (parse_type_spec(C, &ct, &cb, &cw, &cast_space, NULL, NULL, 0)) {
            bool pointer_cast = C->L.cur.kind == TOK_STAR;
            if (pointer_cast) lex_advance(&C->L);
            if (C->L.cur.kind == TOK_RPAREN) {
                lex_advance(&C->L);
                if (pointer_cast) {
                    expr_val_t inner = cg_unary(C);
                    bool local = cast_space == CL_KERNEL_ARG_ADDRESS_LOCAL;
                    if ((cast_space != CL_KERNEL_ARG_ADDRESS_GLOBAL && cast_space != CL_KERNEL_ARG_ADDRESS_CONSTANT && !local) ||
                        inner.type != (local ? VT_LOCAL_PTR : VT_GLOBAL_PTR) ||
                        inner.is_constant_ptr != (cast_space == CL_KERNEL_ARG_ADDRESS_CONSTANT) ||
                        ct == VT_STRUCT || ct == VT_VOID) {
                        log_appendf(C->log, "line %d: unsupported pointer cast or address space\n", C->L.cur.line);
                        C->has_error = true;
                        return v;
                    }
                    inner.elem_type = ct; inner.elem_bytes = cb; inner.vec_width = cw;
                    inner.lval_var = NULL; inner.struct_idx = -1;
                    return inner;
                }
                if (cw > 1u && C->L.cur.kind == TOK_LPAREN) {
                    /* Vector constructor (float4)(a, b, c, d) */
                    lex_advance(&C->L);
                    uint32_t base = cg_alloc_reg(C, cw);
                    uint32_t idx = 0;
                    while (C->L.cur.kind != TOK_RPAREN && C->L.cur.kind != TOK_EOF) {
                        expr_val_t e = cg_load_if_mem(C, cg_expr(C));
                        cg_cast_to(C, &e, ct);
                        for (uint32_t k = 0; k < e.vec_width && idx < cw; k++, idx++) {
                            a740_isa_emit(&C->isa, a740_enc_mov_gpr(base + idx, ct == VT_FLOAT ? A740_TYPE_F32 : A740_TYPE_U32,
                                                                    e.reg + k, ct == VT_FLOAT ? A740_TYPE_F32 : A740_TYPE_U32, A740_FLAG_NONE));
                        }
                        if (C->L.cur.kind == TOK_COMMA) lex_advance(&C->L);
                        else break;
                    }
                    if (C->L.cur.kind == TOK_RPAREN) lex_advance(&C->L);
                    /* Splat if single scalar given to vector constructor */
                    while (idx > 0 && idx < cw) {
                        a740_isa_emit(&C->isa, a740_enc_mov_gpr(base + idx, ct == VT_FLOAT ? A740_TYPE_F32 : A740_TYPE_U32,
                                                                base, ct == VT_FLOAT ? A740_TYPE_F32 : A740_TYPE_U32, A740_FLAG_NONE));
                        idx++;
                    }
                    v.type = ct; v.elem_type = ct; v.vec_width = cw; v.elem_bytes = cb; v.reg = base;
                    return v;
                }
                /* A cast consumes the complete unary operand. In (int)p[i]
                 * the subscript must be applied before the pointer is cast. */
                expr_val_t inner = cg_load_if_mem(C, cg_unary(C));
                cg_cast_to(C, &inner, ct);
                if (cw == 1 && inner.vec_width == 1 && cb < 4 && (ct == VT_INT || ct == VT_UINT)) {
                    uint32_t dst = cg_alloc_reg(C, 1);
                    cg_extract_lane(C, dst, inner.reg, cb * 8u, 0, ct == VT_INT);
                    inner.reg = dst;
                }
                inner.lval_var = NULL;
                inner.elem_type = ct;
                inner.elem_bytes = cb;
                return inner;
            }
        }
        /* Restore and parse parenthesized expression */
        C->L.cur = save_cur; C->L.p = save_p; C->L.line = save_line;
        C->L.has_peek = save_hp; C->L.peek = save_pk;
        v = cg_expr(C);
        if (C->L.cur.kind == TOK_RPAREN) lex_advance(&C->L);
        return v;
    }
    if (C->L.cur.kind == TOK_IDENT && tok_eq(C->L.cur, "sizeof")) {
        lex_advance(&C->L);
        uint32_t sz = 4u;
        if (C->L.cur.kind == TOK_LPAREN) {
            lex_advance(&C->L);
            val_type_t st; uint32_t sb, sw; int32_t sidx;
            if (parse_type_spec_ex(C, &st, &sb, &sw, &sidx, NULL, NULL, NULL, NULL, NULL, 0)) {
                bool ptr = false;
                while (C->L.cur.kind == TOK_STAR) { ptr = true; lex_advance(&C->L); }
                sz = ptr ? 8u : (st == VT_STRUCT && sidx >= 0 ? C->structs[sidx].total_bytes : sb * (sw == 3 ? 4 : sw));
            } else if (C->L.cur.kind == TOK_IDENT) {
                cl_var_t *sv = cg_find_var(C, C->L.cur.start, C->L.cur.len);
                if (sv) sz = (sv->type == VT_GLOBAL_PTR) ? 8u : sv->elem_bytes * (sv->vec_width == 3 ? 4 : sv->vec_width) * (sv->private_count ? sv->private_count : 1u);
                else {
                    const cl_const_table_t *table = cg_find_table(C, C->L.cur);
                    if (table) {
                        uint32_t lanes = table->vec_width == 3 ? 4 : table->vec_width;
                        sz = table->count * table->elem_bytes * (table->columns ? table->columns : lanes);
                    }
                }
                lex_advance(&C->L);
            }
            if (C->L.cur.kind == TOK_RPAREN) lex_advance(&C->L);
        }
        v.type = VT_UINT;
        v.reg = cg_alloc_reg(C, 1);
        a740_isa_emit(&C->isa, a740_enc_mov_imm(v.reg, A740_TYPE_U32, sz, A740_FLAG_NONE));
        return v;
    }
    if (C->L.cur.kind == TOK_IDENT) {
        token_t id = C->L.cur;
        lex_advance(&C->L);
        if (C->L.cur.kind == TOK_LPAREN) {
            /* Function / built-in call */
            lex_advance(&C->L);
            /* Scalar powers of literals can be folded before allocating any
             * argument temporaries. Avoid lowering general pow as powr, whose
             * domain excludes negative bases. */
            if (tok_eq(id, "pow")) {
                static const cl_const_table_t fp = { .type = VT_FLOAT, .elem_bytes = 4u };
                lexer_t scan = C->L;
                uint32_t x, y;
                if (cg_table_literal(&scan, &fp, &x) && scan.cur.kind == TOK_COMMA) {
                    lex_advance(&scan);
                    if (cg_table_literal(&scan, &fp, &y) && scan.cur.kind == TOK_RPAREN) {
                        float a, b;
                        memcpy(&a, &x, sizeof(a));
                        memcpy(&b, &y, sizeof(b));
                        v.type = v.elem_type = VT_FLOAT;
                        v.reg = cg_alloc_reg(C, 1);
                        a740_isa_emit(&C->isa, a740_enc_mov_imm(v.reg, A740_TYPE_F32, float_to_u32(powf(a, b)), A740_FLAG_NONE));
                        C->L = scan;
                        lex_advance(&C->L);
                        return v;
                    }
                }
            }
            uint32_t mark = C->next_scalar_reg;
            expr_val_t args[CG_MAX_HELPER_PARAMS];
            int nargs = 0;
            while (C->L.cur.kind != TOK_RPAREN && C->L.cur.kind != TOK_EOF && nargs < (int)CG_MAX_HELPER_PARAMS) {
                args[nargs++] = cg_expr(C);
                if (C->L.cur.kind == TOK_COMMA) lex_advance(&C->L);
                else break;
            }
            if (C->L.cur.kind != TOK_RPAREN) {
                log_appendf(C->log, "line %d: invalid argument list for '%.*s' after argument #%d\n",
                            id.line, (int)id.len, id.start, nargs);
                C->has_error = true;
                return v;
            }
            lex_advance(&C->L);
            return cg_compact_value(C, mark, cg_builtin_call(C, id.start, id.len, args, nargs));
        }
        cl_var_t *var = cg_find_var(C, id.start, id.len);
        if (!var) {
            const cl_enum_value_t *e = cg_find_enumerator(C, id);
            if (e) {
                v.type = v.elem_type = VT_INT;
                v.is_reg_element = v.read_only = true;
                v.reg = cg_alloc_reg(C, 1);
                a740_isa_emit(&C->isa, a740_enc_mov_imm(v.reg, A740_TYPE_U32, (uint32_t)e->value, A740_FLAG_NONE));
                return v;
            }
            const cl_const_table_t *table = cg_find_table(C, id);
            if (table) return cg_table_read(C, table);
            log_appendf(C->log, "line %d: undeclared identifier '%.*s'\n", id.line, (int)id.len, id.start);
            C->has_error = true;
            return v;
        }
        v.type = var->is_private_alias ? VT_PRIVATE_PTR : var->type;
        v.is_constant_ptr = var->is_constant_ptr;
        v.read_only = var->read_only;
        v.elem_type = var->elem_type;
        v.elem_bytes = var->elem_bytes;
        v.vec_width = var->vec_width;
        v.struct_idx = var->struct_idx;
        v.hw_slot = var->hw_slot;
        v.const_scalar = var->const_scalar;
        v.is_image_write = var->is_image_write;
        v.is_image_3d = var->is_image_3d;
        v.lval_var = var;
        if (var->type == VT_IMAGE || var->type == VT_SAMPLER) {
            v.reg = 0;
        } else if (var->is_const_backed) {
            uint32_t slots = cg_value_slots(var->type, var->vec_width, var->elem_bytes);
            uint32_t r = cg_alloc_reg(C, slots);
            a740_type_t it = (var->type == VT_FLOAT) ? A740_TYPE_F32 : A740_TYPE_U32;
            /* clSetKernelArg packs narrow integers into little-endian words.
             * Addresses always occupy their own slots, even for byte pointers. */
            uint32_t pack = (var->type == VT_INT || var->type == VT_UINT) && var->elem_bytes < 4u
                          ? 4u / var->elem_bytes : 1u;
            for (uint32_t i = 0; i < slots; i++) {
                a740_isa_emit(&C->isa, a740_enc_mov_const(r + i, it, var->const_scalar + i / pack, it, A740_FLAG_NONE));
                if (pack > 1u) cg_extract_lane(C, r+i, r+i, var->elem_bytes*8u, i % pack, var->type == VT_INT);
            }
            v.reg = r;
        } else if (var->is_static_local) {
            v.reg = cg_alloc_reg(C, 1);
            a740_isa_emit(&C->isa, a740_enc_mov_imm(v.reg, A740_TYPE_U32, var->local_offset, A740_FLAG_NONE));
        } else {
            v.reg = var->reg;
        }
        return v;
    }
    return v;
}

static expr_val_t cg_postfix(cg_ctx_t *C) {
    expr_val_t v = cg_primary(C);
    while (C->L.cur.kind == TOK_LBRACKET || C->L.cur.kind == TOK_DOT ||
           C->L.cur.kind == TOK_ARROW || C->L.cur.kind == TOK_INC || C->L.cur.kind == TOK_DEC) {
        if (C->L.cur.kind == TOK_LBRACKET) {
            lex_advance(&C->L);
            if (v.type == VT_PRIVATE_PTR) {
                if (!v.lval_var || !v.lval_var->is_private_alias || v.reg != v.lval_var->reg) {
                    log_appendf(C->log, "line %d: unsupported private pointer subscript\n", C->L.cur.line);
                    C->has_error = true;
                    return v;
                }
                v.type = v.elem_type; /* existing bounded register-array lowering */
                v.is_reg_element = false;
            }
            /* Flatten rectangular local and private arrays in row-major order. */
            uint32_t cols = v.lval_var && !v.is_reg_element ? v.lval_var->columns : 0;
            expr_val_t flat = {0};
            if (cols) {
                expr_val_t row = cg_load_if_mem(C, cg_expr(C));
                if (C->L.cur.kind != TOK_RBRACKET || lex_peek(&C->L).kind != TOK_LBRACKET) {
                    log_appendf(C->log, "line %d: expected two array indices\n", C->L.cur.line);
                    C->has_error = true;
                    return v;
                }
                lex_advance(&C->L); lex_advance(&C->L);
                expr_val_t col = cg_load_if_mem(C, cg_expr(C));
                if (C->L.cur.kind != TOK_RBRACKET || row.vec_width != 1 || col.vec_width != 1 ||
                    (row.type != VT_INT && row.type != VT_UINT) || (col.type != VT_INT && col.type != VT_UINT)) {
                    log_appendf(C->log, "line %d: invalid rectangular array indices\n", C->L.cur.line);
                    C->has_error = true;
                    return v;
                }
                uint32_t stride = cg_alloc_reg(C, 1);
                flat.type = VT_UINT; flat.vec_width = 1; flat.reg = cg_alloc_reg(C, 1);
                a740_isa_emit(&C->isa, a740_enc_mov_imm(stride, A740_TYPE_U32, cols, A740_FLAG_NONE));
                a740_isa_emit(&C->isa, a740_enc_cat3(A740_OPC_MAD_U24, flat.reg, a740_gpr(row.reg),
                               a740_gpr(stride), a740_gpr(col.reg), A740_FLAG_NONE));
            }
            /* Register values are never GPU addresses. Resolve literal lanes and
             * private array indices directly, including buf[i][component]. */
            if (v.type != VT_GLOBAL_PTR && v.type != VT_LOCAL_PTR) {
                uint32_t count = v.lval_var && !v.is_reg_element ? v.lval_var->private_count : 0u;
                uint32_t bound = count ? count : v.vec_width;
                bool literal = C->L.cur.kind == TOK_INT && lex_peek(&C->L).kind == TOK_RBRACKET;
                if ((!count && bound <= 1u) || (literal && C->L.cur.ival >= bound)) {
                    log_appendf(C->log, "line %d: invalid register subscript on '%s' (count %u, width %u)\n",
                                C->L.cur.line, v.lval_var ? v.lval_var->name : "expression", count, v.vec_width);
                    C->has_error = true;
                    return v;
                }
                if (!literal) {
                    expr_val_t index = cols ? flat : cg_load_if_mem(C, cg_expr(C));
                    if (C->L.cur.kind != TOK_RBRACKET || bound > (v.vec_width == 1 ? 64u : 16u) || v.is_lval_mem || v.type == VT_STRUCT ||
                        (count && v.vec_width > 4u) || vt_is_64(v.type) || index.vec_width != 1u ||
                        (index.type != VT_INT && index.type != VT_UINT)) {
                        log_appendf(C->log, "line %d: unsupported dynamic register subscript\n", C->L.cur.line);
                        C->has_error = true;
                        return v;
                    }
                    lex_advance(&C->L);
                    if (count && v.vec_width > 1u) {
                        /* Private arrays use logical-width register strides, including float3.
                         * Materialize a bounded value and never convert its index to an address. */
                        uint32_t w = v.vec_width, dst = cg_alloc_reg(C, w);
                        uint32_t live = C->next_scalar_reg, match = cg_alloc_reg(C, 1);
                        for (uint32_t j = 0; j < w; ++j)
                            a740_isa_emit(&C->isa, a740_enc_mov_gpr(dst+j, A740_TYPE_U32, v.reg+j, A740_TYPE_U32, A740_FLAG_NONE));
                        for (uint32_t i = 1; i < bound; ++i) {
                            a740_isa_emit(&C->isa, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_EQ,
                                          match, a740_gpr(index.reg), a740_imm_src(i), A740_FLAG_NONE));
                            for (uint32_t j = 0; j < w; ++j)
                                a740_isa_emit(&C->isa, a740_enc_cat3(A740_OPC_SEL_B32, dst+j,
                                              a740_gpr(v.reg+i*w+j), a740_gpr(match), a740_gpr(dst+j), A740_FLAG_NONE));
                        }
                        C->next_scalar_reg = live;
                        v.reg = dst;
                        v.lval_var = NULL;
                        v.is_reg_element = v.read_only = true;
                        continue;
                    }
                    v.vec_width = 1u;
                    v.is_reg_element = true;
                    v.indexed_count = bound;
                    /* Snapshot the index before a write could change its own selector. */
                    v.index_reg = cg_alloc_reg(C, 1);
                    a740_isa_emit(&C->isa, a740_enc_mov_gpr(v.index_reg, A740_TYPE_U32, index.reg, A740_TYPE_U32, A740_FLAG_NONE));
                    continue;
                }
                uint32_t lane = (uint32_t)C->L.cur.ival;
                lex_advance(&C->L);
                lex_advance(&C->L);
                if (!count) v.vec_width = 1u;
                if (v.is_lval_mem) {
                    uint32_t delta = cg_alloc_reg(C, 1);
                    uint32_t offset = cg_alloc_reg(C, 1);
                    a740_isa_emit(&C->isa, a740_enc_mov_imm(delta, A740_TYPE_U32, lane * v.elem_bytes, A740_FLAG_NONE));
                    a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_ADD_U, offset, a740_gpr(v.mem_off_reg), a740_gpr(delta), A740_FLAG_NONE));
                    v.mem_off_reg = offset;
                } else {
                    v.reg += lane * vt_reg_slots(v.type, v.vec_width);
                    v.is_reg_element = true;
                }
                continue;
            }
            expr_val_t idx = cols ? flat : cg_load_if_mem(C, cg_expr(C));
            if (C->L.cur.kind != TOK_RBRACKET || idx.vec_width != 1 ||
                (idx.type != VT_INT && idx.type != VT_UINT && idx.type != VT_LONG && idx.type != VT_ULONG)) {
                log_appendf(C->log, "line %d: invalid buffer index\n", C->L.cur.line);
                C->has_error = true;
                return v;
            }
            lex_advance(&C->L);
            uint32_t stride = v.elem_bytes * (v.elem_type == VT_STRUCT ? 1u : (v.vec_width == 3 ? 4u : v.vec_width));
            if (stride == 0) stride = 4u;
            uint32_t off_reg = cg_alloc_reg(C, 1);
            if (stride == 1u) {
                off_reg = idx.reg;
            } else if (stride == 4u) {
                a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_SHL_B, off_reg, a740_gpr(idx.reg), a740_imm_src(2u), A740_FLAG_NONE));
            } else if (stride == 8u) {
                a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_SHL_B, off_reg, a740_gpr(idx.reg), a740_imm_src(3u), A740_FLAG_NONE));
            } else if (stride == 16u) {
                a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_SHL_B, off_reg, a740_gpr(idx.reg), a740_imm_src(4u), A740_FLAG_NONE));
            } else {
                uint32_t sr = cg_alloc_reg(C, 1);
                a740_isa_emit(&C->isa, a740_enc_mov_imm(sr, A740_TYPE_U32, stride, A740_FLAG_NONE));
                a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_MUL_U24, off_reg, a740_gpr(idx.reg), a740_gpr(sr), A740_FLAG_NONE));
            }
            expr_val_t mem;
            memset(&mem, 0, sizeof(mem));
            mem.type = v.elem_type;
            mem.elem_type = v.elem_type;
            mem.elem_bytes = v.elem_bytes;
            mem.vec_width = v.vec_width;
            mem.struct_idx = v.struct_idx;
            mem.is_lval_mem = true;
            mem.is_local_mem = (v.type == VT_LOCAL_PTR);
            mem.is_constant_ptr = v.is_constant_ptr;
            mem.read_only = v.read_only;
            if (mem.is_local_mem) {
                uint32_t addr = cg_alloc_reg(C, 1);
                a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_ADD_U, addr, a740_gpr(v.reg), a740_gpr(off_reg), A740_FLAG_NONE));
                mem.mem_off_reg = addr;
            } else if (stride <= 2u && (idx.type == VT_INT || idx.type == VT_LONG)) {
                /* Interior pointers can have negative signed byte displacements.
                 * Make sign extension and carry explicit before a narrow access. */
                uint32_t pair = cg_alloc_reg(C, 2);
                uint32_t high = cg_alloc_reg(C, 1), carry = cg_alloc_reg(C, 1);
                a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_ASHR_B, high, a740_gpr(off_reg), a740_imm_src(31), A740_FLAG_NONE));
                a740_emit_i64_add(&C->isa, pair, pair + 1, v.reg, v.reg + 1, off_reg, high, carry);
                a740_isa_emit(&C->isa, a740_enc_mov_imm(high, A740_TYPE_U32, 0, A740_FLAG_NONE));
                mem.mem_base_reg = pair;
                mem.mem_off_reg = high;
            } else {
                mem.mem_base_reg = v.reg;
                mem.mem_off_reg = off_reg;
            }
            v = mem;
        } else if (C->L.cur.kind == TOK_DOT || C->L.cur.kind == TOK_ARROW) {
            bool is_arrow = (C->L.cur.kind == TOK_ARROW);
            lex_advance(&C->L);
            if (C->L.cur.kind == TOK_IDENT) {
                if (is_arrow || v.type == VT_STRUCT) {
                    bool priv = is_arrow && v.type == VT_PRIVATE_PTR && cg_alias_count(v);
                    bool ptr = is_arrow && (v.type == VT_GLOBAL_PTR || v.type == VT_LOCAL_PTR);
                    const cl_struct_field_t *f = NULL;
                    if ((is_arrow ? ((priv || ptr) && v.elem_type == VT_STRUCT) : !v.indexed_count) &&
                        v.struct_idx >= 0 && (uint32_t)v.struct_idx < C->num_structs) {
                        const cl_struct_def_t *sd = &C->structs[v.struct_idx];
                        for (uint32_t i = 0; !sd->invalid_layout && i < sd->num_fields; ++i) {
                            const cl_struct_field_t *field = &sd->fields[i];
                            if (tok_eq(C->L.cur, field->name) && field->offset <= sd->total_bytes &&
                                field->size_bytes <= sd->total_bytes - field->offset) { f = field; break; }
                        }
                    }
                    if (!f || f->type == VT_GLOBAL_PTR || f->type == VT_LOCAL_PTR ||
                        (!ptr && !v.is_lval_mem && ((f->offset & 3u) || f->elem_bytes < 4u))) {
                        log_appendf(C->log, "line %d: invalid or unsupported aggregate field '%.*s'\n",
                                    C->L.cur.line, (int)C->L.cur.len, C->L.cur.start);
                        C->has_error = true;
                        return v;
                    }
                    uint32_t field_offset = f->offset;
                    if (f->array_len) {
                        lex_advance(&C->L);
                        if (C->L.cur.kind != TOK_LBRACKET || lex_peek(&C->L).kind != TOK_INT) {
                            log_appendf(C->log, "line %d: expected literal field subscript\n", C->L.cur.line);
                            C->has_error = true;
                            return v;
                        }
                        lex_advance(&C->L);
                        if (C->L.cur.ival >= f->array_len || lex_peek(&C->L).kind != TOK_RBRACKET) {
                            log_appendf(C->log, "line %d: invalid field subscript\n", C->L.cur.line);
                            C->has_error = true;
                            return v;
                        }
                        field_offset += (uint32_t)C->L.cur.ival * (f->size_bytes / f->array_len);
                        lex_advance(&C->L);
                    }
                    if (ptr) {
                        v.is_local_mem = v.type == VT_LOCAL_PTR;
                        v.is_lval_mem = true;
                        v.lval_var = NULL;
                        v.mem_base_reg = v.reg;
                        if (v.is_local_mem) v.mem_off_reg = cg_struct_offset(C, v.reg, field_offset);
                        else {
                            v.mem_off_reg = cg_alloc_reg(C, 1);
                            a740_isa_emit(&C->isa, a740_enc_mov_imm(v.mem_off_reg, A740_TYPE_U32, field_offset, A740_FLAG_NONE));
                        }
                    } else if (v.is_lval_mem) {
                        v.mem_off_reg = cg_struct_offset(C, v.mem_off_reg, field_offset);
                    } else {
                        v.reg += field_offset / 4u;
                        v.is_reg_element = true;
                        if (v.lval_var && v.lval_var->is_const_backed) v.read_only = true;
                    }
                    v.type = v.elem_type = f->type;
                    v.elem_bytes = f->elem_bytes;
                    v.vec_width = f->vec_width;
                    v.struct_idx = f->struct_idx;
                    lex_advance(&C->L);
                } else {
                    token_t field = C->L.cur;
                    const char *chars = field.start;
                    bool numbered = chars[0] == 's' || chars[0] == 'S';
                    unsigned w = (unsigned)field.len - (numbered ? 1u : 0u);
                    const char *set = numbered ? "0123456789abcdef" : strchr("rgba", chars[0]) ? "rgba" : "xyzw";
                    if (numbered) ++chars;
                    bool valid = (w == 1 || w == 2 || w == 3 || w == 4 || w == 8 || w == 16) &&
                                 v.vec_width > 1 && v.vec_width <= 16 &&
                                 v.type != VT_GLOBAL_PTR && v.type != VT_LOCAL_PTR && v.type != VT_PRIVATE_PTR;
                    unsigned lane[16] = {0};
                    for (unsigned i = 0; valid && i < w; ++i) {
                        const char *pos = strchr(set, numbered ? tolower((unsigned char)chars[i]) : chars[i]);
                        if (!pos || (unsigned)(pos-set) >= v.vec_width) valid = false;
                        else lane[i] = (unsigned)(pos-set);
                    }
                    if (!valid) {
                        log_appendf(C->log, "line %d: invalid vector selection '%.*s'\n", field.line, (int)field.len, field.start);
                        C->has_error = true;
                        return v;
                    }
                    uint32_t slots = vt_reg_slots(v.type, 1);
                    bool contiguous = true;
                    for (unsigned i = 1; i < w; ++i) contiguous &= lane[i] == lane[0] + i;
                    /* A .xyz write must preserve .w, including global/local memory.
                     * Packed vectors still require a full-word load before extraction. */
                    if (contiguous && v.is_lval_mem && (v.elem_bytes == 4u || w == 1u)) {
                        v.mem_off_reg = cg_struct_offset(C, v.mem_off_reg, lane[0] * v.elem_bytes);
                    } else if (contiguous) {
                        v = cg_load_if_mem(C, v);
                        v.reg += lane[0] * slots;
                        v.is_reg_element = true;
                        if (!v.lval_var || v.lval_var->is_const_backed) v.read_only = true;
                    } else {
                        v = cg_load_if_mem(C, v);
                        uint32_t dst = cg_alloc_reg(C, slots*w);
                        for (unsigned i = 0; i < w; ++i)
                            for (unsigned j = 0; j < slots; ++j)
                                a740_isa_emit(&C->isa, a740_enc_mov_gpr(dst+i*slots+j, A740_TYPE_U32,
                                            v.reg+lane[i]*slots+j, A740_TYPE_U32, A740_FLAG_NONE));
                        v.reg = dst;
                        v.lval_var = NULL;
                        v.is_reg_element = v.read_only = true;
                    }
                    v.vec_width = w;
                    lex_advance(&C->L);
                }
            }
        } else {
            bool is_inc = (C->L.cur.kind == TOK_INC);
            lex_advance(&C->L);
            if (v.type == VT_GLOBAL_PTR || v.type == VT_LOCAL_PTR) {
                log_appendf(C->log, "line %d: pointer increment not supported\n", C->L.cur.line);
                C->has_error = true;
                return v;
            }
            expr_val_t old = cg_load_if_mem(C, v);
            /* Snapshot a register lvalue before updating it (a[i++]). */
            if (old.lval_var && old.vec_width == 1 && !vt_is_64(old.type)) {
                uint32_t save = cg_alloc_reg(C, 1);
                a740_isa_emit(&C->isa, a740_enc_mov_gpr(save, A740_TYPE_U32, old.reg, A740_TYPE_U32, A740_FLAG_NONE));
                old.reg = save;
                old.lval_var = NULL;
            }
            uint32_t nv = cg_alloc_reg(C, 1);
            a740_isa_emit(&C->isa, a740_enc_cat2_2(is_inc ? A740_OPC_ADD_U : A740_OPC_SUB_U,
                                                   nv, a740_gpr(old.reg), a740_imm_src(1u), A740_FLAG_NONE));
            expr_val_t nexpr = old;
            nexpr.reg = nv;
            cg_store_lval(C, v, nexpr);
            v = old;
        }
    }
    return v;
}

static expr_val_t cg_unary(cg_ctx_t *C) {
    if (C->L.cur.kind == TOK_MINUS) {
        lex_advance(&C->L);
        expr_val_t v = cg_load_if_mem(C, cg_unary(C));
        uint32_t dst = cg_alloc_reg(C, v.vec_width);
        for (uint32_t i = 0; i < v.vec_width; ++i) {
            if (v.type == VT_FLOAT) {
                a740_src_t s = a740_gpr(v.reg+i);
                s.neg = true;
                a740_isa_emit(&C->isa, a740_enc_cat2_1(A740_OPC_ABSNEG_F, dst+i, s, A740_FLAG_NONE));
            } else {
                a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_SUB_S, dst+i, a740_imm_src(0u), a740_gpr(v.reg+i), A740_FLAG_NONE));
            }
        }
        v.lval_var = NULL;
        v.reg = dst;
        return v;
    }
    if (C->L.cur.kind == TOK_TILDE) {
        lex_advance(&C->L);
        expr_val_t v = cg_load_if_mem(C, cg_unary(C));
        uint32_t dst = cg_alloc_reg(C, 1);
        a740_isa_emit(&C->isa, a740_enc_cat2_1(A740_OPC_NOT_B, dst, a740_gpr(v.reg), A740_FLAG_NONE));
        v.reg = dst;
        return v;
    }
    if (C->L.cur.kind == TOK_BANG) {
        lex_advance(&C->L);
        expr_val_t v = cg_load_if_mem(C, cg_unary(C));
        uint32_t dst = cg_alloc_reg(C, 1);
        a740_isa_emit(&C->isa, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_EQ, dst, a740_gpr(v.reg), a740_imm_src(0u), A740_FLAG_NONE));
        v.reg = dst;
        v.type = VT_UINT;
        return v;
    }
    if (C->L.cur.kind == TOK_STAR) {
        lex_advance(&C->L);
        expr_val_t v = cg_unary(C);
        if (v.type == VT_PRIVATE_PTR && cg_alias_count(v)) {
            v.type = v.elem_type;
            v.is_reg_element = true;
        } else if (v.type == VT_GLOBAL_PTR || v.type == VT_LOCAL_PTR) {
            v.is_local_mem = v.type == VT_LOCAL_PTR;
            v.is_lval_mem = true;
            v.lval_var = NULL;
            v.type = v.elem_type;
            v.mem_base_reg = v.reg;
            v.mem_off_reg = v.is_local_mem ? v.reg : cg_alloc_reg(C, 1);
            if (!v.is_local_mem)
                a740_isa_emit(&C->isa, a740_enc_mov_imm(v.mem_off_reg, A740_TYPE_U32, 0, A740_FLAG_NONE));
        } else {
            log_appendf(C->log, "line %d: expected pointer for dereference\n", C->L.cur.line);
            C->has_error = true;
        }
        return v;
    }
    if (C->L.cur.kind == TOK_AMP) {
        /* &buf[i] -> compute 64-bit pointer address for atomic_add(&out[0], val) */
        lex_advance(&C->L);
        expr_val_t inner = cg_postfix(C);
        if (inner.is_table_element) {
            log_appendf(C->log, "line %d: cannot take the address of an inline constant table\n", C->L.cur.line);
            C->has_error = true;
            return inner;
        }
        if (inner.is_lval_mem) {
            if (inner.is_local_mem) {
                inner.type = VT_LOCAL_PTR;
                inner.reg = inner.mem_off_reg;
                inner.is_lval_mem = false;
                return inner;
            } else {
                uint32_t pair = cg_alloc_reg(C, 2);
                uint32_t hi = cg_alloc_reg(C, 1), tmp = cg_alloc_reg(C, 1);
                a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_ASHR_B, hi, a740_gpr(inner.mem_off_reg), a740_imm_src(31u), A740_FLAG_NONE));
                a740_emit_i64_add(&C->isa, pair, pair + 1u, inner.mem_base_reg, inner.mem_base_reg + 1u,
                                  inner.mem_off_reg, hi, tmp);
                inner.type = VT_GLOBAL_PTR;
                inner.reg = pair;
                inner.is_lval_mem = false;
                return inner;
            }
        }
        if (inner.type == VT_PRIVATE_PTR || !cg_alias_count(inner) ||
            (inner.lval_var->private_count && !inner.is_reg_element)) {
            log_appendf(C->log, "line %d: unsupported private address\n", C->L.cur.line);
            C->has_error = true;
            return inner;
        }
        inner.type = VT_PRIVATE_PTR;
        return inner;
    }
    if (C->L.cur.kind == TOK_INC || C->L.cur.kind == TOK_DEC) {
        bool is_inc = (C->L.cur.kind == TOK_INC);
        lex_advance(&C->L);
        expr_val_t target = cg_unary(C);
        if (target.type == VT_GLOBAL_PTR || target.type == VT_LOCAL_PTR) {
            log_appendf(C->log, "line %d: pointer increment not supported\n", C->L.cur.line);
            C->has_error = true;
            return target;
        }
        expr_val_t cur = cg_load_if_mem(C, target);
        uint32_t nv = cg_alloc_reg(C, 1);
        a740_isa_emit(&C->isa, a740_enc_cat2_2(is_inc ? A740_OPC_ADD_U : A740_OPC_SUB_U,
                                               nv, a740_gpr(cur.reg), a740_imm_src(1u), A740_FLAG_NONE));
        cur.reg = nv;
        cg_store_lval(C, target, cur);
        return cur;
    }
    if (C->L.cur.kind == TOK_PLUS) {
        lex_advance(&C->L);
        return cg_unary(C);
    }
    return cg_postfix(C);
}

/* MULL.U forms a 16 x 16 -> 32 product. Add both cross products
 * modulo 2^32, including for negative inputs and mixed signedness. */
static void cg_mul32(cg_ctx_t *C, uint32_t dst, uint32_t a, uint32_t b) {
    uint32_t mark = C->next_scalar_reg;
    uint32_t ha = cg_alloc_reg(C, 1), hb = cg_alloc_reg(C, 1);
    a740_isa_stream_t *s = &C->isa;
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_SHR_B, ha, a740_gpr(a), a740_imm_src(16), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_SHR_B, hb, a740_gpr(b), a740_imm_src(16), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MULL_U, ha, a740_gpr(ha), a740_gpr(b), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MULL_U, hb, a740_gpr(hb), a740_gpr(a), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_ADD_U, ha, a740_gpr(ha), a740_gpr(hb), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_SHL_B, ha, a740_gpr(ha), a740_imm_src(16), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_MULL_U, dst, a740_gpr(a), a740_gpr(b), A740_FLAG_NONE));
    a740_isa_emit(s, a740_enc_cat2_2(A740_OPC_ADD_U, dst, a740_gpr(dst), a740_gpr(ha), A740_FLAG_NONE));
    C->next_scalar_reg = mark;
}

static expr_val_t cg_binop_emit(cg_ctx_t *C, tok_kind_t op, expr_val_t a, expr_val_t b) {
    a = cg_load_if_mem(C, a);
    b = cg_load_if_mem(C, b);

    /* A valid offset within one GEM object fits in a signed 32-bit byte
     * displacement. Preserve the pointer type and propagate carry/borrow. */
    if (op == TOK_PLUS && (b.type == VT_GLOBAL_PTR || b.type == VT_LOCAL_PTR)) {
        expr_val_t tmp = a; a = b; b = tmp;
    }
    if ((op == TOK_PLUS || op == TOK_MINUS) && (a.type == VT_GLOBAL_PTR || a.type == VT_LOCAL_PTR)) {
        uint32_t stride = a.elem_bytes * (a.vec_width == 3 ? 4u : a.vec_width);
        if ((b.type != VT_INT && b.type != VT_UINT && b.type != VT_LONG && b.type != VT_ULONG) ||
            b.vec_width != 1 || !stride || (stride & (stride-1u)) || stride > 32u) {
            log_appendf(C->log, "line %d: unsupported pointer offset or stride\n", C->L.cur.line);
            C->has_error = true;
            return a;
        }
        unsigned shift = 0;
        while ((1u << shift) < stride) ++shift;
        uint32_t offset = b.reg;
        if (shift) {
            offset = cg_alloc_reg(C, 1);
            a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_SHL_B, offset, a740_gpr(b.reg), a740_imm_src(shift), A740_FLAG_NONE));
        }
        expr_val_t ptr = a;
        ptr.lval_var = NULL;
        ptr.reg = cg_alloc_reg(C, a.type == VT_LOCAL_PTR ? 1 : 2);
        if (a.type == VT_LOCAL_PTR) {
            a740_isa_emit(&C->isa, a740_enc_cat2_2(op == TOK_PLUS ? A740_OPC_ADD_U : A740_OPC_SUB_U,
                          ptr.reg, a740_gpr(a.reg), a740_gpr(offset), A740_FLAG_NONE));
        } else {
            uint32_t hi = cg_alloc_reg(C, 1), tmp = cg_alloc_reg(C, 1);
            a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_ASHR_B, hi, a740_gpr(offset), a740_imm_src(31u), A740_FLAG_NONE));
            if (op == TOK_PLUS) a740_emit_i64_add(&C->isa, ptr.reg, ptr.reg+1, a.reg, a.reg+1, offset, hi, tmp);
            else a740_emit_i64_sub(&C->isa, ptr.reg, ptr.reg+1, a.reg, a.reg+1, offset, hi, tmp);
        }
        return ptr;
    }

    /* 64-bit IEEE-754 double arithmetic & comparisons */
    if (a.type == VT_DOUBLE || b.type == VT_DOUBLE) {
        cg_cast_to(C, &a, VT_DOUBLE);
        cg_cast_to(C, &b, VT_DOUBLE);
        uint32_t t0 = cg_alloc_reg(C, 1), t1 = cg_alloc_reg(C, 1), t2 = cg_alloc_reg(C, 1), t3 = cg_alloc_reg(C, 1);
        expr_val_t res;
        memset(&res, 0, sizeof(res));
        res.vec_width = 1u;
        if (op == TOK_LT || op == TOK_LE || op == TOK_GT || op == TOK_GE || op == TOK_EQ || op == TOK_NE) {
            a740_cond_t cc = A740_COND_EQ;
            if (op == TOK_LT) cc = A740_COND_LT;
            else if (op == TOK_LE) cc = A740_COND_LE;
            else if (op == TOK_GT) cc = A740_COND_GT;
            else if (op == TOK_GE) cc = A740_COND_GE;
            else if (op == TOK_NE) cc = A740_COND_NE;
            res.type = VT_UINT; res.elem_type = VT_UINT; res.elem_bytes = 4u;
            res.reg = cg_alloc_reg(C, 1);
            a740_emit_f64_cmp(&C->isa, cc, res.reg, a.reg, a.reg + 1u, b.reg, b.reg + 1u, t0, t1, t2);
            return res;
        }
        res.type = VT_DOUBLE; res.elem_type = VT_DOUBLE; res.elem_bytes = 8u;
        res.reg = cg_alloc_reg(C, 2);
        if (op == TOK_PLUS)       a740_emit_f64_add(&C->isa, res.reg, res.reg + 1u, a.reg, a.reg + 1u, b.reg, b.reg + 1u, false, t0, t1, t2, t3);
        else if (op == TOK_MINUS) a740_emit_f64_add(&C->isa, res.reg, res.reg + 1u, a.reg, a.reg + 1u, b.reg, b.reg + 1u, true, t0, t1, t2, t3);
        else if (op == TOK_STAR)  a740_emit_f64_mul(&C->isa, res.reg, res.reg + 1u, a.reg, a.reg + 1u, b.reg, b.reg + 1u, t0, t1, t2, t3);
        else if (op == TOK_SLASH) a740_emit_f64_div(&C->isa, res.reg, res.reg + 1u, a.reg, a.reg + 1u, b.reg, b.reg + 1u, t0, t1, t2, t3);
        return res;
    }

    /* 64-bit integer (long / ulong) arithmetic, shifts, bitwise & comparisons */
    if (a.type == VT_LONG || a.type == VT_ULONG || b.type == VT_LONG || b.type == VT_ULONG) {
        val_type_t lt = (a.type == VT_ULONG || b.type == VT_ULONG) ? VT_ULONG : VT_LONG;
        bool is_signed = (lt == VT_LONG);
        cg_cast_to(C, &a, lt);
        if (op != TOK_SHL && op != TOK_SHR) cg_cast_to(C, &b, lt);
        expr_val_t res;
        memset(&res, 0, sizeof(res));
        res.vec_width = 1u;
        if (op == TOK_LT || op == TOK_LE || op == TOK_GT || op == TOK_GE || op == TOK_EQ || op == TOK_NE) {
            a740_cond_t cc = A740_COND_EQ;
            if (op == TOK_LT) cc = A740_COND_LT;
            else if (op == TOK_LE) cc = A740_COND_LE;
            else if (op == TOK_GT) cc = A740_COND_GT;
            else if (op == TOK_GE) cc = A740_COND_GE;
            else if (op == TOK_NE) cc = A740_COND_NE;
            uint32_t t0 = cg_alloc_reg(C, 1), t1 = cg_alloc_reg(C, 1);
            res.type = VT_UINT; res.elem_type = VT_UINT; res.elem_bytes = 4u;
            res.reg = cg_alloc_reg(C, 1);
            a740_emit_i64_cmp(&C->isa, cc, is_signed, res.reg, a.reg, a.reg + 1u, b.reg, b.reg + 1u, t0, t1);
            return res;
        }
        res.type = lt; res.elem_type = lt; res.elem_bytes = 8u;
        res.reg = cg_alloc_reg(C, 2);
        if (op == TOK_PLUS) {
            uint32_t tmp = cg_alloc_reg(C, 1);
            a740_emit_i64_add(&C->isa, res.reg, res.reg + 1u, a.reg, a.reg + 1u, b.reg, b.reg + 1u, tmp);
        } else if (op == TOK_MINUS) {
            uint32_t tmp = cg_alloc_reg(C, 1);
            a740_emit_i64_sub(&C->isa, res.reg, res.reg + 1u, a.reg, a.reg + 1u, b.reg, b.reg + 1u, tmp);
        } else if (op == TOK_STAR) {
            uint32_t t0 = cg_alloc_reg(C, 1), t1 = cg_alloc_reg(C, 1), t2 = cg_alloc_reg(C, 1), t3 = cg_alloc_reg(C, 1);
            a740_emit_i64_mul(&C->isa, res.reg, res.reg + 1u, a.reg, a.reg + 1u, b.reg, b.reg + 1u, t0, t1, t2, t3);
        } else if (op == TOK_SHL) {
            uint32_t t0 = cg_alloc_reg(C, 1), t1 = cg_alloc_reg(C, 1);
            a740_emit_i64_shl(&C->isa, res.reg, res.reg + 1u, a.reg, a.reg + 1u, b.reg, t0, t1);
        } else if (op == TOK_SHR) {
            uint32_t t0 = cg_alloc_reg(C, 1), t1 = cg_alloc_reg(C, 1);
            a740_emit_i64_shr(&C->isa, res.reg, res.reg + 1u, a.reg, a.reg + 1u, b.reg, is_signed, t0, t1);
        } else if (op == TOK_AMP || op == TOK_PIPE || op == TOK_CARET) {
            a740_cat2_opc_t bop = (op == TOK_AMP) ? A740_OPC_AND_B : ((op == TOK_PIPE) ? A740_OPC_OR_B : A740_OPC_XOR_B);
            a740_isa_emit(&C->isa, a740_enc_cat2_2(bop, res.reg, a740_gpr(a.reg), a740_gpr(b.reg), A740_FLAG_NONE));
            a740_isa_emit(&C->isa, a740_enc_cat2_2(bop, res.reg + 1u, a740_gpr(a.reg + 1u), a740_gpr(b.reg + 1u), A740_FLAG_NONE));
        }
        return res;
    }

    bool flt = (a.type == VT_FLOAT || b.type == VT_FLOAT);
    if (flt) {
        cg_cast_to(C, &a, VT_FLOAT);
        cg_cast_to(C, &b, VT_FLOAT);
    }
    uint32_t w = a.vec_width > b.vec_width ? a.vec_width : b.vec_width;
    if (w == 0) w = 1u;
    expr_val_t res;
    memset(&res, 0, sizeof(res));
    res.vec_width = w;
    res.elem_bytes = (!flt && w > 1 && a.elem_bytes == b.elem_bytes) ? a.elem_bytes : 4u;
    res.type = flt ? VT_FLOAT : ((a.type == VT_UINT || b.type == VT_UINT) ? VT_UINT : VT_INT);
    res.elem_type = res.type;
    res.reg = cg_alloc_reg(C, w);

    for (uint32_t i = 0; i < w; i++) {
        uint32_t ra = a.reg + (i < a.vec_width ? i : 0);
        uint32_t rb = b.reg + (i < b.vec_width ? i : 0);
        uint32_t rd = res.reg + i;
        switch (op) {
            case TOK_PLUS:
                a740_isa_emit(&C->isa, a740_enc_cat2_2(flt ? A740_OPC_ADD_F : A740_OPC_ADD_U, rd, a740_gpr(ra), a740_gpr(rb), A740_FLAG_NONE));
                break;
            case TOK_MINUS:
                if (flt) {
                    a740_src_t sb = a740_gpr(rb); sb.neg = true;
                    a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_ADD_F, rd, a740_gpr(ra), sb, A740_FLAG_NONE));
                } else {
                    a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_SUB_U, rd, a740_gpr(ra), a740_gpr(rb), A740_FLAG_NONE));
                }
                break;
            case TOK_STAR: {
                if (flt) a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_MUL_F, rd, a740_gpr(ra), a740_gpr(rb), A740_FLAG_NONE));
                else cg_mul32(C, rd, ra, rb);
                break;
            }
            case TOK_SLASH:
                if (flt) {
                    uint32_t rcp = cg_alloc_reg(C, 1);
                    a740_isa_emit(&C->isa, a740_enc_cat4(A740_OPC_RCP, rcp, a740_gpr(rb), A740_FLAG_NONE));
                    a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_MUL_F, rd, a740_gpr(ra), a740_gpr(rcp), A740_FLAG_SS));
                } else {
                    /* Integer division via float rcp approximation */
                    uint32_t fa = cg_alloc_reg(C, 1), fb = cg_alloc_reg(C, 1), rcp = cg_alloc_reg(C, 1), q = cg_alloc_reg(C, 1);
                    a740_type_t it = (res.type == VT_UINT) ? A740_TYPE_U32 : A740_TYPE_S32;
                    a740_isa_emit(&C->isa, a740_enc_mov_gpr(fa, A740_TYPE_F32, ra, it, A740_FLAG_NONE));
                    a740_isa_emit(&C->isa, a740_enc_mov_gpr(fb, A740_TYPE_F32, rb, it, A740_FLAG_NONE));
                    a740_isa_emit(&C->isa, a740_enc_cat4(A740_OPC_RCP, rcp, a740_gpr(fb), A740_FLAG_NONE));
                    a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_MUL_F, q, a740_gpr(fa), a740_gpr(rcp), A740_FLAG_SS));
                    a740_isa_emit(&C->isa, a740_enc_mov_gpr(rd, it, q, A740_TYPE_F32, A740_FLAG_NONE));
                }
                break;
            case TOK_PERCENT: {
                uint32_t fa = cg_alloc_reg(C, 1), fb = cg_alloc_reg(C, 1), rcp = cg_alloc_reg(C, 1), q = cg_alloc_reg(C, 1), qi = cg_alloc_reg(C, 1), p = cg_alloc_reg(C, 1);
                a740_type_t it = (res.type == VT_UINT) ? A740_TYPE_U32 : A740_TYPE_S32;
                a740_isa_emit(&C->isa, a740_enc_mov_gpr(fa, A740_TYPE_F32, ra, it, A740_FLAG_NONE));
                a740_isa_emit(&C->isa, a740_enc_mov_gpr(fb, A740_TYPE_F32, rb, it, A740_FLAG_NONE));
                a740_isa_emit(&C->isa, a740_enc_cat4(A740_OPC_RCP, rcp, a740_gpr(fb), A740_FLAG_NONE));
                a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_MUL_F, q, a740_gpr(fa), a740_gpr(rcp), A740_FLAG_SS));
                a740_isa_emit(&C->isa, a740_enc_mov_gpr(qi, it, q, A740_TYPE_F32, A740_FLAG_NONE));
                cg_mul32(C, p, qi, rb);
                a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_SUB_U, rd, a740_gpr(ra), a740_gpr(p), A740_FLAG_NONE));
                break;
            }
            case TOK_AMP:
                a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_AND_B, rd, a740_gpr(ra), a740_gpr(rb), A740_FLAG_NONE));
                break;
            case TOK_PIPE:
                a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_OR_B, rd, a740_gpr(ra), a740_gpr(rb), A740_FLAG_NONE));
                break;
            case TOK_CARET:
                a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_XOR_B, rd, a740_gpr(ra), a740_gpr(rb), A740_FLAG_NONE));
                break;
            case TOK_SHL:
                a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_SHL_B, rd, a740_gpr(ra), a740_gpr(rb), A740_FLAG_NONE));
                break;
            case TOK_SHR:
                a740_isa_emit(&C->isa, a740_enc_cat2_2(res.type == VT_INT ? A740_OPC_ASHR_B : A740_OPC_SHR_B, rd, a740_gpr(ra), a740_gpr(rb), A740_FLAG_NONE));
                break;
            case TOK_LT: case TOK_LE: case TOK_GT: case TOK_GE: case TOK_EQ: case TOK_NE: {
                a740_cond_t cc = A740_COND_EQ;
                if (op == TOK_LT) cc = A740_COND_LT;
                else if (op == TOK_LE) cc = A740_COND_LE;
                else if (op == TOK_GT) cc = A740_COND_GT;
                else if (op == TOK_GE) cc = A740_COND_GE;
                else if (op == TOK_NE) cc = A740_COND_NE;
                a740_cat2_opc_t cop = flt ? A740_OPC_CMPS_F :
                    (a.type == VT_UINT || b.type == VT_UINT ? A740_OPC_CMPS_U : A740_OPC_CMPS_S);
                a740_isa_emit(&C->isa, a740_enc_cat2_cmp(cop, cc, rd, a740_gpr(ra), a740_gpr(rb), A740_FLAG_NONE));
                break;
            }
            case TOK_LAND: {
                uint32_t ta = cg_alloc_reg(C, 1), tb = cg_alloc_reg(C, 1);
                a740_isa_emit(&C->isa, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_NE, ta, a740_gpr(ra), a740_imm_src(0u), A740_FLAG_NONE));
                a740_isa_emit(&C->isa, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_NE, tb, a740_gpr(rb), a740_imm_src(0u), A740_FLAG_NONE));
                a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_AND_B, rd, a740_gpr(ta), a740_gpr(tb), A740_FLAG_NONE));
                break;
            }
            case TOK_LOR: {
                uint32_t ta = cg_alloc_reg(C, 1), tb = cg_alloc_reg(C, 1);
                a740_isa_emit(&C->isa, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_NE, ta, a740_gpr(ra), a740_imm_src(0u), A740_FLAG_NONE));
                a740_isa_emit(&C->isa, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_NE, tb, a740_gpr(rb), a740_imm_src(0u), A740_FLAG_NONE));
                a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_OR_B, rd, a740_gpr(ta), a740_gpr(tb), A740_FLAG_NONE));
                break;
            }
            default: break;
        }
    }
    if (op == TOK_LT || op == TOK_LE || op == TOK_GT || op == TOK_GE || op == TOK_EQ || op == TOK_NE ||
        op == TOK_LAND || op == TOK_LOR) {
        /* Vector comparisons produce all ones for true, scalar comparisons 1. */
        res.type = res.elem_type = VT_INT;
        if (w > 1) {
            res.elem_bytes = a.vec_width > 1 ? a.elem_bytes : b.elem_bytes;
            for (uint32_t i = 0; i < w; ++i)
                a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_SUB_U, res.reg+i, a740_imm_src(0),
                              a740_gpr(res.reg+i), A740_FLAG_NONE));
        }
    }
    return res;
}

static int binop_prec(tok_kind_t k) {
    switch (k) {
        case TOK_LOR: return 1;
        case TOK_LAND: return 2;
        case TOK_PIPE: return 3;
        case TOK_CARET: return 4;
        case TOK_AMP: return 5;
        case TOK_EQ: case TOK_NE: return 6;
        case TOK_LT: case TOK_LE: case TOK_GT: case TOK_GE: return 7;
        case TOK_SHL: case TOK_SHR: return 8;
        case TOK_PLUS: case TOK_MINUS: return 9;
        case TOK_STAR: case TOK_SLASH: case TOK_PERCENT: return 10;
        default: return 0;
    }
}

static expr_val_t cg_binop(cg_ctx_t *C, int min_prec) {
    uint32_t mark = C->next_scalar_reg;
    expr_val_t lhs = cg_unary(C);
    for (;;) {
        int p = binop_prec(C->L.cur.kind);
        if (p < min_prec) break;
        tok_kind_t op = C->L.cur.kind;
        lex_advance(&C->L);
        expr_val_t rhs = cg_binop(C, p + 1);
        lhs = cg_compact_value(C, mark, cg_binop_emit(C, op, lhs, rhs));
    }
    return lhs;
}

static expr_val_t cg_ternary(cg_ctx_t *C) {
    expr_val_t v = cg_binop(C, 1);
    if (C->L.cur.kind == TOK_QUESTION) {
        lex_advance(&C->L);
        expr_val_t cond = cg_load_if_mem(C, v);
        expr_val_t tval = cg_load_if_mem(C, cg_expr(C));
        if (C->L.cur.kind == TOK_COLON) lex_advance(&C->L);
        expr_val_t fval = cg_load_if_mem(C, cg_ternary(C));
        if (tval.type == VT_FLOAT || fval.type == VT_FLOAT) {
            cg_cast_to(C, &tval, VT_FLOAT);
            cg_cast_to(C, &fval, VT_FLOAT);
        }
        expr_val_t res = tval;
        res.lval_var = NULL;
        if (tval.type == VT_STRUCT || fval.type == VT_STRUCT) {
            log_appendf(C->log, "line %d: unsupported conditional aggregate\n", C->L.cur.line);
            C->has_error = true;
            return res;
        }
        uint32_t slots = vt_reg_slots(tval.type, tval.vec_width);
        if (slots != vt_reg_slots(fval.type, fval.vec_width) ||
            ((tval.type == VT_GLOBAL_PTR || tval.type == VT_LOCAL_PTR) && tval.type != fval.type)) {
            log_appendf(C->log, "line %d: incompatible conditional operands\n", C->L.cur.line);
            C->has_error = true;
            return res;
        }
        res.reg = cg_alloc_reg(C, slots);
        for (uint32_t i = 0; i < slots; ++i)
            a740_isa_emit(&C->isa, a740_enc_cat3(A740_OPC_SEL_B32, res.reg + i,
                         a740_gpr(tval.reg + i), a740_gpr(cond.reg), a740_gpr(fval.reg + i), A740_FLAG_NONE));
        return res;
    }
    return v;
}

static expr_val_t cg_expr(cg_ctx_t *C) {
    expr_val_t lhs = cg_ternary(C);
    tok_kind_t k = C->L.cur.kind;
    if (k == TOK_ASSIGN || k == TOK_PLUS_EQ || k == TOK_MINUS_EQ || k == TOK_STAR_EQ ||
        k == TOK_SLASH_EQ || k == TOK_AMP_EQ || k == TOK_PIPE_EQ || k == TOK_CARET_EQ ||
        k == TOK_SHL_EQ || k == TOK_SHR_EQ) {
        lex_advance(&C->L);
        expr_val_t rhs = cg_expr(C);
        if (k != TOK_ASSIGN) {
            tok_kind_t bop = TOK_PLUS;
            if (k == TOK_MINUS_EQ) bop = TOK_MINUS;
            else if (k == TOK_STAR_EQ) bop = TOK_STAR;
            else if (k == TOK_SLASH_EQ) bop = TOK_SLASH;
            else if (k == TOK_AMP_EQ) bop = TOK_AMP;
            else if (k == TOK_PIPE_EQ) bop = TOK_PIPE;
            else if (k == TOK_CARET_EQ) bop = TOK_CARET;
            else if (k == TOK_SHL_EQ) bop = TOK_SHL;
            else if (k == TOK_SHR_EQ) bop = TOK_SHR;
            rhs = cg_binop_emit(C, bop, lhs, rhs);
        }
        cg_store_lval(C, lhs, rhs);
        return rhs;
    }
    return lhs;
}

/* After a complete statement, a block-local name absent from the rest
 * of that block is dead. Private addresses cannot escape an inline call.
 * Keep outer locals, parameters and return slots fixed, and move remaining
 * local values down in declaration order. A shadowed name merely retains
 * a register longer. Never move a variable across a loop back edge. */
static void cg_reclaim_locals(cg_ctx_t *C, uint32_t first, uint32_t floor) {
    if (C->has_error || C->next_scalar_reg < 60u || first == C->num_vars) return;
    bool used[CG_MAX_VARS] = {0};
    lexer_t L = C->L;
    int depth = 0;
    while (L.cur.kind != TOK_EOF) {
        if (L.cur.kind == TOK_RBRACE && depth-- == 0) break;
        if (L.cur.kind == TOK_LBRACE) ++depth;
        if (L.cur.kind == TOK_IDENT) {
            for (uint32_t j = first; j < C->num_vars; ++j)
                if (!used[j] && tok_eq(L.cur, C->vars[j].name)) used[j] = true;
        }
        lex_advance(&L);
    }
    uint32_t top = floor;
    for (uint32_t j = first; j < C->num_vars; ++j) {
        cl_var_t *v = &C->vars[j];
        if (v->is_static_local || v->is_const_backed || v->is_private_alias || !v->reg) continue;
        if (!used[j]) { v->reg = 0; continue; }
        uint32_t n = cg_value_slots(v->type, v->vec_width, v->elem_bytes) * (v->private_count ? v->private_count : 1u);
        if (n > 1) top = (top+1u) & ~1u;
        if (v->reg < top || v->reg + n > C->next_scalar_reg) {
            log_appendf(C->log, "line %d: inconsistent block register range\n", L.cur.line);
            C->has_error = true;
            return;
        }
        if (v->reg > top) {
            for (uint32_t i = 0; i < n; ++i)
                a740_isa_emit(&C->isa, a740_enc_mov_gpr(top+i, A740_TYPE_U32, v->reg+i, A740_TYPE_U32, A740_FLAG_NONE));
            v->reg = top;
        }
        top += n;
    }
    C->next_scalar_reg = top;
}

static void cg_block(cg_ctx_t *C) {
    if (C->L.cur.kind != TOK_LBRACE) return;
    lex_advance(&C->L);
    uint32_t saved_vars = C->num_vars;
    uint32_t saved_reg = C->next_scalar_reg;
    while (C->L.cur.kind != TOK_RBRACE && C->L.cur.kind != TOK_EOF && !C->has_error) {
        uint32_t live = C->next_scalar_reg, first = C->num_vars;
        const char *start = C->L.cur.start;
        cg_stmt(C);
        if (!C->has_error && start == C->L.cur.start) {
            log_appendf(C->log, "line %d: unsupported statement\n", C->L.cur.line);
            C->has_error = true;
        }
        /* Only declarations outlive the full expression. Keep outer scopes
         * and return registers intact during nested inline expansion. */
        for (uint32_t i = first; i < C->num_vars; i++) {
            const cl_var_t *var = &C->vars[i];
            if (var->is_static_local) continue;
            uint32_t end = var->reg + cg_value_slots(var->type, var->vec_width, var->elem_bytes) *
                           (var->private_count ? var->private_count : 1u);
            if (live < end) live = end;
        }
        C->next_scalar_reg = live;
        cg_reclaim_locals(C, saved_vars, saved_reg);
    }
    if (C->L.cur.kind == TOK_RBRACE) lex_advance(&C->L);
    C->num_vars = saved_vars;
    C->next_scalar_reg = saved_reg;
}

static uint32_t cg_emit_cond_br_false(cg_ctx_t *C, expr_val_t cond) {
    cond = cg_load_if_mem(C, cond);
    a740_isa_emit(&C->isa, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_NE, A740_PRED_P0X,
                                             a740_gpr(cond.reg), a740_imm_src(0u), A740_FLAG_NONE));
    C->branch_depth++;
    if (C->branch_depth > C->max_branch_depth) C->max_branch_depth = C->branch_depth;
    /* Branch if !p0.x (inv=true) */
    return a740_isa_emit(&C->isa, a740_enc_br(A740_PRED_P0X, true, 0));
}

/* Handle literal sampler declarations separately from arithmetic. The
 * hardware needs a sampler descriptor, not a constant placed in a GPR. */
static bool cg_sampler_literal(cg_ctx_t *C, cl_var_t *v) {
    unsigned depth = 0;
    bool norm = false, seen_norm = false;
    uint32_t address = 0, filter = 0;
    if (C->kern->num_samp >= 16u) return false;
    for (;;) {
        while (C->L.cur.kind == TOK_LPAREN) { depth++; lex_advance(&C->L); }
        token_t t = C->L.cur;
        if (!seen_norm && (tok_eq(t, "CLK_NORMALIZED_COORDS_TRUE") || tok_eq(t, "CLK_NORMALIZED_COORDS_FALSE"))) {
            norm = tok_eq(t, "CLK_NORMALIZED_COORDS_TRUE");
            seen_norm = true;
        } else if (!address && tok_eq(t, "CLK_ADDRESS_CLAMP_TO_EDGE")) address = CL_ADDRESS_CLAMP_TO_EDGE;
        else if (!address && tok_eq(t, "CLK_ADDRESS_CLAMP")) address = CL_ADDRESS_CLAMP;
        else if (!address && tok_eq(t, "CLK_ADDRESS_NONE")) address = CL_ADDRESS_NONE;
        else if (!address && tok_eq(t, "CLK_ADDRESS_REPEAT")) address = CL_ADDRESS_REPEAT;
        else if (!address && tok_eq(t, "CLK_ADDRESS_MIRRORED_REPEAT")) address = CL_ADDRESS_MIRRORED_REPEAT;
        else if (!filter && tok_eq(t, "CLK_FILTER_NEAREST")) filter = CL_FILTER_NEAREST;
        else if (!filter && tok_eq(t, "CLK_FILTER_LINEAR")) filter = CL_FILTER_LINEAR;
        else return false;
        lex_advance(&C->L);
        while (depth && C->L.cur.kind == TOK_RPAREN) { depth--; lex_advance(&C->L); }
        if (C->L.cur.kind != TOK_PIPE) break;
        lex_advance(&C->L);
    }
    if (depth || !address || !filter || !seen_norm ||
        (!norm && (address == CL_ADDRESS_REPEAT || address == CL_ADDRESS_MIRRORED_REPEAT))) return false;
    uint32_t slot = C->kern->num_samp++;
    C->kern->inline_samplers[slot].address = address;
    C->kern->inline_samplers[slot].filter = filter;
    C->kern->inline_samplers[slot].normalized = norm;
    v->hw_slot = slot;
    return true;
}

/* A braced private array lives entirely in the previously allocated registers.
 * Omitted elements, including the tail of each nested row, are zero. */
static bool cg_array_initializer(cg_ctx_t *C, cl_var_t *v, uint32_t start, uint32_t len, uint32_t cols) {
    if (C->L.cur.kind != TOK_LBRACE || v->is_static_local || C->has_error) return false;
    lex_advance(&C->L);
    uint32_t slots = vt_reg_slots(v->type, v->vec_width), i = 0;
    while (C->L.cur.kind != TOK_RBRACE) {
        if (i >= len || C->L.cur.kind == TOK_EOF || C->has_error) return false;
        if (C->L.cur.kind == TOK_LBRACE) {
            if (!cols || i % cols || !cg_array_initializer(C, v, start + i, cols, 0)) return false;
            i += cols;
        } else {
            uint32_t live = C->next_scalar_reg;
            expr_val_t init = cg_load_if_mem(C, cg_expr(C));
            if (init.type == VT_VOID || C->has_error || init.vec_width != v->vec_width) return false;
            expr_val_t lv = {0};
            lv.type = v->type; lv.vec_width = v->vec_width; lv.reg = v->reg + (start + i) * slots;
            lv.lval_var = v; lv.is_reg_element = true;
            cg_store_lval(C, lv, init);
            C->next_scalar_reg = live;
            ++i;
        }
        if (C->L.cur.kind == TOK_COMMA) lex_advance(&C->L);
        else if (C->L.cur.kind != TOK_RBRACE) return false;
    }
    for (uint32_t j = i * slots; j < len * slots; ++j)
        a740_isa_emit(&C->isa, a740_enc_mov_imm(v->reg + start * slots + j, A740_TYPE_U32, 0, A740_FLAG_NONE));
    lex_advance(&C->L);
    return true;
}

/* Positional private aggregate initializers. Zero-fill missing members and
 * padding before writing explicitly supplied fields in declaration order. */
static bool cg_struct_init(cg_ctx_t *C, cl_var_t *v, int32_t idx, uint32_t base) {
    if (idx < 0 || (uint32_t)idx >= C->num_structs || C->L.cur.kind != TOK_LBRACE || C->has_error) return false;
    const cl_struct_def_t *sd = &C->structs[idx];
    if (sd->invalid_layout || sd->alignment < 4 || (sd->total_bytes & 3u) || sd->total_bytes > 720u) return false;
    for (uint32_t i = 0; i < sd->total_bytes / 4u; ++i)
        a740_isa_emit(&C->isa, a740_enc_mov_imm(base+i, A740_TYPE_U32, 0, A740_FLAG_NONE));
    lex_advance(&C->L);
    uint32_t i = 0;
    while (C->L.cur.kind != TOK_RBRACE) {
        if (i >= sd->num_fields || (sd->is_union && i) || C->L.cur.kind == TOK_EOF || C->has_error) return false;
        const cl_struct_field_t *f = &sd->fields[i++];
        if (f->array_len || f->elem_bytes < 4 || (f->offset & 3u)) return false;
        uint32_t dst = base + f->offset / 4u;
        if (C->L.cur.kind == TOK_LBRACE) {
            if (f->type != VT_STRUCT || !cg_struct_init(C, v, f->struct_idx, dst)) return false;
        } else {
            uint32_t live = C->next_scalar_reg;
            expr_val_t init = cg_expr(C);
            if (init.type == VT_VOID || init.vec_width != f->vec_width || C->has_error) return false;
            expr_val_t lv = {0};
            lv.type = lv.elem_type = f->type; lv.vec_width = f->vec_width; lv.elem_bytes = f->elem_bytes;
            lv.reg = dst; lv.struct_idx = f->struct_idx; lv.lval_var = v; lv.is_reg_element = true;
            cg_store_lval(C, lv, init);
            C->next_scalar_reg = live;
        }
        if (C->L.cur.kind == TOK_COMMA) lex_advance(&C->L);
        else if (C->L.cur.kind != TOK_RBRACE) return false;
    }
    lex_advance(&C->L);
    return !C->has_error;
}

static void cg_stmt(cg_ctx_t *C) {
    if (C->L.cur.kind == TOK_SEMI) { lex_advance(&C->L); return; }
    if (C->L.cur.kind == TOK_LBRACE) { cg_block(C); return; }

    if (tok_eq(C->L.cur, "return")) {
        lex_advance(&C->L);
        if (C->inline_depth > 0) {
            if (C->L.cur.kind != TOK_SEMI) {
                expr_val_t rv = cg_load_if_mem(C, cg_expr(C));
                if (C->inline_ret_type == VT_STRUCT) {
                    cg_copy_struct(C, C->inline_ret_struct, C->inline_ret_reg, NULL, rv);
                } else if (C->inline_ret_type != VT_VOID) {
                    if (rv.type < VT_INT || rv.type > VT_DOUBLE ||
                        (rv.vec_width != 1u && rv.vec_width != C->inline_ret_vec)) {
                        log_appendf(C->log, "line %d: incompatible helper return type\n", C->L.cur.line);
                        C->has_error = true;
                        return;
                    }
                    cg_cast_to(C, &rv, C->inline_ret_type);
                    uint32_t src_slots = vt_reg_slots(C->inline_ret_type, rv.vec_width);
                    uint32_t rslots = vt_reg_slots(C->inline_ret_type, C->inline_ret_vec);
                    a740_type_t it = (C->inline_ret_type == VT_FLOAT) ? A740_TYPE_F32 : A740_TYPE_U32;
                    for (uint32_t k = 0; k < rslots; k++) {
                        a740_isa_emit(&C->isa, a740_enc_mov_gpr(C->inline_ret_reg + k, it, rv.reg + k % src_slots, it, A740_FLAG_NONE));
                    }
                }
            }
            if (C->L.cur.kind == TOK_SEMI) lex_advance(&C->L);
            if (C->num_inline_rets < CG_MAX_RETS) {
                C->inline_ret_sites[C->num_inline_rets++] = a740_isa_emit(&C->isa, a740_enc_jump(0));
            }
            return;
        }
        if (C->L.cur.kind != TOK_SEMI) (void)cg_expr(C);
        if (C->L.cur.kind == TOK_SEMI) lex_advance(&C->L);
        a740_isa_emit(&C->isa, a740_enc_nop(0, A740_FLAG_SY | A740_FLAG_SS));
        a740_isa_emit(&C->isa, a740_enc_end());
        return;
    }

    if (tok_eq(C->L.cur, "do")) {
        lex_advance(&C->L);
        uint32_t saved_brks = C->num_breaks, saved_cnts = C->num_conts;
        uint32_t loop_pc = C->isa.len;
        a740_isa_emit(&C->isa, a740_enc_nop(0, A740_FLAG_JP));
        cg_stmt(C);
        uint32_t cond_pc = C->isa.len;
        for (uint32_t i = saved_cnts; i < C->num_conts; i++)
            a740_patch_branch(&C->isa, C->cont_sites[i], (int32_t)cond_pc - (int32_t)C->cont_sites[i]);
        if (tok_eq(C->L.cur, "while")) lex_advance(&C->L);
        if (C->L.cur.kind == TOK_LPAREN) lex_advance(&C->L);
        expr_val_t cond = cg_load_if_mem(C, cg_expr(C));
        if (C->L.cur.kind == TOK_RPAREN) lex_advance(&C->L);
        if (C->L.cur.kind == TOK_SEMI) lex_advance(&C->L);
        a740_isa_emit(&C->isa, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_NE, A740_PRED_P0X,
                                                 a740_gpr(cond.reg), a740_imm_src(0u), A740_FLAG_NONE));
        uint32_t br_back = a740_isa_emit(&C->isa, a740_enc_br(A740_PRED_P0X, false, 0));
        a740_patch_branch(&C->isa, br_back, (int32_t)loop_pc - (int32_t)br_back);
        uint32_t exit_pc = C->isa.len;
        for (uint32_t i = saved_brks; i < C->num_breaks; i++)
            a740_patch_branch(&C->isa, C->break_sites[i], (int32_t)exit_pc - (int32_t)C->break_sites[i]);
        C->num_breaks = saved_brks; C->num_conts = saved_cnts;
        a740_isa_emit(&C->isa, a740_enc_nop(0, A740_FLAG_JP));
        return;
    }

    if (tok_eq(C->L.cur, "switch")) {
        lex_advance(&C->L);
        uint32_t saved_brks = C->num_breaks;
        if (C->L.cur.kind == TOK_LPAREN) lex_advance(&C->L);
        expr_val_t sval = cg_load_if_mem(C, cg_expr(C));
        if (C->L.cur.kind == TOK_RPAREN) lex_advance(&C->L);
        if (C->L.cur.kind == TOK_LBRACE) {
            lex_advance(&C->L);
            uint32_t prev_skip = UINT32_MAX;
            while (C->L.cur.kind != TOK_RBRACE && C->L.cur.kind != TOK_EOF && !C->has_error) {
                if (tok_eq(C->L.cur, "case")) {
                    lex_advance(&C->L);
                    expr_val_t cv = cg_load_if_mem(C, cg_expr(C));
                    if (C->L.cur.kind == TOK_COLON) lex_advance(&C->L);
                    if (prev_skip != UINT32_MAX) {
                        uint32_t here = C->isa.len;
                        a740_patch_branch(&C->isa, prev_skip, (int32_t)here - (int32_t)prev_skip);
                        a740_isa_emit(&C->isa, a740_enc_nop(0, A740_FLAG_JP));
                    }
                    a740_isa_emit(&C->isa, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_EQ, A740_PRED_P0X,
                                                             a740_gpr(sval.reg), a740_gpr(cv.reg), A740_FLAG_NONE));
                    prev_skip = a740_isa_emit(&C->isa, a740_enc_br(A740_PRED_P0X, true, 0));
                } else if (tok_eq(C->L.cur, "default")) {
                    lex_advance(&C->L);
                    if (C->L.cur.kind == TOK_COLON) lex_advance(&C->L);
                    if (prev_skip != UINT32_MAX) {
                        uint32_t here = C->isa.len;
                        a740_patch_branch(&C->isa, prev_skip, (int32_t)here - (int32_t)prev_skip);
                        a740_isa_emit(&C->isa, a740_enc_nop(0, A740_FLAG_JP));
                        prev_skip = UINT32_MAX;
                    }
                } else {
                    cg_stmt(C);
                }
            }
            if (C->L.cur.kind == TOK_RBRACE) lex_advance(&C->L);
            uint32_t exit_pc = C->isa.len;
            if (prev_skip != UINT32_MAX)
                a740_patch_branch(&C->isa, prev_skip, (int32_t)exit_pc - (int32_t)prev_skip);
            for (uint32_t i = saved_brks; i < C->num_breaks; i++)
                a740_patch_branch(&C->isa, C->break_sites[i], (int32_t)exit_pc - (int32_t)C->break_sites[i]);
            C->num_breaks = saved_brks;
            a740_isa_emit(&C->isa, a740_enc_nop(0, A740_FLAG_JP));
        }
        return;
    }

    if (tok_eq(C->L.cur, "if")) {
        lex_advance(&C->L);
        if (C->L.cur.kind == TOK_LPAREN) lex_advance(&C->L);
        expr_val_t cond = cg_expr(C);
        if (C->L.cur.kind == TOK_RPAREN) lex_advance(&C->L);
        uint32_t br_idx = cg_emit_cond_br_false(C, cond);
        cg_stmt(C);
        if (tok_eq(C->L.cur, "else")) {
            lex_advance(&C->L);
            uint32_t jmp_idx = a740_isa_emit(&C->isa, a740_enc_jump(0));
            uint32_t else_pc = C->isa.len;
            a740_patch_branch(&C->isa, br_idx, (int32_t)else_pc - (int32_t)br_idx);
            a740_isa_emit(&C->isa, a740_enc_nop(0, A740_FLAG_JP));
            cg_stmt(C);
            uint32_t end_pc = C->isa.len;
            a740_patch_branch(&C->isa, jmp_idx, (int32_t)end_pc - (int32_t)jmp_idx);
            a740_isa_emit(&C->isa, a740_enc_nop(0, A740_FLAG_JP));
        } else {
            uint32_t end_pc = C->isa.len;
            a740_patch_branch(&C->isa, br_idx, (int32_t)end_pc - (int32_t)br_idx);
            a740_isa_emit(&C->isa, a740_enc_nop(0, A740_FLAG_JP));
        }
        if (C->branch_depth > 0) C->branch_depth--;
        return;
    }

    if (tok_eq(C->L.cur, "while")) {
        lex_advance(&C->L);
        uint32_t saved_brks = C->num_breaks, saved_cnts = C->num_conts;
        uint32_t loop_pc = C->isa.len;
        a740_isa_emit(&C->isa, a740_enc_nop(0, A740_FLAG_JP));
        if (C->L.cur.kind == TOK_LPAREN) lex_advance(&C->L);
        expr_val_t cond = cg_expr(C);
        if (C->L.cur.kind == TOK_RPAREN) lex_advance(&C->L);
        uint32_t br_exit = cg_emit_cond_br_false(C, cond);
        cg_stmt(C);
        uint32_t back = a740_isa_emit(&C->isa, a740_enc_jump(0));
        a740_patch_branch(&C->isa, back, (int32_t)loop_pc - (int32_t)back);
        uint32_t exit_pc = C->isa.len;
        a740_patch_branch(&C->isa, br_exit, (int32_t)exit_pc - (int32_t)br_exit);
        for (uint32_t i = saved_brks; i < C->num_breaks; i++)
            a740_patch_branch(&C->isa, C->break_sites[i], (int32_t)exit_pc - (int32_t)C->break_sites[i]);
        for (uint32_t i = saved_cnts; i < C->num_conts; i++)
            a740_patch_branch(&C->isa, C->cont_sites[i], (int32_t)loop_pc - (int32_t)C->cont_sites[i]);
        C->num_breaks = saved_brks; C->num_conts = saved_cnts;
        a740_isa_emit(&C->isa, a740_enc_nop(0, A740_FLAG_JP));
        if (C->branch_depth > 0) C->branch_depth--;
        return;
    }

    if (tok_eq(C->L.cur, "for")) {
        lex_advance(&C->L);
        uint32_t saved_vars = C->num_vars;
        uint32_t saved_brks = C->num_breaks, saved_cnts = C->num_conts;
        if (C->L.cur.kind == TOK_LPAREN) lex_advance(&C->L);
        /* Init */
        if (C->L.cur.kind != TOK_SEMI) cg_stmt(C);
        else lex_advance(&C->L);
        /* Cond */
        uint32_t cond_pc = C->isa.len;
        a740_isa_emit(&C->isa, a740_enc_nop(0, A740_FLAG_JP));
        uint32_t br_exit = UINT32_MAX;
        if (C->L.cur.kind != TOK_SEMI) {
            expr_val_t cond = cg_expr(C);
            br_exit = cg_emit_cond_br_false(C, cond);
        }
        if (C->L.cur.kind == TOK_SEMI) lex_advance(&C->L);
        /* Save step lexer position to emit after body */
        lexer_t step_lex = C->L;
        bool has_step = (C->L.cur.kind != TOK_RPAREN);
        int paren = 0;
        while (C->L.cur.kind != TOK_EOF && (paren > 0 || C->L.cur.kind != TOK_RPAREN)) {
            if (C->L.cur.kind == TOK_LPAREN) paren++;
            else if (C->L.cur.kind == TOK_RPAREN) paren--;
            lex_advance(&C->L);
        }
        if (C->L.cur.kind == TOK_RPAREN) lex_advance(&C->L);
        /* Body */
        cg_stmt(C);
        uint32_t step_pc = C->isa.len;
        for (uint32_t i = saved_cnts; i < C->num_conts; i++)
            a740_patch_branch(&C->isa, C->cont_sites[i], (int32_t)step_pc - (int32_t)C->cont_sites[i]);
        if (has_step) {
            lexer_t after_body = C->L;
            C->L = step_lex;
            (void)cg_expr(C);
            C->L = after_body;
        }
        uint32_t back = a740_isa_emit(&C->isa, a740_enc_jump(0));
        a740_patch_branch(&C->isa, back, (int32_t)cond_pc - (int32_t)back);
        uint32_t exit_pc = C->isa.len;
        if (br_exit != UINT32_MAX) {
            a740_patch_branch(&C->isa, br_exit, (int32_t)exit_pc - (int32_t)br_exit);
            if (C->branch_depth > 0) C->branch_depth--;
        }
        for (uint32_t i = saved_brks; i < C->num_breaks; i++)
            a740_patch_branch(&C->isa, C->break_sites[i], (int32_t)exit_pc - (int32_t)C->break_sites[i]);
        C->num_breaks = saved_brks; C->num_conts = saved_cnts;
        C->num_vars = saved_vars;
        a740_isa_emit(&C->isa, a740_enc_nop(0, A740_FLAG_JP));
        return;
    }

    if (tok_eq(C->L.cur, "break")) {
        lex_advance(&C->L);
        if (C->L.cur.kind == TOK_SEMI) lex_advance(&C->L);
        if (C->num_breaks < CG_MAX_BREAKS)
            C->break_sites[C->num_breaks++] = a740_isa_emit(&C->isa, a740_enc_jump(0));
        return;
    }

    if (tok_eq(C->L.cur, "continue")) {
        lex_advance(&C->L);
        if (C->L.cur.kind == TOK_SEMI) lex_advance(&C->L);
        if (C->num_conts < CG_MAX_BREAKS)
            C->cont_sites[C->num_conts++] = a740_isa_emit(&C->isa, a740_enc_jump(0));
        return;
    }

    /* Variable declaration check */
    val_type_t vt; uint32_t vb, vw, addr_q; uint64_t type_q; int32_t sidx;
    token_t sc = C->L.cur; const char *sp = C->L.p; int sl = C->L.line; bool shp = C->L.has_peek; token_t spk = C->L.peek;
    if (parse_type_spec_ex(C, &vt, &vb, &vw, &sidx, &addr_q, NULL, &type_q, NULL, NULL, 0)) {
        while (C->L.cur.kind != TOK_SEMI && C->L.cur.kind != TOK_EOF) {
            bool is_ptr = false;
            while (C->L.cur.kind == TOK_STAR) { is_ptr = true; lex_advance(&C->L); }
            if (C->L.cur.kind != TOK_IDENT) break;
            token_t vn = C->L.cur;
            lex_advance(&C->L);
            uint32_t arr_len = 0, columns = 0;
            if (C->L.cur.kind == TOK_LBRACKET) {
                lex_advance(&C->L);
                if (C->L.cur.kind != TOK_INT || !C->L.cur.ival || C->L.cur.ival > 32768u ||
                    is_ptr || lex_peek(&C->L).kind != TOK_RBRACKET) {
                    log_appendf(C->log, "line %d: unsupported array declaration\n", vn.line);
                    C->has_error = true;
                    return;
                }
                arr_len = (uint32_t)C->L.cur.ival;
                lex_advance(&C->L);
                lex_advance(&C->L);
                if (C->L.cur.kind == TOK_LBRACKET) {
                    lex_advance(&C->L);
                    if (C->L.cur.kind != TOK_INT || !C->L.cur.ival || C->L.cur.ival > 32768u / arr_len ||
                        lex_peek(&C->L).kind != TOK_RBRACKET) {
                        log_appendf(C->log, "line %d: invalid array column count\n", vn.line);
                        C->has_error = true;
                        return;
                    }
                    columns = (uint32_t)C->L.cur.ival;
                    arr_len *= columns;
                    lex_advance(&C->L);
                    lex_advance(&C->L);
                }
                if (C->L.cur.kind == TOK_LBRACKET || (C->L.cur.kind == TOK_ASSIGN && addr_q == CL_KERNEL_ARG_ADDRESS_LOCAL)) {
                    log_appendf(C->log, "line %d: unsupported array rank or local initializer\n", vn.line);
                    C->has_error = true;
                    return;
                }
            }
            if (is_ptr && addr_q == CL_KERNEL_ARG_ADDRESS_PRIVATE) {
                log_appendf(C->log, "line %d: private pointer variable not supported\n", vn.line);
                C->has_error = true;
                return;
            }
            val_type_t decl_vt = is_ptr ? (addr_q == CL_KERNEL_ARG_ADDRESS_LOCAL ? VT_LOCAL_PTR : VT_GLOBAL_PTR) : vt;
            cl_var_t *v = cg_add_var(C, vn.start, vn.len, decl_vt, vw);
            if (v) {
                v->elem_type = vt;
                v->elem_bytes = vb ? vb : 4u;
                v->struct_idx = sidx;
                v->columns = columns;
                v->is_constant_ptr = is_ptr && addr_q == CL_KERNEL_ARG_ADDRESS_CONSTANT;
                v->read_only = is_ptr && (type_q & CL_KERNEL_ARG_TYPE_CONST);
                if (addr_q == CL_KERNEL_ARG_ADDRESS_LOCAL && arr_len > 0) {
                    v->type = VT_LOCAL_PTR;
                    v->is_static_local = true;
                    v->local_offset = C->kern->static_local_bytes;
                    uint64_t bytes = (uint64_t)arr_len * v->elem_bytes * (vw == 3u ? 4u : vw);
                    if (bytes > 32768u - v->local_offset) {
                        log_appendf(C->log, "line %d: local memory limit exceeded\n", vn.line);
                        C->has_error = true;
                        return;
                    }
                    C->kern->static_local_bytes += ((uint32_t)bytes + 15u) & ~15u;
                } else {
                    if (arr_len && (addr_q != CL_KERNEL_ARG_ADDRESS_PRIVATE || vt == VT_STRUCT)) {
                        log_appendf(C->log, "line %d: unsupported array storage\n", vn.line);
                        C->has_error = true;
                        return;
                    }
                    v->private_count = arr_len;
                    v->reg = cg_alloc_reg(C, cg_value_slots(decl_vt, vw, v->elem_bytes) * (arr_len ? arr_len : 1u));
                }
            }
            if (v && v->type == VT_STRUCT && C->L.cur.kind == TOK_ASSIGN && lex_peek(&C->L).kind == TOK_LBRACE) {
                lex_advance(&C->L);
                if (!cg_struct_init(C, v, v->struct_idx, v->reg)) {
                    log_appendf(C->log, "line %d: invalid aggregate initializer\n", vn.line);
                    C->has_error = true;
                    return;
                }
            } else if (v && C->L.cur.kind == TOK_ASSIGN && (arr_len || vt == VT_SAMPLER)) {
                lex_advance(&C->L);
                bool ok = arr_len ? cg_array_initializer(C, v, 0, arr_len, columns) : cg_sampler_literal(C, v);
                if (!ok) {
                    log_appendf(C->log, "line %d: invalid %s initializer\n", vn.line, arr_len ? "array" : "sampler");
                    C->has_error = true;
                    return;
                }
            } else if (C->L.cur.kind == TOK_ASSIGN) {
                lex_advance(&C->L);
                expr_val_t init = cg_load_if_mem(C, cg_expr(C));
                if (v) {
                    expr_val_t lv;
                    memset(&lv, 0, sizeof(lv));
                    lv.type = v->type; lv.vec_width = v->vec_width; lv.reg = v->reg; lv.lval_var = v;
                    lv.struct_idx = v->struct_idx; lv.elem_bytes = v->elem_bytes;
                    cg_store_lval(C, lv, init);
                }
            }
            if (v && v->type == VT_STRUCT && (type_q & CL_KERNEL_ARG_TYPE_CONST)) v->read_only = true;
            if (C->L.cur.kind == TOK_COMMA) lex_advance(&C->L);
            else break;
        }
        if (C->L.cur.kind == TOK_SEMI) lex_advance(&C->L);
        return;
    }
    C->L.cur = sc; C->L.p = sp; C->L.line = sl; C->L.has_peek = shp; C->L.peek = spk;

    /* Expression statement */
    (void)cg_expr(C);
    if (C->L.cur.kind == TOK_SEMI) lex_advance(&C->L);
}

static void cg_skip_attributes(cg_ctx_t *C) {
    while (tok_eq(C->L.cur, "__attribute__") || tok_eq(C->L.cur, "__attribute")) {
        lex_advance(&C->L);
        if (C->L.cur.kind != TOK_LPAREN) break;
        int depth = 0;
        do {
            if (C->L.cur.kind == TOK_LPAREN) ++depth;
            else if (C->L.cur.kind == TOK_RPAREN) --depth;
            lex_advance(&C->L);
        } while (depth && C->L.cur.kind != TOK_EOF);
    }
}

/* A top-level parameter array decays to a single pointer. Reject extra
 * indirections and multidimensional parameters until strides are modeled. */
static bool cg_param_decl(cg_ctx_t *C, char name[64], bool *ptr, uint64_t *qual) {
    *ptr = C->L.cur.kind == TOK_STAR;
    if (*ptr) lex_advance(&C->L);
    for (;;) {
        cg_skip_attributes(C);
        token_t t = C->L.cur;
        if (tok_eq(t, "restrict") || tok_eq(t, "__restrict") || tok_eq(t, "__restrict__"))
            *qual |= CL_KERNEL_ARG_TYPE_RESTRICT;
        else if (!(tok_eq(t, "const") || tok_eq(t, "__const") || tok_eq(t, "__const__") ||
                   tok_eq(t, "volatile") || tok_eq(t, "__volatile__"))) break;
        lex_advance(&C->L);
    }
    if (C->L.cur.kind != TOK_IDENT || C->L.cur.len >= 64u) return false;
    memcpy(name, C->L.cur.start, C->L.cur.len);
    name[C->L.cur.len] = '\0';
    lex_advance(&C->L);
    if (!*ptr && C->L.cur.kind == TOK_LBRACKET) {
        *ptr = true;
        lex_advance(&C->L);
        if (C->L.cur.kind == TOK_INT) lex_advance(&C->L);
        if (C->L.cur.kind != TOK_RBRACKET) return false;
        lex_advance(&C->L);
    }
    cg_skip_attributes(C);
    return C->L.cur.kind == TOK_COMMA || C->L.cur.kind == TOK_RPAREN;
}

static int compile_one_kernel(cg_ctx_t *C, a740_cl_compiled_kernel_t *kern) {
    memset(kern, 0, sizeof(*kern));
    C->kern = kern;
    C->num_vars = 0;
    C->scope_floor = 0;
    /* Put file-scope names before kernel arguments so local names win.
     * Assign hardware slots after processing the argument samplers. */
    for (uint32_t i = 0; i < C->sampler_count; ++i) {
        token_t name = C->sampler_names[i];
        if (!cg_add_var(C, name.start, name.len, VT_SAMPLER, 1)) return -1;
    }
    C->next_scalar_reg = 4u; /* r0.x/y/z = local_id, start user regs at r1.x */
    C->max_scalar_reg = 4u;
    C->branch_depth = 0;
    C->max_branch_depth = 0;
    C->num_breaks = 0;
    C->num_conts = 0;
    a740_isa_init(&C->isa);

    /* Optional __attribute__((reqd_work_group_size(x, y, z))) */
    while (tok_eq(C->L.cur, "__attribute__")) {
        lex_advance(&C->L);
        int depth = 0;
        if (C->L.cur.kind == TOK_LPAREN) { depth = 1; lex_advance(&C->L); }
        while (depth > 0 && C->L.cur.kind != TOK_EOF) {
            if (tok_eq(C->L.cur, "reqd_work_group_size")) {
                lex_advance(&C->L);
                if (C->L.cur.kind == TOK_LPAREN) {
                    depth++;
                    lex_advance(&C->L);
                    for (int d = 0; d < 3; d++) {
                        if (C->L.cur.kind == TOK_INT) {
                            kern->reqd_wg_size[d] = (uint32_t)C->L.cur.ival;
                            lex_advance(&C->L);
                        }
                        if (C->L.cur.kind == TOK_COMMA) lex_advance(&C->L);
                    }
                }
            }
            if (C->L.cur.kind == TOK_LPAREN) depth++;
            else if (C->L.cur.kind == TOK_RPAREN) depth--;
            lex_advance(&C->L);
        }
    }

    /* Return type (void) */
    if (tok_eq(C->L.cur, "void")) lex_advance(&C->L);
    if (C->L.cur.kind != TOK_IDENT) {
        log_appendf(C->log, "line %d: expected kernel function name\n", C->L.cur.line);
        a740_isa_free(&C->isa);
        return -1;
    }
    size_t nlen = C->L.cur.len < A740_CL_MAX_NAME_LEN - 1u ? C->L.cur.len : A740_CL_MAX_NAME_LEN - 1u;
    memcpy(kern->name, C->L.cur.start, nlen);
    kern->name[nlen] = '\0';
    lex_advance(&C->L);

    /* Parameter list */
    if (C->L.cur.kind != TOK_LPAREN) {
        log_appendf(C->log, "line %d: expected '(' after kernel name '%s'\n", C->L.cur.line, kern->name);
        a740_isa_free(&C->isa);
        return -1;
    }
    lex_advance(&C->L);

    uint32_t next_const = A740_C_ARG_BASE_SCALAR; /* c4.x */
    while (C->L.cur.kind != TOK_RPAREN && C->L.cur.kind != TOK_EOF) {
        if (tok_eq(C->L.cur, "void") && lex_peek(&C->L).kind == TOK_RPAREN) {
            lex_advance(&C->L);
            break;
        }
        val_type_t vt; uint32_t vb, vw, aq, acq; uint64_t tq; int32_t sidx; bool img_3d; char tname[64];
        cg_skip_attributes(C);
        if (!parse_type_spec_ex(C, &vt, &vb, &vw, &sidx, &aq, &acq, &tq, &img_3d, tname, sizeof(tname))) {
            token_t bad = C->L.cur;
            log_appendf(C->log, "line %d: invalid parameter type in kernel '%s' #%u near '%.*s'\n",
                        bad.line, kern->name, kern->num_args + 1u, bad.kind == TOK_IDENT ? (int)(bad.len < 63 ? bad.len : 63) : 0,
                        bad.kind == TOK_IDENT ? bad.start : "");
            a740_isa_free(&C->isa);
            return -1;
        }
        bool is_ptr = false;
        char aname[64] = {0};
        if (!cg_param_decl(C, aname, &is_ptr, &tq) || vt == VT_VOID ||
            (is_ptr && (vt == VT_IMAGE || vt == VT_SAMPLER)) ||
            (vt == VT_STRUCT && (sidx < 0 || C->structs[sidx].invalid_layout)) ||
            (!is_ptr && vt == VT_FLOAT && vb == 2)) {
            log_appendf(C->log, "line %d: invalid parameter declaration in kernel '%s' #%u (%s)\n",
                        C->L.cur.line, kern->name, kern->num_args + 1u, tname);
            a740_isa_free(&C->isa);
            return -1;
        }

        if (kern->num_args >= A740_CL_MAX_ARGS) {
            log_appendf(C->log, "line %d: too many kernel arguments\n", C->L.cur.line);
            a740_isa_free(&C->isa);
            return -1;
        } else {
            a740_cl_arg_meta_t *am = &kern->args[kern->num_args++];
            memset(am, 0, sizeof(*am));
            snprintf(am->name, sizeof(am->name), "%s", aname);
            snprintf(am->type_name, sizeof(am->type_name), "%s%s", tname, is_ptr ? "*" : "");
            am->addr_qual = aq;
            am->access_qual = acq;
            am->type_qual = tq;

            if (vt == VT_IMAGE) {
                am->kind = A740_ARG_IMAGE;
                am->size_bytes = sizeof(void *);
                am->is_image_write = (acq == CL_KERNEL_ARG_ACCESS_WRITE_ONLY || acq == CL_KERNEL_ARG_ACCESS_READ_WRITE);
                am->is_image_3d = img_3d;
                if (am->access_qual == CL_KERNEL_ARG_ACCESS_NONE)
                    am->access_qual = CL_KERNEL_ARG_ACCESS_READ_ONLY;
                am->hw_slot = am->is_image_write ? kern->num_uav++ : kern->num_tex++;
                /* Reserve 4 dwords in constant RAM for (width, height, depth, row_pitch) */
                next_const = (next_const + 3u) & ~3u;
                am->const_scalar = next_const;
                am->const_dwords = 4u;
                next_const += 4u;
            } else if (vt == VT_SAMPLER) {
                am->kind = A740_ARG_SAMPLER;
                am->size_bytes = sizeof(void *);
                am->hw_slot = kern->num_samp++;
                am->const_scalar = next_const;
                am->const_dwords = 1u;
                next_const += 1u;
            } else if (is_ptr && aq == CL_KERNEL_ARG_ADDRESS_LOCAL) {
                am->kind = A740_ARG_LOCAL_PTR;
                am->size_bytes = 0u;
                am->const_scalar = next_const;
                am->const_dwords = 1u;
                next_const += 1u;
            } else if (is_ptr || vt == VT_GLOBAL_PTR) {
                if (next_const & 1u) next_const++;
                am->kind = (aq == CL_KERNEL_ARG_ADDRESS_CONSTANT) ? A740_ARG_CONSTANT_PTR : A740_ARG_GLOBAL_PTR;
                am->size_bytes = sizeof(void *);
                am->const_scalar = next_const;
                am->const_dwords = 2u;
                next_const += 2u;
            } else if (vt_is_64(vt)) {
                if (next_const & 1u) next_const++;
                am->kind = (vw > 1u) ? A740_ARG_VECTOR : A740_ARG_SCALAR_64;
                am->size_bytes = 8u * vw;
                am->const_scalar = next_const;
                am->const_dwords = 2u * vw;
                next_const += 2u * vw;
            } else {
                am->kind = (vw > 1u) ? A740_ARG_VECTOR : A740_ARG_SCALAR_32;
                am->size_bytes = (vb ? vb : 4u) * (vw == 3 ? 4u : vw);
                am->const_scalar = next_const;
                am->const_dwords = (am->size_bytes + 3u) / 4u;
                next_const += am->const_dwords;
            }

            if (next_const > 256u || am->size_bytes > 64u) {
                log_appendf(C->log, "line %d: kernel '%s' parameter #%u exceeds constant storage\n",
                            C->L.cur.line, kern->name, kern->num_args);
                a740_isa_free(&C->isa);
                return -1;
            }
            if (aname[0]) {
                val_type_t var_vt = is_ptr ? (aq == CL_KERNEL_ARG_ADDRESS_LOCAL ? VT_LOCAL_PTR : VT_GLOBAL_PTR) : vt;
                cl_var_t *v = cg_add_var(C, aname, strlen(aname), var_vt, vw);
                if (v) {
                    v->elem_type = vt;
                    v->elem_bytes = vb ? vb : 4u;
                    v->struct_idx = sidx;
                    v->const_scalar = am->const_scalar;
                    v->hw_slot = am->hw_slot;
                    v->is_image_write = am->is_image_write;
                    v->is_image_3d = am->is_image_3d;
                    v->is_const_backed = (vt != VT_IMAGE && vt != VT_SAMPLER);
                    v->is_constant_ptr = is_ptr && aq == CL_KERNEL_ARG_ADDRESS_CONSTANT;
                    v->read_only = is_ptr && (tq & CL_KERNEL_ARG_TYPE_CONST);
                }
            }
        }
        if (C->L.cur.kind == TOK_COMMA) lex_advance(&C->L);
        else break;
    }
    if (C->L.cur.kind == TOK_RPAREN) lex_advance(&C->L);

    cg_skip_attributes(C);
    lexer_t body = C->L;
    for (uint32_t i = 0; i < C->sampler_count; ++i) {
        token_t name = C->sampler_names[i];
        cl_var_t *sample = &C->vars[i];
        C->L = C->sampler_values[i];
        if (!cg_sampler_literal(C, sample) || C->L.cur.kind != TOK_SEMI) {
            log_appendf(C->log, "line %d: invalid program sampler\n", name.line);
            a740_isa_free(&C->isa);
            return -1;
        }
    }
    C->L = body;
    if (C->L.cur.kind != TOK_LBRACE) {
        log_appendf(C->log, "line %d: expected '{' for kernel '%s'\n", C->L.cur.line, kern->name);
        a740_isa_free(&C->isa);
        return -1;
    }
    cg_block(C);
    if (C->has_error || C->isa.oom) {
        a740_isa_free(&C->isa);
        return -1;
    }

    a740_isa_finalize(&C->isa);
    kern->isa_words = C->isa.insns;
    kern->isa_word_count = C->isa.len;
    kern->full_regs = (C->max_scalar_reg >> 2) + 1u;
    if (kern->full_regs < 2u) kern->full_regs = 2u;
    if (kern->full_regs > 48u) kern->full_regs = 48u;
    kern->half_regs = 0u;
    kern->branchstack = C->max_branch_depth;
    if (kern->branchstack > 63u) kern->branchstack = 63u;
    kern->constlen_vec4s = (next_const + 3u) / 4u;
    if (kern->constlen_vec4s < 4u) kern->constlen_vec4s = 4u;
    /* Transfer ownership of isa_words to kern */
    C->isa.insns = NULL;
    C->isa.len = 0;
    C->isa.cap = 0;
    return 0;
}

/* Distinguish a tagged record definition from a function that returns
 * a tagged record. Do not consume the return type on the first pass. */
static bool cg_record_definition(lexer_t L) {
    if (!tok_eq(L.cur, "struct") && !tok_eq(L.cur, "union")) return false;
    lex_advance(&L);
    if (L.cur.kind == TOK_IDENT) lex_advance(&L);
    return L.cur.kind == TOK_LBRACE;
}

static void parse_struct_or_union_def(cg_ctx_t *C, bool is_union, bool is_typedef) {
    char tag[64] = {0};
    if (C->L.cur.kind == TOK_IDENT) {
        size_t tl = C->L.cur.len < 63u ? C->L.cur.len : 63u;
        memcpy(tag, C->L.cur.start, tl);
        lex_advance(&C->L);
    }
    if (C->L.cur.kind != TOK_LBRACE) return;
    lex_advance(&C->L);
    if (C->num_structs >= CG_MAX_STRUCTS) return;
    int32_t sidx = (int32_t)C->num_structs++;
    cl_struct_def_t *sd = &C->structs[sidx];
    memset(sd, 0, sizeof(*sd));
    snprintf(sd->name, sizeof(sd->name), "%s", tag);
    sd->is_union = is_union;

    uint32_t off = 0, max_align = 1u, max_sz = 0;
    while (C->L.cur.kind != TOK_RBRACE && C->L.cur.kind != TOK_EOF) {
        val_type_t ft; uint32_t fb, fw; int32_t fsidx;
        if (!parse_type_spec_ex(C, &ft, &fb, &fw, &fsidx, NULL, NULL, NULL, NULL, NULL, 0)) {
            sd->invalid_layout = true;
            lex_advance(&C->L);
            continue;
        }
        bool is_ptr = false;
        while (C->L.cur.kind == TOK_STAR) { is_ptr = true; lex_advance(&C->L); }
        while (C->L.cur.kind == TOK_IDENT) {
            if (sd->num_fields < CG_MAX_STRUCT_FIELDS) {
                cl_struct_field_t *f = &sd->fields[sd->num_fields++];
                memset(f, 0, sizeof(*f));
                size_t fl = C->L.cur.len < 63u ? C->L.cur.len : 63u;
                memcpy(f->name, C->L.cur.start, fl);
                f->type = is_ptr ? VT_GLOBAL_PTR : ft;
                f->elem_bytes = is_ptr ? 8u : (fb ? fb : 4u);
                f->vec_width = is_ptr ? 1u : fw;
                f->struct_idx = fsidx;
                uint32_t fsz = (ft == VT_STRUCT && !is_ptr && fsidx >= 0)
                    ? C->structs[fsidx].total_bytes
                    : (f->elem_bytes * (f->vec_width == 3 ? 4u : f->vec_width));
                uint32_t align = ft == VT_STRUCT && !is_ptr && fsidx >= 0 ? C->structs[fsidx].alignment : fsz;
                /* Array alignment is that of its element. The padded size
                 * participates in the offsets of all following fields. */
                if (lex_peek(&C->L).kind == TOK_LBRACKET) {
                    lex_advance(&C->L);
                    lex_advance(&C->L);
                    if (C->L.cur.kind != TOK_INT || !C->L.cur.ival || !fsz ||
                        C->L.cur.ival > (1u << 20) / fsz || lex_peek(&C->L).kind != TOK_RBRACKET) {
                        sd->invalid_layout = true;
                        continue;
                    }
                    f->array_len = (uint32_t)C->L.cur.ival;
                    fsz *= f->array_len;
                    lex_advance(&C->L);
                }
                if (!align || !fsz || fsz > (1u << 20) || (align & (align - 1)) || is_ptr ||
                    ft == VT_VOID || ft == VT_IMAGE || ft == VT_SAMPLER ||
                    (fsidx >= 0 && C->structs[fsidx].invalid_layout)) {
                    sd->invalid_layout = true;
                    align = fsz = 4u;
                }
                if (align > max_align) max_align = align;
                if (is_union) {
                    f->offset = 0;
                    if (fsz > max_sz) max_sz = fsz;
                } else {
                    off = (off + align - 1u) & ~(align - 1u);
                    f->offset = off;
                    off += fsz;
                }
                f->size_bytes = fsz;
            } else sd->invalid_layout = true;
            lex_advance(&C->L);
            if (C->L.cur.kind == TOK_COMMA) lex_advance(&C->L);
            else break;
        }
        if (C->L.cur.kind == TOK_SEMI) lex_advance(&C->L);
    }
    if (C->L.cur.kind == TOK_RBRACE) lex_advance(&C->L);
    uint32_t raw_sz = is_union ? max_sz : off;
    sd->alignment = max_align;
    sd->total_bytes = (raw_sz + max_align - 1u) & ~(max_align - 1u);
    if (sd->total_bytes == 0) sd->total_bytes = 4u;

    if (is_typedef && C->L.cur.kind == TOK_IDENT) {
        size_t al = C->L.cur.len < 63u ? C->L.cur.len : 63u;
        if (!sd->name[0]) { memcpy(sd->name, C->L.cur.start, al); sd->name[al] = '\0'; }
        if (C->num_typedefs < CG_MAX_TYPEDEFS) {
            cl_typedef_t *td = &C->typedefs[C->num_typedefs++];
            memset(td, 0, sizeof(*td));
            memcpy(td->alias, C->L.cur.start, al);
            td->type = VT_STRUCT;
            td->elem_bytes = sd->total_bytes;
            td->vec_width = 1u;
            td->struct_idx = sidx;
        }
        lex_advance(&C->L);
    }
    if (C->L.cur.kind == TOK_SEMI) lex_advance(&C->L);
}

/* Program-scope enumerators are integer constants, independent of any
 * kernel register file. Evaluate in wider intermediates and reject values
 * that cannot be represented by the signed 32-bit OpenCL C enum ABI. */
static bool cg_enum_expr(cg_ctx_t *C, int prec, unsigned depth, int64_t *result) {
    if (depth >= 32u) return false;
    lexer_t *L = &C->L;
    token_t tok = L->cur;
    int64_t a;
    lex_advance(L);
    if (tok.kind == TOK_LPAREN) {
        if (!cg_enum_expr(C, 1, depth+1, &a) || L->cur.kind != TOK_RPAREN) return false;
        lex_advance(L);
    } else if (tok.kind == TOK_PLUS || tok.kind == TOK_MINUS || tok.kind == TOK_TILDE || tok.kind == TOK_BANG) {
        if (!cg_enum_expr(C, 11, depth+1, &a)) return false;
        if (tok.kind == TOK_MINUS) a = -a;
        if (tok.kind == TOK_TILDE) a = ~a;
        if (tok.kind == TOK_BANG) a = !a;
    } else if (tok.kind == TOK_INT) {
        if (tok.ival > (uint64_t)INT32_MAX + 1u) return false;
        a = (int64_t)tok.ival;
    } else if (tok.kind == TOK_IDENT) {
        const cl_enum_value_t *prev = cg_find_enumerator(C, tok);
        if (!prev) return false;
        a = prev->value;
    } else return false;
    while (binop_prec(L->cur.kind) >= prec) {
        tok_kind_t op = L->cur.kind;
        int64_t b;
        lex_advance(L);
        if (!cg_enum_expr(C, binop_prec(op)+1, depth+1, &b)) return false;
        switch (op) {
        case TOK_PLUS: a += b; break;
        case TOK_MINUS: a -= b; break;
        case TOK_STAR: a *= b; break;
        case TOK_SLASH: if (!b) return false; a /= b; break;
        case TOK_PERCENT: if (!b) return false; a %= b; break;
        case TOK_PIPE: a |= b; break;
        case TOK_AMP: a &= b; break;
        case TOK_CARET: a ^= b; break;
        case TOK_SHL: if (b < 0 || b >= 32 || a < 0) return false; a <<= b; break;
        case TOK_SHR: if (b < 0 || b >= 32) return false; a >>= b; break;
        default: return false;
        }
        if (a < INT32_MIN || a > INT32_MAX) return false;
    }
    *result = a;
    return true;
}

static bool cg_enum_definition(lexer_t probe) {
    if (tok_eq(probe.cur, "typedef")) lex_advance(&probe);
    if (!tok_eq(probe.cur, "enum")) return false;
    lex_advance(&probe);
    if (probe.cur.kind == TOK_IDENT) lex_advance(&probe);
    return probe.cur.kind == TOK_LBRACE;
}

static bool cg_parse_enum(cg_ctx_t *C) {
    lexer_t *L = &C->L;
    bool alias = tok_eq(L->cur, "typedef");
    if (alias) lex_advance(L);
    lex_advance(L); /* enum */
    if (L->cur.kind == TOK_IDENT) {
        if (C->num_enum_tags >= CG_MAX_ENUM_TAGS || L->cur.len > 58 || cg_enum_has_tag(C, L->cur)) return false;
        C->enum_tags[C->num_enum_tags++] = L->cur;
        lex_advance(L);
    }
    lex_advance(L); /* '{' */
    int64_t next = 0;
    do {
        token_t name = L->cur;
        if (name.kind != TOK_IDENT || C->num_enum_values >= CG_MAX_ENUM_VALUES || cg_find_enumerator(C, name)) return false;
        lex_advance(L);
        if (L->cur.kind == TOK_ASSIGN) {
            lex_advance(L);
            if (!cg_enum_expr(C, 1, 0, &next)) return false;
        }
        if (next < INT32_MIN || next > INT32_MAX) return false;
        cl_enum_value_t *value = &C->enum_values[C->num_enum_values++];
        value->name = name;
        value->value = (int32_t)next++;
        if (L->cur.kind != TOK_COMMA) break;
        lex_advance(L);
    } while (L->cur.kind != TOK_RBRACE);
    if (L->cur.kind != TOK_RBRACE) return false;
    lex_advance(L);
    if (alias) {
        if (L->cur.kind != TOK_IDENT || C->num_typedefs >= CG_MAX_TYPEDEFS ||
            L->cur.len >= sizeof(C->typedefs[0].alias) || cg_find_typedef(C, L->cur.start, L->cur.len)) return false;
        cl_typedef_t *td = &C->typedefs[C->num_typedefs++];
        memcpy(td->alias, L->cur.start, L->cur.len);
        td->type = VT_INT;
        td->elem_bytes = 4;
        td->vec_width = 1;
        td->struct_idx = -1;
        lex_advance(L);
    }
    if (L->cur.kind != TOK_SEMI) return false;
    lex_advance(L);
    return true;
}

static void skip_braced_body(cg_ctx_t *C) {
    if (C->L.cur.kind != TOK_LBRACE) return;
    int depth = 1;
    lex_advance(&C->L);
    while (depth > 0 && C->L.cur.kind != TOK_EOF) {
        if (C->L.cur.kind == TOK_LBRACE) depth++;
        else if (C->L.cur.kind == TOK_RBRACE) depth--;
        lex_advance(&C->L);
    }
    if (depth) {
        log_appendf(C->log, "line %d: unterminated function body\n", C->L.cur.line);
        C->has_error = true;
    }
}

int a740_cl_compile_source(const char *source,
                           const char *options,
                           a740_cl_compiled_program_t *out_prog) {
    if (!source || !out_prog) return -1;
    memset(out_prog, 0, sizeof(*out_prog));

    log_buf_t lb = {0};
    char *pp_log = NULL;
    char *pp = a740_cl_preprocess(source, options, &pp_log);
    if (pp_log) {
        log_appendf(&lb, "%s", pp_log);
        free(pp_log);
    }
    if (!pp) {
        log_appendf(&lb, "error: preprocessing failed\n");
        out_prog->build_log = lb.data;
        out_prog->build_log_len = lb.len;
        return -1;
    }

    cg_ctx_t *C = (cg_ctx_t *)calloc(1, sizeof(*C));
    if (!C) {
        free(pp);
        free(lb.data);
        return -1;
    }
    C->L.src = pp;
    C->L.p = pp;
    C->L.line = 1;
    C->log = &lb;
    lex_advance(&C->L);

    a740_cl_compiled_kernel_t *kernels =
        (a740_cl_compiled_kernel_t *)calloc(A740_CL_MAX_KERNELS, sizeof(*kernels));
    if (!kernels) {
        free(C);
        free(pp);
        free(lb.data);
        return -1;
    }

    /* Register helpers and constants before generating code. A helper may
     * have only a prototype before the kernel and its definition after it. */
    lexer_t pending[A740_CL_MAX_KERNELS];
    uint32_t nk = 0;
    while (C->L.cur.kind != TOK_EOF && !C->has_error) {
        if (tok_eq(C->L.cur, "__kernel") || tok_eq(C->L.cur, "kernel")) {
            lex_advance(&C->L);
            if (nk >= A740_CL_MAX_KERNELS) {
                log_appendf(&lb, "error: too many kernels (>%u)\n", A740_CL_MAX_KERNELS);
                C->has_error = true;
                break;
            }
            lexer_t start = C->L;
            while (C->L.cur.kind != TOK_LBRACE && C->L.cur.kind != TOK_SEMI && C->L.cur.kind != TOK_EOF)
                lex_advance(&C->L);
            if (C->L.cur.kind == TOK_SEMI) {
                lex_advance(&C->L);
                continue;
            }
            if (C->L.cur.kind == TOK_EOF) {
                log_appendf(&lb, "line %d: missing kernel body\n", start.cur.line);
                C->has_error = true;
                break;
            }
            pending[nk++] = start;
            skip_braced_body(C);
        } else if (cg_enum_definition(C->L)) {
            if (!cg_parse_enum(C)) {
                log_appendf(&lb, "line %d: invalid or unsupported enum definition\n", C->L.cur.line);
                C->has_error = true;
            }
        } else if (tok_eq(C->L.cur, "typedef")) {
            lex_advance(&C->L);
            if (tok_eq(C->L.cur, "struct") || tok_eq(C->L.cur, "union")) {
                bool is_u = tok_eq(C->L.cur, "union");
                lex_advance(&C->L);
                parse_struct_or_union_def(C, is_u, true);
            } else {
                val_type_t tt; uint32_t tb, tw; int32_t tsidx;
                if (parse_type_spec_ex(C, &tt, &tb, &tw, &tsidx, NULL, NULL, NULL, NULL, NULL, 0) &&
                    C->L.cur.kind == TOK_IDENT && C->num_typedefs < CG_MAX_TYPEDEFS) {
                    cl_typedef_t *td = &C->typedefs[C->num_typedefs++];
                    memset(td, 0, sizeof(*td));
                    size_t al = C->L.cur.len < 63u ? C->L.cur.len : 63u;
                    memcpy(td->alias, C->L.cur.start, al);
                    td->type = tt; td->elem_bytes = tb; td->vec_width = tw; td->struct_idx = tsidx;
                    lex_advance(&C->L);
                }
                if (C->L.cur.kind == TOK_SEMI) lex_advance(&C->L);
            }
        } else if (cg_record_definition(C->L)) {
            bool is_u = tok_eq(C->L.cur, "union");
            lex_advance(&C->L);
            parse_struct_or_union_def(C, is_u, false);
        } else {
            /* Attempt to parse a top-level user-defined helper function definition */
            lexer_t save = C->L;
            val_type_t rt; uint32_t rb, rw, raq; int32_t rsidx; uint64_t rtq;
            if (parse_type_spec_ex(C, &rt, &rb, &rw, &rsidx, &raq, NULL, &rtq, NULL, NULL, 0)) {
                while (tok_eq(C->L.cur, "const") || tok_eq(C->L.cur, "__const") ||
                       tok_eq(C->L.cur, "constant") || tok_eq(C->L.cur, "__constant")) {
                    rtq |= CL_KERNEL_ARG_TYPE_CONST;
                    lex_advance(&C->L);
                }
                if (rt == VT_SAMPLER && C->L.cur.kind == TOK_IDENT && lex_peek(&C->L).kind == TOK_ASSIGN) {
                    if (C->sampler_count == 16u) {
                        log_appendf(&lb, "line %d: too many program samplers\n", C->L.cur.line);
                        C->has_error = true;
                        break;
                    }
                    C->sampler_names[C->sampler_count] = C->L.cur;
                    lex_advance(&C->L);
                    lex_advance(&C->L);
                    C->sampler_values[C->sampler_count++] = C->L;
                    while (C->L.cur.kind != TOK_SEMI && C->L.cur.kind != TOK_EOF) lex_advance(&C->L);
                    continue;
                }
                if ((raq == CL_KERNEL_ARG_ADDRESS_CONSTANT || (rtq & CL_KERNEL_ARG_TYPE_CONST)) &&
                    C->L.cur.kind == TOK_IDENT && lex_peek(&C->L).kind == TOK_LBRACKET) {
                    token_t name = C->L.cur;
                    if (!cg_parse_table(C, rt, rb, rw)) {
                        log_appendf(&lb, "line %d: invalid or unsupported constant array '%.*s'\n",
                                    name.line, (int)name.len, name.start);
                        C->has_error = true;
                    }
                    continue;
                }
                cg_skip_attributes(C);
                if (C->L.cur.kind == TOK_IDENT && lex_peek(&C->L).kind == TOK_LPAREN &&
                    C->num_helpers < CG_MAX_HELPERS) {
                    cl_helper_fn_t *hf = &C->helpers[C->num_helpers];
                    memset(hf, 0, sizeof(*hf));
                    size_t nl = C->L.cur.len < 63u ? C->L.cur.len : 63u;
                    memcpy(hf->name, C->L.cur.start, nl);
                    hf->ret_type = rt; hf->ret_bytes = rb; hf->ret_vec = rw; hf->ret_struct_idx = rsidx;
                    lex_advance(&C->L); /* ident */
                    lex_advance(&C->L); /* '(' */
                    while (C->L.cur.kind != TOK_RPAREN && C->L.cur.kind != TOK_EOF) {
                        if (tok_eq(C->L.cur, "void") && lex_peek(&C->L).kind == TOK_RPAREN) { lex_advance(&C->L); break; }
                        val_type_t pt; uint32_t pb, pw, paq; int32_t psidx; uint64_t ptq;
                        if (!parse_type_spec_ex(C, &pt, &pb, &pw, &psidx, &paq, NULL, &ptq, NULL, NULL, 0)) break;
                        bool pp_ptr = false;
                        if (hf->num_params >= CG_MAX_HELPER_PARAMS) break;
                        {
                            cl_helper_param_t *p = &hf->params[hf->num_params];
                            if (!cg_param_decl(C, p->name, &pp_ptr, &ptq)) break;
                            ++hf->num_params;
                            p->is_ptr = pp_ptr;
                            p->read_only = pp_ptr && (ptq & CL_KERNEL_ARG_TYPE_CONST);
                            p->addr_qual = paq;
                            p->type = !pp_ptr ? pt : paq == CL_KERNEL_ARG_ADDRESS_LOCAL ? VT_LOCAL_PTR :
                                      paq == CL_KERNEL_ARG_ADDRESS_PRIVATE ? VT_PRIVATE_PTR : VT_GLOBAL_PTR;
                            p->elem_type = pt;
                            p->elem_bytes = pb ? pb : 4u;
                            p->vec_width = pw ? pw : 1u;
                            p->struct_idx = psidx;
                        }
                        if (C->L.cur.kind == TOK_COMMA) lex_advance(&C->L);
                        else break;
                    }
                    bool complete = C->L.cur.kind == TOK_RPAREN;
                    if (complete) lex_advance(&C->L);
                    cg_skip_attributes(C);
                    if (complete && C->L.cur.kind == TOK_SEMI) {
                        /* Never reinterpret a const array parameter in a prototype as a table. */
                        lex_advance(&C->L);
                        continue;
                    }
                    if (complete && C->L.cur.kind == TOK_LBRACE) {
                        hf->body_lex = C->L;
                        C->num_helpers++;
                        skip_braced_body(C);
                        continue;
                    }
                }
            }
            C->L = save;
            lex_advance(&C->L);
        }
    }

    for (uint32_t i = 0; i < nk && !C->has_error; ++i) {
        C->L = pending[i];
        if (compile_one_kernel(C, &kernels[i]) != 0) {
            if (kernels[i].name[0]) log_appendf(&lb, "kernel: %.63s\n", kernels[i].name);
            C->has_error = true;
        }
    }
    bool err = C->has_error;
    free(C);
    free(pp);
    if (err) {
        for (uint32_t i = 0; i < nk; i++) free(kernels[i].isa_words);
        free(kernels);
        out_prog->build_log = lb.data;
        out_prog->build_log_len = lb.len;
        return -1;
    }

    out_prog->num_kernels = nk;
    out_prog->kernels = kernels;
    out_prog->build_log = lb.data;
    out_prog->build_log_len = lb.len;
    return 0;
}

/* SPIR-V IL compiler is implemented in a740_cl_spirv.c */

/* ---- A7CL Program Binary Serialization / Deserialization ---- */
typedef struct a7cl_bin_hdr {
    uint32_t magic;
    uint32_t version;
    uint32_t num_kernels;
    uint32_t reserved;
} a7cl_bin_hdr_t;

int a740_cl_serialize_program(const a740_cl_compiled_program_t *prog,
                              uint8_t **out_buf,
                              size_t *out_size) {
    if (!prog || !out_buf || !out_size) return -1;
    size_t total = sizeof(a7cl_bin_hdr_t);
    for (uint32_t i = 0; i < prog->num_kernels; i++) {
        total += sizeof(a740_cl_compiled_kernel_t);
        total += (size_t)prog->kernels[i].isa_word_count * sizeof(uint64_t);
    }
    uint8_t *buf = (uint8_t *)malloc(total);
    if (!buf) return -1;

    uint8_t *p = buf;
    a7cl_bin_hdr_t hdr = { A740_CL_BINARY_MAGIC, A740_CL_BINARY_VERSION, prog->num_kernels, 0u };
    memcpy(p, &hdr, sizeof(hdr));
    p += sizeof(hdr);
    for (uint32_t i = 0; i < prog->num_kernels; i++) {
        a740_cl_compiled_kernel_t copy = prog->kernels[i];
        copy.isa_words = NULL;
        memcpy(p, &copy, sizeof(copy));
        p += sizeof(copy);
        size_t ibytes = (size_t)prog->kernels[i].isa_word_count * sizeof(uint64_t);
        if (ibytes > 0 && prog->kernels[i].isa_words) {
            memcpy(p, prog->kernels[i].isa_words, ibytes);
            p += ibytes;
        }
    }
    *out_buf = buf;
    *out_size = total;
    return 0;
}

int a740_cl_deserialize_program(const uint8_t *buf,
                                size_t size,
                                a740_cl_compiled_program_t *out_prog) {
    if (!buf || size < sizeof(a7cl_bin_hdr_t) || !out_prog) return -1;
    memset(out_prog, 0, sizeof(*out_prog));

    a7cl_bin_hdr_t hdr;
    memcpy(&hdr, buf, sizeof(hdr));
    if (hdr.magic != A740_CL_BINARY_MAGIC || hdr.version != A740_CL_BINARY_VERSION ||
        hdr.num_kernels > A740_CL_MAX_KERNELS) return -1;

    a740_cl_compiled_kernel_t *kernels =
        (a740_cl_compiled_kernel_t *)calloc(hdr.num_kernels ? hdr.num_kernels : 1u, sizeof(*kernels));
    if (!kernels) return -1;

    size_t off = sizeof(hdr);
    for (uint32_t i = 0; i < hdr.num_kernels; i++) {
        if (off + sizeof(a740_cl_compiled_kernel_t) > size) goto fail;
        memcpy(&kernels[i], buf + off, sizeof(a740_cl_compiled_kernel_t));
        kernels[i].isa_words = NULL;
        off += sizeof(a740_cl_compiled_kernel_t);
        if (kernels[i].num_args > A740_CL_MAX_ARGS || kernels[i].isa_word_count > (1u << 20)) goto fail;
        size_t ibytes = (size_t)kernels[i].isa_word_count * sizeof(uint64_t);
        if (off + ibytes > size) goto fail;
        if (ibytes > 0) {
            kernels[i].isa_words = (uint64_t *)malloc(ibytes);
            if (!kernels[i].isa_words) goto fail;
            memcpy(kernels[i].isa_words, buf + off, ibytes);
            off += ibytes;
        }
    }
    out_prog->num_kernels = hdr.num_kernels;
    out_prog->kernels = kernels;
    return 0;

fail:
    for (uint32_t i = 0; i < hdr.num_kernels; i++) free(kernels[i].isa_words);
    free(kernels);
    return -1;
}

void a740_cl_compiled_program_free(a740_cl_compiled_program_t *prog) {
    if (!prog) return;
    if (prog->kernels) {
        for (uint32_t i = 0; i < prog->num_kernels; i++) {
            free(prog->kernels[i].isa_words);
        }
        free(prog->kernels);
    }
    free(prog->build_log);
    memset(prog, 0, sizeof(*prog));
}
