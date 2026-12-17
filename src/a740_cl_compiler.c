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
    VT_STRUCT,
    VT_IMAGE,
    VT_SAMPLER,
} val_type_t;

static inline bool vt_is_64(val_type_t t) {
    return t == VT_LONG || t == VT_ULONG || t == VT_DOUBLE || t == VT_GLOBAL_PTR;
}

static inline uint32_t vt_reg_slots(val_type_t t, uint32_t vec_w) {
    uint32_t w = vec_w ? vec_w : 1u;
    if (vt_is_64(t)) return 2u * w;
    return w;
}

#define CG_MAX_STRUCTS       32u
#define CG_MAX_STRUCT_FIELDS 32u
#define CG_MAX_TYPEDEFS      64u
#define CG_MAX_HELPERS       64u
#define CG_MAX_HELPER_PARAMS 16u

typedef struct cl_struct_field {
    char       name[64];
    val_type_t type;
    uint32_t   elem_bytes;
    uint32_t   vec_width;
    uint32_t   offset;
    uint32_t   size_bytes;
    int32_t    struct_idx;
} cl_struct_field_t;

typedef struct cl_struct_def {
    char              name[64];
    bool              is_union;
    cl_struct_field_t fields[CG_MAX_STRUCT_FIELDS];
    uint32_t          num_fields;
    uint32_t          total_bytes;
} cl_struct_def_t;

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
    uint32_t   vec_width;    /* 1, 2, 3, 4 */
    int32_t    struct_idx;   /* >= 0 if struct or pointer to struct */
    uint32_t   reg;          /* GPR scalar id (or reg_lo for 64-bit) */
    uint32_t   const_scalar; /* non-zero if backed by constant RAM */
    uint32_t   local_offset; /* for static __local arrays */
    uint32_t   hw_slot;      /* tex/samp/uav slot for images & samplers */
    bool       is_image_write;
    bool       is_image_3d;
    bool       is_const_backed;
    bool       is_static_local;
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
    /* Program-wide structs, typedefs, and helper functions */
    cl_struct_def_t            structs[CG_MAX_STRUCTS];
    uint32_t                   num_structs;
    cl_typedef_t               typedefs[CG_MAX_TYPEDEFS];
    uint32_t                   num_typedefs;
    cl_helper_fn_t             helpers[CG_MAX_HELPERS];
    uint32_t                   num_helpers;
    /* Inline helper return tracking */
    uint32_t                   inline_depth;
    uint32_t                   inline_ret_reg;
    val_type_t                 inline_ret_type;
    uint32_t                   inline_ret_vec;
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
    if (C->next_scalar_reg + count > 180u) {
        /* Recycle temporary register pool if exhausted in huge expressions */
        C->next_scalar_reg = 160u;
    }
    uint32_t r = C->next_scalar_reg;
    C->next_scalar_reg += count;
    if (C->next_scalar_reg > C->max_scalar_reg) C->max_scalar_reg = C->next_scalar_reg;
    return r;
}

static cl_var_t *cg_find_var(cg_ctx_t *C, const char *name, size_t len) {
    for (int i = (int)C->num_vars - 1; i >= 0; i--) {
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
    if (C->num_vars >= CG_MAX_VARS) return NULL;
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
static void cg_stmt(cg_ctx_t *C);
static void cg_block(cg_ctx_t *C);

static void cg_cast_to(cg_ctx_t *C, expr_val_t *v, val_type_t dst_t) {
    if (v->type == dst_t || dst_t == VT_VOID || dst_t == VT_STRUCT || dst_t == VT_IMAGE || dst_t == VT_SAMPLER) return;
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

static expr_val_t cg_load_if_mem(cg_ctx_t *C, expr_val_t v) {
    if (!v.is_lval_mem) return v;
    if (v.elem_type == VT_STRUCT) return v; /* keep struct memory reference for .field access */
    uint32_t w = v.vec_width ? v.vec_width : 1u;
    uint32_t slots = vt_is_64(v.elem_type) ? (2u * w) : w;
    uint32_t dst = cg_alloc_reg(C, slots);
    a740_type_t it = vt_to_isa_type(v.elem_type, v.elem_bytes);
    if (v.is_local_mem) {
        a740_isa_emit(&C->isa, a740_enc_ldl(dst, v.mem_off_reg, 0, it, slots, A740_FLAG_NONE));
    } else {
        a740_isa_emit(&C->isa, a740_enc_ldg_a(dst, v.mem_base_reg, v.mem_off_reg, it, slots, A740_FLAG_NONE));
    }
    a740_isa_emit(&C->isa, a740_enc_nop(0, A740_FLAG_SY));
    v.reg = dst;
    v.type = v.elem_type;
    v.is_lval_mem = false;
    v.lval_var = NULL;
    return v;
}

static void cg_store_lval(cg_ctx_t *C, expr_val_t lhs, expr_val_t rhs) {
    rhs = cg_load_if_mem(C, rhs);
    if (lhs.is_lval_mem) {
        cg_cast_to(C, &rhs, lhs.elem_type);
        uint32_t w = lhs.vec_width ? lhs.vec_width : 1u;
        uint32_t slots = vt_is_64(lhs.elem_type) ? (2u * w) : w;
        a740_type_t it = vt_to_isa_type(lhs.elem_type, lhs.elem_bytes);
        if (lhs.is_local_mem) {
            a740_isa_emit(&C->isa, a740_enc_stl(lhs.mem_off_reg, 0, rhs.reg, it, slots, A740_FLAG_NONE));
        } else {
            a740_isa_emit(&C->isa, a740_enc_stg_a(lhs.mem_base_reg, lhs.mem_off_reg, rhs.reg, it, slots, A740_FLAG_NONE));
        }
    } else if (lhs.lval_var) {
        cg_cast_to(C, &rhs, lhs.lval_var->type);
        uint32_t slots = vt_reg_slots(lhs.lval_var->type, lhs.lval_var->vec_width);
        uint32_t rslots = vt_reg_slots(rhs.type, rhs.vec_width);
        a740_type_t it = (lhs.lval_var->type == VT_FLOAT) ? A740_TYPE_F32 : A740_TYPE_U32;
        for (uint32_t i = 0; i < slots; i++) {
            a740_isa_emit(&C->isa, a740_enc_mov_gpr(lhs.lval_var->reg + i, it, rhs.reg + (i < rslots ? i : 0), it, A740_FLAG_NONE));
        }
    }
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

    bool saw_type = false;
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
        if (tok_eq(t, "const") || tok_eq(t, "__const")) {
            if (out_type_qual) *out_type_qual |= CL_KERNEL_ARG_TYPE_CONST;
            lex_advance(&C->L); continue;
        }
        if (tok_eq(t, "restrict") || tok_eq(t, "__restrict")) {
            if (out_type_qual) *out_type_qual |= CL_KERNEL_ARG_TYPE_RESTRICT;
            lex_advance(&C->L); continue;
        }
        if (tok_eq(t, "volatile")) {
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
        if (tok_eq(t, "static") || tok_eq(t, "inline") || tok_eq(t, "__inline") || tok_eq(t, "extern")) {
            lex_advance(&C->L); continue;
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
        struct { const char *n; val_type_t vt; uint32_t b; uint32_t w; } tbl[] = {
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
            {"short4", VT_INT, 2, 4}, {"ushort4", VT_UINT, 2, 4},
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
    }
    return saw_type;
}

static bool parse_type_spec(cg_ctx_t *C, val_type_t *out_t, uint32_t *out_bytes, uint32_t *out_vec,
                            uint32_t *out_addr_qual, uint64_t *out_type_qual, char *type_name_out, size_t tn_cap) {
    return parse_type_spec_ex(C, out_t, out_bytes, out_vec, NULL, out_addr_qual, NULL, out_type_qual, NULL, type_name_out, tn_cap);
}

/* Emit OpenCL built-in function call */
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
        a740_isa_emit(&C->isa, a740_enc_nop(0, A740_FLAG_SY));
        return res;
    }
    if (nargs >= 3 && (is_fn("write_imagef") || is_fn("write_imagei") || is_fn("write_imageui"))) {
        expr_val_t img = args[0];
        expr_val_t coord = cg_load_if_mem(C, args[1]);
        expr_val_t val = cg_load_if_mem(C, args[2]);
        a740_type_t it = is_fn("write_imagef") ? A740_TYPE_F32 : (is_fn("write_imagei") ? A740_TYPE_S32 : A740_TYPE_U32);
        a740_isa_emit(&C->isa, a740_enc_stib(img.hw_slot, coord.reg, val.reg, it, img.is_image_3d ? 3u : 2u, 4u, A740_FLAG_NONE));
        res.type = VT_VOID;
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
            a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_MAX_S, t, a740_gpr(a0.reg), a740_gpr(a1.reg), A740_FLAG_NONE));
            a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_MIN_S, res.reg, a740_gpr(t), a740_gpr(a2.reg), A740_FLAG_NONE));
        }
        return res;
    }

    /* Atomics: atomic_add, atomic_sub, atomic_xchg, atomic_min, atomic_max, atomic_and, atomic_or, atomic_xor */
    if (nargs >= 2 && strncmp(fname, "atomic_", 7) == 0) {
        a740_atomic_op_t aop = A740_ATOMIC_ADD;
        if (is_fn("atomic_sub")) aop = A740_ATOMIC_SUB;
        else if (is_fn("atomic_xchg")) aop = A740_ATOMIC_XCHG;
        else if (is_fn("atomic_min")) aop = A740_ATOMIC_MIN;
        else if (is_fn("atomic_max")) aop = A740_ATOMIC_MAX;
        else if (is_fn("atomic_and")) aop = A740_ATOMIC_AND;
        else if (is_fn("atomic_or")) aop = A740_ATOMIC_OR;
        else if (is_fn("atomic_xor")) aop = A740_ATOMIC_XOR;
        expr_val_t ptr = args[0];
        expr_val_t val = cg_load_if_mem(C, args[1]);
        res.type = VT_UINT;
        res.reg = cg_alloc_reg(C, 1);
        if (ptr.type == VT_LOCAL_PTR || ptr.is_local_mem) {
            a740_isa_emit(&C->isa, a740_enc_atomic_l(aop, res.reg, ptr.reg, val.reg, A740_TYPE_U32, A740_FLAG_NONE));
        } else {
            a740_isa_emit(&C->isa, a740_enc_atomic_g(aop, res.reg, ptr.reg, val.reg, A740_TYPE_U32, A740_FLAG_NONE));
        }
        a740_isa_emit(&C->isa, a740_enc_nop(0, A740_FLAG_SY));
        return res;
    }

    /* Bit reinterpret casts: as_float / as_uint / as_int */
    if (nargs >= 1 && (is_fn("as_float") || is_fn("as_uint") || is_fn("as_int"))) {
        expr_val_t a0 = cg_load_if_mem(C, args[0]);
        a0.type = is_fn("as_float") ? VT_FLOAT : (is_fn("as_uint") ? VT_UINT : VT_INT);
        return a0;
    }

    /* User-defined helper function inline expansion (aligned with Mesa nir_inline_functions) */
    const cl_helper_fn_t *hfn = cg_find_helper(C, fname, flen);
    if (hfn && C->inline_depth < 8u) {
        lexer_t saved_lex = C->L;
        uint32_t saved_vars = C->num_vars;
        uint32_t saved_ret_reg = C->inline_ret_reg;
        val_type_t saved_ret_type = C->inline_ret_type;
        uint32_t saved_ret_vec = C->inline_ret_vec;
        uint32_t saved_num_rets = C->num_inline_rets;

        uint32_t ret_slots = (hfn->ret_type == VT_VOID) ? 0u : vt_reg_slots(hfn->ret_type, hfn->ret_vec);
        uint32_t ret_reg = ret_slots ? cg_alloc_reg(C, ret_slots) : 0u;
        C->inline_depth++;
        C->inline_ret_reg = ret_reg;
        C->inline_ret_type = hfn->ret_type;
        C->inline_ret_vec = hfn->ret_vec ? hfn->ret_vec : 1u;

        /* Bind arguments to fresh local parameter variables */
        for (uint32_t pi = 0; pi < hfn->num_params && (int)pi < nargs; pi++) {
            const cl_helper_param_t *p = &hfn->params[pi];
            expr_val_t av = args[pi];
            if (!p->is_ptr) av = cg_load_if_mem(C, av);
            cl_var_t *pv = cg_add_var(C, p->name, strlen(p->name), p->type, p->vec_width);
            if (pv) {
                pv->elem_type = p->elem_type;
                pv->elem_bytes = p->elem_bytes;
                pv->struct_idx = p->struct_idx;
                if (p->is_ptr) {
                    pv->reg = av.reg;
                } else {
                    cg_cast_to(C, &av, p->type);
                    uint32_t pslots = vt_reg_slots(p->type, p->vec_width);
                    pv->reg = cg_alloc_reg(C, pslots);
                    a740_type_t it = (p->type == VT_FLOAT) ? A740_TYPE_F32 : A740_TYPE_U32;
                    for (uint32_t k = 0; k < pslots; k++) {
                        a740_isa_emit(&C->isa, a740_enc_mov_gpr(pv->reg + k, it, av.reg + k, it, A740_FLAG_NONE));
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
        C->inline_ret_reg = saved_ret_reg;
        C->inline_ret_type = saved_ret_type;
        C->inline_ret_vec = saved_ret_vec;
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

    /* Default fallback: return 0 */
    res.reg = cg_alloc_reg(C, 1);
    a740_isa_emit(&C->isa, a740_enc_mov_imm(res.reg, A740_TYPE_U32, 0u, A740_FLAG_NONE));
    return res;
}

static expr_val_t cg_primary(cg_ctx_t *C) {
    expr_val_t v;
    memset(&v, 0, sizeof(v));
    v.vec_width = 1u;
    v.elem_bytes = 4u;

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
        if (parse_type_spec(C, &ct, &cb, &cw, NULL, NULL, NULL, 0)) {
            while (C->L.cur.kind == TOK_STAR) lex_advance(&C->L);
            if (C->L.cur.kind == TOK_RPAREN) {
                lex_advance(&C->L);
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
                    v.type = ct; v.elem_type = ct; v.vec_width = cw; v.reg = base;
                    return v;
                }
                expr_val_t inner = cg_load_if_mem(C, cg_primary(C));
                cg_cast_to(C, &inner, ct);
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
                sz = ptr ? 8u : (st == VT_STRUCT && sidx >= 0 ? C->structs[sidx].total_bytes : sb * sw);
            } else if (C->L.cur.kind == TOK_IDENT) {
                cl_var_t *sv = cg_find_var(C, C->L.cur.start, C->L.cur.len);
                if (sv) sz = (sv->type == VT_GLOBAL_PTR) ? 8u : sv->elem_bytes * sv->vec_width;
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
            expr_val_t args[16];
            int nargs = 0;
            while (C->L.cur.kind != TOK_RPAREN && C->L.cur.kind != TOK_EOF && nargs < 16) {
                args[nargs++] = cg_expr(C);
                if (C->L.cur.kind == TOK_COMMA) lex_advance(&C->L);
                else break;
            }
            if (C->L.cur.kind == TOK_RPAREN) lex_advance(&C->L);
            return cg_builtin_call(C, id.start, id.len, args, nargs);
        }
        cl_var_t *var = cg_find_var(C, id.start, id.len);
        if (!var) {
            log_appendf(C->log, "line %d: undeclared identifier '%.*s'\n", id.line, (int)id.len, id.start);
            C->has_error = true;
            return v;
        }
        v.type = var->type;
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
            uint32_t slots = vt_reg_slots(var->type, var->vec_width);
            uint32_t r = cg_alloc_reg(C, slots);
            a740_type_t it = (var->type == VT_FLOAT) ? A740_TYPE_F32 : A740_TYPE_U32;
            for (uint32_t i = 0; i < slots; i++) {
                a740_isa_emit(&C->isa, a740_enc_mov_const(r + i, it, var->const_scalar + i, it, A740_FLAG_NONE));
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
            expr_val_t idx = cg_load_if_mem(C, cg_expr(C));
            if (C->L.cur.kind == TOK_RBRACKET) lex_advance(&C->L);
            uint32_t stride = v.elem_bytes * (v.elem_type == VT_STRUCT ? 1u : v.vec_width);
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
            if (mem.is_local_mem) {
                uint32_t addr = cg_alloc_reg(C, 1);
                a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_ADD_U, addr, a740_gpr(v.reg), a740_gpr(off_reg), A740_FLAG_NONE));
                mem.mem_off_reg = addr;
            } else {
                mem.mem_base_reg = v.reg;
                mem.mem_off_reg = off_reg;
            }
            v = mem;
        } else if (C->L.cur.kind == TOK_DOT || C->L.cur.kind == TOK_ARROW) {
            bool is_arrow = (C->L.cur.kind == TOK_ARROW);
            lex_advance(&C->L);
            if (C->L.cur.kind == TOK_IDENT) {
                if (is_arrow && v.struct_idx >= 0 && (uint32_t)v.struct_idx < C->num_structs) {
                    const cl_struct_def_t *sd = &C->structs[v.struct_idx];
                    for (uint32_t fi = 0; fi < sd->num_fields; fi++) {
                        if (strlen(sd->fields[fi].name) == C->L.cur.len &&
                            memcmp(sd->fields[fi].name, C->L.cur.start, C->L.cur.len) == 0) {
                            const cl_struct_field_t *f = &sd->fields[fi];
                            uint32_t off_r = cg_alloc_reg(C, 1);
                            a740_isa_emit(&C->isa, a740_enc_mov_imm(off_r, A740_TYPE_U32, f->offset, A740_FLAG_NONE));
                            expr_val_t mem;
                            memset(&mem, 0, sizeof(mem));
                            mem.type = f->type;
                            mem.elem_type = f->type;
                            mem.elem_bytes = f->elem_bytes;
                            mem.vec_width = f->vec_width;
                            mem.struct_idx = f->struct_idx;
                            mem.is_lval_mem = true;
                            mem.is_local_mem = (v.type == VT_LOCAL_PTR);
                            if (mem.is_local_mem) {
                                uint32_t addr = cg_alloc_reg(C, 1);
                                a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_ADD_U, addr, a740_gpr(v.reg), a740_gpr(off_r), A740_FLAG_NONE));
                                mem.mem_off_reg = addr;
                            } else {
                                mem.mem_base_reg = v.reg;
                                mem.mem_off_reg = off_r;
                            }
                            v = mem;
                            break;
                        }
                    }
                    lex_advance(&C->L);
                } else if (!is_arrow && v.is_lval_mem && v.elem_type == VT_STRUCT &&
                           v.struct_idx >= 0 && (uint32_t)v.struct_idx < C->num_structs) {
                    const cl_struct_def_t *sd = &C->structs[v.struct_idx];
                    for (uint32_t fi = 0; fi < sd->num_fields; fi++) {
                        if (strlen(sd->fields[fi].name) == C->L.cur.len &&
                            memcmp(sd->fields[fi].name, C->L.cur.start, C->L.cur.len) == 0) {
                            const cl_struct_field_t *f = &sd->fields[fi];
                            if (f->offset > 0) {
                                uint32_t noff = cg_alloc_reg(C, 1);
                                uint32_t imm = cg_alloc_reg(C, 1);
                                a740_isa_emit(&C->isa, a740_enc_mov_imm(imm, A740_TYPE_U32, f->offset, A740_FLAG_NONE));
                                a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_ADD_U, noff, a740_gpr(v.mem_off_reg), a740_gpr(imm), A740_FLAG_NONE));
                                v.mem_off_reg = noff;
                            }
                            v.type = f->type;
                            v.elem_type = f->type;
                            v.elem_bytes = f->elem_bytes;
                            v.vec_width = f->vec_width;
                            v.struct_idx = f->struct_idx;
                            break;
                        }
                    }
                    lex_advance(&C->L);
                } else {
                    v = cg_load_if_mem(C, v);
                    char ch = C->L.cur.start[0];
                    uint32_t comp = 0;
                    if (ch == 'y' || (C->L.cur.len == 2 && C->L.cur.start[1] == '1')) comp = 1;
                    else if (ch == 'z' || (C->L.cur.len == 2 && C->L.cur.start[1] == '2')) comp = 2;
                    else if (ch == 'w' || (C->L.cur.len == 2 && C->L.cur.start[1] == '3')) comp = 3;
                    if (comp < v.vec_width) {
                        v.reg += comp;
                        v.vec_width = 1u;
                    }
                    lex_advance(&C->L);
                }
            }
        } else {
            bool is_inc = (C->L.cur.kind == TOK_INC);
            lex_advance(&C->L);
            expr_val_t old = cg_load_if_mem(C, v);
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
        uint32_t dst = cg_alloc_reg(C, 1);
        if (v.type == VT_FLOAT) {
            a740_src_t s = a740_gpr(v.reg);
            s.neg = true;
            a740_isa_emit(&C->isa, a740_enc_cat2_1(A740_OPC_ABSNEG_F, dst, s, A740_FLAG_NONE));
        } else {
            a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_SUB_S, dst, a740_imm_src(0u), a740_gpr(v.reg), A740_FLAG_NONE));
        }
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
    if (C->L.cur.kind == TOK_AMP) {
        /* &buf[i] -> compute 64-bit pointer address for atomic_add(&out[0], val) */
        lex_advance(&C->L);
        expr_val_t inner = cg_postfix(C);
        if (inner.is_lval_mem) {
            if (inner.is_local_mem) {
                inner.type = VT_LOCAL_PTR;
                inner.reg = inner.mem_off_reg;
                inner.is_lval_mem = false;
                return inner;
            } else {
                uint32_t pair = cg_alloc_reg(C, 2);
                a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_ADD_U, pair, a740_gpr(inner.mem_base_reg), a740_gpr(inner.mem_off_reg), A740_FLAG_NONE));
                a740_isa_emit(&C->isa, a740_enc_mov_gpr(pair + 1u, A740_TYPE_U32, inner.mem_base_reg + 1u, A740_TYPE_U32, A740_FLAG_NONE));
                inner.type = VT_GLOBAL_PTR;
                inner.reg = pair;
                inner.is_lval_mem = false;
                return inner;
            }
        }
        return inner;
    }
    if (C->L.cur.kind == TOK_INC || C->L.cur.kind == TOK_DEC) {
        bool is_inc = (C->L.cur.kind == TOK_INC);
        lex_advance(&C->L);
        expr_val_t target = cg_unary(C);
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

static expr_val_t cg_binop_emit(cg_ctx_t *C, tok_kind_t op, expr_val_t a, expr_val_t b) {
    a = cg_load_if_mem(C, a);
    b = cg_load_if_mem(C, b);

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
    res.elem_bytes = 4u;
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
            case TOK_STAR:
                a740_isa_emit(&C->isa, a740_enc_cat2_2(flt ? A740_OPC_MUL_F : A740_OPC_MULL_U, rd, a740_gpr(ra), a740_gpr(rb), A740_FLAG_NONE));
                break;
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
                a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_MULL_U, p, a740_gpr(qi), a740_gpr(rb), A740_FLAG_NONE));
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
                a740_cat2_opc_t cop = flt ? A740_OPC_CMPS_F : (res.type == VT_UINT ? A740_OPC_CMPS_U : A740_OPC_CMPS_S);
                a740_isa_emit(&C->isa, a740_enc_cat2_cmp(cop, cc, rd, a740_gpr(ra), a740_gpr(rb), A740_FLAG_NONE));
                res.type = VT_UINT;
                break;
            }
            case TOK_LAND: {
                uint32_t ta = cg_alloc_reg(C, 1), tb = cg_alloc_reg(C, 1);
                a740_isa_emit(&C->isa, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_NE, ta, a740_gpr(ra), a740_imm_src(0u), A740_FLAG_NONE));
                a740_isa_emit(&C->isa, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_NE, tb, a740_gpr(rb), a740_imm_src(0u), A740_FLAG_NONE));
                a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_AND_B, rd, a740_gpr(ta), a740_gpr(tb), A740_FLAG_NONE));
                res.type = VT_UINT;
                break;
            }
            case TOK_LOR: {
                uint32_t ta = cg_alloc_reg(C, 1), tb = cg_alloc_reg(C, 1);
                a740_isa_emit(&C->isa, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_NE, ta, a740_gpr(ra), a740_imm_src(0u), A740_FLAG_NONE));
                a740_isa_emit(&C->isa, a740_enc_cat2_cmp(A740_OPC_CMPS_U, A740_COND_NE, tb, a740_gpr(rb), a740_imm_src(0u), A740_FLAG_NONE));
                a740_isa_emit(&C->isa, a740_enc_cat2_2(A740_OPC_OR_B, rd, a740_gpr(ta), a740_gpr(tb), A740_FLAG_NONE));
                res.type = VT_UINT;
                break;
            }
            default: break;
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
    expr_val_t lhs = cg_unary(C);
    for (;;) {
        int p = binop_prec(C->L.cur.kind);
        if (p < min_prec) break;
        tok_kind_t op = C->L.cur.kind;
        lex_advance(&C->L);
        expr_val_t rhs = cg_binop(C, p + 1);
        lhs = cg_binop_emit(C, op, lhs, rhs);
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
        res.reg = cg_alloc_reg(C, 1);
        a740_isa_emit(&C->isa, a740_enc_cat3(A740_OPC_SEL_B32, res.reg,
                                             a740_gpr(tval.reg), a740_gpr(cond.reg), a740_gpr(fval.reg), A740_FLAG_NONE));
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

static void cg_block(cg_ctx_t *C) {
    if (C->L.cur.kind != TOK_LBRACE) return;
    lex_advance(&C->L);
    uint32_t saved_vars = C->num_vars;
    while (C->L.cur.kind != TOK_RBRACE && C->L.cur.kind != TOK_EOF && !C->has_error) {
        cg_stmt(C);
    }
    if (C->L.cur.kind == TOK_RBRACE) lex_advance(&C->L);
    C->num_vars = saved_vars;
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

static void cg_stmt(cg_ctx_t *C) {
    if (C->L.cur.kind == TOK_SEMI) { lex_advance(&C->L); return; }
    if (C->L.cur.kind == TOK_LBRACE) { cg_block(C); return; }

    if (tok_eq(C->L.cur, "return")) {
        lex_advance(&C->L);
        if (C->inline_depth > 0) {
            if (C->L.cur.kind != TOK_SEMI) {
                expr_val_t rv = cg_load_if_mem(C, cg_expr(C));
                if (C->inline_ret_type != VT_VOID) {
                    cg_cast_to(C, &rv, C->inline_ret_type);
                    uint32_t rslots = vt_reg_slots(C->inline_ret_type, C->inline_ret_vec);
                    a740_type_t it = (C->inline_ret_type == VT_FLOAT) ? A740_TYPE_F32 : A740_TYPE_U32;
                    for (uint32_t k = 0; k < rslots; k++) {
                        a740_isa_emit(&C->isa, a740_enc_mov_gpr(C->inline_ret_reg + k, it, rv.reg + k, it, A740_FLAG_NONE));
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
            uint32_t arr_len = 0;
            if (C->L.cur.kind == TOK_LBRACKET) {
                lex_advance(&C->L);
                if (C->L.cur.kind == TOK_INT) { arr_len = (uint32_t)C->L.cur.ival; lex_advance(&C->L); }
                if (C->L.cur.kind == TOK_RBRACKET) lex_advance(&C->L);
            }
            val_type_t decl_vt = is_ptr ? (addr_q == CL_KERNEL_ARG_ADDRESS_LOCAL ? VT_LOCAL_PTR : VT_GLOBAL_PTR) : vt;
            cl_var_t *v = cg_add_var(C, vn.start, vn.len, decl_vt, vw);
            if (v) {
                v->elem_type = vt;
                v->elem_bytes = vb ? vb : 4u;
                v->struct_idx = sidx;
                if (addr_q == CL_KERNEL_ARG_ADDRESS_LOCAL && arr_len > 0) {
                    v->type = VT_LOCAL_PTR;
                    v->is_static_local = true;
                    v->local_offset = C->kern->static_local_bytes;
                    C->kern->static_local_bytes += (arr_len * v->elem_bytes * vw + 15u) & ~15u;
                } else {
                    v->reg = cg_alloc_reg(C, vt_reg_slots(decl_vt, vw));
                }
            }
            if (C->L.cur.kind == TOK_ASSIGN) {
                lex_advance(&C->L);
                expr_val_t init = cg_load_if_mem(C, cg_expr(C));
                if (v) {
                    expr_val_t lv;
                    memset(&lv, 0, sizeof(lv));
                    lv.type = v->type; lv.vec_width = v->vec_width; lv.reg = v->reg; lv.lval_var = v;
                    cg_store_lval(C, lv, init);
                }
            }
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

static int compile_one_kernel(cg_ctx_t *C, a740_cl_compiled_kernel_t *kern) {
    memset(kern, 0, sizeof(*kern));
    C->kern = kern;
    C->num_vars = 0;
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
        if (!parse_type_spec_ex(C, &vt, &vb, &vw, &sidx, &aq, &acq, &tq, &img_3d, tname, sizeof(tname))) {
            log_appendf(C->log, "line %d: invalid parameter type in kernel '%s'\n", C->L.cur.line, kern->name);
            a740_isa_free(&C->isa);
            return -1;
        }
        bool is_ptr = false;
        while (C->L.cur.kind == TOK_STAR) { is_ptr = true; lex_advance(&C->L); }
        while (C->L.cur.kind == TOK_IDENT && (tok_eq(C->L.cur, "restrict") || tok_eq(C->L.cur, "__restrict") || tok_eq(C->L.cur, "const")))
            lex_advance(&C->L);

        char aname[64] = {0};
        if (C->L.cur.kind == TOK_IDENT) {
            size_t al = C->L.cur.len < 63u ? C->L.cur.len : 63u;
            memcpy(aname, C->L.cur.start, al);
            aname[al] = '\0';
            lex_advance(&C->L);
        }

        if (kern->num_args < A740_CL_MAX_ARGS) {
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
                am->size_bytes = (vb ? vb : 4u) * vw;
                am->const_scalar = next_const;
                am->const_dwords = vw;
                next_const += vw;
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
                }
            }
        }
        if (C->L.cur.kind == TOK_COMMA) lex_advance(&C->L);
        else break;
    }
    if (C->L.cur.kind == TOK_RPAREN) lex_advance(&C->L);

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

    uint32_t off = 0, max_align = 4u, max_sz = 0;
    while (C->L.cur.kind != TOK_RBRACE && C->L.cur.kind != TOK_EOF) {
        val_type_t ft; uint32_t fb, fw; int32_t fsidx;
        if (!parse_type_spec_ex(C, &ft, &fb, &fw, &fsidx, NULL, NULL, NULL, NULL, NULL, 0)) {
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
                    : (f->elem_bytes * f->vec_width);
                if (fsz == 0) fsz = 4u;
                uint32_t align = fsz >= 16u ? 16u : (fsz >= 8u ? 8u : (fsz >= 4u ? 4u : fsz));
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
            }
            lex_advance(&C->L);
            if (C->L.cur.kind == TOK_COMMA) lex_advance(&C->L);
            else break;
        }
        if (C->L.cur.kind == TOK_SEMI) lex_advance(&C->L);
    }
    if (C->L.cur.kind == TOK_RBRACE) lex_advance(&C->L);
    uint32_t raw_sz = is_union ? max_sz : off;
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

static void skip_braced_body(cg_ctx_t *C) {
    if (C->L.cur.kind != TOK_LBRACE) return;
    int depth = 1;
    lex_advance(&C->L);
    while (depth > 0 && C->L.cur.kind != TOK_EOF) {
        if (C->L.cur.kind == TOK_LBRACE) depth++;
        else if (C->L.cur.kind == TOK_RBRACE) depth--;
        lex_advance(&C->L);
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

    uint32_t nk = 0;
    while (C->L.cur.kind != TOK_EOF && !C->has_error) {
        if (tok_eq(C->L.cur, "__kernel") || tok_eq(C->L.cur, "kernel")) {
            lex_advance(&C->L);
            if (nk >= A740_CL_MAX_KERNELS) {
                log_appendf(&lb, "error: too many kernels (>%u)\n", A740_CL_MAX_KERNELS);
                C->has_error = true;
                break;
            }
            if (compile_one_kernel(C, &kernels[nk]) != 0) {
                C->has_error = true;
                break;
            }
            nk++;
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
        } else if (tok_eq(C->L.cur, "struct") || tok_eq(C->L.cur, "union")) {
            bool is_u = tok_eq(C->L.cur, "union");
            lex_advance(&C->L);
            parse_struct_or_union_def(C, is_u, false);
        } else {
            /* Attempt to parse a top-level user-defined helper function definition */
            lexer_t save = C->L;
            val_type_t rt; uint32_t rb, rw; int32_t rsidx;
            if (parse_type_spec_ex(C, &rt, &rb, &rw, &rsidx, NULL, NULL, NULL, NULL, NULL, 0)) {
                while (C->L.cur.kind == TOK_STAR) lex_advance(&C->L);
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
                        val_type_t pt; uint32_t pb, pw, paq; int32_t psidx;
                        if (!parse_type_spec_ex(C, &pt, &pb, &pw, &psidx, &paq, NULL, NULL, NULL, NULL, 0)) break;
                        bool pp_ptr = false;
                        while (C->L.cur.kind == TOK_STAR) { pp_ptr = true; lex_advance(&C->L); }
                        if (C->L.cur.kind == TOK_IDENT && hf->num_params < CG_MAX_HELPER_PARAMS) {
                            cl_helper_param_t *p = &hf->params[hf->num_params++];
                            memset(p, 0, sizeof(*p));
                            size_t pl = C->L.cur.len < 63u ? C->L.cur.len : 63u;
                            memcpy(p->name, C->L.cur.start, pl);
                            p->is_ptr = pp_ptr;
                            p->addr_qual = paq;
                            p->type = pp_ptr ? (paq == CL_KERNEL_ARG_ADDRESS_LOCAL ? VT_LOCAL_PTR : VT_GLOBAL_PTR) : pt;
                            p->elem_type = pt;
                            p->elem_bytes = pb ? pb : 4u;
                            p->vec_width = pw ? pw : 1u;
                            p->struct_idx = psidx;
                            lex_advance(&C->L);
                        }
                        if (C->L.cur.kind == TOK_COMMA) lex_advance(&C->L);
                        else break;
                    }
                    if (C->L.cur.kind == TOK_RPAREN) lex_advance(&C->L);
                    if (C->L.cur.kind == TOK_LBRACE) {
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
