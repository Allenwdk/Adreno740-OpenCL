/* SPDX-License-Identifier: MIT */
/*
 * a740_cl_preproc.c - Self-contained OpenCL C 1.2 / 3.0 Preprocessor
 *
 * Handles comments, line continuations, -D options, #define (object & function macros),
 * #undef, #ifdef, #ifndef, #if, #elif, #else, #endif, and #pragma.
 */
#include "a740_cl_compiler.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PP_MAX_MACROS  256u
#define PP_MAX_DEPTH   64u
#define PP_MAX_PARAMS  16u

typedef struct pp_macro {
    char  name[128];
    char *body;
    bool  is_func;
    int   num_params;
    char  params[PP_MAX_PARAMS][64];
} pp_macro_t;

typedef struct pp_buf {
    char  *data;
    size_t len;
    size_t cap;
} pp_buf_t;

static bool pp_buf_append_n(pp_buf_t *b, const char *s, size_t n) {
    if (b->len + n + 1u > b->cap) {
        size_t ncap = b->cap ? b->cap * 2u : 4096u;
        while (ncap < b->len + n + 1u) ncap *= 2u;
        char *p = (char *)realloc(b->data, ncap);
        if (!p) return false;
        b->data = p;
        b->cap = ncap;
    }
    if (n > 0) memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
    return true;
}

static bool pp_buf_append_c(pp_buf_t *b, char c) {
    return pp_buf_append_n(b, &c, 1u);
}

static bool pp_buf_append(pp_buf_t *b, const char *s) {
    return pp_buf_append_n(b, s, strlen(s));
}

typedef struct pp_ctx {
    pp_macro_t macros[PP_MAX_MACROS];
    uint32_t   num_macros;
    bool       cond_active[PP_MAX_DEPTH];
    bool       cond_taken[PP_MAX_DEPTH];
    uint32_t   cond_depth;
} pp_ctx_t;

static pp_macro_t *pp_find_macro(pp_ctx_t *ctx, const char *name, size_t len) {
    for (uint32_t i = 0; i < ctx->num_macros; i++) {
        if (strlen(ctx->macros[i].name) == len && memcmp(ctx->macros[i].name, name, len) == 0)
            return &ctx->macros[i];
    }
    return NULL;
}

static void pp_define_obj(pp_ctx_t *ctx, const char *name, const char *body) {
    size_t nlen = strlen(name);
    if (nlen == 0 || nlen >= sizeof(ctx->macros[0].name)) return;
    pp_macro_t *m = pp_find_macro(ctx, name, nlen);
    if (!m) {
        if (ctx->num_macros >= PP_MAX_MACROS) return;
        m = &ctx->macros[ctx->num_macros++];
        memset(m, 0, sizeof(*m));
        memcpy(m->name, name, nlen + 1u);
    } else {
        free(m->body);
    }
    m->is_func = false;
    m->num_params = 0;
    size_t blen = body ? strlen(body) : 0u;
    m->body = (char *)malloc(blen + 1u);
    if (m->body) {
        if (blen) memcpy(m->body, body, blen);
        m->body[blen] = '\0';
    }
}

static void pp_undef(pp_ctx_t *ctx, const char *name) {
    size_t nlen = strlen(name);
    for (uint32_t i = 0; i < ctx->num_macros; i++) {
        if (strlen(ctx->macros[i].name) == nlen && memcmp(ctx->macros[i].name, name, nlen) == 0) {
            free(ctx->macros[i].body);
            ctx->macros[i] = ctx->macros[ctx->num_macros - 1u];
            ctx->num_macros--;
            return;
        }
    }
}

static void pp_free_ctx(pp_ctx_t *ctx) {
    for (uint32_t i = 0; i < ctx->num_macros; i++) {
        free(ctx->macros[i].body);
    }
}

static bool pp_is_active(const pp_ctx_t *ctx) {
    for (uint32_t i = 0; i < ctx->cond_depth; i++) {
        if (!ctx->cond_active[i]) return false;
    }
    return true;
}

static bool is_ident_start(char c) {
    return isalpha((unsigned char)c) || c == '_';
}

static bool is_ident_cont(char c) {
    return isalnum((unsigned char)c) || c == '_';
}

/* Strip C/C++ comments and join backslash-newline continuations */
static char *pp_strip_comments(const char *src) {
    pp_buf_t out = {0};
    const char *p = src;
    while (*p) {
        if (p[0] == '\\' && p[1] == '\n') {
            p += 2;
            continue;
        }
        if (p[0] == '\\' && p[1] == '\r' && p[2] == '\n') {
            p += 3;
            continue;
        }
        if (p[0] == '/' && p[1] == '/') {
            p += 2;
            while (*p && *p != '\n') p++;
            continue;
        }
        if (p[0] == '/' && p[1] == '*') {
            p += 2;
            while (*p && !(p[0] == '*' && p[1] == '/')) {
                if (*p == '\n') pp_buf_append_c(&out, '\n');
                p++;
            }
            if (*p) p += 2;
            pp_buf_append_c(&out, ' ');
            continue;
        }
        if (*p == '"' || *p == '\'') {
            char q = *p;
            pp_buf_append_c(&out, *p++);
            while (*p && *p != q) {
                if (*p == '\\' && p[1]) {
                    pp_buf_append_c(&out, *p++);
                }
                pp_buf_append_c(&out, *p++);
            }
            if (*p) pp_buf_append_c(&out, *p++);
            continue;
        }
        pp_buf_append_c(&out, *p++);
    }
    if (!out.data) pp_buf_append_n(&out, "", 0);
    return out.data;
}

static void pp_expand_line(pp_ctx_t *ctx, const char *line, pp_buf_t *out, int depth) {
    if (depth > 8) {
        pp_buf_append(out, line);
        return;
    }
    const char *p = line;
    while (*p) {
        if (*p == '"' || *p == '\'') {
            char q = *p;
            pp_buf_append_c(out, *p++);
            while (*p && *p != q) {
                if (*p == '\\' && p[1]) pp_buf_append_c(out, *p++);
                pp_buf_append_c(out, *p++);
            }
            if (*p) pp_buf_append_c(out, *p++);
            continue;
        }
        if (is_ident_start(*p)) {
            const char *st = p;
            while (is_ident_cont(*p)) p++;
            size_t len = (size_t)(p - st);
            pp_macro_t *m = pp_find_macro(ctx, st, len);
            if (!m) {
                pp_buf_append_n(out, st, len);
                continue;
            }
            if (!m->is_func) {
                if (m->body && m->body[0]) {
                    pp_expand_line(ctx, m->body, out, depth + 1);
                }
                continue;
            }
            /* Function-like macro invocation */
            const char *q = p;
            while (*q == ' ' || *q == '\t') q++;
            if (*q != '(') {
                pp_buf_append_n(out, st, len);
                continue;
            }
            q++;
            char *args[PP_MAX_PARAMS];
            int nargs = 0;
            memset(args, 0, sizeof(args));
            while (*q && *q != ')' && nargs < (int)PP_MAX_PARAMS) {
                while (*q == ' ' || *q == '\t') q++;
                const char *as = q;
                int paren = 0;
                while (*q && (paren > 0 || (*q != ',' && *q != ')'))) {
                    if (*q == '(') paren++;
                    else if (*q == ')') paren--;
                    q++;
                }
                const char *ae = q;
                while (ae > as && (ae[-1] == ' ' || ae[-1] == '\t')) ae--;
                size_t alen = (size_t)(ae - as);
                args[nargs] = (char *)malloc(alen + 1u);
                if (args[nargs]) {
                    memcpy(args[nargs], as, alen);
                    args[nargs][alen] = '\0';
                }
                nargs++;
                if (*q == ',') q++;
            }
            if (*q == ')') q++;
            p = q;

            /* Substitute parameters into macro body */
            pp_buf_t sub = {0};
            const char *bp = m->body ? m->body : "";
            while (*bp) {
                if (is_ident_start(*bp)) {
                    const char *bs = bp;
                    while (is_ident_cont(*bp)) bp++;
                    size_t blen = (size_t)(bp - bs);
                    int matched = -1;
                    for (int pi = 0; pi < m->num_params && pi < nargs; pi++) {
                        if (strlen(m->params[pi]) == blen && memcmp(m->params[pi], bs, blen) == 0) {
                            matched = pi;
                            break;
                        }
                    }
                    if (matched >= 0 && args[matched]) {
                        pp_buf_append(&sub, args[matched]);
                    } else {
                        pp_buf_append_n(&sub, bs, blen);
                    }
                } else {
                    pp_buf_append_c(&sub, *bp++);
                }
            }
            if (sub.data) {
                pp_expand_line(ctx, sub.data, out, depth + 1);
                free(sub.data);
            }
            for (int i = 0; i < nargs; i++) free(args[i]);
            continue;
        }
        pp_buf_append_c(out, *p++);
    }
}

/* Simple #if integer constant expression evaluator */
static int64_t pp_eval_expr(pp_ctx_t *ctx, const char *expr) {
    /* Replace defined(X) / defined X before macro expansion */
    pp_buf_t pre = {0};
    const char *p = expr;
    while (*p) {
        if (strncmp(p, "defined", 7) == 0 && !is_ident_cont(p[7])) {
            p += 7;
            while (*p == ' ' || *p == '\t') p++;
            bool has_p = (*p == '(');
            if (has_p) { p++; while (*p == ' ' || *p == '\t') p++; }
            const char *ns = p;
            while (is_ident_cont(*p)) p++;
            size_t nlen = (size_t)(p - ns);
            if (has_p) { while (*p == ' ' || *p == '\t') p++; if (*p == ')') p++; }
            pp_buf_append(&pre, pp_find_macro(ctx, ns, nlen) ? "1" : "0");
        } else {
            pp_buf_append_c(&pre, *p++);
        }
    }
    pp_buf_t exp = {0};
    pp_expand_line(ctx, pre.data ? pre.data : "", &exp, 0);
    free(pre.data);

    const char *s = exp.data ? exp.data : "0";
    while (*s == ' ' || *s == '\t') s++;
    int64_t val = 0;
    bool neg = false;
    if (*s == '!') { neg = true; s++; while (*s == ' ' || *s == '\t') s++; }
    if (isdigit((unsigned char)*s)) {
        val = strtoll(s, NULL, 0);
    } else if (*s == '(') {
        val = strtoll(s + 1, NULL, 0);
    }
    free(exp.data);
    return neg ? !val : val;
}

static void pp_parse_options(pp_ctx_t *ctx, const char *options) {
    if (!options) return;
    const char *p = options;
    while (*p) {
        while (*p && isspace((unsigned char)*p)) p++;
        if (!*p) break;
        if (p[0] == '-' && p[1] == 'D') {
            p += 2;
            while (*p == ' ' || *p == '\t') p++;
            const char *ns = p;
            while (*p && !isspace((unsigned char)*p) && *p != '=') p++;
            size_t nlen = (size_t)(p - ns);
            char name[128];
            if (nlen > 0 && nlen < sizeof(name)) {
                memcpy(name, ns, nlen);
                name[nlen] = '\0';
                if (*p == '=') {
                    p++;
                    const char *vs = p;
                    while (*p && !isspace((unsigned char)*p)) p++;
                    size_t vlen = (size_t)(p - vs);
                    char *val = (char *)malloc(vlen + 1u);
                    if (val) {
                        memcpy(val, vs, vlen);
                        val[vlen] = '\0';
                        pp_define_obj(ctx, name, val);
                        free(val);
                    }
                } else {
                    pp_define_obj(ctx, name, "1");
                }
            }
        } else {
            while (*p && !isspace((unsigned char)*p)) p++;
        }
    }
}

char *a740_cl_preprocess(const char *source, const char *options, char **out_log) {
    if (out_log) *out_log = NULL;
    if (!source) return NULL;

    pp_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));

    /* Standard OpenCL C predefined macros */
    pp_define_obj(&ctx, "__OPENCL_VERSION__", "300");
    pp_define_obj(&ctx, "__OPENCL_C_VERSION__", "120");
    pp_define_obj(&ctx, "CL_VERSION_1_0", "100");
    pp_define_obj(&ctx, "CL_VERSION_1_1", "110");
    pp_define_obj(&ctx, "CL_VERSION_1_2", "120");
    pp_define_obj(&ctx, "CL_VERSION_2_0", "200");
    pp_define_obj(&ctx, "CL_VERSION_3_0", "300");
    pp_define_obj(&ctx, "__ENDIAN_LITTLE__", "1");
    pp_define_obj(&ctx, "CLK_LOCAL_MEM_FENCE", "1");
    pp_define_obj(&ctx, "CLK_GLOBAL_MEM_FENCE", "2");
    pp_define_obj(&ctx, "M_PI", "3.14159265358979323846f");
    pp_define_obj(&ctx, "M_PI_F", "3.14159265358979323846f");
    pp_define_obj(&ctx, "M_E", "2.71828182845904523536f");
    pp_define_obj(&ctx, "FLT_MAX", "3.402823466e+38f");
    pp_define_obj(&ctx, "INT_MAX", "2147483647");
    pp_define_obj(&ctx, "UINT_MAX", "4294967295u");
    pp_define_obj(&ctx, "NULL", "0");
    pp_parse_options(&ctx, options);

    char *clean = pp_strip_comments(source);
    if (!clean) {
        pp_free_ctx(&ctx);
        return NULL;
    }

    pp_buf_t out = {0};
    const char *p = clean;
    while (*p) {
        const char *ls = p;
        while (*p && *p != '\n') p++;
        size_t llen = (size_t)(p - ls);
        if (*p == '\n') p++;

        const char *q = ls;
        const char *le = ls + llen;
        while (q < le && (*q == ' ' || *q == '\t' || *q == '\r')) q++;

        if (q < le && *q == '#') {
            q++;
            while (q < le && (*q == ' ' || *q == '\t')) q++;
            const char *ds = q;
            while (q < le && is_ident_cont(*q)) q++;
            size_t dlen = (size_t)(q - ds);
            while (q < le && (*q == ' ' || *q == '\t')) q++;

            char *arg = (char *)malloc((size_t)(le - q) + 1u);
            if (!arg) continue;
            size_t alen = (size_t)(le - q);
            while (alen > 0 && (q[alen - 1u] == '\r' || q[alen - 1u] == ' ' || q[alen - 1u] == '\t')) alen--;
            memcpy(arg, q, alen);
            arg[alen] = '\0';

            if (dlen == 5 && memcmp(ds, "ifdef", 5) == 0) {
                bool parent = pp_is_active(&ctx);
                bool cond = parent && (pp_find_macro(&ctx, arg, strlen(arg)) != NULL);
                if (ctx.cond_depth < PP_MAX_DEPTH) {
                    ctx.cond_active[ctx.cond_depth] = cond;
                    ctx.cond_taken[ctx.cond_depth] = cond;
                    ctx.cond_depth++;
                }
            } else if (dlen == 6 && memcmp(ds, "ifndef", 6) == 0) {
                bool parent = pp_is_active(&ctx);
                bool cond = parent && (pp_find_macro(&ctx, arg, strlen(arg)) == NULL);
                if (ctx.cond_depth < PP_MAX_DEPTH) {
                    ctx.cond_active[ctx.cond_depth] = cond;
                    ctx.cond_taken[ctx.cond_depth] = cond;
                    ctx.cond_depth++;
                }
            } else if (dlen == 2 && memcmp(ds, "if", 2) == 0) {
                bool parent = pp_is_active(&ctx);
                bool cond = parent && (pp_eval_expr(&ctx, arg) != 0);
                if (ctx.cond_depth < PP_MAX_DEPTH) {
                    ctx.cond_active[ctx.cond_depth] = cond;
                    ctx.cond_taken[ctx.cond_depth] = cond;
                    ctx.cond_depth++;
                }
            } else if (dlen == 4 && memcmp(ds, "elif", 4) == 0 && ctx.cond_depth > 0) {
                uint32_t top = ctx.cond_depth - 1u;
                ctx.cond_active[top] = false;
                bool parent = true;
                for (uint32_t i = 0; i < top; i++) if (!ctx.cond_active[i]) parent = false;
                if (parent && !ctx.cond_taken[top] && pp_eval_expr(&ctx, arg) != 0) {
                    ctx.cond_active[top] = true;
                    ctx.cond_taken[top] = true;
                }
            } else if (dlen == 4 && memcmp(ds, "else", 4) == 0 && ctx.cond_depth > 0) {
                uint32_t top = ctx.cond_depth - 1u;
                bool parent = true;
                for (uint32_t i = 0; i < top; i++) if (!ctx.cond_active[i]) parent = false;
                ctx.cond_active[top] = parent && !ctx.cond_taken[top];
                ctx.cond_taken[top] = true;
            } else if (dlen == 5 && memcmp(ds, "endif", 5) == 0 && ctx.cond_depth > 0) {
                ctx.cond_depth--;
            } else if (pp_is_active(&ctx)) {
                if (dlen == 6 && memcmp(ds, "define", 6) == 0) {
                    const char *ap = arg;
                    const char *ns = ap;
                    while (is_ident_cont(*ap)) ap++;
                    size_t nlen = (size_t)(ap - ns);
                    if (nlen > 0 && nlen < 128u) {
                        char mname[128];
                        memcpy(mname, ns, nlen);
                        mname[nlen] = '\0';
                        if (*ap == '(') {
                            /* Function-like macro */
                            ap++;
                            pp_define_obj(&ctx, mname, "");
                            pp_macro_t *m = pp_find_macro(&ctx, mname, nlen);
                            if (m) {
                                m->is_func = true;
                                m->num_params = 0;
                                while (*ap && *ap != ')' && m->num_params < (int)PP_MAX_PARAMS) {
                                    while (*ap == ' ' || *ap == '\t') ap++;
                                    const char *ps = ap;
                                    while (is_ident_cont(*ap)) ap++;
                                    size_t plen = (size_t)(ap - ps);
                                    if (plen > 0 && plen < 64u) {
                                        memcpy(m->params[m->num_params], ps, plen);
                                        m->params[m->num_params][plen] = '\0';
                                        m->num_params++;
                                    }
                                    while (*ap == ' ' || *ap == '\t') ap++;
                                    if (*ap == ',') ap++;
                                }
                                if (*ap == ')') ap++;
                                while (*ap == ' ' || *ap == '\t') ap++;
                                free(m->body);
                                size_t bl = strlen(ap);
                                m->body = (char *)malloc(bl + 1u);
                                if (m->body) memcpy(m->body, ap, bl + 1u);
                            }
                        } else {
                            while (*ap == ' ' || *ap == '\t') ap++;
                            pp_define_obj(&ctx, mname, ap);
                        }
                    }
                } else if (dlen == 5 && memcmp(ds, "undef", 5) == 0) {
                    pp_undef(&ctx, arg);
                }
            }
            free(arg);
            pp_buf_append_c(&out, '\n');
            continue;
        }

        if (!pp_is_active(&ctx)) {
            pp_buf_append_c(&out, '\n');
            continue;
        }

        char *line_copy = (char *)malloc(llen + 1u);
        if (line_copy) {
            memcpy(line_copy, ls, llen);
            line_copy[llen] = '\0';
            pp_expand_line(&ctx, line_copy, &out, 0);
            free(line_copy);
        }
        pp_buf_append_c(&out, '\n');
    }

    free(clean);
    pp_free_ctx(&ctx);
    if (!out.data) pp_buf_append_n(&out, "", 0);
    return out.data;
}
