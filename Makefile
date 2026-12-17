# SPDX-License-Identifier: MIT
# Makefile for SharkyWoA Adreno740 Native OpenCL 3.0 / 1.2 ICD (Zero Vulkan)

CC       ?= clang
PREFIX   ?= aarch64-w64-mingw32
EXTRA_FLAGS ?=
OUT_DIR  ?= build

SRCS := \
	src/a740_kmd_wddm.c \
	src/a740_pm4_compute.c \
	src/a740_isa.c \
	src/a740_cl_preproc.c \
	src/a740_cl_compiler.c \
	src/a740_cl_spirv.c \
	src/a740_cl_runtime.c \
	src/a740_cl_icd.c

CFLAGS_COMMON := -std=c11 -O2 -Wall -Wextra -Werror -Wno-unused-parameter -Iinclude

.PHONY: all host-test arm64x x86 clean

all: host-test

host-test:
	mkdir -p $(OUT_DIR)
	$(CC) $(CFLAGS_COMMON) -D_POSIX_C_SOURCE=200809L -fsanitize=address,undefined -g -DA740_CL_MOCK_KMD \
		$(SRCS) tests/test_a740_opencl_host.c -lm -lpthread -o $(OUT_DIR)/test_a740_opencl_host
	$(OUT_DIR)/test_a740_opencl_host

arm64x:
	mkdir -p $(OUT_DIR)
	$(PREFIX)-clang -marm64x $(CFLAGS_COMMON) $(EXTRA_FLAGS) -shared \
		$(SRCS) src/adreno740_opencl.def \
		-lgdi32 -lkernel32 -Wl,--enable-stdcall-fixup \
		-o $(OUT_DIR)/adreno740_opencl.dll

x86:
	mkdir -p $(OUT_DIR)
	i686-w64-mingw32-clang $(CFLAGS_COMMON) $(EXTRA_FLAGS) -shared \
		$(SRCS) src/adreno740_opencl.def \
		-lgdi32 -lkernel32 -Wl,--kill-at,--enable-stdcall-fixup \
		-o $(OUT_DIR)/adreno740_opencl_x86.dll

clean:
	rm -rf $(OUT_DIR)
