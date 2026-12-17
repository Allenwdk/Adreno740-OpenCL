# Adreno740-OpenCL

[English](README.md) | 中文

> [!CAUTION]
> **分发声明：请勿将本项目及其发布文件发布或转载至酷安，严禁使用任何中国的网盘进行分发。**

高通 Adreno 740（SM8550）Windows 11 ARM64 原生 OpenCL 3.0 / 1.2 ICD 驱动与离线编译器（`adreno740_opencl.dll` ARM64X 与 `adreno740_opencl_x86.dll` x86）。

## 主要功能

- 直接通过 WDDM `D3DKMTEscape` 对接 `Adreno740.sys` 内核态驱动，不经过 Vulkan 转译
- 原生 Adreno 740（`GEN7_2_1`）PM4 计算命令流与 64 位 `ir3` ISA 指令生成
- 离线 OpenCL C 1.2 / 3.0 编译器、SPIR-V IL 加载与 `cl_khr_icd` 运行时

作为子模块集成于 [SharkyWoA-sheng](https://github.com/SharkyWoA/SharkyWoA-sheng)。

## 许可证

本项目采用 **GNU Affero General Public License v3.0 或更高版本（`AGPL-3.0-or-later`）** 开源，详见 [LICENSE](LICENSE)。
