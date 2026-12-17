# Adreno740-OpenCL

English | [中文](README.zh-CN.md)

> [!CAUTION]
> **分发声明：请勿将本项目及其发布文件发布或转载至酷安，严禁使用任何中国的网盘进行分发。**

Native OpenCL 3.0 / 1.2 ICD and offline compiler (`adreno740_opencl.dll` ARM64X and `adreno740_opencl_x86.dll` x86) for Qualcomm Adreno 740 (SM8550).

## Features

- Direct `Adreno740.sys` WDDM `D3DKMTEscape` compute submission (no Vulkan translation)
- Native Adreno 740 (`GEN7_2_1`) PM4 compute command stream and 64-bit `ir3` ISA codegen
- Offline OpenCL C 1.2 / 3.0 compiler, SPIR-V IL ingestion, and `cl_khr_icd` runtime

Built as part of [SharkyWoA-sheng](https://github.com/SharkyWoA/SharkyWoA-sheng).

## License

Licensed under the **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)**. See [LICENSE](LICENSE).
