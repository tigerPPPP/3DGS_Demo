#!/usr/bin/env python3
"""
3DGS PLY 轻量化剔除与 SPZ (v2) 高压缩比转换工具
================================================
面向 RTX 3060 + 16GB 内存本地轻量化 UE5 渲染管线设计：
1. 纯 NumPy 直接二进制解析标准 3DGS .ply（极低内存占用，避免 plyfile 内存膨胀）
2. 剔除极低透明度（Opacity Pruning）、NaN/Inf 异常点及超大漂浮伪影（Floater Pruning）
3. 支持按需截断球谐阶数（SH Degree 0~3），在保留光照重构能力与极致省显存之间自由权衡
4. 零 C++ 编译依赖，原生实现 Niantic SPZ v2 二进制规范（兼容 XGrids LCC-3DGS-Unreal-Plugin 等主流插件）
   同时支持在已安装官方 nianticlabs/spz 库时自动/手动切换至官方后端，并可选输出剔除后的 .ply 文件。

依赖：仅需 numpy（pip install numpy）

使用示例：
    python ply_to_spz.py scene.ply -o scene.spz --min-opacity 0.05
    python ply_to_spz.py scene.ply -o scene_sh1.spz --min-opacity 0.05 --sh-degree 1 --output-ply scene_pruned.ply
"""

from __future__ import annotations

import argparse
import gzip
import os
import struct
import sys
import time
from typing import Dict, List, Tuple

import numpy as np

# SPZ v2 协议常量 (Niantic Labs)
SPZ_MAGIC = 0x5053474E  # ASCII "NGSP" (little-endian)
SPZ_VERSION = 2
SPZ_COLOR_SCALE = 0.15

# PLY 属性类型到 NumPy dtype 映射（小端序）
PLY_TO_NUMPY_DTYPE: Dict[str, str] = {
    "char": "<i1",
    "int8": "<i1",
    "uchar": "<u1",
    "uint8": "<u1",
    "short": "<i2",
    "int16": "<i2",
    "ushort": "<u2",
    "uint16": "<u2",
    "int": "<i4",
    "int32": "<i4",
    "uint": "<u4",
    "uint32": "<u4",
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "float64": "<f8",
}

# 各阶球谐对应的每通道 f_rest 系数数量: (deg + 1)^2 - 1
SH_DEGREE_TO_DIM = {0: 0, 1: 3, 2: 8, 3: 15}
DIM_TO_SH_DEGREE = {v: k for k, v in SH_DEGREE_TO_DIM.items()}


def sigmoid(x: np.ndarray) -> np.ndarray:
    """数值稳定的 Sigmoid 函数，将 PLY 中的 logit 透明度映射到 [0, 1]。"""
    x_clipped = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clipped))


def parse_ply_header(file_obj) -> Tuple[int, np.dtype, List[Tuple[str, str]], str]:
    """解析标准 3DGS PLY 文件头，返回 (顶点数, NumPy结构化dtype, 属性列表, 格式)。"""
    first_line = file_obj.readline().decode("ascii", errors="strict").strip()
    if first_line != "ply":
        raise ValueError("不是有效的 PLY 文件（缺少 'ply' 文件头）。")

    ply_format = None
    vertex_count = None
    in_vertex_element = False
    properties: List[Tuple[str, str]] = []

    while True:
        raw_line = file_obj.readline()
        if not raw_line:
            raise ValueError("PLY 文件头异常结束，未找到 end_header。")
        line = raw_line.decode("ascii", errors="strict").strip()
        if not line or line.startswith("comment"):
            continue
        if line == "end_header":
            break

        tokens = line.split()
        if tokens[0] == "format":
            ply_format = tokens[1]
        elif tokens[0] == "element":
            if tokens[1] == "vertex":
                vertex_count = int(tokens[2])
                in_vertex_element = True
            else:
                in_vertex_element = False
        elif tokens[0] == "property" and in_vertex_element:
            if tokens[1] == "list":
                raise ValueError("标准 3DGS vertex 元素不应包含 list 属性。")
            prop_type, prop_name = tokens[1], tokens[2]
            if prop_type not in PLY_TO_NUMPY_DTYPE:
                raise ValueError(f"不支持的 PLY 属性类型: {prop_type}")
            properties.append((prop_name, prop_type))

    if ply_format != "binary_little_endian":
        raise ValueError(
            f"当前仅支持 binary_little_endian 格式的 3DGS PLY，实际为: {ply_format}"
        )
    if vertex_count is None or vertex_count <= 0:
        raise ValueError("PLY 文件中未找到有效的 vertex 数量。")

    dtype = np.dtype([(name, PLY_TO_NUMPY_DTYPE[ptype]) for name, ptype in properties])
    return vertex_count, dtype, properties, ply_format


def load_3dgs_ply(ply_path: str) -> Tuple[np.ndarray, List[Tuple[str, str]]]:
    """以内存友好方式直接读取二进制 3DGS PLY 为结构化 NumPy 数组。"""
    with open(ply_path, "rb") as f:
        vertex_count, dtype, properties, _ = parse_ply_header(f)
        data = np.fromfile(f, dtype=dtype, count=vertex_count)

    if len(data) != vertex_count:
        raise ValueError(
            f"PLY 实际读取顶点数 ({len(data)}) 与文件头声明 ({vertex_count}) 不一致。"
        )
    return data, properties


def detect_sh_degree(field_names: Tuple[str, ...]) -> Tuple[int, List[str]]:
    """自动检测 PLY 中包含的球谐（SH）阶数及 f_rest 字段列表。"""
    f_rest_names = [n for n in field_names if n.startswith("f_rest_")]
    f_rest_names.sort(key=lambda s: int(s.split("_")[-1]))
    num_rest = len(f_rest_names)
    if num_rest == 0:
        return 0, []
    if num_rest % 3 != 0 or (num_rest // 3) not in DIM_TO_SH_DEGREE:
        raise ValueError(f"异常的 f_rest 数量: {num_rest}（应为 0, 9, 24 或 45）。")
    return DIM_TO_SH_DEGREE[num_rest // 3], f_rest_names


def prune_gaussians(
    data: np.ndarray,
    min_opacity: float = 0.05,
    max_scale: float | None = None,
    min_scale: float | None = None,
    max_radius: float | None = None,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    剔除低质量/冗余高斯球，大幅降低显存与文件体积：
      1. 剔除含 NaN / Inf 的损坏高斯球
      2. 剔除透明度 sigmoid(opacity) < min_opacity 的极低透明高斯球
      3. 可选剔除过大（漂浮伪影）或过小的高斯球（基于 exp(scale)）
      4. 可选按场景中心半径裁剪远景背景杂点
    """
    total = len(data)
    stats = {"total": total}

    # 1. 有效性掩码（检查核心属性是否有限值）
    core_fields = [
        "x", "y", "z", "opacity",
        "scale_0", "scale_1", "scale_2",
        "rot_0", "rot_1", "rot_2", "rot_3",
        "f_dc_0", "f_dc_1", "f_dc_2",
    ]
    valid_mask = np.ones(total, dtype=bool)
    for field in core_fields:
        if field not in data.dtype.names:
            raise ValueError(f"PLY 缺少标准 3DGS 必需字段: {field}")
        valid_mask &= np.isfinite(data[field])
    stats["removed_nan_inf"] = int(total - np.count_nonzero(valid_mask))

    # 2. 低透明度剔除
    alpha = sigmoid(data["opacity"].astype(np.float32))
    opacity_mask = alpha >= min_opacity
    stats["removed_low_opacity"] = int(np.count_nonzero(valid_mask & ~opacity_mask))
    mask = valid_mask & opacity_mask

    # 3. 尺度异常剔除（可选）
    if max_scale is not None or min_scale is not None:
        scales_log = np.stack(
            [data["scale_0"], data["scale_1"], data["scale_2"]], axis=1
        ).astype(np.float32)
        if max_scale is not None:
            log_max = float(np.log(max_scale))
            scale_max_mask = np.all(scales_log <= log_max, axis=1)
            stats["removed_large_scale"] = int(np.count_nonzero(mask & ~scale_max_mask))
            mask &= scale_max_mask
        if min_scale is not None:
            log_min = float(np.log(min_scale))
            scale_min_mask = np.all(scales_log >= log_min, axis=1)
            stats["removed_small_scale"] = int(np.count_nonzero(mask & ~scale_min_mask))
            mask &= scale_min_mask

    # 4. 空间半径裁剪（可选，去除极远端漂浮点）
    if max_radius is not None:
        xyz = np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float32)
        center = np.median(xyz[mask], axis=0) if np.any(mask) else np.zeros(3)
        dist = np.linalg.norm(xyz - center, axis=1)
        radius_mask = dist <= max_radius
        stats["removed_out_of_radius"] = int(np.count_nonzero(mask & ~radius_mask))
        mask &= radius_mask

    pruned = data[mask]
    stats["kept"] = len(pruned)
    return pruned, stats


def convert_rdf_to_rub(
    positions: np.ndarray,
    quats_xyzw: np.ndarray,
    sh_interleaved: np.ndarray,
    sh_degree: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    将标准 INRIA 3DGS 的 RDF 坐标系（Right-Down-Front）转换为 Niantic SPZ 规范的
    RUB 坐标系（Right-Up-Back）：
      - Position: (x, -y, -z)
      - Quaternion (x, y, z, w): (x, -y, -z, w)
      - SH 系数按对应基函数奇偶性翻转符号
    """
    positions = positions.copy()
    positions[:, 1] *= -1.0
    positions[:, 2] *= -1.0

    quats_xyzw = quats_xyzw.copy()
    quats_xyzw[:, 1] *= -1.0
    quats_xyzw[:, 2] *= -1.0

    if sh_degree > 0 and sh_interleaved.size > 0:
        # 对应 Niantic SPZ C++ coordinate-system.cc 中 RDF <-> RUB 的 SH 翻转符号表
        # L=1 (3 coeffs): [-1, 1, -1]
        # L=2 (5 coeffs): [1, -1, 1, -1, 1]
        # L=3 (7 coeffs): [-1, 1, -1, 1, -1, 1, -1]
        flips_all = np.array(
            [-1, 1, -1,  1, -1, 1, -1, 1,  -1, 1, -1, 1, -1, 1, -1],
            dtype=np.float32,
        )
        sh_dim = SH_DEGREE_TO_DIM[sh_degree]
        flips = flips_all[:sh_dim]
        sh_interleaved = sh_interleaved.copy()
        # sh_interleaved shape: (N, sh_dim, 3)
        sh_interleaved *= flips[None, :, None]

    return positions, quats_xyzw, sh_interleaved


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(arr), 0.0, 255.0).astype(np.uint8)


def _quantize_sh(sh_vals: np.ndarray, bucket_size: int) -> np.ndarray:
    """Niantic SPZ v2 球谐系数桶量化：提升 GZip 压缩率同时保持视觉保真。"""
    q = np.rint(sh_vals * 128.0 + 128.0).astype(np.int32)
    q = ((q + bucket_size // 2) // bucket_size) * bucket_size
    return np.clip(q, 0, 255).astype(np.uint8)


def _pack_quaternion_smallest_three(quats_xyzw: np.ndarray) -> np.ndarray:
    """
    SPZ v3+ 四元数编码（与官方 load-spz.cc 中 packQuaternionSmallestThree 逐位一致）：
    2-bit 最大分量索引 + 3 x (1-bit 符号 + 9-bit 幅值)，共 32 bit，小端序写出 4 字节。
    """
    n = quats_xyzw.shape[0]
    abs_q = np.abs(quats_xyzw)
    i_largest = np.argmax(abs_q, axis=1).astype(np.uint32)
    negate = quats_xyzw[np.arange(n), i_largest] < 0.0
    sqrt1_2 = np.float32(np.sqrt(0.5))

    comp = i_largest.copy()
    for i in range(4):
        use = i_largest != i
        negbit = ((quats_xyzw[:, i] < 0.0) ^ negate).astype(np.uint32)
        mag = np.floor(511.0 * (abs_q[:, i] / sqrt1_2) + 0.5)
        mag = np.clip(mag, 0, 511).astype(np.uint32)
        shifted = (comp << np.uint32(10)) | (negbit << np.uint32(9)) | mag
        comp = np.where(use, shifted, comp)

    out = np.empty((n, 4), dtype=np.uint8)
    out[:, 0] = comp & 0xFF
    out[:, 1] = (comp >> 8) & 0xFF
    out[:, 2] = (comp >> 16) & 0xFF
    out[:, 3] = (comp >> 24) & 0xFF
    return out


def pack_to_spz_v2(
    data: np.ndarray,
    target_sh_degree: int | None = None,
    fractional_bits: int = 12,
    coord_convert: str = "none",
    antialiased: bool = False,
    gzip_level: int = 6,
    spz_version: int = 3,
) -> bytes:
    """
    纯 NumPy 向量化编码 Niantic SPZ v2 二进制流（全量兼容官方解码器及 UE5 主流插件）。

    布局（GZip 压缩前，Structure-of-Arrays）：
      1. Header (16 bytes): magic(u32), version(u32=2), numPoints(u32),
                            shDegree(u8), fractionalBits(u8), flags(u8), reserved(u8)
      2. Positions (N * 9 bytes): 24-bit 有符号定点数 (x, y, z)
      3. Alphas    (N bytes):     uint8 sigmoid(opacity)
      4. Colors    (N * 3 bytes): uint8 f_dc (colorScale = 0.15)
      5. Scales    (N * 3 bytes): uint8 (log_scale + 10.0) * 16.0
      6. Rotations (N * 3 bytes): uint8 归一化四元数 (x, y, z)，w >= 0 隐式重构
      7. SH        (N * shDim * 3 bytes): 桶量化后的交错 [r0,g0,b0, ...] 系数
    """
    num_points = len(data)
    src_sh_degree, f_rest_names = detect_sh_degree(data.dtype.names)
    sh_degree = src_sh_degree if target_sh_degree is None else min(src_sh_degree, target_sh_degree)
    if sh_degree not in SH_DEGREE_TO_DIM:
        raise ValueError(f"sh_degree 必须是 0, 1, 2 或 3，实际为: {sh_degree}")

    # 提取基础属性
    positions = np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float32)
    opacities = data["opacity"].astype(np.float32)
    colors_dc = np.stack([data["f_dc_0"], data["f_dc_1"], data["f_dc_2"]], axis=1).astype(np.float32)
    scales = np.stack([data["scale_0"], data["scale_1"], data["scale_2"]], axis=1).astype(np.float32)

    # INRIA PLY 四元数顺序为 (rot_0=w, rot_1=x, rot_2=y, rot_3=z) -> 转为 (x, y, z, w)
    quats_xyzw = np.stack(
        [data["rot_1"], data["rot_2"], data["rot_3"], data["rot_0"]], axis=1
    ).astype(np.float32)

    # 提取并重排 SH 系数：PLY 为通道优先 [R0..Rk, G0..Gk, B0..Bk] -> SPZ 为系数交错 (N, sh_dim, 3)
    src_sh_dim = SH_DEGREE_TO_DIM[src_sh_degree]
    dst_sh_dim = SH_DEGREE_TO_DIM[sh_degree]
    if dst_sh_dim > 0:
        sh_interleaved = np.empty((num_points, dst_sh_dim, 3), dtype=np.float32)
        for c in range(3):
            base = c * src_sh_dim
            for k in range(dst_sh_dim):
                sh_interleaved[:, k, c] = data[f_rest_names[base + k]]
    else:
        sh_interleaved = np.empty((num_points, 0, 3), dtype=np.float32)

    # 坐标系转换（SPZ 标准约定为 RUB）
    if coord_convert == "rdf_to_rub":
        positions, quats_xyzw, sh_interleaved = convert_rdf_to_rub(
            positions, quats_xyzw, sh_interleaved, sh_degree
        )

    # --- 1. Header (16 bytes) ---
    if spz_version not in (2, 3):
        raise ValueError("内置编码器仅支持 SPZ v2 / v3（gzip 单流格式）。")
    flags = 0x1 if antialiased else 0x0
    header = struct.pack(
        "<IIIBBBB",
        SPZ_MAGIC,
        spz_version,
        num_points,
        sh_degree,
        fractional_bits,
        flags,
        0,
    )

    # --- 2. Positions: 24-bit signed fixed-point (little-endian) ---
    scale_factor = float(1 << fractional_bits)
    pos_fixed = np.clip(
        np.rint(positions * scale_factor), -8388608.0, 8388607.0
    ).astype(np.int32)
    pos_u32 = pos_fixed.view(np.uint32)
    pos_bytes = np.empty((num_points, 3, 3), dtype=np.uint8)
    pos_bytes[:, :, 0] = pos_u32 & 0xFF
    pos_bytes[:, :, 1] = (pos_u32 >> 8) & 0xFF
    pos_bytes[:, :, 2] = (pos_u32 >> 16) & 0xFF

    # --- 3. Alphas: uint8 ---
    alphas_u8 = _to_uint8(sigmoid(opacities) * 255.0)

    # --- 4. Colors (SH DC): uint8 ---
    colors_u8 = _to_uint8(colors_dc * (SPZ_COLOR_SCALE * 255.0) + 127.5)

    # --- 5. Scales (log): uint8 ---
    scales_u8 = _to_uint8((scales + 10.0) * 16.0)

    # --- 6. Rotations ---
    norms = np.linalg.norm(quats_xyzw, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    quats_xyzw = quats_xyzw / norms
    if spz_version >= 3:
        # v3+: smallest-three 编码（4 字节/高斯）
        rots_u8 = _pack_quaternion_smallest_three(quats_xyzw)
    else:
        # v2: 确保 w >= 0，仅编码 (x, y, z)（3 字节/高斯）
        neg_w = quats_xyzw[:, 3] < 0.0
        quats_xyzw[neg_w] *= -1.0
        rots_u8 = _to_uint8(quats_xyzw[:, :3] * 127.5 + 127.5)

    # --- 7. Spherical Harmonics: 1阶用5-bit(bucket=8)，2~3阶用4-bit(bucket=16) ---
    parts = [
        header,
        pos_bytes.tobytes(),
        alphas_u8.tobytes(),
        colors_u8.tobytes(),
        scales_u8.tobytes(),
        rots_u8.tobytes(),
    ]
    if dst_sh_dim > 0:
        sh_u8 = np.empty((num_points, dst_sh_dim, 3), dtype=np.uint8)
        deg1_end = min(3, dst_sh_dim)
        sh_u8[:, :deg1_end, :] = _quantize_sh(sh_interleaved[:, :deg1_end, :], bucket_size=8)
        if dst_sh_dim > 3:
            sh_u8[:, 3:, :] = _quantize_sh(sh_interleaved[:, 3:, :], bucket_size=16)
        parts.append(sh_u8.tobytes())

    raw_payload = b"".join(parts)
    return gzip.compress(raw_payload, compresslevel=gzip_level)


def save_pruned_ply(
    ply_path: str,
    data: np.ndarray,
    properties: List[Tuple[str, str]],
    target_sh_degree: int | None = None,
) -> None:
    """将剔除（及可选 SH 截断）后的高斯点云保存为标准二进制 .ply 文件。"""
    src_sh_degree, f_rest_names = detect_sh_degree(data.dtype.names)
    sh_degree = src_sh_degree if target_sh_degree is None else min(src_sh_degree, target_sh_degree)

    if sh_degree == src_sh_degree:
        out_props = properties
        out_data = data
    else:
        # 截断 f_rest 字段并重新映射索引 0 .. (3*dst_dim - 1)
        src_dim = SH_DEGREE_TO_DIM[src_sh_degree]
        dst_dim = SH_DEGREE_TO_DIM[sh_degree]
        non_rest_props = [(n, t) for n, t in properties if not n.startswith("f_rest_")]
        rest_type = next((t for n, t in properties if n.startswith("f_rest_")), "float")
        new_rest_props = [(f"f_rest_{i}", rest_type) for i in range(dst_dim * 3)]
        out_props = non_rest_props + new_rest_props

        out_dtype = np.dtype([(n, PLY_TO_NUMPY_DTYPE[t]) for n, t in out_props])
        out_data = np.empty(len(data), dtype=out_dtype)
        for n, _ in non_rest_props:
            out_data[n] = data[n]
        for c in range(3):
            for k in range(dst_dim):
                out_data[f"f_rest_{c * dst_dim + k}"] = data[f_rest_names[c * src_dim + k]]

    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {len(out_data)}",
    ]
    for prop_name, prop_type in out_props:
        header_lines.append(f"property {prop_type} {prop_name}")
    header_lines.append("end_header\n")

    with open(ply_path, "wb") as f:
        f.write("\n".join(header_lines).encode("ascii"))
        out_data.tofile(f)


def try_pack_with_official_spz(
    temp_ply_path: str,
    output_spz_path: str,
) -> bool:
    """若用户安装了官方 nianticlabs/spz Python 绑定，可选择用其生成最新版 SPZ。"""
    try:
        import spz  # type: ignore
    except ImportError:
        return False

    cloud = spz.load_splat_from_ply(temp_ply_path)
    opts = spz.PackOptions()
    return bool(spz.save_spz(cloud, opts, output_spz_path))


def format_size(num_bytes: int) -> str:
    mb = num_bytes / (1024 * 1024)
    if mb >= 1.0:
        return f"{mb:.2f} MB"
    return f"{num_bytes / 1024:.2f} KB"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="3DGS .ply 轻量化剔除与 .spz 高压缩比转换工具（适配 16GB 内存 / RTX 3060 UE5 管线）"
    )
    parser.add_argument("input_ply", help="输入的标准 3DGS .ply 文件路径")
    parser.add_argument(
        "-o", "--output", dest="output_spz", default=None,
        help="输出的 .spz 文件路径（默认与输入同名，后缀改为 .spz）"
    )
    parser.add_argument(
        "--min-opacity", type=float, default=0.05,
        help="最小透明度阈值 (Sigmoid 后，范围 0~1，默认 0.05；设 0.08~0.10 可进一步激进瘦身)"
    )
    parser.add_argument(
        "--max-scale", type=float, default=None,
        help="可选：剔除任一轴向实际尺度 exp(scale) 大于该值的超大漂浮伪影（如 5.0）"
    )
    parser.add_argument(
        "--min-scale", type=float, default=None,
        help="可选：剔除任一轴向实际尺度小于该值的微噪点（如 1e-5）"
    )
    parser.add_argument(
        "--max-radius", type=float, default=None,
        help="可选：以点云中位数为中心，裁剪超过该半径的远景杂点"
    )
    parser.add_argument(
        "--sh-degree", type=int, choices=[0, 1, 2, 3], default=None,
        help="目标球谐阶数 (0/1/2/3)。默认保留原阶数；降至 1 或 0 可额外减少 50%%~75%% 体积与显存"
    )
    parser.add_argument(
        "--fractional-bits", type=int, default=12,
        help="SPZ 位置 24-bit 定点数小数位精度（默认 12，即 1/4096 米约 0.24mm，最大范围 ±2048 米）"
    )
    parser.add_argument(
        "--coord-convert", choices=["rdf_to_rub", "none"], default="none",
        help="坐标系转换：默认 none（与官方 spz 库 PackOptions 默认行为一致，保留 PLY 原始坐标）；rdf_to_rub 则转为 RUB"
    )
    parser.add_argument(
        "--spz-version", type=int, choices=[2, 3], default=3,
        help="SPZ 格式版本：默认 3（smallest-three 四元数，主流插件兼容性最好）；2 为旧版"
    )
    parser.add_argument(
        "--gzip-level", type=int, choices=range(1, 10), default=6,
        help="GZip 压缩等级 1~9（默认 6，兼顾速度与压缩比；设为 9 可获极限压缩）"
    )
    parser.add_argument(
        "--output-ply", default=None,
        help="可选：同时导出剔除后的轻量 .ply 文件（便于对比或导入仅支持 .ply 的插件）"
    )
    parser.add_argument(
        "--use-official-spz", action="store_true",
        help="使用已安装的官方 nianticlabs/spz 扩展库进行编码（需提前从 GitHub 编译安装）"
    )

    args = parser.parse_args()

    if not os.path.isfile(args.input_ply):
        print(f"[错误] 找不到输入文件: {args.input_ply}", file=sys.stderr)
        sys.exit(1)

    output_spz = args.output_spz or (os.path.splitext(args.input_ply)[0] + ".spz")
    t0 = time.perf_counter()

    # 1. 读取 PLY
    orig_size = os.path.getsize(args.input_ply)
    print(f"[1/3] 正在读取 3DGS PLY: {args.input_ply} ({format_size(orig_size)}) ...")
    data, properties = load_3dgs_ply(args.input_ply)
    src_sh_deg, _ = detect_sh_degree(data.dtype.names)
    print(f"      原始高斯球数量: {len(data):,} | 原始球谐阶数: SH-{src_sh_deg}")

    # 2. 剔除低透明度与异常高斯球
    print(f"[2/3] 正在执行轻量化剔除 (min_opacity={args.min_opacity}) ...")
    pruned, stats = prune_gaussians(
        data,
        min_opacity=args.min_opacity,
        max_scale=args.max_scale,
        min_scale=args.min_scale,
        max_radius=args.max_radius,
    )
    del data  # 尽早释放原始大数组，保护 16GB 内存

    kept_ratio = (stats["kept"] / stats["total"] * 100.0) if stats["total"] > 0 else 0.0
    print(
        f"      保留高斯球: {stats['kept']:,} / {stats['total']:,} ({kept_ratio:.1f}%)\n"
        f"      - 剔除 NaN/Inf: {stats['removed_nan_inf']:,}\n"
        f"      - 剔除低透明度: {stats['removed_low_opacity']:,}"
    )
    if "removed_large_scale" in stats:
        print(f"      - 剔除超大漂浮球: {stats['removed_large_scale']:,}")
    if "removed_small_scale" in stats:
        print(f"      - 剔除极小噪点: {stats['removed_small_scale']:,}")
    if "removed_out_of_radius" in stats:
        print(f"      - 剔除超半径远景: {stats['removed_out_of_radius']:,}")

    if stats["kept"] == 0:
        print("[错误] 剔除后剩余 0 个高斯球，请调低 --min-opacity 或放宽过滤条件。", file=sys.stderr)
        sys.exit(1)

    # 可选导出剔除后的 .ply
    if args.output_ply:
        save_pruned_ply(args.output_ply, pruned, properties, target_sh_degree=args.sh_degree)
        ply_out_size = os.path.getsize(args.output_ply)
        print(f"      已同步导出轻量 PLY: {args.output_ply} ({format_size(ply_out_size)})")

    # 3. 打包并压缩为 .spz
    dst_sh_deg = src_sh_deg if args.sh_degree is None else min(src_sh_deg, args.sh_degree)
    print(f"[3/3] 正在编码并压缩为 SPZ (SH-{dst_sh_deg}) -> {output_spz} ...")

    if args.use_official_spz:
        tmp_ply = args.output_ply or (output_spz + ".tmp_pruned.ply")
        if not args.output_ply:
            save_pruned_ply(tmp_ply, pruned, properties, target_sh_degree=args.sh_degree)
        try:
            ok = try_pack_with_official_spz(tmp_ply, output_spz)
            if not ok:
                raise RuntimeError("未能调用官方 spz 库，请先安装或去掉 --use-official-spz 使用内置纯 Python 编码器。")
        finally:
            if not args.output_ply and os.path.exists(tmp_ply):
                os.remove(tmp_ply)
    else:
        spz_bytes = pack_to_spz_v2(
            pruned,
            target_sh_degree=args.sh_degree,
            fractional_bits=args.fractional_bits,
            coord_convert=args.coord_convert,
            gzip_level=args.gzip_level,
            spz_version=args.spz_version,
        )
        with open(output_spz, "wb") as f:
            f.write(spz_bytes)

    spz_size = os.path.getsize(output_spz)
    ratio = orig_size / spz_size if spz_size > 0 else 0.0
    elapsed = time.perf_counter() - t0
    print(
        f"\n[完成] 耗时 {elapsed:.2f}s\n"
        f"       原始 PLY: {format_size(orig_size)} -> 输出 SPZ: {format_size(spz_size)}\n"
        f"       总压缩比: {ratio:.2f}x (体积缩减 {(1 - spz_size / orig_size) * 100:.1f}%)"
    )


if __name__ == "__main__":
    main()
