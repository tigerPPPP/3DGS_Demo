# 基于 3DGS 的轻量化三维场景风格化与球谐光照重构 UE5 演示系统

> **Cloud-Edge Collaborative 3D Gaussian Splatting (3DGS) System**: Cloud Training (PyCOLMAP + gsplat) → Opacity Pruning & SPZ v3 Quantization (17.7x Compression) → SO(3) Spherical Harmonics Relighting → UE5 Compute Shader Real-Time Multi-Stylization.

针对消费级轻量化硬件（**RTX 3060 Laptop 6GB 显存 + 16GB 内存**），本项目设计并实现了 **「云端训练 + 本地极致压缩推理渲染」** 的端云协同三维重建、光照重构与实时风格化演示系统。

---

## 系统架构

```mermaid
flowchart LR
    A["手机实拍环拍视频<br/>(720×1280, 42s)"] --> B["云端重建与训练<br/>(RTX 4090: PyCOLMAP + gsplat)"]
    B --> C["标准 3DGS .ply<br/>(412万高斯 / 975.8 MB)"]
    C --> D["轻量化剔除 & SPZ v3 编码<br/>(ply_to_spz.py)"]
    C --> E["SO(3) 球谐光照重构<br/>(sh_relight_3dgs.py)"]
    D --> F["轻量 .spz 资产<br/>(55.0 MB, 17.7x 压缩)"]
    E --> F
    F --> G["UE 5.8 Compute Shader 渲染<br/>(LCC4Unreal + 深度感知 HLSL 风格化)"]
```

---

## 核心技术与实测数据

### 1. 3DGS 轻量化剔除与零依赖 SPZ v3 压缩 (`ply_to_spz.py`)
- 纯 NumPy 结构化二进制直读 `.ply`（避免 `plyfile` 内存膨胀，保护 16GB 物理内存）；
- 自动清洗 `NaN/Inf` 并基于 Sigmoid 透明度剔除极低透明冗余高斯球（支持尺度/空间半径裁剪及 SH 阶数截断）；
- 原生实现 **Niantic SPZ v2/v3** 二进制规范：24-bit 定点坐标 + 8-bit 对数尺度/颜色/透明度 + Smallest-Three 32-bit 四元数编码 + 球谐桶量化 + GZip 压缩。

| 测试场景 | 原始 `.ply` 体积 | 压缩后 `.spz` 体积 | 压缩比 | 本地 RTX 3060 (6GB) 显存占用 |
| :--- | :---: | :---: | :---: | :---: |
| **自采实拍原创场景 (`my_scene`)** | 975.81 MB (412.5 万点) | **55.05 MB** (268.9 万点) | **17.73x** (-94.4%) | 流畅实时渲染 |
| **Mip-NeRF360 `bonsai`** | 273.68 MB (115.7 万点) | **17.09 MB** (90.4 万点) | **16.01x** (-93.8%) | **77.00 MB VRAM** |

### 2. 基于球谐函数（SH）的 3D 光照重构 (`sh_relight_3dgs.py`)
- 不改变高斯球几何结构，直接在 0–3 阶实球谐辐射场空间进行物理一致的光照编辑：
  - **精确 SO(3) 球谐旋转**：通过单位球面正交最小二乘投影求解 $L=1\,(3\times3),\,L=2\,(5\times5),\,L=3\,(7\times7)$ Wigner-D 实球谐旋转矩阵（正交误差 $< 1.2\times10^{-7}$），旋转环境主光方向；
  - **漫反射与视角高光解耦调制**：分别调控 0 阶 DC 基底色温与 1–3 阶高光增益，并向 $L=1$ 注入虚拟方向光源；
  - 支持在 UE5 运行时通过 **`Q` / `E`** 动态切换 `1阶` / `3阶` 球谐，直观对比视角相关高光反射贡献。

### 3. UE5 Compute Shader 轻量管线与深度感知多风格化 (`GS_StyleDemo/Shaders/Stylize_Shader.hlsl`)
- 摒弃高内存消耗的 Niagara 粒子方案，采用基于 Compute Shader 与视锥剔除的 **LCC4Unreal (`LCC2`)** 管线，并在 `DefaultEngine.ini` 关闭 Lumen / VSM / Nanite / TSR 以适配 6GB 显存；
- 结合 `PostProcessInput0`（场景色彩）与 `LCC2` 原生输出的 `SceneDepth`（中位深度缓冲），编写 HLSL 后处理着色器实现 5 种模式实时无缝切换：
  - `[1]` 写实原图 / `[2]` 东方水墨国画（深度留白 + 墨韵量化） / `[3]` 赛博霓虹（双通道 Sobel 发光轮廓） / `[4]` 手绘素描（程序化交叉排线） / `[5]` 印象派油画（4 象限 Kuwahara 最小方差滤波）；
- 配备 UMG 实时状态 HUD 面板，`[1-5]` 风格化与 `[6-9]` 3D 球谐重光照可任意实时叠加。

---

## 目录结构

```text
.
├── Scripts/
│   ├── ply_to_spz.py                 # 3DGS 低透明剔除与 SPZ v2/v3 压缩编码器
│   ├── sh_relight_3dgs.py            # 3DGS 球谐函数 (SH) SO(3) 旋转与光照重构引擎
│   └── autodl_train_3dgs.sh          # 云端视频抽帧 -> COLMAP -> 3DGS 一键训练脚本
├── RawData/                          # 本地原始 .ply 点云与实拍视频（不入版本库）
└── GS_StyleDemo/
    ├── Config/DefaultEngine.ini      # 面向 RTX 3060 6GB 的 UE5 极限轻量化渲染配置
    ├── Content/                      # UE5 关卡、材质、UMG 及 .spz 运行时资产
    ├── Plugins/LCC4Unreal/           # 第三方 3DGS 渲染插件（需自行放入，不入版本库）
    ├── Shaders/Stylize_Shader.hlsl   # UE5 深度感知多风格化 HLSL 后处理核心代码
    └── GS_StyleDemo.uproject         # UE 5.8 工程文件
```

---

## 快速使用

```bash
# 1. 将标准 3DGS .ply 剔除并压缩为 UE5 兼容的 SPZ v3
python Scripts/ply_to_spz.py RawData/scene.ply -o GS_StyleDemo/Content/Splats/scene.spz --min-opacity 0.05

# 2. 生成 3D 球谐光照重构版本（sunset / moonlight / studio / cyber_relight）
python Scripts/sh_relight_3dgs.py RawData/scene.ply --preset sunset -o GS_StyleDemo/Content/Splats/scene_sunset.spz
python Scripts/sh_relight_3dgs.py RawData/scene.ply --preset moonlight -o GS_StyleDemo/Content/Splats/scene_moonlight.spz
```

> **说明**：出于 GitHub 单文件大小限制，原始 `.ply`、压缩 `.spz` 模型及 UE5 第三方插件二进制文件（`LCC4Unreal`）未纳入版本库；请自行从 [XGrids LCC-3DGS-Unreal-Plugin](https://github.com/xgrids/LCC-3DGS-Unreal-Plugin) 获取对应 UE 版本的预编译插件放入 `GS_StyleDemo/Plugins/LCC4Unreal/`。
