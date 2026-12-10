#!/usr/bin/env bash
# ==============================================================================
# AutoDL 云端 3DGS 一键训练闭环脚本 (手机环拍视频 -> COLMAP -> 3DGS -> 标准 .ply)
# 适用硬件：AutoDL 单卡 RTX 4090 (24GB 显存，约 2 元/小时，1 个场景全流程约 15~25 分钟)
# 推荐镜像：PyTorch 2.1+ / Python 3.10 / CUDA 11.8 或 12.1
#
# 使用方法：
#   1. 在 AutoDL 开启学术加速：source /etc/network_turbo
#   2. 上传你的环拍视频到 /root/autodl-tmp/my_scene.mp4
#   3. 运行：bash autodl_train_3dgs.sh /root/autodl-tmp/my_scene.mp4 my_scene 2.0 15000
#      参数说明：
#        $1: 输入视频路径（必填）
#        $2: 场景名称（默认 custom_scene）
#        $3: 抽帧帧率 FPS（默认 2.0，建议最终总帧数控制在 120~250 帧）
#        $4: 训练迭代次数（默认 15000，兼顾速度与画质；追求极致可设 30000）
# ==============================================================================

set -euo pipefail

VIDEO_PATH="${1:-}"
SCENE_NAME="${2:-custom_scene}"
EXTRACT_FPS="${3:-2.0}"
ITERATIONS="${4:-15000}"

if [[ -z "$VIDEO_PATH" || ! -f "$VIDEO_PATH" ]]; then
    echo "[错误] 请传入有效的视频文件路径！"
    echo "示例: bash autodl_train_3dgs.sh /root/autodl-tmp/ecnu_campus.mp4 ecnu_campus 2.0 15000"
    exit 1
fi

WORK_ROOT="/root/autodl-tmp/3dgs_work"
SCENE_DIR="${WORK_ROOT}/data/${SCENE_NAME}"
OUTPUT_DIR="${WORK_ROOT}/output/${SCENE_NAME}"
REPO_DIR="${WORK_ROOT}/gaussian-splatting"

mkdir -p "${SCENE_DIR}/input" "${OUTPUT_DIR}"

echo "============================================================"
echo "  端云协同 3DGS 云端训练管线启动"
echo "  输入视频 : ${VIDEO_PATH}"
echo "  场景目录 : ${SCENE_DIR}"
echo "  抽帧速率 : ${EXTRACT_FPS} FPS | 训练步数: ${ITERATIONS}"
echo "============================================================"

# 0. 开启 AutoDL 学术加速（若存在）
if [[ -f /etc/network_turbo ]]; then
    echo "[0/4] 启用 AutoDL 学术加速..."
    # shellcheck disable=SC1091
    source /etc/network_turbo
fi

# 1. 检查/安装基础依赖 (ffmpeg, colmap, gaussian-splatting)
echo "[1/4] 检查运行环境 (ffmpeg / colmap / gaussian-splatting)..."
if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v colmap >/dev/null 2>&1 || ! command -v xvfb-run >/dev/null 2>&1; then
    apt-get update -y
    DEBIAN_FRONTEND=noninteractive apt-get install -y ffmpeg colmap xvfb git build-essential
fi

if [[ ! -d "${REPO_DIR}" ]]; then
    echo "      正在克隆官方 graphdeco-inria/gaussian-splatting 仓库..."
    git clone https://github.com/graphdeco-inria/gaussian-splatting.git --recursive "${REPO_DIR}"
    pip install -q plyfile tqdm ninja
    pip install -q "${REPO_DIR}/submodules/diff-gaussian-rasterization" --no-build-isolation
    pip install -q "${REPO_DIR}/submodules/simple-knn" --no-build-isolation
fi

# 2. 视频抽帧（自动控制分辨率避免爆显存，最长边限制 1600px）
echo "[2/4] 正在从视频抽帧 (${EXTRACT_FPS} FPS, 最长边 <= 1600px)..."
rm -f "${SCENE_DIR}/input/"*.jpg
ffmpeg -hide_banner -loglevel warning -i "${VIDEO_PATH}" \
    -vf "fps=${EXTRACT_FPS},scale='if(gt(iw,ih),min(1600,iw),-2)':'if(gt(iw,ih),-2,min(1600,ih))'" \
    -qscale:v 2 "${SCENE_DIR}/input/frame_%04d.jpg"

FRAME_COUNT=$(ls -1 "${SCENE_DIR}/input/"*.jpg | wc -l)
echo "      共抽取 ${FRAME_COUNT} 张训练视角图片。"
if (( FRAME_COUNT < 30 )); then
    echo "[警告] 抽取图片少于 30 张，可能导致 COLMAP 重建失败，建议提高抽帧 FPS！"
fi

# 3. COLMAP 稀疏重建与相机位姿估计（xvfb 虚拟显示，完美兼容 Ubuntu 20.04 / 22.04 无头服务器）
echo "[3/4] 正在运行 COLMAP 特征提取、匹配与稀疏重建..."
export QT_QPA_PLATFORM=offscreen
xvfb-run -a python "${REPO_DIR}/convert.py" -s "${SCENE_DIR}" --camera OPENCV

# 4. 3DGS 训练（输出标准 INRIA .ply，完美兼容本地 ply_to_spz.py 与 sh_relight_3dgs.py）
echo "[4/4] 正在启动 3DGS 训练 (${ITERATIONS} iterations)..."
python "${REPO_DIR}/train.py" \
    -s "${SCENE_DIR}" \
    -m "${OUTPUT_DIR}" \
    --iterations "${ITERATIONS}" \
    --save_iterations "${ITERATIONS}" \
    --sh_degree 3 \
    --eval

FINAL_PLY="${OUTPUT_DIR}/point_cloud/iteration_${ITERATIONS}/point_cloud.ply"
if [[ -f "${FINAL_PLY}" ]]; then
    EXPORT_PLY="${WORK_ROOT}/${SCENE_NAME}.ply"
    cp "${FINAL_PLY}" "${EXPORT_PLY}"
    echo "============================================================"
    echo "  [训练完成] 标准 3DGS 模型已导出至："
    echo "  ${EXPORT_PLY} ($(du -h "${EXPORT_PLY}" | cut -f1))"
    echo ""
    echo "  下一步：将该 .ply 下载回本地 RawData/ 目录，然后执行："
    echo "    python Scripts/ply_to_spz.py RawData/${SCENE_NAME}.ply -o GS_StyleDemo/Content/Splats/${SCENE_NAME}.spz"
    echo "    python Scripts/sh_relight_3dgs.py RawData/${SCENE_NAME}.ply --preset sunset -o GS_StyleDemo/Content/Splats/${SCENE_NAME}_sunset.spz"
    echo "============================================================"
else
    echo "[错误] 未找到输出的 point_cloud.ply，请检查上方训练日志。"
    exit 1
fi
