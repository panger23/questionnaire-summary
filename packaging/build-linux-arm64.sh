#!/usr/bin/env bash
# 在 arm64 Linux（容器里）构建「信创 / 银河麒麟」免安装包。
#
# 用法（在仓库根目录的手机/服务器上，容器内执行）：
#   docker run --rm -v "$PWD":/src -w /src quay.io/pypa/manylinux_2_28_aarch64:latest \
#       bash packaging/build-linux-arm64.sh
#
# 为什么用 manylinux_2_28：它把 glibc 下限锁在 2.28，
# 而银河麒麟桌面 V10 SP1（Debian 11 底座）是 glibc 2.31，所以能跑；
# 反过来（在 glibc 2.3x 的新系统上构建）就会在麒麟上报 GLIBC 版本过低。
#
# 为什么不直接用镜像里的 /opt/python：manylinux 的 CPython 是静态编译的（没有
# libpython.so），PyInstaller 明确要求共享库，所以这里额外下载一份
# python-build-standalone（带 libpython3.11.so，且同样是 glibc 2.17 打底）。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# ---- Python 3.11（python-build-standalone，带共享库） ----
PBS_TAG="${PBS_TAG:-20261123}"
PBS_VER="${PBS_VER:-3.11.18}"
PBS_DIR="${PBS_DIR:-/opt/pbs}"
PBS_URL="https://github.com/astral-sh/python-build-standalone/releases/download/${PBS_TAG}/cpython-${PBS_VER}+${PBS_TAG}-aarch64-unknown-linux-gnu-install_only.tar.gz"

PY="${PYTHON_BIN:-}"
if [ -z "$PY" ]; then
  if [ ! -x "$PBS_DIR/python/bin/python3" ]; then
    echo "== 下载 python-build-standalone ${PBS_VER}（${PBS_TAG}）"
    mkdir -p "$PBS_DIR"
    # 用镜像自带的 python 下载，不依赖 curl/wget
    BOOT_PY="$(command -v python3.11 || command -v python3)"
    "$BOOT_PY" - "$PBS_URL" /tmp/pbs.tar.gz <<'PY'
import sys, urllib.request
url, dest = sys.argv[1], sys.argv[2]
print("GET", url)
urllib.request.urlretrieve(url, dest)
PY
    tar -xzf /tmp/pbs.tar.gz -C "$PBS_DIR"
    rm -f /tmp/pbs.tar.gz
  fi
  PY="$PBS_DIR/python/bin/python3"
fi
"$PY" -V
echo "== 构建机：$(uname -m)，Python：$("$PY" -V 2>&1)，glibc：$(ldd --version 2>/dev/null | head -1)"

echo "== 安装依赖"
"$PY" -m pip install -q --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple
"$PY" -m pip install -q -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 网页端不做任何 GUI 操作：换成 headless 版 OpenCV，
# 免得成品在没装 libGL / X11 的内网机器上 import cv2 就崩。
if "$PY" -m pip show opencv-python >/dev/null 2>&1; then
  "$PY" -m pip uninstall -q -y opencv-python
fi
"$PY" -m pip install -q -r packaging/requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
"$PY" -m unittest discover -s tests

echo "== 依赖自检（PyInstaller 的静态分析看不到部分动态 import，这里先跑一遍真导入）"
"$PY" - <<'PY'
import cv2, numpy, pymupdf, fastapi, openpyxl, xlsxwriter, onnxruntime
from rapidocr_onnxruntime import RapidOCR  # noqa: F401
print("依赖自检 OK：cv2", cv2.__version__,
      "| numpy", numpy.__version__,
      "| onnxruntime", onnxruntime.__version__)
PY

echo "== PyInstaller 打包"
"$PY" -m PyInstaller --clean --noconfirm packaging/app.spec

echo "== 精简体积"
# 1) 删掉程序永远用不到的 PyMuPDF 版面分析模型和开发头文件（约 51MB）
rm -rf dist/LuShen/_internal/pymupdf/layout dist/LuShen/_internal/pymupdf/mupdf-devel
echo -n "精简后未压缩体积："
du -sh dist/LuShen | cut -f1

echo "== 成品依赖的 glibc 版本（必须 ≤ 2.31，麒麟 V10 SP1 是 2.31）"
if command -v objdump >/dev/null 2>&1; then
  find dist/LuShen -type f \( -name '*.so' -o -name '*.so.*' -o -perm -u+x \) -print0 2>/dev/null \
    | xargs -0 -r objdump -T 2>/dev/null \
    | grep -oE 'GLIBC_[0-9]+\.[0-9]+' | sort -u -V | tail -n 3 || true
fi

echo "== 组装发布目录"
rm -rf dist/发布
mkdir -p dist/发布/LuShen
cp -a dist/LuShen/. dist/发布/LuShen/
cp packaging/使用说明-linux.txt dist/发布/LuShen/README.txt
cp packaging/start.sh dist/发布/LuShen/start.sh
chmod +x dist/发布/LuShen/LuShen dist/发布/LuShen/start.sh

echo "== 用 tar.xz 保留 PyInstaller 的相对软链接和可执行权限"
archive=dist/LuShen-linux-aarch64.tar.xz
tar -C dist/发布 -cJf "$archive" LuShen
sha256sum "$archive"
du -h "$archive"
mkdir -p dist/check-linux
tar -C dist/check-linux -xJf "$archive"
if find dist/check-linux/LuShen -xtype l -print -quit | grep -q .; then
  echo "解压后存在失效软链接"
  exit 1
fi
"$PY" packaging/test_bundle.py bash dist/check-linux/LuShen/start.sh
