#!/usr/bin/env bash
set -euo pipefail

checkpoint=${1:?Pass the YOLO26n or YOLO26s PyTorch checkpoint}
calibration=${2:?Pass a text file listing calibration images with absolute paths}
output=${3:?Pass an output directory}
export_python=${EXPORT_PYTHON:-python3}
rknn_python=${RKNN_PYTHON:-python3}
revision=174e44c77230735b1458946debb62b3982c1ee58
model=$(basename "$checkpoint" .pt)
case "$model" in
    yolo26n|yolo26s) ;;
    *) echo "Use a yolo26n.pt or yolo26s.pt detection checkpoint" >&2; exit 1 ;;
esac

"$rknn_python" -c 'from importlib.metadata import version
if version("rknn3-toolkit") != "1.1.0":
    raise SystemExit("Use the RKNN3 Toolkit 1.1.0 Python environment")'

checkpoint=$(cd "$(dirname "$checkpoint")" && pwd)/$(basename "$checkpoint")
calibration=$(cd "$(dirname "$calibration")" && pwd)/$(basename "$calibration")
mkdir -p "$output"
cd "$output"
if [ "$checkpoint" != "$PWD/$model.pt" ]; then
    cp "$checkpoint" "$model.pt"
fi
curl --fail --silent --show-error --location --retry 3 --connect-timeout 15 \
    "https://raw.githubusercontent.com/airockchip/rknn3-model-zoo/$revision/examples/yolo26/python/convert.py" \
    -o convert-rockchip.py
"$export_python" -c 'import sys
from ultralytics import YOLO
YOLO(sys.argv[1]).export(format="onnx", imgsz=640, device="cpu", opset=17,
                        simplify=False, dynamic=False, end2end=True)' "$model.pt"
"$rknn_python" -u convert-rockchip.py --onnx "$model.onnx" --platform rk3572 \
    --dtype w8a8 --dataset "$calibration" --output "$model.rknn"
test -s "$model.rknn" && test -s "$model.weight"
