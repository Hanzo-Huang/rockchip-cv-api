#!/usr/bin/env bash
set -euo pipefail

revision=174e44c77230735b1458946debb62b3982c1ee58
source="https://raw.githubusercontent.com/airockchip/rknn3-model-zoo/$revision"
destination=/opt/rockchip/rknn3
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT

for path in \
    LICENSE \
    3rdparty/rknpu3/include/{rknn3_api.h,float16.h} \
    3rdparty/rknpu3/Linux/aarch64/{librknn3_api.so,librknn3_api_native.so} \
    examples/yolo26/cpp/{yolo26.h,postprocess.h,postprocess.cc} \
    utils/{common.h,image_utils.h}; do
    mkdir -p "$scratch/$(dirname "$path")"
    curl --fail --silent --show-error --location --retry 3 --connect-timeout 15 \
        "$source/$path" -o "$scratch/$path"
done

sdk="$scratch/3rdparty/rknpu3"
example="$scratch/examples/yolo26/cpp"
libraries="$sdk/Linux/aarch64"
strings "$libraries/librknn3_api.so" > "$scratch/runtime-version"
grep -F 'librknn3_api version: 1.1.0 (' "$scratch/runtime-version"

"${CXX:-g++}" -std=c++17 -O3 -shared -fPIC -Wl,-z,defs -Wl,-rpath,'$ORIGIN' \
    -I"$sdk/include" -I"$example" -I"$scratch/utils" \
    "$1" "$example/postprocess.cc" -L"$libraries" -lrknn3_api \
    -o "$scratch/librk3572_detector.so"

mkdir -p "$destination"
install -m 0644 "$libraries"/librknn3_api{,_native}.so \
    "$scratch/librk3572_detector.so" "$scratch/LICENSE" "$destination/"
