# Rockchip CV API

**Run computer vision on RK3572, RK3576, and RK3588 over HTTP.**

Start a Docker container on your Rockchip board and send an image to
`POST /api/predict`. Each image includes the model, RKNN userspace runtime,
and a C++ engine that uses the board’s NPU for inference.
Your app can call it from any machine with an HTTP client.

[Quick start](#quick-start) · [Models](#models) · [API](#api) · [Video](#video) · [Build and publish](#build-and-publish)

## Quick start

You need an ARM64 Rockchip board running Linux with Docker. For **RK3572**,
start YOLO26 detection with the RKNN3 1.1.0 image. Use `yolo26s` in the image
path for the small model.

```sh
docker run -d --name cv-api --restart unless-stopped \
  --device=/dev/rknpu3 --device=/dev/dma_heap -p 8000:8000 \
  -v /proc/device-tree/compatible:/proc/device-tree/compatible:ro \
  ghcr.io/hanzo-huang/rockchip-cv-api/yolo26n:rk3572-int8
```

The RK3572 images accept JPEG and PNG uploads and frames from uploaded
videos. They use OpenCV for letterboxing and class-wise NMS after NPU
inference. The continuous sources in [Video](#video) use the RK3576/RK3588
backend.

For **RK3576 or RK3588**, the board OS supplies the NPU, RGA, and MPP drivers.

**Start YOLO26 on RK3576 or RK3588**

```sh
CHIP=rk3588  # Use rk3576 on an RK3576 board.
IMAGE="ghcr.io/hanzo-huang/rockchip-cv-api/yolo26n:${CHIP}-int8"

docker run -d --name cv-api --restart unless-stopped \
  --privileged -p 8000:8000 \
  -v /proc/device-tree/compatible:/proc/device-tree/compatible:ro \
  "$IMAGE"
```

Pick a model and tag from the [model catalog](#models),
or [build the same image locally](#build-locally). Use a different container
name and host port, such as `-p 8001:8000`, to serve a second model.

**Check the model and send an image**

Run this on the board or replace `localhost` with the board's IP address.

```sh
API=http://localhost:8000

curl -fsS "$API/health"
curl -fsS "$API/api/metadata"
curl -fsS "$API/api/predict" -F "file=@image.jpg"
```

Call `/api/metadata` when your client connects to discover the model's task,
labels, and result format. See [Read model metadata](#read-model-metadata) for
the response fields and raster decoding instructions.

Use a local JPEG or PNG for `image.jpg`. Open `http://<board-ip>:8000/docs`
for interactive requests.

<details>
<summary>Example detection response</summary>

```json
{
  "success": true,
  "source": "image",
  "predictions": [
    {
      "class": "person",
      "class_id": 0,
      "confidence": 0.92,
      "box": {"x1": 100, "y1": 200, "x2": 300, "y2": 500}
    }
  ],
  "image": {"width": 1280, "height": 720}
}
```

This excerpt shows bounding boxes in original image pixels. A frame with
no detections returns an empty `predictions` array. Responses also include
the loaded model and timing fields.

</details>

### Python client

Install `requests` in your application environment with
`python -m pip install requests`. This example selects the result field from
the model metadata and prints boxes for the quick-start detection model.

```python
import requests

api = "http://localhost:8000"  # Use the board's IP when calling remotely.

metadata_response = requests.get(f"{api}/api/metadata", timeout=10)
metadata_response.raise_for_status()
metadata = metadata_response.json()

with open("image.jpg", "rb") as image:
    response = requests.post(
        f"{api}/api/predict",
        files={"file": image},
        data={"conf": 0.3},
        timeout=30,
    )

response.raise_for_status()
result = response.json()[metadata["output"]["field"]]
if metadata["model"]["task"] == "detection":
    for item in result:
        print(item["class"], item["confidence"], item["box"])
```

## Models

**RK3572** supports YOLO26n and YOLO26s object detection in INT8, with
tags `yolo26n:rk3572-int8` and `yolo26s:rk3572-int8`. The build pairs each
RKNN3 graph with its matching weight file and verifies both checksums.

On **RK3576 and RK3588**, YOLO26 supports sizes `n`, `s`, and `m` in `int8` and `fp16` on both
boards. Start with `n` for the smallest model. Each tag serves one model,
and Docker can reuse common runtime layers across images from the same build.

The catalog includes these RKNN Toolkit 2.3.2 builds for RK3576 and RK3588 in
`int8` and `fp16`.

| Family | Sizes or variants | Tasks |
| --- | --- | --- |
| YOLOv5 | `n`, `s`, `m`, plus `s-relu` for detection | Detection, instance segmentation, classification |
| YOLOv6 | `n`, `s`, `m` | Detection |
| YOLOv7 | Base, `tiny` | Detection |
| YOLOv8, YOLO11 | `n`, `s`, `m` | Detection, instance segmentation, pose, oriented boxes, classification |
| YOLOv10 | `n`, `s`, `m`, `b`, `l`, `x` | Detection |
| YOLOX | `nano`, `s`, `m` | Detection |
| PP-YOLOE | `s`, `m` | Detection |
| YOLO-World | `v2s`, `v2m` | Detection with the model zoo’s fixed COCO vocabulary |

The build verifies SHA-256 checksums for weights and metadata pinned to
Hugging Face revisions. YOLO-World packages also verify the precomputed COCO
text embeddings pinned to the RKNN Model Zoo source revision. The embeddings
serve as the detector’s second input and let the image bundle one RKNN model.
These packages use the published YOLOv8 COCO labels, which follow the same
class order as the embeddings.

Image names below use the prefix `ghcr.io/hanzo-huang/rockchip-cv-api/`.

| Task | Example RK3588 image | Prediction result |
| --- | --- | --- |
| Object detection | `yolo26n:rk3588-int8` | `predictions` with boxes and scores |
| Instance segmentation | `yolo26n-seg:rk3588-int8` | `predictions[].mask` |
| Pose estimation | `yolo26n-pose:rk3588-int8` | `predictions[].keypoints` as `[x, y, confidence]` |
| Oriented boxes | `yolo26n-obb:rk3588-int8` | `predictions[].polygon` with four corners |
| Classification | `yolo26n-cls:rk3588-int8` | `classification` with ranked classes |
| Semantic segmentation | `yolo26n-sem:rk3588-int8` | `semantic` raster and class labels |
| Depth estimation | `yolo26n-depth:rk3588-int8` | `depth` raster |

Replace `rk3588` with `rk3576` for the other board, or `int8` with `fp16`
to change precision. Run `python3 tools/models.py list` for all image tags
and build IDs in the [model catalog](models/).

<details>
<summary>Raster format and compatibility tags</summary>

Masks, semantic maps, and depth maps have `width`, `height`, `box`, and
`runs`. The box locates the raster in the source image. Runs alternate value
and count in row-major order. Semantic values are class IDs. Recover depth
samples with `offset + value * scale`. The value `65536` marks invalid depth.
YOLO26 Depth packages resize frames to fill the model input using RGA. Their
manifest's `runtime_preprocess` selects this resize while `preprocess` records
the conversion metadata.

The workflow also publishes the existing references under
`ghcr.io/hanzo-huang/rockchip-cv-api`. YOLO26 detection tags there without a
precision suffix, such as `rk3588-yolo26n`,
are aliases for the corresponding Hugging Face INT8 images. The shorter
`rk3576-yolo26` and `rk3588-yolo26` aliases select the nano variant. These
images use the end-to-end export, which handles detection selection in the
model. The catalog lists the precision-suffixed ID, such as
`yolo26n-rk3588-int8`. Existing IDs without a precision suffix still select
the same INT8 image for builds and named prediction requests.

</details>

## API

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Check model and runtime status |
| `GET` | `/api/models` | Identify the model loaded in this container |
| `GET` | `/api/metadata` | Discover the model's labels, input size, and prediction format |
| `POST` | `/api/predict` | Predict an image, a video frame, or the latest live frame |
| `GET`, `POST` | `/api/config` | Read or update default confidence and NMS thresholds |
| `GET` | `/api/video_feed` | Stream the configured source as annotated MJPEG |
| `GET` | `/docs`, `/openapi.json` | Browse or export the API schema |

Send an image as multipart `file` or a clip as `video`. For a clip, set
`timestamp` in seconds to select one frame. It defaults to `0`.
A POST with no upload predicts the latest frame from `RK_SOURCE`.

```sh
curl -fsS "$API/api/predict" -F "video=@clip.mp4" -F "timestamp=1.5"
```

Optional multipart fields `conf` and `iou` override thresholds for one
request. Their initial defaults are `0.25` and `0.45`. To update service
defaults, POST JSON with `obj_thresh` and `nms_thresh` to `/api/config`.
NMS runs in C++ when enabled for the export. The compatibility route
`/api/models/{model_id}/predict` accepts the loaded ID, family, or a
configured compatibility alias.

### Read model metadata

```sh
curl -fsS "$API/api/metadata"
```

The JSON response includes `schema_version` (currently `1`), `model` (including
its task), `model_input` (the network width and height), `class_count`, `labels`,
and `output`. The index into `labels` is the zero-based `class_id`. The labels
reflect `RK_CLASSES` when set. If the label list is empty, use the class ID
directly. Depth has zero classes.

Read `prediction[metadata["output"]["field"]]` from the prediction response to
get the task's main result. When `output.item_field` is present, read that key
from each item in the result array. `output.point_fields` gives the order of
values in each keypoint or polygon vertex. Coordinates use source-image pixels.
Use the prediction's `image.width` and `image.height` for the frame size.

For raster results, expand each `[value, count]` pair in the flat `runs` array,
then reshape the values into `height` rows of `width` samples. The raster's
`box` locates it in the source image. Mask values are `0` or `1`, semantic
values are class IDs, and depth samples use `offset + value * scale`. Skip the
sentinel given by `output.raster.invalid_value` in the metadata before applying
that formula.

<details>
<summary>Latency and configuration</summary>

The response body reports stage timings in milliseconds, including upload
storage, decoding, context wait, DMA upload, RGA preprocessing,
`rknn_run_ms`, `output_get_ms`, and postprocessing. `nms_ms`, when present,
is part of `postprocess_ms`. The `Server-Timing` header reports request
parsing, receive wait, response encoding, and total server time before
response headers. Several timings overlap. Measure the full request on
the client to include transport and response delivery.

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `RK_NMS` | Model setting | Enable or disable server NMS with `on` or `off` |
| `RK_SOURCE` | Unset | RTSP URL, mounted video file, or H.264 V4L2 device |
| `RK_WORKERS` | `0` | Automatic live worker count, or `1` for a single context |
| `RK_MAX_UPLOAD_MB` | `128` | Maximum upload size in MB |
| `RK_CLASSES` | Packaged labels | Override labels with one class per line |
| `RK_PACKAGE` | `/opt/model/package.json` | Model package manifest path |

Use `docker logs cv-api` to investigate startup failures. Check that the
image tag matches the board and its kernel drivers are available.
HTTP 503 on a live request means the source is unavailable or has yet to
provide a usable frame.

</details>

## Video

For continuous prediction, add `-e RK_SOURCE=rtsp://192.168.1.10/live` to
the Docker run command. For a local video, pass
`-v "$PWD/media:/media:ro" -e RK_SOURCE=/media/input.mp4`.
An H.264 V4L2 camera can use `-e RK_SOURCE=/dev/video0`.

Continuous H.264/H.265 sources use MPP hardware decoding. Once a frame is
ready, call `curl -fsS -X POST "$API/api/predict"` for the latest result or
open `http://<board-ip>:8000/api/video_feed` for the MJPEG preview. The
preview draws detection boxes. Clients can render additional task results
from the API. Local files follow media timestamps and retain the last
result at EOF.

## Build and publish

### Build locally

Build on ARM64 using a model ID from the catalog. Inference requires
the matching Rockchip board.

```sh
python3 tools/models.py list

docker build --platform linux/arm64 --target model \
  --build-arg MODEL_ID=yolo26n-rk3588-int8 \
  -t yolo26n:rk3588-int8 .
```

Set `IMAGE=yolo26n:rk3588-int8` in the quick-start command to
run the local build. To add a model, follow the manifest structure and
validation steps in [AGENTS.md](AGENTS.md).

### GitHub Actions

The [Model images workflow](.github/workflows/images.yml) validates the
catalog, builds and caches the shared runtime, then builds model images
on native ARM64 runners. It checks imports and package integrity before
publishing to GHCR. Use the matching board to verify NPU inference.

| Trigger | Result |
| --- | --- |
| Pull request | Build and check model images |
| Push to `main` | Build and publish every model tag |
| Manual run | Publish one catalog ID, all models for a selected chip, or the full catalog |
| Application release | Publish model tags and versioned tags, and attach offline Docker archives |

For an offline install, download a matching archive from a published release
and run `docker load -i rk3588-yolo26n-int8.tar.gz` on the board.

<details>
<summary>Publishing from a fresh GitHub repository</summary>

1. If you reuse an existing GHCR package, grant the new repository **Write**
   access under the package's **Manage Actions access** settings. The workflow
   uses `GITHUB_TOKEN`. After the first publish to each model package, set its
   visibility to **Public** for anonymous pulls.
   [GHCR package permissions](https://docs.github.com/en/packages/learn-github-packages/configuring-a-packages-access-control-and-visibility)
2. In **Actions → Model images → Run workflow**, enter `yolo26n-rk3588-int8`
   to publish one image. Run it on the matching board and check `/health`,
   `/api/models`, and a real-image prediction before publishing the full matrix.

</details>

## Credits

The C++ inference engine draws from [rockchip-yolo-cpp](https://github.com/Hanzo-Huang/rockchip-yolo-cpp).
The HTTP interface follows [Seeed's Rockchip CV API](https://github.com/Seeed-Projects/reComputer-RK-CV/tree/main/src/rk3588_yolo11).
Model manifests pin weights and metadata from the
[HanzoHuang model repositories](https://huggingface.co/HanzoHuang/models).
The model cards identify upstream exports from the
[RKNN Model Zoo](https://github.com/airockchip/rknn_model_zoo) and the
additional variants built using its export layouts.
