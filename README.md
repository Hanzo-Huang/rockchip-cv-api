# YOLO26 RKNN3 model assets

These files contain the INT8/W8A8 YOLO26n and YOLO26s COCO object detectors
compiled for RK3572 with RKNN3 Toolkit 1.1.0. Each model requires its
`model.rknn` graph and the companion `model.weight` file. The metadata records
the upstream checkpoint, exporter, calibration data, and class order.

The [Rockchip CV API](https://github.com/Hanzo-Huang/rockchip-cv-api) catalog
pins the exact commit, together with checksum validation for all three files.
The upstream [Ultralytics YOLO26 implementation](https://github.com/ultralytics/ultralytics)
and the [Rockchip YOLO26 detector exporter](https://github.com/airockchip/rknn3-model-zoo/tree/174e44c77230735b1458946debb62b3982c1ee58/examples/yolo26)
provide the source and model provenance.
