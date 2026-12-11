# Shared interface

`src.data.load_image` returns 2-D native-resolution uint8 [0,255]. `load_mask`
returns uint8 {0,1}. Dark annotated defects are foreground. RGB display conversions
are explicit. No inference stage reads ground truth. Configurations select the pipeline.

`run_single_image(image, config)` returns mask, stages, stats, runtime_s,
stage_timings_s and metadata. D also returns response and cell_roi. Stages contain
uint8 display arrays; the response is float32 critical-k evidence computed from float64 local statistics, not a probability.
Stats include eight-connected regions, pixel areas, centroids and bounding boxes.
No physical count error is claimed without instance annotations.

Reflect padding in NumPy matches OpenCV BORDER_REFLECT_101. Adaptive OpenCV
thresholding instead uses its documented replicate boundary. Morphological erosion
uses neutral outside 1, dilation neutral outside 0; ROI erosion uses outside 0.
FFT filtering has periodic boundaries. Library comparisons use identical kernels,
including an identical supplied ellipse when OpenCV's rasterization differs from a disk.

Mariam owns integration interfaces. Other members change their assigned modules and
tests, not parallel versions of shared metrics, loaders or classical_v2.py.
