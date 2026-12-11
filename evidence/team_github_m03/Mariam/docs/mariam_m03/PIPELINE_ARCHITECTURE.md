# Pipeline block diagrams and stage contracts

All inputs are 2D uint8 grayscale in [0,255]; all final masks are uint8 {0,1},
where 1 means defect. Spectra are complex128 and response maps are floating point.

## Required baselines
Baseline 0: raw grayscale, fixed dark threshold 127, binary mask and measurement.
Baseline 1: raw grayscale, NumPy Otsu, exactly one 3x3 opening, binary measurement.
Neither baseline uses ROI restriction, contrast enhancement or restoration.

## Pipeline A
```mermaid
flowchart TD
 A["Raw: uint8 0-255"] --> B["Spatial enhancement: uint8 0-255"]
 B --> C["Global or Otsu threshold: uint8 0-1"]
 C --> D["Component measurements: count, area, boxes"]
```

## Pipeline B
```mermaid
flowchart TD
 A["Raw: uint8 0-255"] --> B["Spatial restoration: uint8 0-255"]
 B --> C["DFT filtering: complex128 internally, uint8 output"]
 C --> D["Adaptive segmentation: uint8 0-1"]
 D --> E["Connected components and measurements"]
```

## Pipeline C and the current C-derived D
```mermaid
flowchart TD
 A["Raw: uint8 0-255"] --> B["Restoration and frequency filtering: uint8 0-255"]
 B --> C["Illumination correction and CLAHE: uint8 0-255"]
 B --> R["Cell ROI: uint8 0-1"]
 C --> S["Sauvola segmentation: float statistics, binary mask"]
 R --> S
 S --> M["Opening, closing, hole filling, area filtering: uint8 0-1"]
 M --> Q["Final mask, area, component boxes, CPU timings"]
```

C retains its original configuration. The verified D snapshot uses convex cell outlines
instead of the original threshold-derived ROI. Exact parameters are in pipeline_d.yaml.
The directional residual and geodesic-growth candidates remain in source and tests as
documented experimental alternatives; they are not falsely presented as the selected winner.
