# Milestone 3 verified snapshot

This package contains working implementations and executed evidence for checkpoint 3,
"Stages working" (official specification, page 8). The official PDF calls the checkpoints
suggested internal milestones, with no separate graded submission.

## Completed and executed
- Two required raw-image baselines and complete A/B/C pipelines; all five archived test
  mean IoUs independently reproduced on all 503 original test images. This is reproduction
  of an already inspected test set, not a new unbiased test.
- 5,928 controlled per-image stage-study records. Counts: {"restoration": 3456, "frequency": 432, "enhancement": 264, "segmentation": 264, "morphology": 864, "resolution_quantization": 216, "kernel_size": 432}.
- 432 frozen-snapshot robustness observations: 24 tuning images, Gaussian and salt/pepper,
  three levels per noise model and seeds 7, 42, 2026.
- 192 controlled ablation observations on 24 tuning images.
- 32 predicted masks compressed in four byte representations, five encode/decode trials each.
  All 640 reconstructions use np.array_equal and match exactly.
- 144 automated pytest tests passed, including the original 56 and 30 new classical
  extension tests, with additional metric, refined-pipeline, and codec tests.
- 26 independent hand-value calculations plus existing NumPy/library parity tests.
- Working C-derived D candidate: full tuning mean IoU
  0.292730 on 633 eligible
  tuning images. This is a method-selection result, not test/generalization accuracy.
- Four real tuning examples and executed stage outputs for all six pipelines.

## Unfinished optimization and external gates
The directional-only family was rejected (full tuning mean IoU 0.155126).
The ROI/restoration interaction screen completed on 96 tuning images; its full 633-image
confirmation did not finish in this snapshot. It is not the selected configuration.
The separate 276-image grouped development-validation subset remains unopened for
method selection and has not yet been evaluated for the final improved pipeline.
ELPV source verification/download completed, but new transfer evaluation is not included.
The public deployment and a real GitHub Actions run have not been verified.
The 4-person team still needs the instructor exception to the specification's 5-6-person rule.
No team review, merge, personal contribution, final v1.0 tag or academic grade is asserted.

## Data integrity
All 1,507 archived pairs are aligned 590x640 images. Original manifests remain unchanged:
1,004 development, 503 legacy test. No exact file or decoded-image duplicates were found.
73 capture-related groups cross the original split; these are potential related-image leakage,
not proof of identical images. 95 related development images were excluded from new
experiments. Eligible development data: 633 tuning, 276 grouped validation.
All new method selection and studies in this package use development tuning only.

## AI assistance
AI assisted implementation, debugging, execution, tests, explanations and packaging.
Assigned responsibility is not proof of personal authorship. Each member must review,
understand, test, adapt and genuinely contribute from their own GitHub account.
Historical contribution sources and live repository records are retained in evidence.
