# Completed bonus evidence

These are measured achievements, not a promised grade. The specification caps
the bonus at up to 5% in total; the instructor decides eligibility.

| Achievement | Executed evidence | Scope |
|---|---|---|
| Automated tests and CI | 176 newly passing integrated tests; archived successful 176-test GitHub CI run | Archived CI receipt names its exact earlier commit; it is not a new remote release check. |
| Lossless final-mask compression | 32 images, 128 serialized files, decoded arrays verified | RLE 352.238806:1; Huffman 1212.442304:1; ratios include headers. |
| Speed optimization | 16 identical images, nine trials/method/image, exact output equality | Median full-D gain 1.165819x. Standalone median operation 42.076270x; final D omits that median stage. |
| Second dataset | Same fixed 128 ELPV images, 64 positive and 64 negative | Image-level ROC-AUC: C 0.58557129, D 0.61791992. Pixel IoU is unavailable. |
| Public deployed demo | Local application and tests are present | Public deployment remains unverified and is not counted as completed. |

The bonus ZIP contains matching source, configs, tests, example assets, measured
CSV/JSON evidence, all serialized compressed masks, the report and verification
records. It is independent of the older bonus archive. Install requirements and
run `python VERIFY_BONUS.py` to inspect saved files without rerunning experiments.
Full study reproduction requires separately downloaded licensed input datasets.
