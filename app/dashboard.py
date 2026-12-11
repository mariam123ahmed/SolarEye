"""Working stage explorer with real EL examples and downloadable measurements."""
import json,sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from src.config import load_config
from src.data import load_image,load_mask
from src.pipeline import run_single_image
from src.metrics import segmentation_metrics
from src.demo_io import decode_upload,overlay,component_image,output_archive,png_bytes
from src.demo_io import experimental_decision,compression_preview
from src.frequency import compute_fft_spectrum
PIPELINES={"E13 · MSPS review":"pipeline_e13",
           "F · test-informed":"pipeline_f",
           "F Fast · test-informed":"pipeline_f_fast",
           "Ranking only (E)":"pipeline_e",
           "SolarEye V2 (D)":"pipeline_d","Original SolarEye (C)":"pipeline_c",
           "Pipeline B":"pipeline_b","Pipeline A":"pipeline_a",
           "Otsu + opening baseline":"baseline_1","Fixed 127 baseline":"baseline_0"}

LIMITATIONS="""
E13 is the default for MSPS review. E ranks components. F adds seam suppression.
On 276 reused validation images E13 reaches 38.61% IoU and F reaches 44.57%.
F has 44 zero-overlap cases versus 40 for E13. Its seam rule was motivated by test
failures, so the official split is a diagnostic only. F Fast uses exact-mode real FFT.

**Measured performance (MSPS official test split, 503 images, mean per-image IoU):**
Pipeline F 47.3%, D 29.6%, C 23.8%, Otsu baseline 0.2%.

**Where Pipeline F fails (84 test images with IoU < 0.1):**
- *Ranking dropped the defect* (35): periodic dark dots where grid lines cross, or a
  seam fragment, scored higher than a faint real defect.
- *Below threshold* (31): the defect is too faint for the Sauvola threshold.
- *Empty prediction* (9) and *outside the cell ROI* (7): edge and corner defects.

**Severity labels** are an experimental area rule, not an electrical measurement:
no region, under 1% of the cell ROI, or at least 1% of the cell ROI.

**Noise:** on the 276 validation images F drops from 44.6% (clean) to 24.7% with
Gaussian noise sigma 10 and to 28.6% with 8% salt-and-pepper noise.
**Scale:** parameters are in pixels; at 0.5x resolution IoU falls to about 15%.

**Not supported:** ordinary photographs (EL only), whole modules, colour images
with non-EL content.
"""


def histogram(gray):
    """Return a 256-bin gray-level histogram as a list of counts."""
    import numpy as np
    return np.bincount(np.asarray(gray,dtype="uint8").ravel(),minlength=256).tolist()


def main():
    """Inspect a real image, compare frozen pipelines, and export reproducible outputs."""
    import streamlit as st
    st.set_page_config(page_title="SolarEye EL inspection",page_icon="☀",layout="wide")
    st.markdown("""<style>
    .stApp {background:#f5f7fb;color:#182d40}
    [data-testid='stMetric'] {background:white;padding:16px;border-radius:12px}
    [data-testid='stSidebar'] {background:#eaf0f5}
    h1,h2,h3 {color:#153c4c}
    </style>""",unsafe_allow_html=True)
    st.title("SolarEye")
    st.caption("Classical image processing for solar-cell electroluminescence inspection")
    st.caption("F and F Fast use a test-informed seam rule. "
               "The 503-image result is diagnostic only.")
    with st.sidebar:
        st.header("Inspect an image")
        selected=st.selectbox("Pipeline",list(PIPELINES))
        upload=st.file_uploader("Upload an EL image",type=["png","jpg","jpeg","tif","bmp"])
        samples=sorted((ROOT/"app/examples").glob("*_image.png"))
        sample=st.selectbox("Or choose a real EL example",
            ["Select an example"]+[p.stem.replace("_image","") for p in samples])
        reference=st.file_uploader("Optional aligned reference mask",type=["png","tif","bmp"])
        compare=st.checkbox("Compare with Pipelines C and D",value=True)
        process=st.button("Process image",type="primary")
        st.caption("Academic EL prototype. Morphology does not measure power loss or safety.")
    if not process and "inspection" not in st.session_state:
        st.info("Upload an EL image or select an example, then choose Process image.")
        return
    if process:
        try:
            gt=None
            if upload:
                image=decode_upload(upload.getvalue());name=upload.name
            elif sample!="Select an example":
                image=load_image(ROOT/f"app/examples/{sample}_image.png");name=sample
                gt=load_mask(ROOT/f"app/examples/{sample}_mask.png")
            else:st.warning("Choose an image first.");return
            if image.size>16_000_000:st.error("Use fewer than 16 million pixels.");return
            if reference:
                gt=decode_upload(reference.getvalue(),True)
                if gt.shape!=image.shape:
                    st.error("The mask and image dimensions must match exactly.");return
            with st.spinner("Processing image..."):
                path=ROOT/f"configs/{PIPELINES[selected]}.yaml"
                result=run_single_image(image,load_config(path))
                old=None
                if compare:
                    old={k:run_single_image(image,load_config(ROOT/f"configs/{k}.yaml"))
                         for k in ("pipeline_c","pipeline_d")}
            metrics=segmentation_metrics(result["mask"],gt) if gt is not None else None
            st.session_state["inspection"]=(name,image,gt,result,old,metrics,selected)
        except (ValueError,FileNotFoundError,OSError) as exc:
            st.error(f"Could not process file: {exc}");return
    name,image,gt,result,old,metrics,selected=st.session_state["inspection"]
    st.subheader(f"{name} - {selected}")
    stats=result["stats"];cols=st.columns(4)
    cols[0].metric("Processing time",f'{result["runtime_s"]*1000:.1f} ms')
    cols[1].metric("Predicted regions",stats["defect_count"])
    cols[2].metric("Predicted area",f'{stats["total_area_px"]:,} px')
    cols[3].metric("Area within cell ROI",f'{stats["area_pct"]:.3f}%')
    if metrics:
        st.caption(f'IoU {metrics["iou"]:.3f}, Dice {metrics["dice"]:.3f}, '
            f'precision {metrics["precision"]:.3f}, recall {metrics["recall"]:.3f}')
    st.info(experimental_decision(stats))
    st.caption("Experimental rule: zero, below 1%, or at least 1% predicted ROI area. "
               "This rule estimates neither electrical quality nor power loss.")
    tabs=st.tabs(["Result","Processing stages","Regions","Comparison","Download",
                  "Frequency & compression","Limitations"])
    with tabs[0]:
        c1,c2=st.columns(2)
        c1.image(image,caption="Original EL image",width="stretch")
        c2.image(overlay(image,result["mask"],stats["components"]),
                 caption="Defect overlay and bounding boxes",width="stretch")
        if gt is not None:
            c1.image(gt*255,caption="Ground truth",width="stretch")
            c2.image(result["mask"]*255,caption="Final predicted mask",width="stretch")
    with tabs[1]:
        stages=list(result["stages"].items())
        for i in range(0,len(stages),3):
            for column,(key,stage) in zip(st.columns(3),stages[i:i+3]):
                column.image(stage,caption=key.replace("_"," "),width="stretch")
        st.dataframe(pd.DataFrame(result["stage_timings_s"].items(),
            columns=["Stage","Seconds"]),hide_index=True)
        enhanced=result["stages"].get("04_enhanced",image)
        st.bar_chart(pd.DataFrame({"original":histogram(image),
                                   "enhanced":histogram(enhanced)}))
        st.caption("Gray-level histograms (256 bins) before and after enhancement.")
    with tabs[2]:
        st.image(component_image(result["mask"]),caption="Connected components",width=600)
        st.dataframe(pd.DataFrame(stats["components"]),hide_index=True)
        st.caption("Predicted regions are connected components, not validated instances.")
    with tabs[3]:
        if old is None:st.info("Enable comparison and process the image again.")
        else:
            runs={"Pipeline C":old["pipeline_c"],"Pipeline D":old["pipeline_d"],
                  selected:result}
            rows=[]
            for column,(label,run) in zip(st.columns(3),runs.items()):
                column.image(overlay(image,run["mask"],run["stats"]["components"]),
                             caption=label,width="stretch")
                rows.append({"Pipeline":label,"Seconds":run["runtime_s"],
                    "Regions":run["stats"]["defect_count"],
                    "IoU":segmentation_metrics(run["mask"],gt)["iou"]
                    if gt is not None else None})
            st.dataframe(rows,hide_index=True)
            st.caption("Previously inspected images provide exploratory comparison evidence.")
    with tabs[4]:
        st.download_button("Download all outputs",output_archive(image,result,metrics),
                           "SolarEye_Inspection.zip",mime="application/zip")
        st.download_button("Download binary mask",png_bytes(result["mask"]*255),
                           "SolarEye_Mask.png",mime="image/png")
        st.download_button("Download measurements",json.dumps(stats,indent=2),
                           "SolarEye_Measurements.json",mime="application/json")
    with tabs[5]:
        c1,c2=st.columns(2)
        _,spectrum=compute_fft_spectrum(image)
        maximum=float(spectrum.max())
        c1.image(spectrum/maximum if maximum>0 else spectrum,
                 caption="Centered log Fourier magnitude",width="stretch")
        frequency=result["stages"].get("03_frequency",image)
        _,after=compute_fft_spectrum(frequency)
        maximum=float(after.max())
        c2.image(after/maximum if maximum>0 else after,
                 caption="Frequency-stage spectrum",width="stretch")
        records,blobs=compression_preview(result["mask"])
        st.dataframe(records,hide_index=True)
        st.caption("Actual bytes include headers and decoding tables. "
                   "Sparse masks compress well; ratios vary by image.")
        for codec,blob in blobs.items():
            st.download_button(f"Download {codec.upper()} mask",blob,
                f"SolarEye_Mask.{codec}",mime="application/octet-stream")
    with tabs[6]:
        st.markdown(LIMITATIONS)
    st.caption("Faint cracks, grid lines, image scale and illumination can cause errors.")
if __name__=="__main__":main()

