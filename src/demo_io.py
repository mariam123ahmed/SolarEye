"""Shared upload and output helpers for SolarEye. Owner: Mariam, AI-assisted."""
import csv,io,json,tempfile,zipfile
from pathlib import Path
import cv2,numpy as np
from src.data import load_image,load_mask
from src.packed_masks import pack_mask,unpack_mask

def experimental_decision(stats):
    """Describe predicted regions using an explicit nonphysical area rule."""
    area=float(stats["area_pct"])
    if int(stats["total_area_px"])==0:
        return "No region detected; faint defects may still be present."
    if area<1.:
        return "Localized predicted regions: review the overlay."
    return "Extended predicted regions: prioritize visual review."

def compression_preview(mask):
    """Return real serialized bytes and exact reconstruction checks for the UI."""
    records=[];blobs={}
    for codec in ("rle","huffman"):
        blob=pack_mask(mask,codec);decoded=unpack_mask(blob)
        exact=bool(np.array_equal(mask,decoded))
        if not exact:raise ValueError("Lossless codec reconstruction failed.")
        records.append({"Codec":codec,"Encoded bytes incl. metadata":len(blob),
            "Raw uint8 bytes":mask.nbytes,"Compression ratio":mask.nbytes/len(blob),
            "Exact reconstruction":exact})
        blobs[codec]=blob
    return records,blobs

def decode_upload(payload,mask=False):
    """Use canonical disk loaders for byte uploads."""
    with tempfile.TemporaryDirectory(prefix="solareye_") as temp:
        path=Path(temp)/"upload.png";path.write_bytes(payload)
        return load_mask(path) if mask else load_image(path)

def overlay(gray,mask,components):
    """Return RGB display with red mask and gold bounding boxes."""
    rgb=cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB);out=rgb.copy()
    out[mask>0]=np.rint(.35*rgb[mask>0]+.65*np.array([238,81,70])).astype(np.uint8)
    for c in components:
        x,y,w,h=c["bbox_xywh"]
        cv2.rectangle(out,(x,y),(x+w-1,y+h-1),(255,192,65),1)
    return out

def component_image(mask):
    """Color eight-connected components deterministically."""
    _,labels=cv2.connectedComponents(mask.astype(np.uint8),8)
    colors=np.random.default_rng(42).integers(50,255,(int(labels.max())+1,3),dtype=np.uint8)
    colors[0]=0
    return colors[labels]

def png_bytes(array,rgb=False):
    """Serialize grayscale or RGB images to exact PNG bytes."""
    a=cv2.cvtColor(array,cv2.COLOR_RGB2BGR) if rgb else array
    ok,encoded=cv2.imencode(".png",a)
    if not ok:raise ValueError("PNG encoding failed.")
    return encoded.tobytes()

def output_archive(image,result,metrics=None):
    """Create mask, stages, RGB overlay and measurement files in one real ZIP."""
    summary={k:result[k] for k in ["metadata","runtime_s","stage_timings_s","stats"]}
    summary["reference_metrics"]=metrics
    summary["limitations"]=("EL image morphology only. "
                            "Components are not physical defect counts.")
    handle=io.BytesIO()
    with zipfile.ZipFile(handle,"w",zipfile.ZIP_DEFLATED) as z:
        for name,stage in result["stages"].items():
            z.writestr(f"stages/{name}.png",png_bytes(stage.astype(np.uint8)))
        z.writestr("final_mask.png",png_bytes(result["mask"]*255))
        colored=overlay(image,result["mask"],result["stats"]["components"])
        z.writestr("overlay.png",png_bytes(colored,True))
        z.writestr("components.png",png_bytes(component_image(result["mask"]),True))
        z.writestr("measurements.json",json.dumps(summary,indent=2))
        text=io.StringIO();writer=csv.writer(text)
        fields=["id","area_px","x","y","width","height","centroid_x","centroid_y"]
        writer.writerow(fields)
        for c in result["stats"]["components"]:
            writer.writerow([c["id"],c["area_px"],*c["bbox_xywh"],*c["centroid_xy"]])
        z.writestr("components.csv",text.getvalue())
    return handle.getvalue()

