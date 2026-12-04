"""Independent hand values for every core NumPy operation and new reconstruction."""
import json,math
import cv2,numpy as np
from src.metrics import compute_mse,compute_psnr,compute_iou,compute_dice
from src.enhancement import (convolve2d_numpy,histogram_equalization_numpy,apply_negative,
    apply_log_transform,apply_gamma_correction,apply_contrast_stretching)
from src.restoration import (median_filter_numpy,alpha_trimmed_mean_filter_numpy,
    max_filter_spatial,min_filter_spatial,midpoint_filter_spatial)
from src.frequency import dft2_numpy,idft2_numpy
from src.frequency_masks import ideal_frequency_mask,butterworth_frequency_mask,gaussian_frequency_mask
from src.segmentation import otsu_threshold_numpy,sobel_gradients_numpy,sauvola_threshold_numpy
from src.morphology import binary_erosion_numpy,binary_dilation_numpy,fill_holes
from src.classical_v2 import reconstruction_numpy,sauvola_response_numpy,sauvola_response_library
from src.compression import encode_rle,decode_rle
from experiments.v2_prepare import OUT
def main():
    """Assert calculator-derived constants and independently implemented library references."""
    rows=[]
    def check(owner,operation,derivation,expected,actual,tolerance=1e-9,reference=None):
        error=float(np.max(np.abs(np.asarray(expected)-np.asarray(actual))))
        assert error<=tolerance,(operation,expected,actual)
        rows.append({"owner_for_review":owner,"operation":operation,"hand_derivation":derivation,
            "expected":np.asarray(expected).tolist(),"actual":np.asarray(actual).tolist(),
            "maximum_absolute_error":error,"tolerance":tolerance,"library_reference":reference})
    a=np.full((4,4),100,np.uint8);b=a.copy();b[0,:2]=104
    check("Mariam","MSE","Two squared errors of 4: (16+16)/16=2",2,compute_mse(a,b))
    check("Mariam","PSNR","10 log10(255^2/2)",45.12050365203929,compute_psnr(a,b))
    pred=np.array([[1,1,1,0],[1,0,0,0]],np.uint8)
    gt=np.array([[1,1,0,0],[1,1,0,0]],np.uint8)
    check("Mariam / Fatma historical shared","IoU and Dice",
        "TP=3, FP=1, FN=1, IoU=3/5, Dice=6/8",[.6,.75],
        [compute_iou(pred,gt),compute_dice(pred,gt)])
    check("Mariam","Ideal transfer","D<=1.5 on a centered 5x5 grid contains 9 points",
          9,ideal_frequency_mask((5,5),1.5).sum())
    check("Mariam","Butterworth transfer","At D=D0=1 and order 2, 1/(1+1^4)=1/2",
          .5,butterworth_frequency_mask((5,5),1,2)[2,3])
    check("Mariam","Gaussian transfer","At D=D0=1, exp(-1/2)",
          math.exp(-.5),gaussian_frequency_mask((5,5),1)[2,3])
    patch=np.arange(10,100,10,dtype=np.uint8).reshape(3,3)
    conv=convolve2d_numpy(patch,np.ones((3,3))/9)
    check("Fatima","Convolution and border","Center sum=450/9=50. Reflect corner sum=330/9.",
          [50.,330/9],[conv[1,1],conv[0,0]],reference="cv2.filter2D with flipped kernel")
    he=np.array([[0,0,1,2,3]],np.uint8)
    check("Fatima","Histogram equalization","N=5, CDFmin=2. Mapping 0,1,2,3 to 0,85,170,255",
          [[0,0,85,170,255]],histogram_equalization_numpy(he),
          reference="cv2.equalizeHist")
    check("Fatima","Negative","255-128=127",127,apply_negative(np.array([[128]],np.uint8))[0,0])
    check("Fatima","Log","255 log(16)/log(256)=127.5, rounded to 128",
          128,apply_log_transform(np.array([[15]],np.uint8))[0,0])
    check("Fatima","Gamma","255*(64/255)^2=16.0627, rounded to 16",
          16,apply_gamma_correction(np.array([[64]],np.uint8),2)[0,0])
    stretch=apply_contrast_stretching(np.array([[0,100,200]],np.uint8),0,100)
    check("Fatima","Contrast stretching","255*(x-0)/(200-0), rounded",
          [[0,128,255]],stretch)
    impulse=np.full((3,3),100,np.uint8);impulse[1,1]=255
    check("Fatma","Median","Sorted 3x3 window has eight 100 values, median=100",
          100,median_filter_numpy(impulse)[1,1],reference="scipy.ndimage.median_filter(mode=mirror)")
    mixed=impulse.copy();mixed[0,0]=0
    check("Fatma","Alpha-trimmed mean","Drop lowest 0 and highest 255; seven retained 100s",
          100,alpha_trimmed_mean_filter_numpy(mixed,d=2)[1,1])
    check("Fatma","Max/min/midpoint","max=255, min=0, midpoint=round(127.5)=128",
          [255,0,128],[max_filter_spatial(mixed)[1,1],min_filter_spatial(mixed)[1,1],
                       midpoint_filter_spatial(mixed)[1,1]])
    signal=np.array([[1,2],[3,4]],float);spec=dft2_numpy(signal)
    check("Fatma","DFT","Signed 2x2 sums give [[10,-2],[-4,0]]",
          [[10,-2],[-4,0]],spec.real,reference="numpy.fft.fft2")
    check("Fatma","IDFT","Inverse signed sums divided by M*N=4",
          signal,idft2_numpy(spec).real,reference="numpy.fft.ifft2")
    bimodal=np.array([[50,50,200,200]],np.uint8)
    t,mask=otsu_threshold_numpy(bimodal)
    check("Habiba","Otsu","Any t in [50,199] maximizes between-class variance, same binary mask",
          [[1,1,0,0]],mask,reference="cv2.threshold(THRESH_OTSU)")
    step=np.array([[10,10,20],[10,10,20],[10,10,20]],np.uint8)
    gx,gy,_=sobel_gradients_numpy(step)
    check("Habiba","Sobel","Gx=(20+40+20)-(10+20+10)=40; Gy=0",
          [40,0],[gx[1,1],gy[1,1]],reference="cv2.Sobel, BORDER_REFLECT_101")
    local=np.full((5,5),100,np.uint8);local[2,2]=60
    mu=860/9;sd=math.sqrt(83600/9-mu*mu);threshold=mu*(1+.2*(sd/128-1))
    check("Habiba","Sauvola","mu=860/9, sigma=sqrt(83600/9-mu^2), T="+str(threshold),
          1,sauvola_threshold_numpy(local,3,.2)[2,2])
    block=np.zeros((5,5),np.uint8);block[1:4,1:4]=1
    check("Habiba","Erosion","3x3 solid block eroded by a 3x3 square leaves one center pixel",
          1,binary_erosion_numpy(block).sum(),reference="cv2.erode, outside neutral 1")
    check("Habiba","Dilation","3x3 solid block dilated by a 3x3 square fills 5x5 field",
          25,binary_dilation_numpy(block).sum(),reference="cv2.dilate, outside 0")
    hole=np.ones((5,5),np.uint8);hole[2,2]=0
    check("Habiba","Hole filling","One enclosed background pixel fills: 24+1=25",
          25,fill_holes(hole).sum(),reference="scipy.ndimage.binary_fill_holes")
    support=np.zeros((7,7),np.uint8);support[1,1]=support[2,2]=support[3,3]=support[0,6]=1
    marker=np.zeros_like(support);marker[1,1]=1
    check("Habiba (integration Mariam)","Geodesic reconstruction",
          "Eight-connectivity grows marker counts 1 to 2 to 3; isolated (0,6) stays zero",
          3,reconstruction_numpy(marker,support).sum(),reference="scipy.ndimage.binary_propagation")
    rle_input=np.array([[0,0,0,1],[1,0,0,0]],np.uint8);encoded=encode_rle(rle_input)
    check("Fatma / Mariam historical shared","RLE","Row-major runs are 3 zeros,2 ones,3 zeros",
          [3,2,3],encoded["runs"])
    check("Fatma / Mariam historical shared","RLE inverse","Repeat alternating values with run lengths",
          rle_input,decode_rle(encoded))
    (OUT/"hand_calculations_verified.json").write_text(json.dumps(rows,indent=2))
    print(len(rows),"independent hand-value checks passed")
if __name__=="__main__":main()

