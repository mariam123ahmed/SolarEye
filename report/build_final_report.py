"""Build the final white-paper PDF and editable source from executed CSV evidence."""
from pathlib import Path
import html,json,platform,xml.etree.ElementTree as ET
import numpy as np,pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,
    Image,PageBreak,Flowable,KeepTogether)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/v2'
DATA=json.loads((OUT/'report_data.json').read_text());DEST=ROOT/'report'
DEST.mkdir(exist_ok=True);W=A4[0]-86;NAVY=colors.HexColor('#153c4c')
TEAL=colors.HexColor('#117e86');GOLD=colors.HexColor('#e9ad38')
font=Path('C:/Windows/Fonts/arial.ttf');bold=font.with_name('arialbd.ttf')
if not font.exists():
    import matplotlib
    font=Path(matplotlib.get_data_path())/'fonts/ttf/DejaVuSans.ttf'
    bold=font.with_name('DejaVuSans-Bold.ttf')
pdfmetrics.registerFont(TTFont('SolarArial',str(font)))
pdfmetrics.registerFont(TTFont('SolarArialBold',str(bold)))
ST=getSampleStyleSheet()
ST.add(ParagraphStyle(name='BodySolar',fontName='SolarArial',fontSize=9.5,
    leading=13.4,spaceAfter=8,textColor=colors.HexColor('#233b4d')))
ST.add(ParagraphStyle(name='TitleSolar',fontName='SolarArialBold',fontSize=24,
    leading=28,textColor=NAVY,spaceAfter=13))
ST.add(ParagraphStyle(name='HeadingSolar',fontName='SolarArialBold',fontSize=17,
    leading=21,textColor=NAVY,spaceAfter=12))
ST.add(ParagraphStyle(name='SubSolar',fontName='SolarArialBold',fontSize=11,
    leading=15,textColor=TEAL,spaceBefore=8,spaceAfter=6))
ST.add(ParagraphStyle(name='CaptionSolar',fontName='SolarArial',fontSize=8,
    leading=10.8,spaceAfter=9,textColor=colors.HexColor('#425466')))
ST.add(ParagraphStyle(name='CellSolar',fontName='SolarArial',fontSize=8.3,leading=11))
ST.add(ParagraphStyle(name='SmallSolar',fontName='SolarArial',fontSize=8.1,leading=11,
    spaceAfter=6))
story=[];editable=[];claims=[];fig=0;tab=0;main_pages={}
def fmt(x,n=2):return f'{100*float(x):.{n}f}%'
def p(text,style='BodySolar'):
    story.append(Paragraph(text,ST[style]));editable.append(text+'\n')
def heading(text):p(text,'HeadingSolar')
def sub(text):p(text,'SubSolar')
def table(headers,rows,widths=None,caption=''):
    global tab
    tab+=1
    p(f'Table {tab}. {caption}','CaptionSolar')
    data=[[Paragraph(html.escape(str(v)),ST['CellSolar']) for v in headers]]
    data.extend([[Paragraph(html.escape(str(v)),ST['CellSolar']) for v in r] for r in rows])
    t=Table(data,colWidths=widths or [W/len(headers)]*len(headers),repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e4eef1')),
        ('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),6),
        ('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),5),
        ('BOTTOMPADDING',(0,0),(-1,-1),5),('LINEBELOW',(0,0),(-1,0),.6,TEAL),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f5f8fa')])]))
    story.extend([t,Spacer(1,9)])
    editable.extend([' | '.join(map(str,headers))]+[' | '.join(map(str,r)) for r in rows])
def figure(path,caption,maxheight=240):
    global fig
    from PIL import Image as PILImage
    path=Path(path);assert path.is_file(),path
    a,b=PILImage.open(path).size;scale=min(W/a,maxheight/b)
    story.append(Image(str(path),width=a*scale,height=b*scale,hAlign='CENTER'));fig+=1
    p(f'Figure {fig}. {caption}','CaptionSolar');editable.append(f'![Figure {fig}]({path.relative_to(ROOT).as_posix()})')
class Mark(Flowable):
    def __init__(self,name):super().__init__();self.name=name;self.width=0;self.height=0
    def draw(self):main_pages[self.name]=self.canv.getPageNumber()
class Architecture(Flowable):
    def __init__(self):super().__init__();self.width=W;self.height=255
    def draw(self):
        c=self.canv
        labels=[('Shared grayscale load','uint8 [0,255]'),('Restoration dispatch','uint8 [0,255]'),
          ('Fourier notch + contrast','complex128 FFT then uint8 [0,255]'),
          ('Image-derived ROI + local statistics','uint8 {0,1}; float32 critical-k map'),
          ('Threshold + component refinement','uint8 {0,1}'),('Measurements + output','pixel areas, boxes, centroid and timings')]
        for i,(title,dtype) in enumerate(labels):
            y=224-i*42;c.setFillColor(colors.HexColor('#e4eef1'));c.setStrokeColor(TEAL)
            c.roundRect(58,y,W-116,34,5,stroke=1,fill=1)
            c.setFillColor(NAVY);c.setFont('SolarArialBold',9);c.drawCentredString(W/2,y+21,title)
            c.setFont('SolarArial',8);c.drawCentredString(W/2,y+9,dtype)
            if i<5:
                c.line(W/2,y,W/2,y-8);c.line(W/2,y-8,W/2-3,y-4);c.line(W/2,y-8,W/2+3,y-4)
def page(n,title):
    if story:story.append(PageBreak())
    story.append(Mark(str(n)));editable.append(f'\n# {title}\n');heading(title)
def footer(canvas,doc):
    canvas.setStrokeColor(TEAL);canvas.setLineWidth(.6)
    canvas.line(43,35,A4[0]-43,35);canvas.setFont('SolarArial',7.3);canvas.setFillColor(NAVY)
    canvas.drawString(43,23,'SolarEye  /  CSE281  /  AI-assisted candidate for team review')
    canvas.drawRightString(A4[0]-43,23,str(doc.page))

C=DATA['validation']['pipeline_c'];D=DATA['validation']['pipeline_d'];delta=DATA['paired_change']
tests=ET.parse(ROOT/'evidence/v2/final_integration_tests.xml').getroot()
test_count=sum(int(x.attrib.get('tests',0)) for x in tests.iter('testsuite'))
legacy=json.loads((OUT/'final_d_legacy_diagnostic/execution.json').read_text())
course_count=sum(DATA['studies'][n]['rows'] for n in ['restoration','frequency','enhancement',
    'segmentation','morphology','resolution_quantization','kernel_size'])
claims.extend([{'claim':'paired_C_IoU','value':C['iou']['mean'],'source':DATA['sources']['validation']},
 {'claim':'paired_D_IoU','value':D['iou']['mean'],'source':DATA['sources']['validation']},
 {'claim':'course_rows','value':course_count,'source':'experiments/v2/*_per_image.csv'},
 {'claim':'historical_local_tests','value':test_count,'source':'evidence/v2/final_integration_tests.xml'}])

page(1,'SolarEye: Classical EL Defect Segmentation')
p('Mariam, Fatma, Fatima and Habiba<br/>Alamein International University - CSE281<br/>'
  'Final technical white paper - 10 December 2026','SmallSolar')
sub('Abstract')
p('SolarEye segments dark defects in solar-cell electroluminescence images. On 276 reused MSPS development-validation images, mean foreground IoU rises from 23.7737% for C and 29.9030% for D to 38.6106% for E13. Filtering weak and seam-like regions removes many false positives but sometimes erases real defects. On 215 screened PVEL-S images, E13 trails D by 0.1392 percentage points. We recommend E13 for MSPS review only. Prior inspection and capture overlap rule out a fresh independent test claim.')
sub('1. Problem and error costs')
p('The intended user is an EL inspection reviewer who needs a defect mask, an overlay and '
  'reproducible image measurements. The input is a native-resolution 8-bit grayscale image. '
  'The output is a same-size binary mask plus connected-region areas, boxes and processing time. '
  'A false negative can hide a weak crack; a false positive increases inspection effort and can '
  'confuse a normal grid line with damage. Pixel IoU directly penalizes missed and excess mask '
  'area under severe class imbalance. Image accuracy would be dominated by background pixels.')
p('The work remains within classical DIP. No learned model, pretrained detector or neural '
  'segmenter participates in inference, tuning or scoring. Algorithm choices follow measured '
  'development comparisons. Original baselines and archived results remain unchanged.')
table(['Input','Output','Primary / supporting metrics'],[
 ['590 x 640, grayscale uint8','uint8 mask {0,1}; 1 is defect','Per-image IoU; Dice/F1, precision, recall'],
 ['Native alignment; no mask resizing','8-connected regions and pixel boxes','FPR/FNR, area error; MSE/PSNR for controlled restoration']
 ],[110,155,W-265],'Task contract. Physical defect-count error is unavailable because labels are semantic masks.')

page(2,'2. Dataset integrity and image analysis')
p(f'The supplied MSPS archive has {DATA["dataset"]["images"]:,} aligned pairs with '
  f'{DATA["dataset"]["dev"]:,} original development and {DATA["dataset"]["legacy_test"]} '
  'original test images. The provider describes rounded counts of 1,500/1,000/500 [1]. '
  'The archive checksum matches the supplied source receipt. The project reports measured '
  'counts rather than silently dropping the seven additional files. The CC BY 4.0 attribution '
  'is retained, and raw data is excluded from Git.')
p(f'All audited images are 590 x 640 uint8. Annotated defects occupy an average '
  f'{DATA["dataset"]["mean_defect_area_pct"]:.4f}% of pixels; median defect area is '
  f'{DATA["dataset"]["median_defect_pixels"]:.0f} pixels. Defect mean intensity is below '
  f'background mean in {fmt(DATA["dataset"]["polarity_fraction"])} of pairs. Thus dark foreground '
  'is broadly appropriate, while contrast and image context still matter.')
figure(OUT/'figures/image_analysis.png','Executed input, reference mask, histogram, illumination profile and centered Fourier analysis. '
       'The dominant cell/background range explains weak global thresholding; periodic structure motivates a directional notch.',260)
p('No exact file or decoded-image duplicates were found. Conservative grouping joins capture '
  'stems and near-duplicates using pHash distance <=4 with normalized-thumbnail RMSE <=0.12. '
  'There are 73 related groups across the original development/test division. Excluding 95 '
  'related development images leaves 633 tuning and 276 grouped development-validation images '
  '(seed 20261204). Capture stems are proxies because true panel IDs are unavailable. This '
  'reduces leakage risk without proving independence. The reserved set provides development '
  'validation, never a newly untouched test set.')

page(3,'3. Baselines and complete pipeline architecture')
table(['Pipeline','Frozen design'],[
 ['B0','Raw grayscale <127, with no enhancement or ROI.'],
 ['B1','Raw Otsu followed by one 3 x 3 opening.'],
 ['A','Spatial enhancement followed by global/Otsu segmentation and measurements.'],
 ['B','Noise removal, spatial contrast and local segmentation, then measurements.'],
 ['C','Median 3; directional FFT notch; illumination flattening + CLAHE; original ROI; Sauvola; morphology.'],
 ['D','Tuning-selected C-family extension: no pre-smoothing; convex cell ROI, margin 5; Sauvola k=0.22; vectorized refinement.']
 ],[65,W-65],'Both mandatory baselines and A/B/C retain their original frozen files. D is an explicit extension.')
story.append(Architecture());fig+=1
p(f'Figure {fig}. Shared architecture with intermediate types and ranges. D uses an identity restoration '
  'stage for the clean-input configuration. The Fourier image returns to uint8 before enhancement. '
  'The critical-k map uses float64 local calculations and a float32 stored response.','CaptionSolar')
p('D retains the frequency notch (DC radius 8, half-width 2.5), illumination scale 35, CLAHE '
  'clip 2 with 8 x 8 tiles, local window 25, rectangular opening and closing of size 3, hole '
  'filling and minimum component area 40 pixels. Convex hulls are formed separately for up '
  'to two bright cell components. A 5-pixel erosion limits boundary responses. These choices '
  'are selected from tuning comparisons rather than altered after validation. The final '
  'hysteresis ratio is 1, so the implemented reconstruction reduces to a single threshold '
  'for this selected configuration. The extension must not be described as benefiting '
  'from threshold growth when it is disabled in effect.')

p('E13 keeps D components whose response upper quartile is at least 0.27. It removes seams spanning over 35% of either axis if area divided by maximum span is below 12 pixels. It closes gaps, fills holes and clips to the image-derived ROI.')
page(4,'4. NumPy implementations and mathematical checks')
p('Every work package has at least two NumPy operations, independent small examples and '
  'library comparisons. The 26 executed verification records include expected output, actual '
  'output, error and tolerance. Two additional sampling/quantization checks are in the final '
  'regression suite. These checks establish implementation behavior; they do not establish '
  'segmentation accuracy on unseen captures.')
table(['Review owner','Examples and independent references'],[
 ['Mariam','Shared MSE/PSNR/IoU and transfer masks; small known arrays, scikit-image metrics, closed-form transfer values.'],
 ['Fatma','NumPy median and alpha-trimmed mean; SciPy/OpenCV under matched borders. Matrix DFT/IDFT versus NumPy FFT.'],
 ['Fatima','True convolution versus flipped-kernel cv2.filter2D; NumPy histogram equalization versus equalizeHist; sampling/quantization checks.'],
 ['Habiba','Otsu, Sobel and integral Sauvola versus library masks/statistics; NumPy erosion/dilation versus the same supplied structuring element.']
 ],[83,W-83],'Assigned review ownership follows the documented team roles. AI assistance and student authorship remain distinct.')
sub('Hand-worked examples')
p('For a 3 x 3 patch [10,20,30; 40,50,60; 70,80,90] and a normalized 3 x 3 mean '
  'kernel, the center is 450/9 = 50. Reflect101 padding gives top-left 330/9 = 36.6667. '
  'The output width is (N-F+2P)/S+1 = (3-3+2)/1+1 = 3. Zero padding would change '
  'the border value and would be an invalid library comparison.')
p('For reference/prediction arrays with TP=3, FP=1 and FN=1: IoU=3/5=0.6 and '
  'Dice=6/8=0.75. With two intensity errors of 4 in a 4 x 4 image, MSE=32/16=2 '
  'and PSNR=10 log10(255^2/2)=45.1205 dB. The 2 x 2 DFT of [1,2;3,4] is '
  '[10,-2;-4,0], and the inverse divides the signed sums by four.')
p('Sauvola uses T=m[1+k(s/128-1)] [3]. Rewriting its dark-pixel inequality gives '
  'critical-k=(m-I)/[m(1-s/128)]. The implementation guards the denominator and '
  'compares the resulting response with k. NumPy integral sums and OpenCV box filters '
  'produce matching threshold masks in the regression tests.')
p('Reflect101 applies to spatial smoothing and local statistics. OpenCV adaptive '
  'thresholding uses replication. Binary erosion/dilation use neutral outside values '
  '(one/zero respectively); ROI erosion uses zero. FFT filtering is periodic. The NumPy '
  'disk and OpenCV ellipse rasterizations differ, so comparisons supply the same kernel '
  'rather than assuming their names imply identical shapes.')

page(5,'5. Controlled experiments and method selection')
counts=[(n.replace('_',' ').title(),DATA['studies'][n]['rows']) for n in
 ['restoration','frequency','enhancement','segmentation','morphology','resolution_quantization','kernel_size']]
table(['Completed course study','Per-image records'],counts,[W-110,110],
      f'{course_count:,} preserved course-study records on 24 grouped tuning images. Counts are observations, not independent images.')
p('Gaussian noise uses sigma 5, 15 and 30, while salt-and-pepper density is 0.01, '
  '0.03 and 0.08. Seeds are 7, 42 and 2026. The original image is the reference for '
  'recovering controlled perturbations; it is not guaranteed noise-free physical truth. '
  'Mean, Gaussian, median, min, max, midpoint and alpha-trimmed filters are evaluated '
  'with MSE and PSNR. Kernel sizes are 3, 5 and 7. Frequency comparisons cover ideal, '
  'Butterworth and Gaussian low-pass filters at cutoffs 15, 35 and 70.')
figure(OUT/'figures/restoration_comparison.png','Restoration comparisons on the fixed tuning subset. '
       'The noise model changes which filter is useful; suppressing image noise alone does not guarantee better defect IoU.',175)
p('Enhancement studies compare negative, log, gamma, stretching, histogram equalization, '
  'CLAHE, illumination correction and sharpening under a fixed segmentation setup. '
  'Segmentation compares eleven region or boundary responses. Boundary-only gradient scores '
  'are labeled as such and are not interpreted as equivalent filled-mask segmentation. '
  'Morphology tests rectangle, ellipse and cross elements of sizes 3, 5 and 7.')
p('Method selection first screened directional residual candidates, which were rejected '
  'when their full tuning performance was weaker. C-family OFAT comparisons then tested '
  'ROI, restoration, enhancement, local window, thresholds and morphology. Prespecified '
  'ROI/restoration interactions on 96 tuning images were reused from saved successful '
  'execution. Four candidates were confirmed on all 633 tuning images. The selected '
  'tuning IoU is 30.5253%; its exact configuration bytes were hashed before validation.')

page(6,'6. E13 improves MSPS validation overlap')
m4=ROOT/'experiments/m04/evaluation'
paired=pd.read_csv(m4/'msps_paired_per_image.csv')
p('We screened 18 classical variants on 96 tuning images and compared two finalists on 633 tuning images. E13 scored 38.7288% tuning IoU. We froze the operator before reusing the 276-image development validation partition. Each image has equal weight, including empty predictions.')
rows=[]
for key in ['baseline_0','baseline_1','pipeline_a','pipeline_b','pipeline_c','pipeline_d','E13']:
    a=paired[paired.pipeline=='E13'] if key=='E13' else pd.read_csv(OUT/'development_validation'/(key+'_per_image.csv'))
    rows.append([key.replace('pipeline_','').replace('baseline_','B').upper()]+[fmt(a[k].mean(),4) for k in ['iou','dice','precision','recall']]+[str((a.iou==0).sum())])
table(['Method','Mean IoU','Dice','Precision','Recall','Zero IoU'],rows,[70,93,83,93,84,W-423],'Full-field per-image means on the same 276 MSPS images. E13 improves precision but slightly reduces recall relative to D.')
figure(m4/'paired_performance.png','The direction of the E13 gain reverses on screened PVEL-S. The two populations are evaluated separately.',183)
p('E13 adds 8.7076 percentage points over D (group bootstrap 95% interval 6.55 to 11.03 points across 248 proxy groups). Relative gains are 29.12% over D and 62.41% over C. The mean hides 40 zero-overlap cases, four more than D.')
p('PVEL-S [7] is a provisional transfer check. Screening removed 25 train-related images from 240. On the remaining 215, C, D and E13 reach 2.2017%, 4.5330% and 4.3938% IoU. Fixed pixel scales and cell boundaries transfer poorly. The license is unresolved, so images and masks are excluded.')
claims.extend([dict(claim=x.dataset+' '+x.pipeline+' mean IoU',value=x.mean_iou,source='experiments/m04/evaluation/final_summary.csv') for x in pd.read_csv(m4/'final_summary.csv').itertuples()])

page(7,'7. Ablations, robustness and sampling sensitivity')
p('Final controlled ablations use the same 24 tuning images, unchanged frozen parameters '
  'and six individual stage removals. The reference mean IoU is 28.24%. Removing the '
  'ROI, frequency stage or contrast stage causes a pronounced loss on this subset. '
  'Removing hole filling leaves this subset unchanged. Removing closing improves its '
  'mean slightly; this exploratory observation does not justify changing the frozen '
  'configuration after validation. Results are retained rather than selectively reported.')
figure(OUT/'figures/ablation_comparison.png','Controlled final D ablations. The complete '
       'CSV includes reference and six effective interventions, 168 observations.',180)
figure(OUT/'figures/robustness.png','Final D robustness: 24 images, two noise models, '
       'three levels and three seeds, 432 observations. Error bars describe SD of the three seed means.',180)
p('Gaussian-noise mean IoU decreases from 27.53% at sigma 5 to 16.03% at sigma 15 '
  'and 5.61% at sigma 30. Salt-and-pepper means are 26.63%, 26.07% and 20.07% '
  'at the three densities. These values expose a substantial Gaussian sensitivity. '
  'The clean-input choice to omit smoothing preserves some weak detail but offers '
  'limited protection under heavier noise.')
p('The final sampling study keeps masks at native alignment and reconstructs reduced '
  'images before inference. A declared 80%-of-native mean-IoU retention rule accepts '
  '0.25 spatial scale as the lowest tested passing scale and 16 gray levels as the '
  'lowest tested passing level on this small subset. The 0.125 scale and 8/4-level '
  'settings fail that demonstration rule. Quantization effects are nonmonotonic and '
  'do not establish an industrial bit-depth requirement.')

p('Fixed E13 stress check on 24 tuning images, mean IoU ± sample SD across three seeds. Gaussian sigma 5, 15 and 30 gives 31.05 ± 0.93%, 19.14 ± 0.83% and 7.47 ± 1.29%. Impulse densities 1%, 3% and 8% give 34.41 ± 2.16%, 32.43 ± 3.31% and 23.93 ± 2.07%. These are separate draws from D. No parameter changed.')
page(8,'8. When filtering helps and when it fails')
figure(m4/'msps_case_panel_1.png','Selected MSPS cases. The first two rows illustrate clutter rejection. The third shows why a cleaner mask can miss a defect.',294)
p('On First__20210512015241_1, D includes 4,643 false-positive pixels. E13 leaves one and preserves all 93 true positives. On Second__20210510062200_6, D finds 56 annotated pixels and E13 finds none. The entire target lies inside the ROI, so ROI expansion alone would not fix this miss.')
table(['Error source','Evidence','Next controlled check'],[
 ['Weak response','False negatives rise from 26,934 to 27,220 pixels.','Stratify recall by local contrast.'],
 ['Grid and seams','False positives fall from 452,396 to 86,625 pixels.','Audit long real cracks separately.'],
 ['ROI truncation','104 images lose some annotated area before detection.','Compare boundary recall by distance to edge.']
 ],[102,202,W-304],'Aggregate pixel counts for D and E13 explain the precision gain. They differ from equal-weight image means.')
p('Faint narrow defects can disappear while strong border responses survive. The original C and D failure atlas remains in experiments/v2. All proposed checks need fresh development data. We made no post-evaluation changes to the operator.')

page(9,'9. Bonus evidence and measured computation')
speed=DATA['speed_summary'];comp={r['codec']:r for r in DATA['compression_summary']}
elpv=[r for r in DATA['elpv_transfer_summary'] if r['type']=='all']
table(['Evidence','Measured outcome','Interpretation'],[
 ['Automated tests','191 local tests passed including E13.','Historical Actions run 47445066987 passed. E13 CI pending.'],
 ['ELPV transfer','128 fixed endpoint-labeled images; C AUC 0.5856, D AUC 0.6179.','Image-level area ranking only. No pixel masks or segmentation IoU.'],
 ['Lossless output',f'32 predicted masks; pooled RLE {comp["rle"]["pooled_ratio"]:.2f}x, Huffman {comp["huffman"]["pooled_ratio"]:.2f}x.','Actual headers/tables included; five round-trip trials per codec/image.'],
 ['Speed',f'Median operation {speed["operation_speedup"]:.2f}x; full D backend {speed["full_pipeline_speedup"]:.3f}x.','16 images, nine randomized trials/method; exact output equivalence.'],
 ['Public demo','Working application and real-image AppTest. Public URL unavailable.','Network/account deployment remains an external gate.']
 ],[92,211,W-303],'Bonus completion is evidence-based. No bonus points are guaranteed.')
p('ELPV [2] contains image-level probabilities and cell types. The fixed source-verified '
  'subset uses 32 images per cell-type/endpoint-label stratum. D has an image-level '
  'AUC interval of 0.5100 to 0.7174 under stratified image bootstrap. Module IDs are '
  'unavailable for clustered uncertainty, and earlier ELPV examination exists. These '
  'results are transfer evidence, not independent pixel-level segmentation validation. '
  'The noncommercial share-alike image license is documented separately from code licensing.')
p('Compression compares actual uint8, bit-packed, RLE and Huffman-RLE files. Sparse '
  'or blank masks compress exceptionally well, so a large compression ratio is not an '
  'accuracy result. All 640 repeated codec reconstructions match with np.array_equal. '
  'The median-filter speedup is an isolated operation result: selected D omits median '
  'restoration. The smaller full-D speedup measures equivalent local-statistics and '
  'reconstruction backends, not an algorithmic C-to-D comparison.')
p(f'The complete D run on the original 503-image set takes {legacy["wall_s"]:.2f} seconds '
  'wall time locally, including I/O. Per-image and per-stage timings accompany the CSV. '
  'This satisfies the ten-minute bound in the measured Windows CPU environment. '
  'Actual execution on a free Google Colab host remains unverified; the supplied '
  'CPU notebook and pinned environment enable that final check.')

p('Separately, all 276 E13 validation masks round-trip exactly. Relative to one byte per pixel, pooled RLE reaches 904.38 to 1 and Huffman-RLE 1647.76 to 1 including headers. Sparsity and empty predictions affect both ratios. See e13_codec_bytes.csv.')
page(10,'10. Reproducibility, limitations and accountability')
p('Install the pinned core/app requirements, run the automated suite, then use '
  'python -m src.run_pipeline with the frozen configuration and an input image. '
  'The application supports all seven pipelines, optional aligned ground truth, original '
  'versus selected pipeline comparison, stage images, spectra, connected regions, measurements, actual '
  'codec downloads and processing time. Its experimental review labels use a declared '
  'area rule and carry no electrical-quality interpretation. Public deployment '
  'remains pending; the real-image application test passed.')
table(['Member','Documented review scope','Evidence to understand and review'],[
 ['Mariam','Tech lead and integration','Pipeline/configuration, shared metrics and masks, robustness, CI, compression, UI, reproducibility.'],
 ['Fatma','Data, restoration and frequency','Dataset audit/splits, shared loader, controlled noise, NumPy restoration/DFT, MSE/PSNR and cutoff studies.'],
 ['Fatima','Enhancement and image analysis','Point transforms, histogram/convolution, smoothing/sharpening, kernel, resolution and quantization studies.'],
 ['Habiba','Segmentation, morphology and evaluation','Thresholds/edges, morphology/components, tuning, paired evaluation and forty-case failure evidence.']
 ],[70,140,W-210],'Ownership follows repository work packages and user-confirmed responsibilities. This table does not assert historical authorship of AI-assisted changes.')
p('Repository audit preserves the exact main and member branch trees, PR changes and '
  'file/function reconciliation. Fatma\'s uploaded M3 handoff was documentation only; '
  'Fatima\'s enhancement and Habiba\'s segmentation/morphology work are retained, while '
  'missing integration dependencies are restored. Four disjoint contribution packages '
  'are simulated against inspected main and checked by hashes and the test suite. '
  'Old foundation PR #2 must be reconciled as superseded, not merged after the final candidate.')
p('Remaining scientific limits include capture grouping by proxies, prior test inspection, '
  'selection among many candidates, strong class imbalance, uncertain transfer across '
  'sensors and annotation styles, and severe noise/thin-defect failures. No untouched '
  'appropriately licensed pixel-annotated external set was established. Future work '
  'requires new independent captures and prospective evaluation before further tuning.')
p('AI assistance supported recovery, coding, tests, experimental execution, analysis and '
  'document preparation. Each member must review, reproduce and genuinely contribute '
  'through their own account. No peer review or instructor approval is fabricated. '
  'The four-person team needs documented approval because the specification requests '
  'five to six members. Public hosting, actual free-Colab execution, team review and '
  'final v1.0 tagging remain explicit release gates. The observed improvement supports '
  'a stronger course prototype, while its remaining errors rule out safety certification.')
claims.append(dict(claim='M04 tests',value=191,source='evidence/M04_tests.xml'))
story.append(Mark('main_end'))

story.append(PageBreak());heading('References')
refs=[
 '[7] Xiaoyun Chen, Dataset of solar cells defect segmentation, Kaggle v1. https://www.kaggle.com/datasets/xiaoyunchen666/dataset-of-solar-cells-defect-segmentation. License unresolved.',
 '[1] S. Zhao, Y. Hao, C. Wang and Q. Li, MSPS: Monocrystalline Silicon Photovoltaic Cell Defect Segmentation Dataset, Zenodo, 2026. doi:10.5281/zenodo.21549573. https://github.com/wch313/MSPS-Dataset. Archive counts verified locally.',
 '[2] S. Deitsch et al., A Benchmark for Visual Identification of Defective Solar Cells in Electroluminescence Imagery, dataset repository. https://github.com/zae-bayern/elpv-dataset. Source commit 93e82ae507c36b3f2c8227eade8b792fcbefcca6.',
 '[3] J. Sauvola and M. Pietikainen, Adaptive document image binarization, Pattern Recognition, vol. 33, no. 2, pp. 225-236, 2000. doi:10.1016/S0031-3203(99)00055-2.',
 '[4] R. C. Gonzalez and R. E. Woods, Digital Image Processing, 4th ed., Pearson, 2018.',
 '[5] N. Otsu, A threshold selection method from gray-level histograms, IEEE Transactions on Systems, Man, and Cybernetics, vol. 9, no. 1, pp. 62-66, 1979.',
 '[6] Alamein International University, CSE281 Course Project Specification, supplied official 11-page document, sections 3-8. Course rules take priority over internal milestones.',
 '[7] NumPy, SciPy, OpenCV, scikit-image and Streamlit official documentation. Version pins and tested environment are recorded in requirements*.txt and evidence/final/.',
 '[8] SolarEye repository and executed evidence, https://github.com/mariam123ahmed/SolarEye. Inspected main 217a9d667881a0d2a3b4a1ce8add22a40b24690d. Draft candidate PR #15; no final release tag.'
]
for r in refs:p(html.escape(r),'SmallSolar')
sub('Numerical traceability')
p('The v2 tables use experiments/v2/report_data.json. The E13 comparison uses experiments/m04/evaluation. Run python scripts/check_m04.py to verify paired rows and stored prediction areas. A separate 16-image comparison gives median E13 time 102.74 ms versus 88.55 ms for D. The 1.166x optimization applies only to D.')
story.append(PageBreak());heading('Appendix A. Executed hand verification')
math=json.loads((OUT/'hand_calculations_verified.json').read_text())
for i,r in enumerate(math,1):
    sub(f'A{i:02}. {r["operation"]}')
    expected=json.dumps(r['expected']);actual=json.dumps(r['actual'])
    if len(expected)>160:expected=expected[:157]+'... (full array in JSON)'
    if len(actual)>160:actual=actual[:157]+'... (full array in JSON)'
    p(html.escape(f'{r["hand_derivation"]}. Expected: {expected}. Actual: {actual}. '
        f'Maximum absolute error: {r["maximum_absolute_error"]}; tolerance: {r["tolerance"]}.'),'SmallSolar')
sub('A27-A28. New image-analysis regression examples')
p('Four-level quantization maps [0,42,43,128,255] to [0,0,85,170,255] by rounding '
  'the level index then reconstructing its uint8 intensity. Area downsampling of '
  '[0,255;255,0] to one pixel yields rounded mean 128; bilinear reconstruction is '
  'the constant 2 x 2 value 128. Tests print/assert these expected values.','SmallSolar')

pdf=DEST/'SolarEye_FINAL_TECHNICAL_REPORT.pdf'
doc=SimpleDocTemplate(str(pdf),pagesize=A4,rightMargin=43,leftMargin=43,
    topMargin=45,bottomMargin=47,title='SolarEye Final Technical Report',author='SolarEye team review candidate')
doc.build(story,onFirstPage=footer,onLaterPages=footer)
(DEST/'SolarEye_FINAL_TECHNICAL_REPORT.md').write_text('\n'.join(editable),encoding='utf-8')
(DEST/'NUMERICAL_CLAIMS.json').write_text(json.dumps(claims,indent=2))
(DEST/'REPORT_PAGE_MAP.json').write_text(json.dumps(main_pages,indent=2))
assert [main_pages[str(i)] for i in range(1,11)]==list(range(1,11)),main_pages
assert main_pages['main_end']==10,main_pages
print(json.dumps({'pdf':str(pdf),'main_pages':10,'page_map':main_pages,'figures':fig,'tables':tab}))
