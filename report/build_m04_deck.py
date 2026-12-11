"""Build the final pitch from preserved measurements; no experiments run."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
R=Path(__file__).resolve().parents[1]
OUT=R/'report'
P=OUT/'SolarEye_FINAL_PRESENTATION.pptx'
V=json.loads((R/'RELEASE_VERIFICATION.json').read_text());D=json.loads((R/'experiments/v2/report_data.json').read_text())
NAVY='122D43';TEAL='009F98';BG='F5F7FA';INK='19364B';MUTED='536D7D';WHITE='FFFFFF';GOLD='E8A23D'
prs=Presentation();prs.slide_width=Inches(13.3333);prs.slide_height=Inches(7.5)
prs.core_properties.title='SolarEye: Classical EL Defect Segmentation'
prs.core_properties.author='Mariam, Fatma, Fatima and Habiba; AI-assisted for team review'

def text(s,t,x,y,w,h,pt=21,color=INK,bold=False):
 b=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h));f=b.text_frame;f.word_wrap=True
 f.margin_left=f.margin_right=f.margin_top=f.margin_bottom=0
 for i,line in enumerate(str(t).split('\n')):
  p=f.paragraphs[0] if i==0 else f.add_paragraph();p.text=line;p.font.name='Arial';p.font.size=Pt(pt)
  p.font.color.rgb=RGBColor.from_string(color);p.font.bold=bold;p.space_after=Pt(9)
 return b
def rect(s,x,y,w,h,color):
 b=s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h))
 b.fill.solid();b.fill.fore_color.rgb=RGBColor.from_string(color);b.line.fill.background();return b
def image(s,p,x,y,w,h):
 iw,ih=Image.open(p).size;k=min(w/iw,h/ih)
 s.shapes.add_picture(str(p),Inches(x+(w-iw*k)/2),Inches(y+(h-ih*k)/2),width=Inches(iw*k),height=Inches(ih*k))
def cards(s,items,dark=False):
 n=len(items);width=(12.15-.25*(n-1))/n
 for i,(head,body) in enumerate(items):
  x=.6+i*(width+.25);rect(s,x,1.95,width,3.95,'1E4259' if dark else WHITE)
  text(s,head,x+.2,2.18,width-.4,.8,24,TEAL if not dark else '4ED6C8',True)
  text(s,body,x+.2,3.14,width-.4,2.55,19,WHITE if dark else INK)

chart=R/'experiments/m04/evaluation/paired_performance.png'
slides=[
dict(title='SolarEye',section='Classical digital image processing',speaker='Mariam',sec=25,kind='cover',
 notes='SolarEye detects annotated dark defects in electroluminescence solar-cell images with classical image processing. Our pitch connects image evidence, implementation choices and measured errors. The final result compares C and D on exactly the same 276 validation images. We reconstructed the recorded member packages and preserved completed experiments.',source='CSE281 | Alamein International University'),
dict(title='Sparse defects make error costs matter',section='Task and baselines',speaker='Mariam',sec=35,
 cards=[('Input','590 × 640 grayscale uint8\nNative image/mask alignment\nDark foreground'),('Output','Binary mask {0,1}\nOverlay and connected regions\nSame image size'),('Metric','IoU = TP/(TP+FP+FN)\nReport Dice, precision, recall\nBackground accuracy can mislead')],
 takeaway='B0: raw <127.  B1: Otsu + one 3 × 3 opening.',
 notes='A missed defect can hide damage; a false positive creates unnecessary review work. Most pixels are background, so pixel accuracy would be misleading. We keep two explicit baselines: fixed threshold 127, and raw Otsu followed by an opening. Connected regions are measurements, not validated physical defect counts.',source='configs/baseline_0.yaml; configs/baseline_1.yaml; src/evaluate.py'),
dict(title='The archive contains 1,507 aligned pairs',section='Dataset integrity',speaker='Fatma',sec=45,
 cards=[('1,507 pairs','1,004 original development\n503 legacy test\nMeasured counts retained'),('0.0495%','Mean annotated pixel area\nStrong class imbalance\nMedian defect area: 155 pixels'),('Integrity checks','No exact file duplicates\nNo decoded-image duplicates\nCapture grouping still required')],
 takeaway='MSPS: CC BY 4.0. Raw images retain separate source and license instructions.',
 notes='The provider uses rounded counts, while the actual supplied archive has 1,507 aligned pairs. We retain the measured count and checksum rather than silently dropping files. The image dimensions and sparse labels motivate local methods and area-sensitive metrics. Exact duplication checks do not rule out related captures, so grouping remains necessary.',source='experiments/v2/dataset_audit.csv; dataset_protocol.json'),
dict(title='Freeze selection before paired validation',section='Leakage controls',speaker='Fatma',sec=40,
 cards=[('633 tuning images','Select the method and parameters\nDisjoint image IDs and groups\nFreeze D before validation'),('276 validation images','Use the same IDs for C and D\nReport paired differences\nDevelopment evidence'),('503 legacy test images','Already inspected previously\nRelated capture groups exist\nDiagnostic, not untouched testing')],
 takeaway='95 related development images excluded. Filename groups are proxies.',
 notes='The original test set had already been inspected and has related capture groups across the original split. We therefore do not call it an untouched test. Grouped development data produces 633 tuning and 276 validation images with disjoint proxy groups. D is selected on tuning, then frozen. Filename proxies reduce leakage risk without proving independent panel identities.',source='development_tuning_manifest.csv; development_validation_manifest.csv; pipeline_d_freeze.json'),
dict(title='Restoration and frequency choices need evidence',section='Fatma: data and filtering',speaker='Fatma',sec=40,kind='figure',figure='experiments/v2/figures/frequency_cutoffs.png',
 takeaway='Final clean-input D omits pre-smoothing; the median benchmark is separate.',
 notes='We compare controlled noise models, levels, seeds and filters with matched borders. A two-by-two DFT hand check maps [1,2;3,4] to [10,-2;-4,0], and the inverse divides by four. Periodic grid structure motivates the directional notch with a protected DC region. The selected clean-input D configuration uses identity restoration, not median filtering.',source='src/restoration.py; src/frequency.py; frequency_per_image.csv'),
dict(title='Image analysis determines the enhancement',section='Fatima: image analysis',speaker='Fatima',sec=45,kind='figure',figure='experiments/v2/figures/image_analysis.png',
 takeaway='Uneven illumination → flattening. Sparse dark defects → local thresholding.',
 notes='The histogram is dominated by the cell and background. Defects are sparse and usually darker. The illumination profile exposes spatial variation and cell boundaries. The Fourier view shows periodic content. Those observations motivate flattening, local contrast enhancement and a directional notch. We connect each analysis plot to a design decision.',source='experiments/v2/figures/image_analysis.png'),
dict(title='Small arrays expose implementation errors',section='Fatima: NumPy verification',speaker='Fatima',sec=40,
 cards=[('Hand calculation','10 20 30\n40 50 60\n70 80 90\nCenter mean = 450/9 = 50'),('Fair library comparison','True convolution flips a kernel\nMatch Reflect101 borders\nCompare equalization with OpenCV\nRecord output error and tolerance')],
 takeaway='26 saved independent hand/library comparisons, plus the regression suite.',
 notes='For a normalized three-by-three mean kernel, the center value of this patch is fifty. Reflect101 gives a top-left value of 36.6667, so comparing a zero-padded implementation would be unfair. True convolution flips the kernel; OpenCV filter2D is correlation. Histogram equalization has its own library comparison. These checks verify implementation behavior, not generalization accuracy.',source='hand_calculations_verified.json; src/enhancement.py'),
dict(title='5,928 controlled course-study observations',section='Experimental design',speaker='Fatima',sec=40,
 cards=[('Filtering','Restoration: 3,456\nFrequency: 432\nKernel size: 432'),('Image operations','Enhancement: 264\nSegmentation: 264\nMorphology: 864'),('Sampling','Resolution / quantization: 216\nFixed 24-image tuning subset\nObservations, not 5,928 images')],
 takeaway='Completed CSV evidence is preserved. Noise studies use seeds 7, 42 and 2026.',
 notes='The seven course-study groups total 5,928 records on a fixed 24-image tuning subset. They are observations under controlled factors, not independent images. Noise comparisons use three seeds and multiple levels. We preserve these completed records. E13 noise tests use 24 tuning images, three seeds and three levels. Gaussian mean IoU falls from 31.05 to 7.47 percent.',source='experiments/v2/*_per_image.csv; report/NUMERICAL_CLAIMS.json'),
dict(title='D extends frozen C with an explicit configuration',section='Habiba: segmentation and morphology',speaker='Habiba',sec=45,kind='flow',
 takeaway='Sauvola k=0.22; window 25. low_ratio=1 means no effective hysteresis growth.',
 notes='Original C stays frozen. D retains the notch, illumination flattening, CLAHE and local thresholding, but uses a convex cell ROI with a five-pixel margin and omits pre-smoothing. Morphology uses three-by-three opening and closing, hole filling and a forty-pixel minimum area. The response is a float32 critical-k map, not a probability. The selected low ratio is one, so we do not claim a benefit from hysteresis growth.',source='configs/pipeline_c.yaml; configs/pipeline_d.yaml; src/classical_v2.py'),
dict(title='D gains 6.1293 percentage points of mean IoU',section='Habiba: paired validation',speaker='Habiba',sec=55,kind='results',
 takeaway='143 improved · 105 degraded · 28 tied. Same 276 images; per-image macro means.',
 notes='C obtains 23.7737 percent mean IoU and D obtains 29.9030 percent on the same 276 image IDs. The paired difference is 6.1293 percentage points. The saved capture-group bootstrap interval is 3.3386 to 8.7634 points across 248 proxy groups. D improves 143 images, degrades 105, and ties 28, so improvement is not uniform. We never compare D tuning performance with C legacy test performance.',source='development_validation/all_per_image.csv; report_data.json'),
dict(title='Failure analysis defines the remaining limits',section='Habiba: error analysis',speaker='Habiba',sec=45,kind='figure',figure='experiments/v2/figures/failure_comparison.png',
 takeaway='Validation failures reviewed: morphology 12 · ROI 6 · threshold/restoration 2.',
 notes='The top example responds to a boundary and creates false positives; the lower example misses the annotated defect. Among twenty reviewed validation failures, morphology removed true response in twelve, ROI exclusion affected six, and threshold or restoration accounted for two. Forty exported legacy and validation cases were reviewed without changing the configuration afterward. Thin defects and imperfect labels limit the result.',source='failure_atlas/visual_review_40_cases.csv; figures/failure_comparison.png'),
dict(title='Bonus claims stay within their measured scope',section='Mariam: completed extensions',speaker='Mariam',sec=45,
 cards=[('Lossless masks','D study, 32 masks\nRLE: 352.24:1\nHuffman-RLE: 1212.44:1\nE13 RLE 904.38 to 1'),('Measured speed','Full D: 1.166×\nStandalone median: 42.08×\n16 images × 9 trials/method\nExact output equivalence'),('Second dataset','128 fixed ELPV images\nImage-level AUC:\nC: 0.58557; D: 0.61792\nPixel IoU unavailable')],
 takeaway='176 tests passed; successful archived CI is preserved. Bonus cap: up to 5% total.',
 notes='Compression uses actual files, metadata and exact round trips. Sparse masks explain large ratios; compression is not an accuracy result. The full-D gain is 1.166 times, while 42.08 times is an isolated median operation that selected D omits. ELPV has image-level labels, so we report image AUC only. The successful archived CI receipt names run 47445066987 and PR 15; it is not a claim of a new remote release check.',source='compression_summary.csv; speed_summary.json; elpv_transfer_summary.csv; evidence/final/'),
dict(title='A demo should expose stages and failures',section='Mariam: application',speaker='Mariam',sec=40,kind='figure',figure='evidence/final/demo_example_1_overlay.png',
 takeaway='Choose an EL image → inspect stages and mask → download measurements and output.',
 notes='The Streamlit app shows intermediate stages, the final mask, an overlay and downloadable measurements. Demonstrate a supplied example and a failure rather than hiding weak cases. Predicted connected regions are not validated physical defect counts. A local demo and a public deployment are distinct: the current release does not claim a verified public URL. The notebook supports CPU use and exposes verification status honestly.',source='app/dashboard.py; app/examples/; RELEASE_VERIFICATION.json'),
dict(title='One canonical tree, four review responsibilities',section='Mariam: integration and provenance',speaker='Mariam',sec=35,
 cards=[('Fatma / Fatima','Data, restoration and Fourier\nImage analysis and enhancement\nDisjoint member deltas'),('Habiba / Mariam','Segmentation and morphology\nMetrics, integration, UI, codecs\nExplicit shared-module contracts'),('Verification','191 local tests passed\nVerify each package hash\nHistorical CI 47445066987\nAI assistance disclosed')],
 takeaway='Ownership is review responsibility. Meaningful commits and real student review still matter.',
 notes='The merge order is Fatma, Fatima, Habiba, then Mariam. The corrected delivery reconstructs exactly 973 repository files, with the other three member packages unchanged. Source, frozen configurations, evidence and the accepted report are preserved. A generated ownership table does not establish historical authorship. Each student must understand and review the work, make meaningful contributions and disclose AI assistance.',source='docs/github_uploads/FINAL_UPLOAD_AND_MERGE_GUIDE.md; CORRECTED_PACKAGE_VERIFICATION.json'),
dict(title='Better masks, with limits we can explain',section='Conclusion',speaker='Mariam',sec=25,kind='close',
 notes='Our supported conclusion is a paired development-validation improvement from 23.7737 to 29.9030 percent mean IoU. It is not an industrial-readiness claim. The release is reconstructed and tested, and its evidence is preserved. Before submission, review the final code, add the delivered slides under report, complete available environment checks, and tag the actual reviewed final commit. We are ready to discuss both design choices and failed cases.',source='Final technical report; canonical verification and merge guide')]

slides[0]['notes']='We use classical image processing to locate sparse defects in solar cell electroluminescence images. We compare three frozen methods on the same validation data and explain where the improvement fails to transfer.'
slides[8].update(title='E13 filters the regions that D detects',takeaway='E13 rejects weak components below 0.27 at the upper quartile and removes long, thin seams.',source='configs/pipeline_e13.yaml and experiments/m04/candidate.py')
slides[8]['notes']+=' E13 rejects a component if its upper quartile response is below 0.27 or if it spans over 35 percent of an axis with area per span below 12 pixels. Closing and hole filling precede the final ROI intersection.'
slides[9].update(title='E13 improves MSPS overlap but trails D on PVEL-S',takeaway='MSPS validation against D on 276 images. E13 improves 105, ties 165 and worsens six.',notes='We screened 18 variants on 96 tuning images and confirmed two on 633. MSPS validation is reused. Mean E13 IoU is 38.6106 percent, Dice 49.4050, precision 60.1522 and recall 53.7763 percent. The gain over D is 8.7076 points. On 215 screened PVEL-S images D scores 4.5330 percent and E13 4.3938. We exclude images and masks because permission is unresolved.',source='experiments/m04/evaluation/final_summary.csv')
slides[10].update(title='The same filter can erase a faint defect',figure='experiments/m04/evaluation/msps_case_panel_1.png',takeaway='E13 reduces false positives, but 40 images have zero overlap compared with 36 for D.',notes='In the first case E13 keeps 93 true pixels and cuts 4,643 false pixels to one. In the third it loses all 56 true positives. The ROI misses part of the annotation in 104 validation images.',source='experiments/m04/evaluation/msps_selected_case_metrics.csv')
slides[11].update(takeaway='191 local tests passed. The previous CI run covers earlier code. E13 CI and hosting remain pending.',notes='Explain the byte denominator, decoding table and bit padding. All 276 E13 masks round-trip. Huffman-RLE reached 1647.76 to one. The 1.166 times gain applies only to D. Median E13 time was 102.74 ms on a separate 16-image comparison. ELPV AUC measures image ranking.')
slides[12].update(title='From an EL image to a reviewable mask',figure='evidence/M04_overlay.png',source='E13 overlay from the first MSPS validation pair',notes='Run a new EL image through E13. Show the ROI, raw response, final overlay, runtime and export. Compare with C, then demonstrate the faint defect failure. The display is a review aid.')
slides[13].update(source='M04 file matrix and tests. Historical Actions run 47445066987.',notes='Each member reviews, contributes, tests, commits and pushes from her own account. Mariam coordinates integration and deployment. The previous Actions run does not cover E13. Team size approval is unresolved.')
slides[14].update(title='E13 is the strongest MSPS candidate',notes='The validation gain comes mostly from fewer false positives. PVEL-S performance remains low. New panel groups and independent evaluation are needed before broader use.')
for n,item in enumerate(slides,1):
 s=prs.slides.add_slide(prs.slide_layouts[6]);dark=item.get('kind') in ['cover','close'];s.background.fill.solid()
 s.background.fill.fore_color.rgb=RGBColor.from_string(NAVY if dark else BG)
 text(s,item['section'].upper(),.6,.3,12,.3,11,TEAL,True)
 text(s,item['title'],.6,.85,12.1,.9,29,WHITE if dark else NAVY,True)
 text(s,item['source'][:150],.6,7.1,10.7,.25,8.5,'B6D0DD' if dark else MUTED)
 text(s,f'{n:02d} | {item["speaker"]}',11.0,7.05,1.8,.35,10,WHITE if dark else MUTED)
 kind=item.get('kind','cards')
 if kind=='cover':
  text(s,'CLASSICAL EL DEFECT\nSEGMENTATION',.7,2.0,8,1.7,38,WHITE,True)
  text(s,'Mariam · Fatma · Fatima · Habiba',.75,4.35,8,.6,23,'D4E5EE')
  cards(s,[('29.9030%','Mean validation IoU\nSame 276 images\n10-minute team pitch')],True)
  # Place the single hero card at the right, preserving the title.
  for sh in list(s.shapes)[-3:]:sh.left=Inches(9.25);sh.width=Inches(3.45)
 elif kind=='close':
  text(s,'C 23.77%    D 29.90%    E13 38.61%',.75,2.2,11.8,1.0,43,WHITE,True)
  text(s,'Mean IoU on the same 276 validation images',.8,3.5,11.7,.8,25,'D4E5EE')
  text(s,'On screened PVEL-S, D still leads E13 by 0.1392 points.',.8,5.0,11.7,1.0,27,WHITE,True)
 elif kind=='figure':image(s,R/item['figure'],.65,1.85,12.0,4.75)
 elif kind=='results':
  image(s,chart,.6,1.95,9.25,4.45)
  rect(s,9.95,2.1,2.7,3.6,WHITE);text(s,'+8.7076 pp',10.12,2.4,2.35,.9,25,TEAL,True)
  text(s,'Saved 95% interval\n+6.55 to +11.03 pp\n248 capture-proxy groups',10.12,3.6,2.3,1.7,18,INK)
 elif kind=='flow':
  nodes=[('1 · Native uint8','No pre-smoothing'),('2 · FFT notch','DC radius 8; width 2.5'),('3 · Flatten + CLAHE','Sigma 35; clip 2'),('4 · Convex cell ROI','Margin 5 pixels'),('5 · Local threshold','Window 25; k=0.22'),('6 · Morphology / mask','3 × 3; area ≥40 pixels')]
  for i,(head,body) in enumerate(nodes):
   x=.65+(i%3)*4.2;y=1.95+(i//3)*2.0;rect(s,x,y,3.85,1.6,WHITE)
   text(s,head,x+.2,y+.2,3.45,.55,22,TEAL,True);text(s,body,x+.2,y+.94,3.45,.45,17)
 else:cards(s,item['cards'])
 if item.get('takeaway'):text(s,item['takeaway'],.75,6.56,11.9,.47,17,NAVY,True)
 s.notes_slide.notes_text_frame.text=f'SPEAKER: {item["speaker"]}\nTIME: {item["sec"]} seconds\n\n{item["notes"]}\n\nSource: {item["source"]}'
assert len(slides)==15 and sum(x['sec'] for x in slides)==600
for i,s in enumerate(prs.slides,1):
 for sh in s.shapes:
  assert sh.left>=0 and sh.top>=0 and sh.left+sh.width<=prs.slide_width+9144 and sh.top+sh.height<=prs.slide_height+9144,(i,sh.shape_id)
prs.save(P);check=Presentation(P);assert len(check.slides)==15
assert all(s.notes_slide.notes_text_frame.text for s in check.slides)
print('15 slides, 600 seconds, 15 notes')
