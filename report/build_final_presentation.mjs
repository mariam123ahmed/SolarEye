// Editable presentation built from actual SolarEye CSV summaries and executed images.
import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL,fileURLToPath} from 'node:url';
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
const workspace=process.env.SOLAREYE_WORKSPACE||path.dirname(root);
const runtime=process.env.SOLAREYE_NODE_MODULES||'C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1130-87-0_26.1130.87.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules';
const skill=process.env.SOLAREYE_PRESENTATION_SKILL||'C:/Users/COMPUMARTS/.codex/plugins/cache/openai-primary-runtime/presentations/26.1204.10027/skills/presentations';
const {Presentation,PresentationFile}=await import(pathToFileURL(path.join(runtime,'@oai/artifact-tool/dist/artifact_tool.mjs')).href);
const {defineLayoutSlot,fillLayoutSlot,addSlideNumber}=await import(pathToFileURL(path.join(skill,'container_tools/native_layout_slots.mjs')).href);
const {makeSpeakerNotesParagraphs,applyPresentationChartFont,finalizePresentation}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')).href);
const D=JSON.parse(await fs.readFile(path.join(root,'experiments/v2/report_data.json'),'utf8'));
const X=JSON.parse(await fs.readFile(path.join(root,'report/presentation_data.json'),'utf8'));
const p=Presentation.create({slideSize:{width:1280,height:720}});
const navy='#153c4c',teal='#117e86',gold='#e9ad38',muted='#557080',light='#eef4f6';
const font='Arial',fontPolicy={basis:'design',families:[font]};
const build=path.join(workspace,'final_work/ppt_build');await fs.mkdir(build,{recursive:true});
function text(slide,name,value,x,y,w,h,size=19,color=navy,bold=false){
 const s=slide.shapes.add({name,geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{style:'solid',fill:'none',width:0}});
 s.text=value;s.text.style={fontFamily:font,fontSize:`${size}pt`,color,bold,insets:0,verticalAlignment:'top'};return s;
}
function rect(slide,name,x,y,w,h,fill=light){return slide.shapes.add({name,geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:{style:'solid',fill:'none',width:0}});}
async function picture(slide,relative,x,y,w,h,fit='contain'){
 const b=await fs.readFile(path.join(root,relative));
 slide.images.add({name:relative,blob:b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),contentType:'image/png',fit,position:{left:x,top:y,width:w,height:h}});
}
const master=p.masters.add('SolarEye body');
text(master,'SolarEye wordmark','SolarEye',56,672,170,30,12.5,teal,true);
addSlideNumber(master,{position:{left:1178,top:674,width:50,height:24},style:{fontFamily:font,fontSize:'11pt',color:muted,alignment:'right'}});
const layout=p.layouts.add('SolarEye evidence');layout.setParentLayoutId(master.id);
const title=defineLayoutSlot(layout,{name:'Title',type:'title',index:0,position:{left:56,top:34,width:1168,height:61},style:{fontFamily:font,fontSize:'32pt',color:navy,bold:true,insets:0}});
const subtitle=defineLayoutSlot(layout,{name:'Subtitle',type:'subtitle',index:1,position:{left:56,top:104,width:1168,height:66},style:{fontFamily:font,fontSize:'17pt',color:muted,insets:0}});
const footer=defineLayoutSlot(layout,{name:'Source',type:'body',index:2,position:{left:238,top:677,width:900,height:25},style:{fontFamily:font,fontSize:'9.5pt',color:muted,italic:true,insets:0}});
const guide=[];const chartSources={};let chartN=0;
function slide(titleText,sub,who,seconds,cues,source){
 const s=p.slides.add({layoutId:layout.id});s.background.fill='#ffffff';
 fillLayoutSlot(s,title,titleText);fillLayoutSlot(s,subtitle,sub);fillLayoutSlot(s,footer,'Source: '+source.label);
 s.speakerNotes.text=makeSpeakerNotesParagraphs({cues:[`${who}: ${seconds} seconds.`,...cues],sources:[source.path]});
 guide.push({slide:guide.length+1,speaker:who,seconds,title:titleText,cues,source:source.path});return s;
}
function chart(s,type,categories,series,x,y,w,h,source,horizontal=false){
 const c=s.charts.add(type,{position:{left:x,top:y,width:w,height:h},categories,series,
  hasLegend:series.length>1,barOptions:type==='bar'?{direction:horizontal?'bar':'column',grouping:'clustered'}:undefined,
  dataLabels:{showValue:true,position:type==='line'?'above':'outEnd',numberFormatCode:'0.0',textStyle:{fontSize:'13pt'}},
  xAxis:{textStyle:{fontFamily:font,fontSize:'12pt',color:muted}},
  yAxis:{textStyle:{fontFamily:font,fontSize:'12pt',color:muted},majorGridlines:{style:'solid',fill:'#d9e5eb',width:1}}});
 applyPresentationChartFont(c,{fontFamily:font});
 chartN++;chartSources[`ppt/charts/chart${chartN}.xml`]=source;return c;
}
function table(s,values,x,y,w,h,widths){
 const t=s.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width:w,height:h,values,columnWidths:widths});
 for(let r=0;r<values.length;r++)for(let c=0;c<values[0].length;c++){
  const cell=t.getCell(r,c);cell.text.style={fontFamily:font,fontSize:'15pt',color:navy,bold:r===0};
  cell.fill=r===0?'#dfecef':r%2?'#f2f6f8':'#ffffff';
 }
 t.borders.assign({style:'solid',fill:'#ffffff',width:1});return t;
}
// 1. Dedicated cover, real licensed EL artwork, no plotted exhibit.
{
 const s=p.slides.add();s.background.fill=navy;rect(s,'Photo ground',640,0,640,720,'#0b161f');
 await picture(s,'app/examples/example_1_image.png',640,0,640,720,'cover');
 text(s,'Title','SolarEye',56,190,550,108,54,'#ffffff',true);
 text(s,'Subtitle','Classical solar-cell\ndefect inspection',59,310,520,110,25,'#ffffff');
 text(s,'Authors','Mariam   Fatma   Fatima   Habiba',59,495,530,42,17,'#ffffff');
 text(s,'Course','CSE281 · Alamein International University',59,556,530,35,14,'#b7d3dc');
 const date=text(s,'Date','5 December 2026',59,609,480,30,13,'#b7d3dc');date.text.italic=true;
 s.speakerNotes.text=makeSpeakerNotesParagraphs({cues:['Mariam: 15 seconds.','Introduce an explainable EL mask and measurement prototype. State that evidence includes remaining failures.'],sources:['MSPS real image, CC BY 4.0. app/examples/source_manifest.csv. Image is cover artwork, not a claim of successful detection.']});
 guide.push({slide:1,speaker:'Mariam',seconds:15,title:'SolarEye'});
}
// 2. Problem and output.
{
 const s=slide('Locate defects and expose inspection errors','A pixel mask supports visual review. Incorrect predictions have different costs.','Mariam',30,
  ['Explain why background-dominated pixel accuracy is misleading.','A connected region is a prediction, not a physical defect count.'],{label:'SolarEye task contract',path:'docs/INTEGRATION_CONTRACT.md; src/metrics.py'});
 await picture(s,'app/examples/example_2_image.png',58,188,485,420);
 text(s,'Output heading','Output for the reviewer',596,202,590,45,24,teal,true);
 text(s,'Output','Binary mask and defect overlay\n\nConnected regions, pixel areas and boxes\n\nProcessing time and downloadable evidence',596,270,590,235,22);
 text(s,'Costs','Missed cracks reduce sensitivity. Grid-line false positives increase review work.',596,530,590,95,18,muted);
}
// 3. Dataset and split discipline.
{
 const s=slide('Separate capture groups before new selection','The original test set was already inspected. New evaluation remains development validation.','Fatma',45,
  ['Explain the measured 1507 versus rounded provider count.','Describe the capture-stem proxy and conservative near-duplicate rule.','No reshuffle creates a fresh independent test.'],{label:'MSPS audit and grouped protocol',path:'experiments/v2/dataset_protocol.json; dataset_audit.csv; development_*_manifest.csv'});
 table(s,[['Partition','Images','Role'],['Original development','1004','Preserved reference'],['Original test','503','Previously inspected'],['Related development exclusions','95','Protect new grouping'],['New grouped tuning','633','Select methods'],['Reserved grouped validation','276','Frozen paired comparison']],62,188,1140,371,[430,170,540]);
 text(s,'Grouping limitation','73 related groups cross the original split. Panel identities remain unavailable.',65,585,1120,45,19,muted);
}
// 4. Image analysis with a native histogram and exact Fourier image.
{
 const s=slide('Sparse dark defects compete with regular structure','Mean annotated area is 0.0495% of the image. Illumination and grids dominate the appearance.','Fatima',40,
  ['Describe why global thresholding selects background and borders.','The spectrum separates periodic grid structure from local dark details.'],{label:'Executed MSPS image analysis',path:'experiments/v2/dataset_audit.csv; report/presentation_data.json; app/examples/source_manifest.csv'});
 await picture(s,'evidence/final/presentation_raw.png',60,180,300,330);
 await picture(s,'evidence/final/presentation_fft.png',390,180,300,330);
 const hist=chart(s,'bar',X.histogram.categories,[{name:'Pixels (%)',values:X.histogram.values,fill:teal}],720,180,500,340,'Raw example histogram, 32 intensity bins, percent of image pixels, report/presentation_data.json');
 hist.dataLabels={showValue:false};
 text(s,'Raw caption','Real EL input',66,535,300,32,18,muted);
 text(s,'FFT caption','Centered log Fourier magnitude',386,535,315,60,18,muted);
 text(s,'Histogram caption','Intensity distribution (%)',720,535,500,50,18,muted);
 text(s,'Analysis finding','The pipeline needs image-derived cell support and local contrast, while preserving weak structures.',66,608,1140,40,19);
}
// 5. Editable pipeline diagram.
{
 const s=slide('Pipeline D refines the strongest classical family','The selected clean-input configuration omits smoothing and preserves the original baselines.','Mariam',45,
  ['Explain dispatch and the common output contract.','State that low_ratio=1 makes reconstruction equivalent to a single threshold in final D.'],{label:'Frozen configuration and source',path:'configs/pipeline_d.yaml; src/classical_v2.py; experiments/v2/pipeline_d_freeze.json'});
 const stages=[['Raw grayscale','uint8 0-255'],['Fourier notch and contrast correction','complex128 FFT, then uint8 0-255'],['Convex cell support and local statistics','ROI uint8 0/1, response float32'],['Threshold and morphological refinement','binary uint8 0/1'],['Region measurement and export','areas, boxes, timing and mask bytes']];
 for(let i=0;i<stages.length;i++){
  const y=182+i*86;rect(s,'Stage '+i,95,y,1080,66);
  text(s,'Stage title '+i,stages[i][0],115,y+5,1035,29,20,navy,true);
  text(s,'Stage type '+i,stages[i][1],115,y+35,1035,25,15,muted);
  if(i<4)text(s,'Stage connector '+i,'↓',617,y+62,45,27,20,teal,true);
 }
}
// 6. Restoration and frequency evidence.
{
 const s=slide('The noise model changes the useful filter','Controlled recovery uses original images as references for known perturbations.','Fatma',35,
  ['Explain salt-and-pepper order statistics versus Gaussian averaging.','Distinguish a low-pass restoration study from the final directional grid notch.'],{label:'Controlled restoration and cutoff studies',path:'experiments/v2/restoration_per_image.csv; frequency_per_image.csv'});
 chart(s,'bar',X.restoration.categories,X.restoration.series,60,194,760,395,'Restoration PSNR means at Gaussian sigma15 and salt-pepper density0.03, 24 images x 3 seeds');
 text(s,'PSNR heading','Mean PSNR (dB)',65,600,680,35,17,muted);
 text(s,'Cutoff heading','Frequency study',855,199,330,45,23,teal,true);
 text(s,'Cutoff detail','Ideal, Butterworth and Gaussian\n\nCutoffs 15, 35 and 70\n\nRinging and blur depend on transfer shape',855,269,330,270,20);
 text(s,'Noise limitation','Reference images may contain intrinsic noise.',855,557,330,70,16,muted);
}
// 7. Enhancement and analysis.
{
 const s=slide('Evaluate contrast changes with fixed segmentation','Enhancement evidence includes all required transforms, smoothing and sharpening.','Fatima',35,
  ['Explain CDF-min normalization in histogram equalization.','Discuss why a visually stronger image can yield a worse mask.'],{label:'Enhancement and kernel studies',path:'experiments/v2/enhancement_per_image.csv; kernel_size_per_image.csv; src/enhancement.py'});
 chart(s,'bar',X.enhancement.categories,[{name:'Mean IoU (%)',values:X.enhancement.values,fill:teal}],60,195,1140,350,'Fixed local-threshold enhancement study on 24 tuning images');
 text(s,'Enhancement note','Kernel study: 3, 5 and 7 pixels. Sampling study: native GT alignment and 256 down to 4 gray levels.',65,585,1140,60,19,muted);
}
// 8. Segmentation and morphology.
{
 const s=slide('Local thresholds need careful region refinement','Opening and small-object removal suppress texture but can erase real narrow defects.','Habiba',40,
  ['Explain Sauvola mean/std and dark-pixel polarity.','Explain horizontal component suppression and its risk to genuine horizontal cracks.','Clarify 8-connected foreground versus hole-filling background connectivity.'],{label:'Segmentation and structuring-element evidence',path:'src/segmentation.py; src/morphology.py; experiments/v2/segmentation_per_image.csv; morphology_per_image.csv'});
 table(s,[['Operation','Purpose','Main limitation'],['Sauvola, window25','Adapt to local contrast','Faint marks can miss threshold'],['Grid component suppression','Remove long thin horizontal artifacts','May remove a real crack'],['3 x 3 opening and closing','Reject specks and reconnect regions','Can remove thin geometry'],['Area >=40, hole filling','Reduce small texture components','Small genuine defects disappear']],60,195,1150,350,[330,390,430]);
 text(s,'Growth fact','Final D selects k=0.22 and growth ratio=1. The implemented growth operation adds no extra pixels in this configuration.',65,585,1140,61,18,muted);
}
// 9. Mathematical understanding.
{
 const s=slide('Small examples verify the implementation','The executed checks compare hand values, NumPy code and independent references.','Fatima',40,
  ['Work the center and reflected corner without running the code.','Explain true convolution versus OpenCV correlation.','Other team members should be able to derive the metric example too.'],{label:'Executed mathematical verification',path:'experiments/v2/hand_calculations_verified.json; tests/test_image_analysis.py'});
 text(s,'Patch heading','3 x 3 mean-filter example',65,195,545,45,24,teal,true);
 table(s,[['10','20','30'],['40','50','60'],['70','80','90']],65,260,440,185,[146,147,147]);
 text(s,'Mean arithmetic','Center: 450 / 9 = 50\nReflected corner: 330 / 9 = 36.6667',65,482,525,110,23);
 text(s,'Metric heading','Mask overlap example',650,195,545,45,24,teal,true);
 text(s,'Metric arithmetic','TP = 3, FP = 1, FN = 1\n\nIoU = 3 / 5 = 0.60\n\nDice = 6 / 8 = 0.75',650,270,545,250,25);
 text(s,'Verification count','26 saved mathematical records and additional sampling/quantization regression checks.',650,565,545,70,18,muted);
}
// 10. Headline paired results.
{
 const c=D.validation.pipeline_c,d=D.validation.pipeline_d,change=D.paired_change;
 const s=slide('Frozen D improves the paired validation mean','Same 276 grouped development-validation images, with full-image pixel metrics.','Habiba',60,
  ['Do not compare a tuning number with a test number.','Mean gain is6.13 percentage points, not6.13 percent relative.','Discuss both 143 improved and105 degraded images.'],{label:'Paired grouped validation and group bootstrap',path:'experiments/v2/development_validation/all_per_image.csv; report_data.json paired_change'});
 chart(s,'bar',['B0','B1','A','B','C','D'],[{name:'Mean IoU (%)',values:['baseline_0','baseline_1','pipeline_a','pipeline_b','pipeline_c','pipeline_d'].map(n=>100*D.validation[n].iou.mean),fill:teal}],55,183,845,410,'Same 276-image validation summary, primary IoU');
 text(s,'Paired gain',`+${(100*change.mean_iou_delta).toFixed(2)} pts`,935,204,290,70,36,teal,true);
 text(s,'Bootstrap',`95% group interval\n${(100*change.ci95_low).toFixed(2)} to ${(100*change.ci95_high).toFixed(2)} pts`,935,292,290,110,21);
 text(s,'Zero IoU',`Zero-IoU images\nC: ${c.zero_iou_cases}   D: ${d.zero_iou_cases}`,935,433,290,90,21);
 text(s,'Paired caution',`${change.improved} improve, ${change.degraded} degrade, ${change.tied} tie. The reserved partition remains development evidence.`,62,614,1150,42,18,muted);
}
// 11. Controlled ablations.
{
 const a=D.ablations;
 const s=slide('Several stages matter, while some add little','Six effective removals hold all other selected parameters fixed on 24 tuning images.','Habiba',40,
  ['Removing closing is slightly better on this small diagnostic subset.','This observation does not authorize retuning after validation.'],{label:'Final controlled ablations',path:'experiments/v2/ablations_per_image.csv; ablations_summary.csv'});
 chart(s,'bar',a.map(r=>r.method.replaceAll('_',' ')),[{name:'Mean IoU (%)',values:a.map(r=>100*r.mean),fill:teal}],63,183,1150,420,'Final controlled ablations, 168 observations',true);
 text(s,'Ablation caution','Hole filling leaves this subset unchanged. Every ablation and unsuccessful candidate remains available.',64,618,1140,40,18,muted);
}
// 12. Robustness.
{
 const models=['gaussian','salt_pepper'];
 const s=slide('Gaussian noise remains a major weakness','24 images, three levels and three seeds per noise model give 432 observations.','Mariam',35,
  ['Report sensitivity rather than presenting only clean performance.','Explain seed means versus variation across images.'],{label:'Final frozen-D robustness',path:'experiments/v2/robustness_per_image.csv; report_data.json robustness'});
 chart(s,'line',['Low','Medium','High'],models.map((m,i)=>({name:m==='gaussian'?'Gaussian':'Salt and pepper',values:D.robustness.filter(r=>r.noise===m).map(r=>100*r.mean),line:{style:'solid',fill:i?gold:teal,width:3}})),70,190,1140,390,'Mean of three seed means for each noise/level; SD in full report');
 text(s,'Noise settings','Gaussian sigma: 5, 15, 30. Salt-and-pepper density: 0.01, 0.03, 0.08. Seeds: 7, 42, 2026.',65,614,1140,42,18,muted);
}
// 13. Full failure disclosure.
{
 const s=slide('Thin defects and cell boundaries still fail','Forty worst-case executions include all stages, exact masks and visual review notes.','Habiba',45,
  ['Show a vertical intercell-gap false response and a missed curved hairline.','Explain why removing every small-object filter also admits texture.','No configuration changed after this failure review.'],{label:'Exact validation failure arrays',path:'experiments/v2/failure_atlas/development_validation/case_05_arrays.npz; case_16_arrays.npz; visual_review_40_cases.csv'});
 await picture(s,'experiments/v2/figures/failure_comparison.png',58,182,1165,420);
 text(s,'Failure interpretation','Gold pixels are false negatives. Red pixels are false positives. Zooms preserve executed pixel values.',64,620,1140,35,18,muted);
}
// 14. Actual bonus evidence.
{
 const comp=Object.fromEntries(D.compression_summary.map(r=>[r.codec,r]));
 const s=slide('Bonus claims follow executed evidence','Public hosting and live free-Colab execution still require external verification.','Mariam',40,
  ['Distinguish operation speedup from full-pipeline speedup.','ELPV lacks pixel masks, so do not claim segmentation IoU.','Sparse-mask compression ratios do not measure detection quality.'],{label:'Executed bonus and CI evidence',path:'experiments/v2/compression_summary.csv; elpv_transfer_summary.csv; speed_summary.json; evidence/final/github_ci_success.json'});
 table(s,[['Opportunity','Actual evidence','Status'],['Tests and CI',`${X.local_tests} local tests; genuine GitHub Actions run`,'Verified code candidate'],['Second dataset','128 fixed ELPV images; D image AUC0.6179','Image-level transfer only'],['Lossless compression',`RLE ${comp.rle.pooled_ratio.toFixed(2)}x; Huffman ${comp.huffman.pooled_ratio.toFixed(2)}x`,'Headers included, exact reconstruction'],['Speed optimization',`Operation ${D.speed_summary.operation_speedup.toFixed(2)}x; full D ${D.speed_summary.full_pipeline_speedup.toFixed(3)}x`,'16 images x9 paired trials'],['Public demo','Application and real-image test complete','Public URL remains unavailable']],60,186,1150,400,[280,510,360]);
 text(s,'Median scope','The standalone median benchmark is separate. Selected D uses no median restoration.',65,616,1140,35,18,muted);
}
// 15. Live demonstration, rendered from actual outputs rather than a fake UI screenshot.
{
 const s=slide('Live inspection walkthrough','Choose an image, inspect its stages, compare C with D, then export the mask and measurements.','Mariam',45,
  ['Launch streamlit run app/dashboard.py before the presentation.','Inspect a new audience-provided EL image during the actual live defense.','Show a known failure too. The displayed panels are executed outputs, not a browser screenshot.'],{label:'Executed real-image demo outputs',path:'evidence/final/demo_examples.csv; app/dashboard.py; tests/test_dashboard.py'});
 await picture(s,'app/examples/example_3_image.png',60,183,355,340);
 await picture(s,'evidence/final/demo_example_3_overlay.png',455,183,355,340);
 text(s,'Demo measurements','Compare the masks\n\nInspect connected regions\n\nDownload actual RLE or Huffman bytes',855,211,350,300,23);
 text(s,'Input label','Original EL image',66,548,350,40,18,muted);
 text(s,'Overlay label','Actual frozen-D overlay',460,548,350,40,18,muted);
 text(s,'Demo limitation','Experimental review labels describe predicted area. Electrical quality and safety require independent measurements.',65,615,1140,40,18,muted);
}
// 16. Honest closure.
{
 const s=slide('A stronger prototype still needs team review','The evidence supports a development improvement with clear residual limitations.','Mariam',10,
  ['Close with the paired result and the unresolved release gates.','AI assistance, four-member approval, public hosting and free-Colab verification remain explicit.'],{label:'Final quality gate and course specification',path:'evidence/final/quality_gate.json; docs/AI_ASSISTANCE_AND_REVIEW.md; supplied CSE281 specification sections6-8'});
 text(s,'Closing result','23.77% C     29.90% D',65,245,1140,90,42,teal,true);
 text(s,'Closing context','Paired grouped development-validation IoU',65,351,1140,60,24);
 text(s,'Closing limitations','New independent captures are needed.\nEvery member must understand and review the AI-assisted work.\nFour-person team approval and final release authorization are pending.',65,466,1140,150,22,muted);
}
if(guide.reduce((n,r)=>n+r.seconds,0)!==600)throw new Error('Speaking allocation must equal600 seconds');
await fs.writeFile(path.join(root,'report/SLIDE_SPEAKING_GUIDE.json'),JSON.stringify(guide,null,2));
const md=['# SolarEye 10-minute speaking guide','',...guide.map(r=>`## Slide${r.slide}: ${r.title}\n${r.speaker}, ${r.seconds} seconds.\n${(r.cues||[]).join('\n')}\nEvidence: ${r.source||'MSPS source manifest'}.\n`)];
await fs.writeFile(path.join(root,'report/SLIDE_SPEAKING_GUIDE.md'),md.join('\n'));
const candidate=path.join(build,'candidate.pptx');await(await PresentationFile.exportPptx(p)).save(candidate);
for(let i=0;i<p.slides.items.length;i++){
 const blob=await p.export({slide:p.slides.items[i],format:'png',scale:1});
 await fs.writeFile(path.join(build,`slide_${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await blob.arrayBuffer()));
}
const target=path.join(build,'validated');await fs.mkdir(target,{recursive:true});
const final=path.join(target,'SolarEye_FINAL_PRESENTATION.pptx');
const receipt=await finalizePresentation({workspaceDir:workspace,candidatePath:candidate,finalPath:final,
 pythonExecutable:process.env.SOLAREYE_PYTHON||'C:/Users/COMPUMARTS/AppData/Local/Programs/Python/Python313/python.exe',
 integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),
 layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry'],
 requestedSlideCount:16,requiredNativeTableOwnerSlides:[3,8,9,14],
 requiredNativeChartOwnerSlides:[4,6,7,10,11,12],fontPolicy,
 materializeLiteralChartWorkbooks:true,chartSources,verifyArtifactToolImport:true,
 receiptPath:path.join(build,'presentation_validation.json')});
await fs.copyFile(final,path.join(root,'report/SolarEye_FINAL_PRESENTATION.pptx'));
console.log(JSON.stringify({slides:16,speaking_seconds:600,charts:chartN,final,receipt}));
