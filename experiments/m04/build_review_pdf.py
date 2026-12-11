"""Render the completed review and existing predictions. No inference or tuning."""
from pathlib import Path
import html,re
import cv2,numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.pagesizes import A4
from PIL import Image as PILImage
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parent

def panels():
    meta=pd.read_csv(ROOT.parents[1]/'experiments/v2/development_validation_manifest.csv').set_index('image_id')
    cases=pd.read_csv(ROOT/'evaluation/msps_selected_case_metrics.csv').to_dict('records')
    z=np.load(ROOT/'evaluation/msps_candidate_packed_predictions.npz')
    masks={k:np.unpackbits(v)[:590*640].reshape(590,640)>0 for k,v in zip(z['image_ids'],z['masks'])}
    paths=[]
    for page in range(2):
        fig,axs=plt.subplots(3,3,figsize=(10,9.1))
        for i,c in enumerate(cases[page*3:page*3+3]):
            k=c['image_id'];r=meta.loc[k]
            a=cv2.imread(str(ROOT/'data/msps'/r.image_path.split('data/raw/msps/')[-1]),0)
            g=cv2.imread(str(ROOT/'data/msps'/r.mask_path.split('data/raw/msps/')[-1]),0)>0;m=masks[k]
            yy,xx=np.nonzero(g|m);y0=max(0,int(yy.min())-12);y1=min(a.shape[0],int(yy.max())+13);x0=max(0,int(xx.min())-12);x1=min(a.shape[1],int(xx.max())+13)
            for ax in axs[i]:ax.axis('off')
            axs[i,0].imshow(a,cmap='gray',vmin=0,vmax=255);axs[i,0].contour(g,levels=[.5],colors='lime',linewidths=.5)
            axs[i,0].set_title(k.split('/')[-1],fontsize=7)
            axs[i,1].imshow(a[y0:y1,x0:x1],cmap='gray',vmin=0,vmax=255);axs[i,1].contour(g[y0:y1,x0:x1],levels=[.5],colors='lime',linewidths=.8)
            if m.any():axs[i,1].contour(m[y0:y1,x0:x1],levels=[.5],colors='red',linewidths=.8)
            error=np.zeros((*g.shape,3),np.uint8);error[g&m]=[60,180,130];error[~g&m]=[220,65,65];error[g&~m]=[50,110,240]
            axs[i,2].imshow(error[y0:y1,x0:x1]);axs[i,2].set_title(f"D {c['old_iou']*100:.2f}% / E13 {c['new_iou']*100:.2f}%",fontsize=8)
        fig.tight_layout(pad=.8);dest=ROOT/f'evaluation/msps_case_panel_{page+1}.png';fig.savefig(dest,dpi=150);plt.close(fig);paths.append(dest)
    return paths

def main():
    paths=panels();styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='StudyBody',fontName='Helvetica',fontSize=9,leading=12.8,spaceAfter=7,textColor=colors.HexColor('#203349')))
    styles.add(ParagraphStyle(name='StudyTable',fontName='Helvetica',fontSize=7.3,leading=10))
    styles['Title'].textColor=colors.HexColor('#102D43');styles['Heading2'].textColor=colors.HexColor('#137A80')
    def fmt(s):return re.sub(r'\*\*(.*?)\*\*',r'<b>\1</b>',html.escape(s))
    story=[];lines=(ROOT/'STUDY_RESULTS_AND_RECOMMENDATION.md').read_text().splitlines();i=0
    while i<len(lines):
        s=lines[i]
        if s.startswith('|'):
            block=[]
            while i<len(lines) and lines[i].startswith('|'):
                vals=[x.strip() for x in lines[i].strip('|').split('|')]
                if not all(re.fullmatch(r':?-+:?',x or ' ') for x in vals):block.append(vals)
                i+=1
            cols=len(block[0]);widths={6:[171,42,68,68,68,77],5:[180,78,78,78,80],3:[245,125,124]}[cols];widths=[w*494/sum(widths) for w in widths]
            t=Table([[Paragraph(fmt(c),styles['StudyTable']) for c in r] for r in block],colWidths=widths,repeatRows=1,hAlign='LEFT')
            t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#D9EBED')),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),.5,colors.HexColor('#137A80')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.whitesmoke,colors.white]),('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]));story.extend([t,Spacer(1,10)]);continue
        if s.startswith('# '):story.append(Paragraph(fmt(s[2:]),styles['Title']))
        elif s.startswith('## '):story.append(Paragraph(fmt(s[3:]),styles['Heading2']))
        elif s:story.append(Paragraph(fmt(s),styles['StudyBody']))
        i+=1
    story.extend([PageBreak(),Paragraph('Paired performance and selected MSPS cases',styles['Heading2']),Image(str(ROOT/'evaluation/paired_performance.png'),width=494,height=187),Paragraph('All values are mean foreground IoU. The common vertical scale makes the transfer failure visible. The following panels show two largest gains, two largest losses and two low-IoU cases, selected after freezing. They illustrate mechanisms and are not a random sample.',styles['StudyBody'])])
    for j,dest in enumerate(paths):
        if j:story.extend([PageBreak(),Paragraph('Remaining selected MSPS failure cases',styles['Heading2'])])
        with PILImage.open(dest) as im:w,h=im.size
        scale=min(494/w,450/h);story.append(Image(str(dest),width=w*scale,height=h*scale))
        story.append(Paragraph('Green contour: reference mask; red: E13. Error: green true positive, red false positive, blue false negative. Scores use the full image; insets are for display only. MSPS: Zenodo 21549573, CC BY 4.0.',styles['StudyBody']))
    out=ROOT.parent/'SolarEye_M4_STUDY_RESULTS_AND_RECOMMENDATION.pdf'
    def footer(c,d):
        c.setFont('Helvetica',8);c.setFillColor(colors.HexColor('#526578'));c.drawString(50,27,'SolarEye | New M4 study - accepted report unchanged');c.drawRightString(545,27,str(d.page))
    SimpleDocTemplate(str(out),pagesize=A4,leftMargin=50,rightMargin=50,topMargin=42,bottomMargin=42,title='SolarEye M4 Bounded Study Results',author='SolarEye - AI-assisted study').build(story,onFirstPage=footer,onLaterPages=footer)
    r=PdfReader(str(out));txt='\n'.join(x.extract_text() for x in r.pages)
    for s in ['38.6106%','4.3938%','40%-50%','Unknown','330.367']:assert s in txt,s
    print('REVIEW',len(r.pages),'pages',out.stat().st_size)

if __name__=='__main__':main()
