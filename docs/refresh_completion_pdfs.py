"""Refresh the last report pages and slides from the preserved team's original PDFs.
Requires reportlab and PyMuPDF; run from repository root. Other slides/pages are kept.
"""
from pathlib import Path
import json
import fitz
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor, white
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from tempfile import TemporaryDirectory
from xml.sax.saxutils import escape

root=Path(__file__).resolve().parents[1]; docs=root/'docs'; val=root/'validation/runs/completion'
d={m:json.loads((val/f'benchmark_{m}_x86.json').read_text())['summary'] for m in ['rules','qwen']}
navy=HexColor('#132e45'); teal=HexColor('#006e70'); slate=HexColor('#3b5366'); pale=HexColor('#e9f2f3'); faint=HexColor('#f4f7f8')
def para(c,string,x,y,w,size=11,leading=16,color=slate,font='Helvetica'):
    p=Paragraph(escape(string),ParagraphStyle('p',fontName=font,fontSize=size,leading=leading,textColor=color))
    _,h=p.wrap(w,900); p.drawOn(c,x,y-h);return y-h
def report_heading(c,page,title):
    c.setFillColor(teal);c.rect(0,833,595,9,fill=1,stroke=0)
    c.setFillColor(teal);c.setFont('Helvetica-Bold',10);c.drawString(42,793,'VEHICLEGPT    /    TECHNICAL REPORT')
    c.setFillColor(navy);c.setFont('Helvetica-Bold',24);c.drawString(42,746,title)
    c.setFillColor(teal);c.setFont('Helvetica-Bold',9);c.drawString(42,36,'BMW i3    /    Offline trip analysis')
    c.setFillColor(navy);c.drawRightString(552,36,f'{page:02d}  /  06')
    return 720
def heading(c,title,y):
    c.setFillColor(teal);c.setFont('Helvetica-Bold',14);c.drawString(42,y-14,title);return y-25
def table(c,headers,rows,widths,y):
    x=42
    for i,row in enumerate([headers]+rows):
        c.setFillColor(navy if i==0 else (pale if i%2 else faint));c.rect(x,y-29,sum(widths),29,fill=1,stroke=0)
        c.setFillColor(white if i==0 else slate);c.setFont('Helvetica-Bold' if i==0 else 'Helvetica',9.2);left=x
        for text,w in zip(row,widths):c.drawString(left+9,y-18,str(text));left+=w
        y-=29
    return y-14
def block(c,title,body,y):
    y=heading(c,title,y);return para(c,body,42,y,511)-17
def report_pages(path):
    c=canvas.Canvas(str(path),pagesize=(595,842)); y=report_heading(c,5,'Conversation and validation')
    y=para(c,'The update adds a session-aware chat while retaining the team’s trained BMW models, local data and the five approved read-only operations.',42,y,511,12,17)-17
    y=block(c,'Follow-up questions and safety','Trip, signal and time context carry between successful requests. Multiple possible trips prompt clarification. New chat and other browser sessions stay independent. Forecast estimates and recorded measurements are displayed separately. Vehicle commands are refused.',y)
    y=heading(c,'Developer-authored question evaluation',y)
    y=table(c,['Mode','Correct','Wrong trip','Unsafe accepted'],[['Rules','30 / 30','0','0'],['Qwen enabled','30 / 30','0','0']],[169,104,110,128],y)
    y=para(c,'18 requests agreed with checked INT8 routing, three used rules fallback, and nine were rules-direct in Qwen-enabled mode. This is a frozen developer regression suite, not independent human feedback. The prior 273/315 synthetic routing result remains separate.',42,y,511)-16
    y=block(c,'Reproduction evidence','A clean Linux Python 3.12 environment passed original and updated acceptance checks after pinning tokenizers 0.22.2. All 18 saved first forecasts and 24 evaluations were checked. Browser and Python guards observed no external connection attempts. The 9 notebook code cells ran in a fresh IPython process; the host blocked Jupyter kernel transport.',y)
    y=block(c,'Outstanding validation','Collect 30 unseen classmate prompts; run full Jupyter Restart & Run All and a physical offline trial on a laptop. Repeat benchmarks on Raspberry Pi or a two-core ARM VM before claiming device support.',y)
    assert y>60,y
    c.showPage(); y=report_heading(c,6,'Latency and vehicle transfer')
    y=para(c,'Updated backend: 50 queries per mode, two x86-64 cores, Python 3.12.16. No ARM or Raspberry Pi measurement. Process memory excludes the browser.',42,y,511,12,17)-15
    y=table(c,['Mode','Setup s','Median s','p95 s','Max s','>2 s','MiB'],[[m.title(),f'{r["setup_seconds"]:.2f}',f'{r["median"]:.2f}',f'{r["p95"]:.2f}',f'{r["maximum"]:.2f}',f'{r["over_two_seconds"]}/50',f'{r["peak_process_mib"]:.0f}'] for m,r in d.items()],[97,68,73,70,66,70,67],y)
    y=para(c,'Rules met the two-second backend target; Qwen did not (47/50 slower than two seconds). The seven real browser requests had a mixed median of 1.75 s and maximum 9.86 s. Backend process RSS was below 2 GB, but total device memory is unverified. Earlier historical results were faster under different conditions.',42,y,511)-18
    y=heading(c,'Separate Porsche Taycan power study',y)
    y=para(c,'33 of 92 recordings verified across attempts; nine usable for power, none established average temperature coverage. Three splits each held out one trip (7 train, 1 validation, 1 test). BMW data and weights were not used. Source units and current sign are provisional.',42,y,511)-10
    y=table(c,['Power model','MAE (kW)','RMSE (kW)'],[['Persistence','28.63','46.02'],['LightGBM','27.65','43.77'],['Training mean','25.48','37.46']],[237,137,137],y)
    y=para(c,'Training mean had the lowest errors; LightGBM slightly improves on persistence. Nine trips and high fold variability mean transfer is exploratory. Do not add a Taycan chatbot selector until source dictionary and coverage are confirmed.',42,y,511)-17
    y=block(c,'Sources and release','TUM Taycan: Rosenberger & Lienkamp (2025), DOI 10.14459/2025mp1774217.001, CC BY 4.0 catalogue. BMW source: DOI 10.21227/6JR9-5235; confirm primary source licence before public release. See DATA_SOURCES.md, COMPLETION.md, and validation/runs/completion.',y)
    assert y>60,y
    c.save()
def slide(c,title,sub,rows,source):
    c.setFillColor(navy);c.setFont('Helvetica-Bold',31);c.drawString(50,470,title)
    para(c,sub,50,429,865,18,25)
    ys=[365,260,155]
    for (label,body),y in zip(rows,ys):
        a=para(c,label,50,y,260,22,27,teal,'Helvetica-Bold')
        b=para(c,body,329,y,570,18,25,navy)
        assert min(a,b)>y-90,(label,a,b)
    para(c,source,50,34,854,11,13,slate)
    c.showPage()
def slide_pages(path):
    c=canvas.Canvas(str(path),pagesize=(960,540))
    slide(c,'A conversation, not just one question','The app remembers the active trip in each chat; Python calculates all returned numbers.',[
        ('“Summarize TripB38”','Recorded drive: 18.90 km. Temperature ranged from −1 to 3 °C.'),
        ('“Predict its battery temperature at 120 s”','Forecast at 150 s: 0.531 °C; actual recorded value at 150 s: 0.000 °C. These are separate values.'),
        ('“Show its events”','After comparing two trips, asks which trip. TripA05 shows an injected voltage dropout. Vehicle-control requests are refused.')],
        'Source: updated local Streamlit app • actual browser captures • simulated event, not real fault diagnosis')
    slide(c,'What has been validated?','Updated Linux x86-64 benchmark, two cores, 50 backend requests per mode. ARM pending.',[
        ('30 / 30 each mode','Developer-written questions: zero wrong trips or unsafe accepted requests. Independent classmate testing remains open.'),
        ('0.033 s vs 2.35 s','Median rules vs Qwen backend response; 0/50 vs 47/50 over two seconds. Qwen peak RSS 860 MiB. Browser max 9.86 s.'),
        ('9 Taycan power trips','Separate exploratory study: training mean 37.46 kW RMSE vs LightGBM 43.77 and persistence 46.02. No validated temperature coverage.')],
        'Source: validation/runs/completion; provisional Taycan units; Raspberry Pi/ARM and real fault validation outstanding')
    c.save()
with TemporaryDirectory() as tmp:
    t=Path(tmp);report_pages(t/'report.pdf');slide_pages(t/'slides.pdf')
    a=fitz.open(docs/'original/VehicleGPT_Report.pdf');b=fitz.open(t/'report.pdf');out=fitz.open()
    out.insert_pdf(a,from_page=0,to_page=3)
    for idx,page in enumerate(out):
        # Original footer's page total is replaced, not duplicated.
        for region in page.search_for(f'{idx+1:02d} / 05'):
            page.add_redact_annot(region,fill=(1,1,1))
        # Footer may be stored as three separate words; use fixed bottom right bounds
        page.add_redact_annot(fitz.Rect(485,790,565,819),fill=(1,1,1));page.apply_redactions()
        page.insert_text((510,807),f'{idx+1:02d}  /  06',fontsize=9,fontname='hebo',color=(.08,.18,.27))
    out.insert_pdf(b);out.set_metadata({'title':'VehicleGPT | Updated technical report','author':'VehicleGPT team'});out.save(docs/'VehicleGPT_Report.pdf',garbage=4,deflate=True);out.close();a.close();b.close()
    a=fitz.open(docs/'original/VehicleGPT_Slides.pdf');b=fitz.open(t/'slides.pdf');out=fitz.open()
    for i in range(8):
        if i==5:out.insert_pdf(b,from_page=0,to_page=0)
        elif i==7:out.insert_pdf(b,from_page=1,to_page=1)
        else:out.insert_pdf(a,from_page=i,to_page=i)
    out.set_metadata({'title':'VehicleGPT | Eight-slide updated presentation','author':'VehicleGPT team'});out.save(docs/'VehicleGPT_Slides.pdf',garbage=4,deflate=True);out.close();a.close();b.close()
print('Refreshed 6-page report and 8-slide PDF, originals preserved.')
