from datetime import datetime
import io
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RImage
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm

def build_pdf(pil_image, domain, result):
    out=io.BytesIO(); doc=SimpleDocTemplate(out,pagesize=A4,rightMargin=1.6*cm,leftMargin=1.6*cm,topMargin=1.5*cm,bottomMargin=1.5*cm)
    styles=getSampleStyleSheet(); story=[Paragraph('BioVision AI 2.0 — Image Review',styles['Title']),Paragraph(f"Domain: {domain.title()} · Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",styles['Normal']),Spacer(1,10)]
    if pil_image:
        b=io.BytesIO(); pil_image.thumbnail((900,700)); pil_image.save(b,format='JPEG'); b.seek(0); story.append(RImage(b,width=10*cm,height=7*cm,kind='proportional')); story.append(Spacer(1,8))
    story.append(Paragraph(f"Image relevant: {result.get('image_relevant')} · Quality: {result.get('image_quality')}",styles['Heading2']))
    story.append(Paragraph(result.get('verification_reason',''),styles['BodyText']))
    for heading,key in [('Visible observations','visible_observations'),('Possible findings (not a diagnosis)','possible_findings'),('Recommended next steps','recommended_next_steps'),('Limitations','limitations')]:
        story.append(Paragraph(heading,styles['Heading3'])); values=result.get(key,[])
        if key=='possible_findings': values=[f"{x.get('name','')} — {x.get('supporting_visual_evidence','')} Caution: {x.get('caution','')}" for x in values if isinstance(x,dict)]
        safe=[str(x).replace('&','&amp;').replace('<','&lt;').replace('>','&gt;') for x in values]
        story.append(Paragraph('<br/>'.join('• '+x for x in safe) or 'Not available',styles['BodyText']))
    story.append(Paragraph('RAG references: '+', '.join(result.get('used_reference_ids',[])),styles['BodyText']))
    story.append(Spacer(1,12)); story.append(Paragraph('Important: Gemini output is not a calibrated probability or confirmed diagnosis. This educational tool does not replace a clinician, veterinarian, or agricultural specialist.',styles['Italic']))
    doc.build(story); return out.getvalue()
