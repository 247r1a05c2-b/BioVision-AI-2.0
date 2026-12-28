from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle
from reportlab.lib import colors

def build_report(title,source,metrics,screening=None,notes=None):
    buf=BytesIO(); doc=SimpleDocTemplate(buf,pagesize=A4,rightMargin=38,leftMargin=38,topMargin=38,bottomMargin=38)
    styles=getSampleStyleSheet(); story=[Paragraph("BioVision AI 2.0 — Research Report",styles["Title"]),Paragraph(title,styles["Heading2"]),Spacer(1,10)]
    story.append(Paragraph("Dataset source: "+str(source),styles["BodyText"]))
    story.append(Paragraph("This is an educational research output, not a medical diagnosis or clinically validated assessment.",styles["BodyText"]))
    story.append(Spacer(1,12))
    rows=[["Model","Accuracy","Precision","Recall","F1","ROC-AUC"],*[[k,*[f"{v.get(m,0):.3f}" for m in ["Accuracy","Precision","Recall","F1","ROC-AUC"]]] for k,v in metrics.items()]]
    t=Table(rows,repeatRows=1);t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#16395c")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.4,colors.grey),("FONTSIZE",(0,0),(-1,-1),8),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#edf3f8")])]))
    story += [t,Spacer(1,12)]
    if screening: story.append(Paragraph("Sample output: "+str(screening),styles["BodyText"]))
    if notes:
        story.append(Spacer(1,8));story.append(Paragraph("Notes: "+str(notes),styles["BodyText"]))
    doc.build(story);buf.seek(0);return buf.getvalue()
