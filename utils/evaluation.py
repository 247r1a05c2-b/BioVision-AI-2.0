"""Metrics from human-reviewed labels only. No synthetic or generated ground truth."""
from pathlib import Path
import csv, json
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
ROOT=Path(__file__).resolve().parents[1]
PATH=ROOT/'database'/'reviewed_labels.jsonl'

def add_review(domain,truth,prediction):
    PATH.parent.mkdir(exist_ok=True)
    row={'domain':domain,'truth':truth.strip(),'prediction':prediction.strip()}
    with PATH.open('a',encoding='utf-8') as f: f.write(json.dumps(row,ensure_ascii=False)+'\n')

def load_reviews():
    if not PATH.exists(): return []
    rows=[]
    for line in PATH.read_text(encoding='utf-8').splitlines():
        try:
            x=json.loads(line)
            if x.get('truth') and x.get('prediction') and x.get('domain') in {'plant','human','animal'}: rows.append(x)
        except Exception: pass
    return rows

def calculate_metrics(rows):
    if len(rows)<2: return None
    y=[x['truth'].strip().casefold() for x in rows]; p=[x['prediction'].strip().casefold() for x in rows]
    labels=sorted(set(y)|set(p))
    precision,recall,f1,support=precision_recall_fscore_support(y,p,labels=labels,average='macro',zero_division=0)
    per={label:{'precision':float(a),'recall':float(b),'f1':float(c),'support':int(d)} for label,a,b,c,d in zip(labels,*precision_recall_fscore_support(y,p,labels=labels,average=None,zero_division=0))}
    return {'sample_count':len(rows),'accuracy':float(accuracy_score(y,p)),'precision_macro':float(precision),'recall_macro':float(recall),'f1_macro':float(f1),'labels':labels,'confusion_matrix':confusion_matrix(y,p,labels=labels).tolist(),'per_class':per}

def export_reviews():
    import io
    out=io.StringIO(); w=csv.DictWriter(out,fieldnames=['domain','truth','prediction']); w.writeheader(); w.writerows(load_reviews()); return out.getvalue()
