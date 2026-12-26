"""Compute metrics from a frozen, independently labelled benchmark CSV.

CSV columns: image_id, group_id, domain, split, true_label, predicted_label,
reviewer_id, adjudicated, source_id. Only split=test, adjudicated=true rows count.
"""
from __future__ import annotations
import argparse, csv, json
from collections import defaultdict

def main():
    p=argparse.ArgumentParser()
    p.add_argument("csv_path")
    p.add_argument("--output",default="benchmark_metrics.json")
    args=p.parse_args()
    rows=[]
    with open(args.csv_path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r.get("split","").lower()=="test" and r.get("adjudicated","").lower() in {"true","1","yes"}:
                if not all(r.get(k,"").strip() for k in ("image_id","group_id","domain","true_label","predicted_label","reviewer_id","source_id")):
                    raise SystemExit("A test row is missing required provenance fields.")
                rows.append(r)
    if not rows: raise SystemExit("No adjudicated held-out test rows were found; no metrics computed.")
    # Guard against repeated source groups appearing under multiple split labels.
    groups=defaultdict(set)
    with open(args.csv_path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r.get("group_id"): groups[r["group_id"]].add(r.get("split",""))
    leaked=[g for g,s in groups.items() if len(s)>1]
    if leaked: raise SystemExit("Group leakage detected across splits: "+", ".join(leaked[:10]))
    labels=sorted({r["true_label"] for r in rows}|{r["predicted_label"] for r in rows})
    matrix={t:{p:0 for p in labels} for t in labels}
    for r in rows: matrix[r["true_label"]][r["predicted_label"]]+=1
    total=len(rows); correct=sum(matrix[x][x] for x in labels)
    per={}
    for label in labels:
        tp=matrix[label][label]
        fp=sum(matrix[t][label] for t in labels if t!=label)
        fn=sum(matrix[label][p] for p in labels if p!=label)
        precision=tp/(tp+fp) if tp+fp else 0.0
        recall=tp/(tp+fn) if tp+fn else 0.0
        f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
        per[label]={"precision":precision,"recall":recall,"f1":f1,"support":sum(matrix[label].values())}
    result={"status":"measured_on_supplied_test_manifest","n_test":total,"accuracy":correct/total,"precision_macro":sum(x["precision"] for x in per.values())/len(labels),"recall_macro":sum(x["recall"] for x in per.values())/len(labels),"f1_macro":sum(x["f1"] for x in per.values())/len(labels),"labels":labels,"confusion_matrix":matrix,"per_class":per,"domains":sorted({r["domain"] for r in rows}),"source_ids":sorted({r["source_id"] for r in rows}),"reviewers":sorted({r["reviewer_id"] for r in rows}),"warning":"These are only as reliable as the independent labels, split design and model predictions in the supplied CSV."}
    with open(args.output,"w",encoding="utf-8") as f: json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()
