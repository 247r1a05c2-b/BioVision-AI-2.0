"""Train one scratch ResNet18 classifier for a single BioVision domain.

Expected layout:
data/<domain>/{train,val,test}/<class_name>/*.(jpg|jpeg|png|webp)

No disease weights are bundled. Each run writes a checkpoint and metrics
only after a real labelled dataset has been supplied.
"""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support

def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def main() -> None:
    p=argparse.ArgumentParser()
    p.add_argument("--domain",choices=["plant","human","animal"],required=True)
    p.add_argument("--data",default="data")
    p.add_argument("--output",default="models")
    p.add_argument("--epochs",type=int,default=15)
    p.add_argument("--batch-size",type=int,default=16)
    p.add_argument("--lr",type=float,default=0.001)
    p.add_argument("--image-size",type=int,default=224)
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    seed_everything(args.seed)
    root=Path(args.data)/args.domain
    required=[root/"train",root/"val",root/"test"]
    missing=[str(x) for x in required if not x.is_dir()]
    if missing: raise SystemExit("Missing dataset folders: "+", ".join(missing))
    train_tf=transforms.Compose([transforms.Resize((args.image_size,args.image_size)),transforms.RandomHorizontalFlip(),transforms.RandomRotation(12),transforms.ColorJitter(brightness=.15,contrast=.15,saturation=.12),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    eval_tf=transforms.Compose([transforms.Resize((args.image_size,args.image_size)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    train_ds=datasets.ImageFolder(required[0],transform=train_tf)
    val_ds=datasets.ImageFolder(required[1],transform=eval_tf)
    test_ds=datasets.ImageFolder(required[2],transform=eval_tf)
    if len(train_ds.classes)<2: raise SystemExit("At least two class folders are required.")
    if train_ds.classes!=val_ds.classes or train_ds.classes!=test_ds.classes:
        raise SystemExit("Train, val and test must contain exactly the same class folders.")
    counts={c:sum(1 for _,y in train_ds.samples if y==i) for i,c in enumerate(train_ds.classes)}
    if min(counts.values())<2: raise SystemExit("Each class needs at least 2 training images; more are strongly recommended.")
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader=DataLoader(train_ds,batch_size=args.batch_size,shuffle=True,num_workers=0)
    val_loader=DataLoader(val_ds,batch_size=args.batch_size,shuffle=False,num_workers=0)
    test_loader=DataLoader(test_ds,batch_size=args.batch_size,shuffle=False,num_workers=0)
    # Train from random initialization: no pretrained disease model or external weights.
    model=models.resnet18(weights=None)
    model.fc=nn.Linear(model.fc.in_features,len(train_ds.classes))
    model.to(device)
    criterion=nn.CrossEntropyLoss()
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    best=-1.0; out=Path(args.output)/args.domain; out.mkdir(parents=True,exist_ok=True)
    best_path=out/"best_model.pt"
    for epoch in range(args.epochs):
        model.train(); running=0.0
        for x,y in train_loader:
            x,y=x.to(device),y.to(device); optimizer.zero_grad()
            loss=criterion(model(x),y); loss.backward(); optimizer.step(); running+=loss.item()*x.size(0)
        model.eval(); preds=[]; truths=[]
        with torch.no_grad():
            for x,y in val_loader:
                logits=model(x.to(device)); preds.extend(logits.argmax(1).cpu().tolist()); truths.extend(y.tolist())
        val_acc=accuracy_score(truths,preds) if truths else 0.0
        print(f"epoch {epoch+1}/{args.epochs} loss={running/max(1,len(train_ds)):.4f} val_accuracy={val_acc:.4f}")
        if val_acc>best:
            best=val_acc
            torch.save({"state_dict":model.state_dict(),"classes":train_ds.classes,"image_size":args.image_size,"architecture":"resnet18","domain":args.domain},best_path)
    checkpoint=torch.load(best_path,map_location=device,weights_only=False)
    model.load_state_dict(checkpoint["state_dict"]); model.eval()
    preds=[]; truths=[]
    with torch.no_grad():
        for x,y in test_loader:
            preds.extend(model(x.to(device)).argmax(1).cpu().tolist()); truths.extend(y.tolist())
    labels=list(range(len(train_ds.classes)))
    precision,recall,f1,_=precision_recall_fscore_support(truths,preds,labels=labels,zero_division=0)
    report=classification_report(truths,preds,labels=labels,target_names=train_ds.classes,output_dict=True,zero_division=0)
    metrics={"domain":args.domain,"classes":train_ds.classes,"train_images":len(train_ds),"validation_images":len(val_ds),"test_images":len(test_ds),"class_train_counts":counts,"test_accuracy":accuracy_score(truths,preds),"macro_precision":float(np.mean(precision)),"macro_recall":float(np.mean(recall)),"macro_f1":float(np.mean(f1)),"confusion_matrix":confusion_matrix(truths,preds,labels=labels).tolist(),"classification_report":report,"warning":"Metrics apply only to this supplied held-out dataset; they are not clinical/agricultural validation."}
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    print(json.dumps({k:metrics[k] for k in ("test_accuracy","macro_precision","macro_recall","macro_f1")},indent=2))
    print(f"Saved model: {best_path}\nSaved metrics: {out/'metrics.json'}")
if __name__=="__main__": main()
