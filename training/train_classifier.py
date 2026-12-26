"""Train a scratch ResNet18 for one BioVision domain using ImageFolder data."""
from __future__ import annotations
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets,transforms,models
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix,precision_recall_fscore_support

def main():
 p=argparse.ArgumentParser()
 p.add_argument("--domain",choices=["plant","human","animal"],required=True)
 p.add_argument("--data",default="data"); p.add_argument("--output",default="models")
 p.add_argument("--epochs",type=int,default=15); p.add_argument("--batch-size",type=int,default=16)
 p.add_argument("--lr",type=float,default=.001); p.add_argument("--image-size",type=int,default=224)
 p.add_argument("--seed",type=int,default=42); a=p.parse_args()
 random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
 root=Path(a.data)/a.domain; dirs=[root/"train",root/"val",root/"test"]
 if any(not d.is_dir() for d in dirs): raise SystemExit("Expected data/<domain>/{train,val,test}/<class> image folders.")
 norm=transforms.Normalize([.485,.456,.406],[.229,.224,.225])
 train_tf=transforms.Compose([transforms.Resize((a.image_size,a.image_size)),transforms.RandomHorizontalFlip(),transforms.RandomRotation(12),transforms.ColorJitter(.15,.15,.12),transforms.ToTensor(),norm])
 eval_tf=transforms.Compose([transforms.Resize((a.image_size,a.image_size)),transforms.ToTensor(),norm])
 tr=datasets.ImageFolder(dirs[0],transform=train_tf); va=datasets.ImageFolder(dirs[1],transform=eval_tf); te=datasets.ImageFolder(dirs[2],transform=eval_tf)
 if len(tr.classes)<2 or tr.classes!=va.classes or tr.classes!=te.classes: raise SystemExit("Train/val/test need the same 2+ class folders.")
 counts={c:sum(y==i for _,y in tr.samples) for i,c in enumerate(tr.classes)}
 if min(counts.values())<2: raise SystemExit("At least 2 training images per class required; substantially more are recommended.")
 device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
 tl=DataLoader(tr,batch_size=a.batch_size,shuffle=True,num_workers=0); vl=DataLoader(va,batch_size=a.batch_size,shuffle=False,num_workers=0); el=DataLoader(te,batch_size=a.batch_size,shuffle=False,num_workers=0)
 model=models.resnet18(weights=None); model.fc=nn.Linear(model.fc.in_features,len(tr.classes)); model.to(device)
 opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4); loss_fn=nn.CrossEntropyLoss()
 out=Path(a.output)/a.domain; out.mkdir(parents=True,exist_ok=True); best=-1; checkpoint_path=out/"best_model.pt"
 for epoch in range(a.epochs):
  model.train(); total=0
  for x,y in tl:
   x,y=x.to(device),y.to(device); opt.zero_grad(); loss=loss_fn(model(x),y); loss.backward(); opt.step(); total+=loss.item()*len(y)
  model.eval(); pp=[]; yy=[]
  with torch.no_grad():
   for x,y in vl: pp.extend(model(x.to(device)).argmax(1).cpu().tolist()); yy.extend(y.tolist())
  score=accuracy_score(yy,pp) if yy else 0
  print(f"epoch {epoch+1}/{a.epochs} loss={total/max(1,len(tr)):.4f} val_accuracy={score:.4f}")
  if score>best:
   best=score; torch.save({"state_dict":model.state_dict(),"classes":tr.classes,"image_size":a.image_size,"architecture":"resnet18","domain":a.domain},checkpoint_path)
 ck=torch.load(checkpoint_path,map_location=device,weights_only=False); model.load_state_dict(ck["state_dict"]); model.eval()
 pred=[]; truth=[]
 with torch.no_grad():
  for x,y in el: pred.extend(model(x.to(device)).argmax(1).cpu().tolist()); truth.extend(y.tolist())
 labels=list(range(len(tr.classes))); pr,re,f1,_=precision_recall_fscore_support(truth,pred,labels=labels,zero_division=0)
 metrics={"domain":a.domain,"classes":tr.classes,"train_images":len(tr),"validation_images":len(va),"test_images":len(te),"train_class_counts":counts,"test_accuracy":accuracy_score(truth,pred),"macro_precision":float(np.mean(pr)),"macro_recall":float(np.mean(re)),"macro_f1":float(np.mean(f1)),"confusion_matrix":confusion_matrix(truth,pred,labels=labels).tolist(),"classification_report":classification_report(truth,pred,labels=labels,target_names=tr.classes,output_dict=True,zero_division=0),"interpretation":"Held-out dataset metrics only; not clinical, veterinary or agricultural validation."}
 (out/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
 print(json.dumps({k:metrics[k] for k in ("test_accuracy","macro_precision","macro_recall","macro_f1")},indent=2))
 print("Saved",checkpoint_path,"and",out/"metrics.json")
if __name__=="__main__": main()
