from __future__ import annotations
"""Optional deep-learning branches: ResNet18 for labelled images and LSTM for grouped signals.

Install requirements-deep-learning.txt to enable these functions. Training is local/CPU-safe
with conservative defaults. These are research baselines, not validated medical models.
"""
import io, zipfile
from pathlib import PurePosixPath
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError

def _torch():
    try:
        import torch
        from torch import nn
        from torch.utils.data import Dataset, DataLoader, random_split
        from torchvision import models, transforms
        return torch, nn, Dataset, DataLoader, random_split, models, transforms
    except ImportError as exc:
        raise RuntimeError("Deep learning dependencies are optional. Install with: pip install -r requirements-deep-learning.txt") from exc

def _image_members(raw, limit=1200):
    try: z=zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile as exc: raise ValueError("Upload a valid image ZIP.") from exc
    items=[]
    with z:
        for m in z.infolist():
            p=PurePosixPath(m.filename)
            if m.is_dir() or p.suffix.lower() not in {".jpg",".jpeg",".png",".webp"}: continue
            parts=[x for x in p.parts if x not in ("",".")]
            if len(parts)<2 or p.is_absolute() or ".." in p.parts: continue
            if m.file_size>15*1024*1024: continue
            try:
                with z.open(m) as fh, Image.open(fh) as im:
                    im=ImageOps.exif_transpose(im).convert("RGB")
                    if im.width*im.height>25_000_000: continue
                    items.append((im.copy(),parts[-2]))
            except (UnidentifiedImageError,OSError,Image.DecompressionBombError): continue
            if len(items)>limit: raise ValueError(f"Maximum {limit} images per training run.")
    labels=sorted({y for _,y in items})
    if len(labels)!=2: raise ValueError(f"ResNet baseline requires exactly two class folders; found {labels}.")
    counts={c:sum(y==c for _,y in items) for c in labels}
    if min(counts.values())<15: raise ValueError("At least 15 readable images per class are required for the ResNet + hybrid embedding baseline.")
    return items,labels,counts

def train_resnet18_zip(uploaded_zip, epochs=4, batch_size=16, image_size=160):
    torch,nn,Dataset,DataLoader,_,models,transforms=_torch()
    raw=uploaded_zip.getvalue() if hasattr(uploaded_zip,"getvalue") else uploaded_zip.read()
    if len(raw)>250*1024*1024: raise ValueError("Image ZIP exceeds 250 MB.")
    items,classes,counts=_image_members(raw)
    class ImageDS(Dataset):
        def __init__(self,rows,train):
            self.rows=rows
            self.tf=transforms.Compose(([transforms.RandomRotation(5)] if train else [])+[transforms.Resize((image_size,image_size)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
        def __len__(self): return len(self.rows)
        def __getitem__(self,i):
            im,label=self.rows[i]
            return self.tf(im),classes.index(label)
    rng=np.random.default_rng(42); indices=[]
    for c in classes:
        ids=np.array([i for i,(_,y) in enumerate(items) if y==c]); rng.shuffle(ids)
        cut=max(1,int(len(ids)*.2)); indices.extend((ids[cut:].tolist(),ids[:cut].tolist()))
    train_ids=indices[0]+indices[2]; val_ids=indices[1]+indices[3]
    train_rows=[items[i] for i in train_ids]; val_rows=[items[i] for i in val_ids]
    train_dl=DataLoader(ImageDS(train_rows,True),batch_size=batch_size,shuffle=True,num_workers=0)
    val_dl=DataLoader(ImageDS(val_rows,False),batch_size=batch_size,shuffle=False,num_workers=0)
    net=models.resnet18(weights=None); net.fc=nn.Linear(net.fc.in_features,2)
    device="cuda" if torch.cuda.is_available() else "cpu"; net.to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=2e-4,weight_decay=1e-4); lossfn=nn.CrossEntropyLoss()
    history=[]
    for epoch in range(max(1,min(int(epochs),20))):
        net.train(); total=correct=loss_sum=0
        for x,y in train_dl:
            x,y=x.to(device),y.to(device); opt.zero_grad(); logits=net(x); loss=lossfn(logits,y); loss.backward(); opt.step()
            loss_sum+=float(loss.item())*len(y); correct+=int((logits.argmax(1)==y).sum()); total+=len(y)
        net.eval(); vc=vt=0
        with torch.no_grad():
            for x,y in val_dl:
                x,y=x.to(device),y.to(device); logits=net(x); vc+=int((logits.argmax(1)==y).sum()); vt+=len(y)
        history.append({"epoch":epoch+1,"train_loss":loss_sum/max(total,1),"train_accuracy":correct/max(total,1),"validation_accuracy":vc/max(vt,1)})
    state={k:v.detach().cpu() for k,v in net.state_dict().items()}
    # Use learned CNN embeddings as inputs to the classical + four-qubit VQC comparison.
    hybrid_bundle=None
    try:
        from utils.hybrid_quantum import train_models
        feature_net=models.resnet18(weights=None); feature_net.load_state_dict(state); feature_net.fc=nn.Identity(); feature_net.eval()
        emb=[]; labs=[]
        feature_tf=ImageDS(train_rows,False)
        feature_dl=DataLoader(feature_tf,batch_size=batch_size,shuffle=False,num_workers=0)
        with torch.no_grad():
            for xb,yb in feature_dl:
                emb.extend(feature_net(xb).numpy()); labs.extend(yb.numpy())
        hybrid_bundle=train_models(pd.DataFrame(np.asarray(emb),columns=[f"resnet_embedding_{i}" for i in range(512)]),pd.Series([classes[int(i)] for i in labs]),steps=3)
    except Exception as exc:
        hybrid_error=str(exc)[:300]
    else: hybrid_error=""
    return {"kind":"resnet18","state_dict":state,"classes":classes,"image_size":image_size,"history":history,"counts":counts,"architecture":"ResNet18 trained from scratch + optional CNN-embedding classical/VQC fusion","device_used":device,"torch_version":torch.__version__,"hybrid_bundle":hybrid_bundle,"hybrid_error":hybrid_error}

def predict_resnet18(model_bundle,image):
    torch,nn,_,_,_,models,transforms=_torch()
    net=models.resnet18(weights=None); net.fc=nn.Linear(net.fc.in_features,2); net.load_state_dict(model_bundle["state_dict"]); net.eval()
    size=int(model_bundle["image_size"])
    tf=transforms.Compose([transforms.Resize((size,size)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    x=tf(ImageOps.exif_transpose(image).convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        logits=net(x); p=torch.softmax(logits,dim=1)[0].numpy()
    scores={c:float(v) for c,v in zip(model_bundle["classes"],p)}
    if model_bundle.get("hybrid_bundle") is not None:
        feature_net=models.resnet18(weights=None); feature_net.load_state_dict(model_bundle["state_dict"]); feature_net.fc=nn.Identity(); feature_net.eval()
        with torch.no_grad(): embedding=feature_net(x).numpy()
        hb=model_bundle["hybrid_bundle"]; xx=hb["preprocessor"].transform(pd.DataFrame(embedding,columns=hb["features"])).astype(float)
        for name,m in hb["models"].items(): scores["CNN embedding · "+name]=float(m.predict_proba(xx)[0,1])
        if hb.get("quantum_model") is not None:
            qx=np.pad(xx,((0,0),(0,max(0,4-xx.shape[1]))))[:,:4]; q=float(hb["quantum_model"].predict_proba(qx)[0])
            scores["CNN embedding · Quantum VQC"]=q
            scores["CNN embedding · Hybrid RF + VQC"]=.5*(scores.get("CNN embedding · Random Forest",q)+q)
    return scores

def train_lstm_csv(frame,target,group_column,time_column,feature_columns,epochs=12,sequence_length=32):
    torch,nn,_,_,_,_,_=_torch()
    if not group_column or not time_column or group_column not in frame or time_column not in frame: raise ValueError("Choose sequence/group and time-step columns.")
    if not feature_columns: raise ValueError("Select at least one numeric signal feature.")
    data=frame[[group_column,time_column,*feature_columns,target]].copy()
    for c in [*feature_columns,target]: data[c]=pd.to_numeric(data[c],errors="coerce")
    data=data.dropna(subset=[target,*feature_columns])
    labels=sorted(data[target].unique().tolist())
    if len(labels)!=2: raise ValueError("LSTM baseline currently supports exactly two numeric target labels.")
    groups=[]
    for gid,g in data.sort_values(time_column).groupby(group_column):
        if g[target].nunique()!=1: raise ValueError(f"Target label changes within sequence {gid}; supply one label per recording/patient.")
        arr=g[feature_columns].to_numpy(dtype=np.float32)
        if len(arr)<4: continue
        if len(arr)>sequence_length:
            idx=np.linspace(0,len(arr)-1,sequence_length).astype(int); arr=arr[idx]
        elif len(arr)<sequence_length:
            pad=np.repeat(arr[-1:, :],sequence_length-len(arr),axis=0); arr=np.concatenate([arr,pad])
        groups.append((arr,labels.index(g[target].iloc[0])))
    if len(groups)<30: raise ValueError("Need at least 30 independent labelled sequences after grouping.")
    group_class_counts=np.bincount([label for _,label in groups],minlength=2)
    if group_class_counts.min()<15: raise ValueError("Need at least 15 independent recordings per class for the grouped LSTM training split.")
    X=np.stack([x for x,_ in groups]); y=np.array([label for _,label in groups],dtype=np.int64)\n    rng=np.random.default_rng(42); tr=[]; va=[]
    for cls in (0,1):
        ids=np.flatnonzero(y==cls); rng.shuffle(ids); cut=max(1,int(len(ids)*.8)); tr.extend(ids[:cut].tolist()); va.extend(ids[cut:].tolist())
    tr=np.asarray(tr,dtype=int); va=np.asarray(va,dtype=int)
    if len(va)<2: raise ValueError("Need at least two held-out sequences across both classes.")
    X=np.stack([x for x,_ in groups]); y=np.array([y for _,y in groups],dtype=np.int64)
    mean=X[tr].mean(axis=(0,1),keepdims=True); std=X[tr].std(axis=(0,1),keepdims=True)+1e-6; X=np.clip((X-mean)/std,-8,8)
    xt=torch.tensor(X[tr],dtype=torch.float32); yt=torch.tensor(y[tr],dtype=torch.long)
    xv=torch.tensor(X[va],dtype=torch.float32); yv=torch.tensor(y[va],dtype=torch.long)
    class LSTMNet(nn.Module):
        def __init__(self,nf):
            super().__init__(); self.lstm=nn.LSTM(nf,48,batch_first=True,bidirectional=True); self.head=nn.Sequential(nn.Dropout(.25),nn.Linear(96,32),nn.ReLU(),nn.Linear(32,2))
        def forward(self,x):
            z,_=self.lstm(x); return self.head(z[:,-1,:])
    net=LSTMNet(len(feature_columns)); opt=torch.optim.AdamW(net.parameters(),lr=1e-3); lossfn=nn.CrossEntropyLoss(); history=[]
    for ep in range(max(1,min(int(epochs),60))):
        net.train(); opt.zero_grad(); logits=net(xt); loss=lossfn(logits,yt); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): acc=float((net(xv).argmax(1)==yv).float().mean())
        history.append({"epoch":ep+1,"train_loss":float(loss.item()),"validation_accuracy":acc})
    # The sequence representation is also evaluated by classical and quantum ML.
    hybrid_bundle=None; hybrid_error=""
    try:
        from utils.hybrid_quantum import train_models
        net.eval()
        with torch.no_grad(): embeddings=net.lstm(torch.tensor(X[tr],dtype=torch.float32))[0][:,-1,:].numpy()
        hybrid_bundle=train_models(pd.DataFrame(embeddings,columns=[f"lstm_embedding_{i}" for i in range(96)]),pd.Series([str(labels[i]) for i in y[tr]]),steps=3)
    except Exception as exc: hybrid_error=str(exc)[:300]
    return {"kind":"lstm","state_dict":{k:v.detach().cpu() for k,v in net.state_dict().items()},"classes":[str(x) for x in labels],"features":list(feature_columns),"sequence_length":sequence_length,"mean":mean.reshape(-1).tolist(),"std":std.reshape(-1).tolist(),"history":history,"n_sequences":len(groups),"architecture":"Bidirectional LSTM + optional sequence-embedding classical/VQC fusion","hybrid_bundle":hybrid_bundle,"hybrid_error":hybrid_error}

def predict_lstm_csv(model_bundle,frame,group_column,time_column):
    torch,nn,_,_,_,_,_=_torch()
    features=model_bundle["features"]; length=int(model_bundle["sequence_length"])
    class LSTMNet(nn.Module):
        def __init__(self,nf):
            super().__init__(); self.lstm=nn.LSTM(nf,48,batch_first=True,bidirectional=True); self.head=nn.Sequential(nn.Dropout(.25),nn.Linear(96,32),nn.ReLU(),nn.Linear(32,2))
        def forward(self,x):
            z,_=self.lstm(x); return self.head(z[:,-1,:])
    net=LSTMNet(len(features)); net.load_state_dict(model_bundle["state_dict"]); net.eval()
    output=[]
    for gid,g in frame.sort_values(time_column).groupby(group_column):
        arr=g[features].apply(pd.to_numeric,errors="coerce").dropna().to_numpy(dtype=np.float32)
        if not len(arr): continue
        if len(arr)>length: arr=arr[np.linspace(0,len(arr)-1,length).astype(int)]
        elif len(arr)<length: arr=np.concatenate([arr,np.repeat(arr[-1:,:],length-len(arr),axis=0)])
        arr=np.clip((arr-np.array(model_bundle["mean"]))/np.array(model_bundle["std"]),-8,8)
        with torch.no_grad():
            tx=torch.tensor(arr[None],dtype=torch.float32); probs=torch.softmax(net(tx),dim=1)[0].numpy(); embedding=net.lstm(tx)[0][:,-1,:].numpy()
        scores={c:float(v) for c,v in zip(model_bundle["classes"],probs)}
        hb=model_bundle.get("hybrid_bundle")
        if hb is not None:
            xx=hb["preprocessor"].transform(pd.DataFrame(embedding,columns=hb["features"])).astype(float)
            for name,m in hb["models"].items(): scores["LSTM embedding · "+name]=float(m.predict_proba(xx)[0,1])
            if hb.get("quantum_model") is not None:
                qx=np.pad(xx,((0,0),(0,max(0,4-xx.shape[1]))))[:,:4]; q=float(hb["quantum_model"].predict_proba(qx)[0])
                scores["LSTM embedding · Quantum VQC"]=q
                scores["LSTM embedding · Hybrid RF + VQC"]=.5*(scores.get("LSTM embedding · Random Forest",q)+q)
        output.append({"group":str(gid),"prediction":model_bundle["classes"][int(np.argmax(probs))],"scores":scores})
    return output

def gradcam_resnet18(model_bundle,image):
    """Return a normalized Grad-CAM overlay for the last ResNet18 convolution block."""
    torch,nn,_,_,_,models,transforms=_torch()
    net=models.resnet18(weights=None); net.fc=nn.Linear(net.fc.in_features,2); net.load_state_dict(model_bundle["state_dict"]); net.eval()
    activation={}; gradient={}
    def forward_hook(_,__,out): activation["v"]=out
    def backward_hook(_,gin,gout): gradient["v"]=gout[0]
    h1=net.layer4.register_forward_hook(forward_hook); h2=net.layer4.register_full_backward_hook(backward_hook)
    size=int(model_bundle["image_size"])
    tf=transforms.Compose([transforms.Resize((size,size)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    x=tf(ImageOps.exif_transpose(image).convert("RGB")).unsqueeze(0)
    net.zero_grad(); logits=net(x); cls=int(logits.argmax(1)); logits[0,cls].backward()
    weights=gradient["v"].mean(dim=(2,3),keepdim=True); cam=torch.relu((weights*activation["v"]).sum(dim=1,keepdim=True))
    cam=torch.nn.functional.interpolate(cam,size=(size,size),mode="bilinear",align_corners=False)[0,0]
    cam=cam.detach().numpy(); cam=(cam-cam.min())/(cam.max()-cam.min()+1e-8)
    h1.remove(); h2.remove()
    return cam,model_bundle["classes"][cls]
