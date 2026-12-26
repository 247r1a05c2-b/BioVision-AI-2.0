"""Optional trained classifier loader; PyTorch is imported only when a checkpoint exists."""
from pathlib import Path
import os
ROOT=Path(__file__).resolve().parents[1]
MODEL_DIR=Path(os.getenv("BIOVISION_MODEL_DIR",str(ROOT/"models")))

def predict_domain(image,domain,top_k=3):
    path=MODEL_DIR/domain/"best_model.pt"
    if not path.is_file():
        return {"available":False,"message":f"No trained {domain} checkpoint found. Train it using training/README.md."}
    try:
        import torch
        from torch import nn
        from torchvision import models,transforms
    except ImportError:
        return {"available":False,"message":"A trained checkpoint exists, but optional PyTorch dependencies are not installed in this runtime."}
    ck=torch.load(path,map_location="cpu",weights_only=False)
    classes=ck.get("classes",[])
    if not classes: return {"available":False,"message":"Checkpoint has no class labels."}
    model=models.resnet18(weights=None); model.fc=nn.Linear(model.fc.in_features,len(classes))
    model.load_state_dict(ck["state_dict"]); model.eval()
    size=int(ck.get("image_size",224))
    tf=transforms.Compose([transforms.Resize((size,size)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    x=tf(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad(): probs=torch.softmax(model(x),dim=1)[0]
    values,indices=torch.topk(probs,min(top_k,len(classes)))
    return {"available":True,"domain":domain,"model":"ResNet18 trained from scratch","scores":[{"class":classes[int(i)],"score":float(v)} for v,i in zip(values,indices)],"interpretation":"Uncalibrated model scores; not diagnostic probabilities or validated accuracy."}
