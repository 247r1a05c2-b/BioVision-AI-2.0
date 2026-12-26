"""Download and split the 10 tomato classes from PlantVillage into ImageFolder folders.

PlantVillage's upstream Hugging Face version has train/test splits that preserve
leaf grouping. This script derives validation from upstream train and leaves
upstream test untouched. Install datasets and Pillow first.
"""
from pathlib import Path
import argparse,random
from datasets import load_dataset

CLASSES=[
 "Tomato___Bacterial_spot","Tomato___Early_blight","Tomato___healthy",
 "Tomato___Late_blight","Tomato___Leaf_Mold","Tomato___Septoria_leaf_spot",
 "Tomato___Spider_mites Two-spotted_spider_mite","Tomato___Target_Spot",
 "Tomato___Tomato_Yellow_Leaf_Curl_Virus","Tomato___Tomato_mosaic_virus"
]
def main():
 p=argparse.ArgumentParser()
 p.add_argument("--output",default="data/plant")
 p.add_argument("--validation-fraction",type=float,default=.15)
 p.add_argument("--seed",type=int,default=42)
 p.add_argument("--max-per-class",type=int,default=0,help="Optional cap for a quick smoke test; 0 means all.")
 a=p.parse_args()
 random.seed(a.seed); out=Path(a.output)
 print("Downloading PlantVillage from Hugging Face; first run may be large.")
 ds=load_dataset("mohanty/PlantVillage","color")
 train=ds["train"]; test=ds["test"]
 names=train.features["label"].names
 lookup={name:i for i,name in enumerate(names)}
 missing=[c for c in CLASSES if c not in lookup]
 if missing: raise SystemExit("Upstream class names differ; inspect label names: "+repr(names))
 def save_split(split,part):
  counts={c:0 for c in CLASSES}
  indices=[i for i,row in enumerate(split) if names[int(row["label"])] in CLASSES]
  if part=="train":
   random.shuffle(indices)
   val_indices=set()
   by_class={c:[] for c in CLASSES}
   for i in indices: by_class[names[int(split[i]["label"])]].append(i)
   for c,ids in by_class.items():
    n=max(1,int(len(ids)*a.validation_fraction))
    val_indices.update(ids[:n])
  else: val_indices=set()
  for i in indices:
   row=split[i]; label=names[int(row["label"])]
   subset="val" if i in val_indices else part
   if a.max_per_class and counts[label]>=a.max_per_class: continue
   folder=out/subset/label; folder.mkdir(parents=True,exist_ok=True)
   image=row["image"].convert("RGB")
   image.save(folder/f"{i:07d}.jpg",quality=95)
   counts[label]+=1
  return counts
 tr=save_split(train,"train"); te=save_split(test,"test")
 print("Finished. Train export counts (includes validation images):",tr)
 print("Test export counts:",te)
 print("Review data/plant and source licence/citation before training.")
if __name__=="__main__": main()
