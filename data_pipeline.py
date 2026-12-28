from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

DATASET_IDS={"Diabetes":891,"Heart Disease":45}
MAX_UCI_RECORDS=1600

def load_health_dataset(name):
    if name=="Breast Cancer":
        d=load_breast_cancer(as_frame=True)
        return d.data, pd.Series(d.target).map({0:"malignant",1:"benign"}), "Wisconsin Diagnostic Breast Cancer (scikit-learn mirror)"
    try:
        from ucimlrepo import fetch_ucirepo
        ds=fetch_ucirepo(id=DATASET_IDS[name])
        X=ds.data.features.select_dtypes(include=[np.number]).copy()
        y=ds.data.targets.iloc[:,0]
        if name=="Heart Disease":
            y=(pd.to_numeric(y,errors="coerce").fillna(0)>0).astype(int)
        valid=y.notna()
        X,y=X.loc[valid],y.loc[valid].astype(str)
        if X.empty or y.nunique()!=2:
            raise ValueError("Expected a usable binary target")
        if len(X)>MAX_UCI_RECORDS:
            frame=X.copy()
            frame["__target__"]=y.values
            per_class=max(1,MAX_UCI_RECORDS//y.nunique())
            frame=frame.groupby("__target__",group_keys=False).apply(
                lambda g:g.sample(min(len(g),per_class),random_state=42)
            ).reset_index(drop=True)
            y=frame.pop("__target__")
            X=frame
        return X.reset_index(drop=True),pd.Series(y).reset_index(drop=True),"UCI Machine Learning Repository (stratified sample)"
    except Exception as exc:
        seed=891 if name=="Diabetes" else 45
        X,y=make_classification(n_samples=1200,n_features=10,n_informative=6,n_redundant=2,weights=[.58,.42],random_state=seed)
        X=pd.DataFrame(X,columns=[f"feature_{i+1}" for i in range(X.shape[1])])
        y=pd.Series(y).map({0:"class 0",1:"class 1"})
        return X,y,"Synthetic demonstration fallback; UCI fetch unavailable: "+str(exc)[:160]

def prepare_dataset(X,y):
    enc=LabelEncoder()
    labels=enc.fit_transform(pd.Series(y).astype(str))
    if len(enc.classes_)!=2:
        raise ValueError("This prototype currently requires binary classification.")
    Xtr,Xte,ytr,yte=train_test_split(X,labels,test_size=.25,random_state=42,stratify=labels)
    prep=Pipeline([
        ("imputer",SimpleImputer(strategy="median")),
        ("scaler",StandardScaler()),
        ("select",SelectKBest(f_classif,k=min(4,X.shape[1])))
    ])
    a=prep.fit_transform(Xtr,ytr)
    b=prep.transform(Xte)
    selected=prep.named_steps["select"].get_support()
    features=list(np.asarray(X.columns)[selected])
    return a.astype(float),b.astype(float),ytr,yte,prep,enc,features
