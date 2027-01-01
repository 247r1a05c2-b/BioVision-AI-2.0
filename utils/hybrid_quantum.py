from __future__ import annotations
"""Classical and hybrid quantum-classical tabular disease research pipeline."""
from time import perf_counter
import numpy as np
import pandas as pd
import pennylane as qml
from pennylane import numpy as pnp
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

def load_dataset(name):
    if name == "Breast Cancer (Wisconsin Diagnostic)":
        d = load_breast_cancer(as_frame=True)
        return d.data.copy(), pd.Series(d.target).map({0:"malignant",1:"benign"}), "Wisconsin Diagnostic Breast Cancer · scikit-learn public mirror"
    ids = {"Heart Disease (UCI)":45, "Diabetes Health Indicators (UCI)":891}
    if name not in ids: raise ValueError("Choose a supported public dataset or upload a CSV.")
    try:
        from ucimlrepo import fetch_ucirepo
        d = fetch_ucirepo(id=ids[name])
        X = d.data.features.select_dtypes(include=[np.number]).copy()
        y = d.data.targets.iloc[:,0]
        valid = y.notna()
        X, y = X.loc[valid], y.loc[valid]
        if name.startswith("Heart Disease"):
            y = (pd.to_numeric(y,errors="coerce").fillna(0)>0).astype(int)
        elif pd.to_numeric(y,errors="coerce").nunique(dropna=True)>2:
            y = (pd.to_numeric(y,errors="coerce").fillna(0)>0).astype(int)
        y = pd.Series(y).astype(str)
        if X.empty or y.nunique()!=2: raise ValueError("Dataset target is not binary.")
        if len(X)>1800:
            frame=X.copy(); frame["__y__"]=y.to_numpy()
            frame=frame.groupby("__y__",group_keys=False).apply(lambda g:g.sample(min(len(g),900),random_state=42)).reset_index(drop=True)
            y=frame.pop("__y__").astype(str); X=frame
        return X.reset_index(drop=True),y.reset_index(drop=True),f"UCI Machine Learning Repository · dataset ID {ids[name]}"
    except Exception as exc:
        raise RuntimeError(f"Could not retrieve {name} from UCI. Check network or upload a licensed CSV. No synthetic data is substituted. Details: {str(exc)[:220]}") from exc

class QuantumClassifier:
    """Four-qubit variational classifier on PennyLane's classical simulator."""
    def __init__(self,steps=5,max_train_samples=48):
        self.steps=max(1,min(int(steps),8)); self.weights=None; self.max_train_samples=max_train_samples
        self._build_circuit()
    def _build_circuit(self):
        self.dev=qml.device("default.qubit",wires=4)
        @qml.qnode(self.dev,interface="autograd")
        def circuit(x,w):
            qml.AngleEmbedding(x,wires=range(4),rotation="Y")
            qml.BasicEntanglerLayers(w,wires=range(4))
            return qml.expval(qml.PauliZ(0))
        self.circuit=circuit
    def __getstate__(self):
        state=self.__dict__.copy()
        state.pop("dev",None); state.pop("circuit",None)
        return state
    def __setstate__(self,state):
        self.__dict__.update(state)
        self._build_circuit()
    def fit(self,X,y):
        X=np.asarray(X,dtype=float); y=np.asarray(y,dtype=int)
        if X.ndim!=2 or X.shape[1]!=4 or len(X)!=len(y) or len(y)<8 or len(np.unique(y))!=2:
            raise ValueError("VQC requires four features, two classes and at least eight training rows.")
        rng=np.random.default_rng(27); chosen=[]
        for label in (0,1):
            ids=np.flatnonzero(y==label)
            if len(ids)<2: raise ValueError("Both classes need at least two rows.")
            chosen.extend(rng.choice(ids,size=min(self.max_train_samples//2,len(ids)),replace=False).tolist())
        Xq=pnp.array(np.clip(X[np.asarray(chosen)],-3,3),requires_grad=False)
        target=pnp.array(1.0-2.0*y[np.asarray(chosen)],requires_grad=False)
        self.weights=pnp.array(.02*rng.standard_normal((2,4)),requires_grad=True)
        opt=qml.AdamOptimizer(stepsize=.045)
        def loss(w):
            return pnp.mean((pnp.stack([self.circuit(row,w) for row in Xq])-target)**2)
        for _ in range(self.steps): self.weights=opt.step(loss,self.weights)
        return self
    def predict_proba(self,X):
        if self.weights is None: raise RuntimeError("Fit the VQC first.")
        out=[]
        for row in np.asarray(X,dtype=float):
            exp=float(self.circuit(np.clip(row,-3,3),self.weights))
            out.append(np.clip((1-exp)/2,0,1))
        return np.asarray(out)

def _metrics(y,p):
    from sklearn.metrics import roc_auc_score
    pred=(np.asarray(p)>=.5).astype(int)
    try: auc=float(roc_auc_score(y,p))
    except Exception: auc=float("nan")
    return {"Accuracy":float(accuracy_score(y,pred)),"Precision":float(precision_score(y,pred,zero_division=0)),
            "Recall":float(recall_score(y,pred,zero_division=0)),"F1":float(f1_score(y,pred,zero_division=0)),"ROC-AUC":auc}

def train_models(X,y,steps=5,test_df=None,target_column=None):
    X=pd.DataFrame(X).copy().apply(pd.to_numeric,errors="coerce")
    y=pd.Series(y).astype("string")
    valid=y.notna() & X.notna().any(axis=1)
    X,y=X.loc[valid].reset_index(drop=True),y.loc[valid].astype(str).reset_index(drop=True)
    enc=LabelEncoder(); labels=enc.fit_transform(y)
    if len(enc.classes_)!=2: raise ValueError("Only binary classification (two target labels) is supported.")
    if len(X)<24 or min(np.bincount(labels))<8: raise ValueError("Provide at least 24 labelled rows and eight examples per class.")
    if test_df is None:
        Xtr,Xte,ytr,yte=train_test_split(X,labels,test_size=.25,random_state=42,stratify=labels)
        split="Stratified 75/25 hold-out split"
    else:
        if not target_column or target_column not in test_df: raise ValueError("Testing CSV must include the selected target column.")
        missing=[c for c in X.columns if c not in test_df]
        if missing: raise ValueError("Testing CSV missing features: "+", ".join(missing))
        Xtr,ytr=X,labels
        Xte=test_df[list(X.columns)].apply(pd.to_numeric,errors="coerce")
        raw=test_df[target_column].astype("string"); ok=raw.notna() & Xte.notna().any(axis=1)
        Xte=Xte.loc[ok].reset_index(drop=True); raw=raw.loc[ok].astype(str).reset_index(drop=True)
        if set(raw)-set(enc.classes_): raise ValueError("Testing CSV contains labels absent from training data.")
        yte=enc.transform(raw)
        if len(Xte)<8 or len(np.unique(yte))!=2: raise ValueError("Independent test data needs eight rows and both classes.")
        split="Independent user-provided testing CSV"
    prep=Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler()),("select",SelectKBest(f_classif,k=min(4,X.shape[1])))])
    A=prep.fit_transform(Xtr,ytr).astype(float); B=prep.transform(Xte).astype(float)
    selected=list(np.asarray(X.columns)[prep.named_steps["select"].get_support()])
    Aq=np.pad(A,((0,0),(0,max(0,4-A.shape[1]))))[:,:4]
    Bq=np.pad(B,((0,0),(0,max(0,4-B.shape[1]))))[:,:4]
    models={"Logistic Regression":LogisticRegression(max_iter=1200,class_weight="balanced"),
            "Random Forest":RandomForestClassifier(n_estimators=160,max_depth=9,class_weight="balanced",random_state=42),
            "SVM":SVC(probability=True,class_weight="balanced",random_state=42)}
    start=perf_counter(); probs={}; metrics={}
    for name,model in models.items():
        model.fit(A,ytr); probs[name]=model.predict_proba(B)[:,1]; metrics[name]=_metrics(yte,probs[name])
    qmodel=None; qerror=None; qtime=0.0
    try:
        qstart=perf_counter(); qmodel=QuantumClassifier(steps).fit(Aq,ytr)
        qp=qmodel.predict_proba(Bq); qtime=perf_counter()-qstart
        probs["Quantum VQC"]=qp; probs["Hybrid RF + VQC"]=.5*probs["Random Forest"]+.5*qp
        metrics["Quantum VQC"]=_metrics(yte,qp); metrics["Hybrid RF + VQC"]=_metrics(yte,probs["Hybrid RF + VQC"])
    except Exception as exc: qerror=str(exc)[:400]
    return {"source":"User-provided CSV" if test_df is not None else "Dataset supplied to training pipeline",
            "split_label":split,"n_rows":len(X),"n_train":len(Xtr),"n_test":len(Xte),"features":list(X.columns),
            "selected_features":selected,"classes":list(enc.classes_),"preprocessor":prep,"models":models,
            "quantum_model":qmodel,"quantum_error":qerror,"quantum_seconds":qtime,"total_seconds":perf_counter()-start,
            "X_test":Xte,"y_test":yte,"probabilities":probs,"metrics":metrics,"X_reference":X}
