from __future__ import annotations
import time, warnings
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from quantum_engine import QuantumClassifier

warnings.filterwarnings("ignore")
st.set_page_config(page_title="BioVision AI 2.0 | Hybrid Quantum Health", page_icon="🧬", layout="wide")
st.markdown("""
<style>
.stApp{background:radial-gradient(circle at 12% 0%,#17365d 0,#081426 38%,#050b16 100%);color:#edf5ff}
[data-testid="stSidebar"]{background:#0b1a2e;border-right:1px solid #24496d}
.block-container{max-width:1450px;padding-top:1.5rem}
.hero{padding:28px 32px;border:1px solid #2c5b87;border-radius:22px;background:linear-gradient(110deg,#102b4b,#10203b 65%,#102f50);box-shadow:0 18px 55px #0005}
.hero h1{font-size:2.35rem;margin:0;color:#fff}.hero p{color:#b8d2ee;margin:.5rem 0 0;font-size:1.05rem}
.kpi{background:#102540;border:1px solid #294d72;border-radius:15px;padding:16px}.kpi small{color:#9eb9d6}.kpi h2{margin:5px 0 0;color:#fff}
div[data-testid="stMetric"]{background:#102540;border:1px solid #294d72;padding:12px;border-radius:12px}
.stButton>button[kind="primary"]{background:#1479c9;border:0}
</style>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def load_dataset(name: str):
    try:
        from ucimlrepo import fetch_ucirepo
        ids={"Diabetes":891,"Heart Disease":45,"Breast Cancer":17}
        ds=fetch_ucirepo(id=ids[name])
        X=ds.data.features.copy()
        y=ds.data.targets.iloc[:,0].copy()
        X=X.select_dtypes(include=[np.number]).replace([np.inf,-np.inf],np.nan)
        if name=="Heart Disease":
            y=(pd.to_numeric(y,errors="coerce").fillna(0)>0).astype(int)
        else:
            y=y.astype(str)
        valid=y.notna()
        X,y=X.loc[valid],y.loc[valid]
        if len(X)>6000:
            combined=X.copy()
            combined["__target__"]=y.values
            per_class=max(1,6000//combined["__target__"].nunique())
            combined=combined.groupby("__target__",group_keys=False).apply(
                lambda g:g.sample(min(len(g),per_class),random_state=42)
            ).reset_index(drop=True)
            y=combined.pop("__target__")
            X=combined
        return X.reset_index(drop=True),pd.Series(y).reset_index(drop=True),"UCI Machine Learning Repository"
    except Exception:
        if name=="Breast Cancer":
            raw=load_breast_cancer(as_frame=True)
            return raw.data,pd.Series(raw.target).map({0:"malignant",1:"benign"}),"Scikit-learn Wisconsin Diagnostic Breast Cancer dataset"
        seed={"Diabetes":31,"Heart Disease":45}[name]
        X,y=make_classification(n_samples=1600,n_features=12,n_informative=7,n_redundant=2,
                                weights=[.58,.42],class_sep=.85,random_state=seed)
        X=pd.DataFrame(X,columns=[f"clinical_feature_{i+1}" for i in range(X.shape[1])])
        return X,pd.Series(y).map({0:"lower-risk sample",1:"higher-risk sample"}),"Synthetic demonstration data (UCI unavailable)"

def score_model(y,p):
    pred=(p>=.5).astype(int)
    try: auc=roc_auc_score(y,p)
    except Exception: auc=0.0
    return {"Accuracy":accuracy_score(y,pred),"Precision":precision_score(y,pred,zero_division=0),
            "Recall":recall_score(y,pred,zero_division=0),"F1":f1_score(y,pred,zero_division=0),"ROC-AUC":auc}

def prepare_data(X,y):
    enc=LabelEncoder()
    yv=enc.fit_transform(y.astype(str))
    if len(enc.classes_)!=2:
        yv=(yv>0).astype(int); classes=["Class 0","Class 1"]
    else: classes=list(enc.classes_)
    Xtr,Xte,ytr,yte=train_test_split(X,yv,test_size=.25,random_state=42,stratify=yv)
    prep=Pipeline([("imputer",SimpleImputer(strategy="median")),
                   ("scale",StandardScaler()),
                   ("select",SelectKBest(score_func=f_classif,k=min(4,X.shape[1])))])
    return (prep.fit_transform(Xtr,ytr).astype(float),prep.transform(Xte).astype(float),
            ytr.astype(int),yte.astype(int),prep,classes)

@st.cache_resource(show_spinner=False)
def train_models(name,steps):
    X,y,source=load_dataset(name)
    Xtr,Xte,ytr,yte,prep,classes=prepare_data(X,y)
    models={"Logistic Regression":LogisticRegression(max_iter=1200,class_weight="balanced"),
            "Random Forest":RandomForestClassifier(n_estimators=140,max_depth=8,class_weight="balanced",random_state=42),
            "SVM":SVC(probability=True,kernel="rbf",class_weight="balanced",random_state=42)}
    fitted,probs,metrics={},{},{}
    for label,model in models.items():
        model.fit(Xtr,ytr); p=model.predict_proba(Xte)[:,1]
        fitted[label]=model;probs[label]=p;metrics[label]=score_model(yte,p)
    qmodel=QuantumClassifier(n_qubits=Xtr.shape[1],steps=steps)
    start=time.time();qmodel.fit(Xtr,ytr);qtime=time.time()-start
    qp=qmodel.predict_proba(Xte)
    probs["Quantum VQC"]=qp;metrics["Quantum VQC"]=score_model(yte,qp)
    probs["Hybrid (RF + VQC)"]=.5*probs["Random Forest"]+.5*qp
    metrics["Hybrid (RF + VQC)"]=score_model(yte,probs["Hybrid (RF + VQC)"])
    return {"X":X,"source":source,"Xtest":Xte,"ytest":yte,"classes":classes,"models":fitted,
            "qmodel":qmodel,"probabilities":probs,"metrics":metrics,"qtime":qtime}

def main():
    st.markdown('<div class="hero"><h1>🧬 BioVision AI 2.0</h1><p>Hybrid Quantum Machine Learning Platform for Early Disease Detection · Research prototype</p></div>',unsafe_allow_html=True)
    with st.sidebar:
        st.markdown("## Platform navigation")
        page=st.radio("Open module",["Overview","Disease Screening","Quantum Lab","Model Evaluation","Data & Methodology"])
        disease=st.selectbox("Disease dataset",["Diabetes","Heart Disease","Breast Cancer"])
        steps=st.slider("Quantum training iterations",5,40,15,5)
        st.caption("PennyLane state-vector simulator · no quantum hardware required")
        if st.button("Retrain models",type="primary",use_container_width=True): train_models.clear()
    if page=="Overview":
        st.subheader("Research platform overview")
        cols=st.columns(4)
        for col,val,label in zip(cols,["3","3","1","1"],["Disease datasets","Classical baselines","Quantum VQC","Hybrid model"]):
            col.markdown(f'<div class="kpi"><small>{label}</small><h2>{val}</h2></div>',unsafe_allow_html=True)
        st.markdown("### End-to-end workflow")
        for i,txt in enumerate(["Public dataset collection","Cleaning, imputation and normalization","Four-feature selection for quantum encoding","Classical ML and variational quantum circuit","Hybrid score fusion","Held-out evaluation and dashboard"]):
            st.info(f"**{i+1}.** {txt}")
        st.markdown("### Research modules")
        st.write("Diabetes risk classification · Heart disease classification · Breast tumour benign/malignant classification")
        st.warning("Educational research only. Outputs are not diagnoses and must not be used to make treatment decisions.")
        return
    with st.spinner("Loading the dataset and training classical and quantum models. The first run may take a few minutes..."):
        try: result=train_models(disease,steps)
        except Exception as exc:
            st.error(f"Training error: {exc}")
            st.info("Please retry. The app needs internet access for UCI dataset retrieval; the breast-cancer and synthetic fallbacks are built in.")
            return
    if page=="Disease Screening":
        st.subheader(f"{disease} · Sample screening")
        st.caption(f"Data source: {result['source']} · Held-out test records: {len(result['ytest'])}")
        st.info("Choose an unseen test record to compare experimental model outputs. Scores are not clinically calibrated.")
        idx=st.slider("Held-out sample index",0,len(result["ytest"])-1,0)
        sample=result["Xtest"][idx:idx+1]
        rf=float(result["models"]["Random Forest"].predict_proba(sample)[0,1])
        qv=float(result["qmodel"].predict_proba(sample)[0])
        hybrid=.5*rf+.5*qv
        c1,c2,c3=st.columns(3);c1.metric("Random Forest",f"{rf:.1%}");c2.metric("Quantum VQC",f"{qv:.1%}");c3.metric("Hybrid score",f"{hybrid:.1%}")
        fig=go.Figure(go.Bar(x=["Random Forest","Quantum VQC","Hybrid"],y=[rf,qv,hybrid],marker_color=["#3b82f6","#9b72cf","#21b88a"]))
        fig.update_layout(title="Positive-class model scores",yaxis_range=[0,1],template="plotly_dark")
        st.plotly_chart(fig,use_container_width=True)
        st.caption(f"Encoded classes: {result['classes']}. Confirm source label definitions before interpreting class 1.")
    elif page=="Quantum Lab":
        st.subheader("Variational Quantum Classifier")
        st.write("Four selected, scaled features are angle-encoded into four qubits. Trainable entangling layers transform the state, and a Pauli-Z expectation value is measured.")
        st.code("AngleEmbedding(features, rotation='Y')\nBasicEntanglerLayers(trainable_weights)\nMeasurement: expectation(PauliZ(0))",language="python")
        st.metric("Qubits",4);st.metric("Training iterations",steps);st.metric("Quantum training time",f"{result['qtime']:.2f} sec")
        st.success("Quantum circuit executed using PennyLane's local simulator.")
        st.caption("Simulation demonstrates hybrid quantum-classical computation; it does not demonstrate quantum advantage.")
    elif page=="Model Evaluation":
        st.subheader("Held-out test performance")
        frame=pd.DataFrame([{"Model":k,**v} for k,v in result["metrics"].items()]).set_index("Model")
        st.dataframe(frame.style.format("{:.3f}"),use_container_width=True)
        metric=st.selectbox("Metric chart",["Accuracy","Precision","Recall","F1","ROC-AUC"])
        st.plotly_chart(px.bar(frame.reset_index(),x="Model",y=metric,color="Model",title=f"{metric} comparison",template="plotly_dark"),use_container_width=True)
        chosen=st.selectbox("Confusion matrix",list(result["probabilities"]))
        pred=(result["probabilities"][chosen]>=.5).astype(int)
        cm=confusion_matrix(result["ytest"],pred)
        st.plotly_chart(px.imshow(cm,text_auto=True,x=["Predicted 0","Predicted 1"],y=["Actual 0","Actual 1"],title=chosen,template="plotly_dark"),use_container_width=True)
        st.download_button("Download metrics CSV",frame.to_csv().encode(),file_name=f"{disease.lower().replace(' ','_')}_metrics.csv",mime="text/csv")
    else:
        st.subheader("Dataset and methodology")
        st.write(f"**Source:** {result['source']}")
        st.write(f"**Records:** {len(result['X'])} · **Input features:** {result['X'].shape[1]} · **Quantum features:** 4")
        st.write("**Split:** stratified 75% training / 25% held-out testing, fixed random seed.")
        st.write("**Preprocessing:** median imputation, standard scaling, ANOVA feature selection.")
        st.write("**Classical models:** Logistic Regression, Random Forest, RBF SVM.")
        st.write("**Quantum model:** PennyLane VQC with angle embedding and trainable entangling layers.")
        st.write("**Hybrid model:** equal-weight average of Random Forest and VQC positive-class scores.")
        st.dataframe(result["X"].head(10),use_container_width=True)
        st.download_button("Download first 100 dataset rows",result["X"].head(100).to_csv(index=False).encode(),file_name="biovision_dataset_sample.csv",mime="text/csv")

if __name__=="__main__": main()
