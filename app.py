from __future__ import annotations
import os, time
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix
from data_pipeline import load_health_dataset,prepare_dataset
from quantum_engine import QuantumClassifier
from clinical_rag import LocalHealthRAG
from reporting import build_report
from custom_disease import train_uploaded_disease

st.set_page_config(page_title="BioVision AI 2.0 | Hybrid Quantum Health",page_icon="🧬",layout="wide")
st.markdown("""
<style>
.stApp{background:radial-gradient(circle at 10% 0%,#15385e 0,#081426 42%,#050b16 100%);color:#edf5ff}
[data-testid="stSidebar"]{background:#0b1a2e;border-right:1px solid #24496d}
.block-container{max-width:1480px;padding-top:1.2rem}
.hero{padding:26px 30px;border:1px solid #2c5b87;border-radius:20px;background:linear-gradient(110deg,#102b4b,#10203b 65%,#102f50)}
.hero h1{font-size:2.25rem;margin:0;color:white}.hero p{color:#b8d2ee;margin:.45rem 0 0}
div[data-testid="stMetric"]{background:#102540;border:1px solid #294d72;padding:12px;border-radius:12px}
</style>
""",unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def get_data(name): return load_health_dataset(name)

def score(y,p):
    pred=(p>=.5).astype(int)
    try: auc=roc_auc_score(y,p)
    except Exception: auc=0.0
    return {"Accuracy":accuracy_score(y,pred),"Precision":precision_score(y,pred,zero_division=0),
            "Recall":recall_score(y,pred,zero_division=0),"F1":f1_score(y,pred,zero_division=0),"ROC-AUC":auc}

@st.cache_resource(show_spinner=False)
def train_all(name,steps):
    X,y,source=get_data(name)
    Xtr,Xte,ytr,yte,prep,encoder,features=prepare_dataset(X,y)
    classical={"Logistic Regression":LogisticRegression(max_iter=1000,class_weight="balanced"),
               "Random Forest":RandomForestClassifier(n_estimators=150,max_depth=8,class_weight="balanced",random_state=42),
               "SVM":SVC(probability=True,class_weight="balanced",random_state=42)}
    fitted={}; probs={}; metrics={}
    for label,model in classical.items():
        model.fit(Xtr,ytr); fitted[label]=model
        probs[label]=model.predict_proba(Xte)[:,1]; metrics[label]=score(yte,probs[label])
    qmodel=QuantumClassifier(n_qubits=4,steps=steps)
    start=time.time();qmodel.fit(Xtr,ytr);qtime=time.time()-start
    probs["Quantum VQC"]=qmodel.predict_proba(Xte);metrics["Quantum VQC"]=score(yte,probs["Quantum VQC"])
    probs["Hybrid RF + VQC"]=.5*probs["Random Forest"]+.5*probs["Quantum VQC"]
    metrics["Hybrid RF + VQC"]=score(yte,probs["Hybrid RF + VQC"])
    return {"X":X,"y":y,"source":source,"Xtest":Xte,"ytest":yte,"prep":prep,"encoder":encoder,
            "features":features,"models":fitted,"quantum":qmodel,"probabilities":probs,"metrics":metrics,"qtime":qtime}

def gemini_rag_answer(question,contexts,api_key):
    if not api_key: return None
    try:
        from google import genai
        client=genai.Client(api_key=api_key)
        evidence="\\n\\n".join("Topic: "+x["topic"]+"\\nReference text: "+x["text"] for x in contexts)
        prompt=("Answer the user's general health-information question using only the supplied reference snippets. "
                "Do not diagnose, calculate individual risk, prescribe treatment, or contradict emergency guidance. "
                "Mention when the snippets are insufficient and advise a qualified clinician for personal medical decisions. "
                "Keep the answer concise.\\n\\nREFERENCE SNIPPETS:\\n"+evidence+"\\n\\nQUESTION: "+question)
        response=client.models.generate_content(model="gemini-2.5-flash",contents=prompt)
        return response.text
    except Exception as exc:
        return "Gemini could not answer; showing retrieved reference text instead. "+str(exc)

def gemini_image_review(image,api_key):
    if not api_key: return "Image review is disabled. Add a Gemini API key in the sidebar to enable an optional descriptive review."
    try:
        from google import genai
        from google.genai import types
        client=genai.Client(api_key=api_key)
        response=client.models.generate_content(model="gemini-2.5-flash",contents=[
            "Describe only visible, non-diagnostic features of this medical-related image. Do not diagnose, estimate disease probability, or recommend treatment. State image-quality limitations and advise professional review.",
            types.Part.from_bytes(data=image.getvalue(),mime_type=image.type or "image/jpeg")])
        return response.text or "No description returned."
    except Exception as exc: return "Image review could not run: "+str(exc)

def main():
    st.markdown('<div class="hero"><h1>🧬 BioVision AI 2.0</h1><p>Hybrid Quantum Machine Learning Platform for Early Disease Detection · Research prototype</p></div>',unsafe_allow_html=True)
    with st.sidebar:
        st.markdown("## Navigation")
        page=st.radio("Platform",["Overview","Add New Disease","Patient Screening","Quantum Lab","Model Evaluation","Explainability","AI Health Assistant","Image Review","Reports & Data"])
        custom_names=list(st.session_state.get("custom_diseases", {}).keys())
        disease=st.selectbox("Disease dataset",["Diabetes","Heart Disease","Breast Cancer"]+custom_names)
        steps=st.slider("Quantum training iterations",3,8,4,1,help="Lower values keep the free cloud demo responsive. Classical models still train on the full dataset split.")
        gemini_key=st.text_input("Optional Gemini API key",type="password",help="Used only for the optional image description. Not required for ML/RAG.")
        if st.button("Retrain models",type="primary",use_container_width=True): train_all.clear()
    if page=="Overview":
        st.subheader("Platform overview")
        cols=st.columns(4)
        for c,v,l in zip(cols,["3","3","1","1"],["Disease benchmark tasks","Classical baselines","Quantum VQC","Hybrid model"]):
            c.metric(l,v)
        st.markdown("### System workflow")
        st.info("Public dataset / patient inputs → preprocessing → feature selection → classical ML + quantum circuit → hybrid score fusion → evaluation, explanation and report.")
        st.markdown("### Research modules")
        st.write("Diabetes classification · Heart disease classification · Breast tumour benign/malignant classification")
        st.warning("This platform is not a medical device. Outputs are experimental model scores, not diagnoses or clinical risk estimates.")
        st.markdown("### Data governance")
        st.write("Use de-identified or synthetic test records only. Do not upload identifiable patient records.")
        return
    if page=="AI Health Assistant":
        st.subheader("Evidence-aware health information assistant")
        rag=LocalHealthRAG()
        question=st.text_area("Ask about screening, prevention or model limitations",placeholder="What does a screening test measure?")
        if st.button("Retrieve guidance",type="primary") and question.strip():
            answer,sources=rag.answer(question)
            generated=gemini_rag_answer(question,sources,gemini_key)
            st.write(generated if generated else answer)
            if not gemini_key: st.caption("Showing local RAG retrieval. Add a Gemini API key in the sidebar to generate a grounded LLM response.")
            st.markdown("**Retrieved knowledge sources**")
            for source in sources: st.caption(source["topic"]+" · retrieval similarity "+str(round(source["score"],3)))
        st.caption("Educational information only. For personal symptoms or treatment decisions, consult a qualified clinician.")
        return
    if page=="Image Review":
        st.subheader("Optional image description")
        st.warning("Image AI is not a validated diagnostic model. It will not identify disease or estimate malignancy.")
        upload=st.file_uploader("Upload a medical-related image (JPG/PNG)",type=["jpg","jpeg","png"])
        if upload:
            image=Image.open(upload).convert("RGB")
            st.image(image,caption="Uploaded image preview",use_container_width=True)
            if st.button("Describe visible image features"): st.write(gemini_image_review(upload,gemini_key))
        return
    if page=="Add New Disease":
        st.subheader("Add and train a new disease")
        st.write("Upload labelled CSV data. The target column must contain exactly two classes, such as Positive/Negative.")
        disease_name=st.text_input("Disease name",placeholder="e.g. Malaria")
        train_file=st.file_uploader("Training dataset (CSV)",type=["csv"],key="new_disease_train")
        test_file=st.file_uploader("Separate testing dataset (optional CSV)",type=["csv"],key="new_disease_test")
        if train_file:
            try:
                train_df=pd.read_csv(train_file)
                st.caption(f"Training data: {len(train_df)} rows · {len(train_df.columns)} columns")
                st.dataframe(train_df.head(8),use_container_width=True)
                target=st.selectbox("Target/output column",list(train_df.columns))
                numeric_cols=[c for c in train_df.columns if c!=target and pd.api.types.is_numeric_dtype(train_df[c])]
                features=st.multiselect("Input feature columns (numeric)",numeric_cols,default=numeric_cols[:min(8,len(numeric_cols))])
                test_df=pd.read_csv(test_file) if test_file else None
                if test_df is not None:
                    st.caption(f"Separate testing data: {len(test_df)} rows")
                if st.button("Train and add disease",type="primary",disabled=not disease_name.strip() or not features):
                    with st.spinner("Training classical and compatible quantum models..."):
                        try:
                            bundle=train_uploaded_disease(train_df,target,features,test_df,steps)
                            st.session_state.setdefault("custom_diseases",{})[disease_name.strip()]=bundle
                            st.session_state["custom_disease_columns"] = st.session_state.get("custom_disease_columns",{})
                            st.session_state["custom_disease_columns"][disease_name.strip()] = features
                            st.success(f"{disease_name.strip()} trained and added. Select it under Disease dataset and open Patient Screening.")
                            st.dataframe(pd.DataFrame(bundle["metrics"]).T.style.format("{:.3f}"),use_container_width=True)
                            st.caption("Evaluation: "+bundle["split_label"])
                            if bundle["quantum_error"]:
                                st.warning("Classical models trained; quantum model was skipped: "+bundle["quantum_error"])
                        except Exception as exc:
                            st.error("Could not train this dataset: "+str(exc))
            except Exception as exc:
                st.error("Could not read the CSV: "+str(exc))
        st.info("CSV requirements: one row per record, numeric input features, a labelled target column, and the same columns in the separate test CSV. This prototype currently supports binary classification.")
        return

    if disease in st.session_state.get("custom_diseases", {}) and page=="Patient Screening":
        bundle=st.session_state["custom_diseases"][disease]
        st.subheader(disease+" — experimental screening")
        st.warning("Research demonstration only. Not a medical diagnosis or calibrated risk estimate.")
        raw={}
        with st.form("custom_patient_features"):
            for feature in bundle["features"]:
                raw[feature]=st.number_input(feature,value=0.0,format="%.4f")
            submitted=st.form_submit_button("Run experimental screening",type="primary")
        if submitted:
            row=pd.DataFrame([{c:raw[c] for c in bundle["features"]}])
            transformed=bundle["prep"].transform(row)
            rf=float(bundle["models"]["Random Forest"].predict_proba(transformed)[0,1])
            q=float(bundle["quantum"].predict_proba(transformed)[0]) if bundle["quantum"] else None
            hybrid=(0.5*(rf+q)) if q is not None else rf
            cols=st.columns(3)
            cols[0].metric("Random Forest score",f"{rf:.1%}")
            if q is not None:
                cols[1].metric("Quantum VQC score",f"{q:.1%}")
                cols[2].metric("Hybrid score",f"{hybrid:.1%}")
            else:
                cols[1].metric("Predicted class",str(bundle["class_names"][int(rf>=0.5)]))
                cols[2].metric("Model", "Classical")
            st.caption("Experimental model scores only. They are not calibrated probabilities of disease.")
        return

    if disease in st.session_state.get("custom_diseases", {}) and page!="Patient Screening":
        bundle=st.session_state["custom_diseases"][disease]
        if page=="Model Evaluation":
            st.subheader(disease+" — uploaded dataset evaluation")
            st.caption("Evaluation method: "+bundle["split_label"])
            frame=pd.DataFrame(bundle["metrics"]).T
            st.dataframe(frame.style.format("{:.3f}"),use_container_width=True)
            metric=st.selectbox("Metric",["Accuracy","Precision","Recall","F1","ROC-AUC"],key="custom_metric")
            st.plotly_chart(px.bar(frame.reset_index(names="Model"),x="Model",y=metric,color="Model",template="plotly_dark"),use_container_width=True)
            model=st.selectbox("Confusion matrix model",list(bundle["probabilities"]),key="custom_cm_model")
            cm=confusion_matrix(bundle["ytest"],(bundle["probabilities"][model]>=0.5).astype(int))
            st.plotly_chart(px.imshow(cm,text_auto=True,template="plotly_dark",title=model+" confusion matrix"),use_container_width=True)
            return
        st.info("The selected custom disease is available in Patient Screening and Model Evaluation. Select one of the built-in datasets to use the other research modules.")
        return

    with st.spinner("Preparing a small quantum training batch and classical benchmarks. The first run may take a short moment..."):
        try: result=train_all(disease,steps)
        except Exception as exc:
            st.error("Model pipeline failed: "+str(exc));st.info("Try reducing quantum iterations or check the deployment logs.");return
    if page=="Patient Screening":
        st.subheader(disease+" — patient feature screening")
        st.caption("Dataset: "+result["source"]+" · holdout test records: "+str(len(result["ytest"])))
        st.warning("Research demonstration only. This does not diagnose disease, provide a calibrated risk estimate, or replace a clinician.")
        feature_cols=st.columns(2); raw={}
        defaults=result["X"][result["features"]].median(numeric_only=True)
        with st.form("patient_features"):
            for i,f in enumerate(result["features"]):
                raw[f]=feature_cols[i%2].number_input(f, value=float(defaults.get(f,0.0)),format="%.4f")
            submitted=st.form_submit_button("Run experimental screening",type="primary")
        if submitted:
            row=pd.DataFrame([{c:raw.get(c,0.0) for c in result["X"].columns}])
            # The pipeline expects original feature columns; unspecified columns use training medians.
            for c in result["X"].columns:
                if c not in row: row[c]=float(result["X"][c].median())
            row=row[result["X"].columns]
            transformed=result["prep"].transform(row)
            rf=float(result["models"]["Random Forest"].predict_proba(transformed)[0,1])
            q=float(result["quantum"].predict_proba(transformed)[0]); hybrid=.5*(rf+q)
            a,b,c=st.columns(3);a.metric("Random Forest score",f"{rf:.1%}");b.metric("Quantum VQC score",f"{q:.1%}");c.metric("Hybrid score",f"{hybrid:.1%}")
            st.caption("Scores refer to the encoded positive class: "+str(result["encoder"].classes_[1])+". They are not calibrated patient risk probabilities.")
            st.session_state["last_screen"]={"Random Forest":rf,"Quantum VQC":q,"Hybrid":hybrid}
    elif page=="Quantum Lab":
        st.subheader("Variational Quantum Classifier")
        st.write("Four selected numeric features are angle-encoded into four simulated qubits. Trainable entangling layers are optimized with a classical optimizer; Pauli-Z measurement supplies the model score.")
        st.code("AngleEmbedding(features, rotation='Y')\nBasicEntanglerLayers(trainable_weights)\nExpectation value: PauliZ(0)",language="python")
        a,b=st.columns(2);a.metric("Qubits",4);b.metric("Training duration",f"{result['qtime']:.2f} s")
        st.success("PennyLane local simulator executed successfully for this training run.")
        st.caption("A simulator is classical software that emulates quantum-circuit behaviour. This experiment does not establish quantum advantage.")
    elif page=="Model Evaluation":
        st.subheader("Held-out evaluation")
        st.caption("Stratified 75/25 split; metrics are from this dataset split only.")
        frame=pd.DataFrame(result["metrics"]).T
        st.dataframe(frame.style.format("{:.3f}"),use_container_width=True)
        metric=st.selectbox("Metric",["Accuracy","Precision","Recall","F1","ROC-AUC"])
        st.plotly_chart(px.bar(frame.reset_index(names="Model"),x="Model",y=metric,color="Model",template="plotly_dark",title=metric+" comparison"),use_container_width=True)
        model=st.selectbox("Confusion matrix model",list(result["probabilities"]))
        cm=confusion_matrix(result["ytest"],(result["probabilities"][model]>=.5).astype(int))
        st.plotly_chart(px.imshow(cm,text_auto=True,x=["Predicted 0","Predicted 1"],y=["Actual 0","Actual 1"],template="plotly_dark",title=model+" confusion matrix"),use_container_width=True)
        st.download_button("Download evaluation metrics CSV",frame.to_csv().encode(),file_name="biovision_metrics.csv",mime="text/csv")
    elif page=="Explainability":
        st.subheader("Model explainability")
        rf=result["models"]["Random Forest"]
        importance=getattr(rf,"feature_importances_",np.zeros(4))
        imp=pd.DataFrame({"Selected feature":result["features"],"Random Forest importance":importance})
        st.plotly_chart(px.bar(imp,x="Selected feature",y="Random Forest importance",template="plotly_dark",title="Random Forest feature importance"),use_container_width=True)
        st.write("Global feature importance summarizes the fitted forest; it is not causal evidence.")
        try:
            import shap
            explanation=shap.TreeExplainer(rf).shap_values(result["Xtest"][:min(80,len(result["Xtest"]))])
            if isinstance(explanation,list): values=np.asarray(explanation[1])
            else:
                values=np.asarray(explanation)
                if values.ndim==3: values=values[:,:,1]
            shap_frame=pd.DataFrame({"Feature":result["features"],"Mean |SHAP|":np.abs(values).mean(axis=0)})
            st.markdown("### SHAP global explanation")
            st.plotly_chart(px.bar(shap_frame.sort_values("Mean |SHAP|",ascending=False),x="Feature",y="Mean |SHAP|",template="plotly_dark"),use_container_width=True)
            st.caption("SHAP values describe model contribution on the selected benchmark records; they do not explain biological causation.")
        except Exception as exc:
            st.info("SHAP is unavailable in this runtime: "+str(exc))
        st.dataframe(imp.sort_values("Random Forest importance",ascending=False),use_container_width=True)
    elif page=="AI Health Assistant":
        st.subheader("Evidence-aware health information assistant")
        rag=LocalHealthRAG()
        question=st.text_area("Ask about screening, prevention or model limitations",placeholder="What does a screening test measure?")
        if st.button("Retrieve guidance",type="primary") and question.strip():
            answer,sources=rag.answer(question)
            generated=gemini_rag_answer(question,sources,gemini_key)
            st.write(generated if generated else answer)
            if not gemini_key: st.caption("Showing local RAG retrieval. Add a Gemini API key in the sidebar to generate a grounded LLM response.")
            st.markdown("**Retrieved knowledge sources**")
            for s in sources: st.caption(s["topic"]+" · retrieval similarity "+str(round(s["score"],3)))
        st.caption("This is a small local educational knowledge base, not a complete medical reference. For personal symptoms, consult a qualified clinician.")
    elif page=="Image Review":
        st.subheader("Optional image description")
        st.warning("Image AI is not a validated diagnostic model. It will not identify disease or estimate malignancy.")
        upload=st.file_uploader("Upload a medical-related image (JPG/PNG)",type=["jpg","jpeg","png"])
        if upload:
            image=Image.open(upload).convert("RGB");st.image(image,caption="Uploaded image preview",use_container_width=True)
            if st.button("Describe visible image features"):
                st.write(gemini_image_review(upload,gemini_key))
    elif page=="Reports & Data":
        st.subheader("Research report and dataset")
        st.write("**Dataset source:** "+result["source"])
        st.write("**Records:** "+str(len(result["X"]))+" · **features:** "+str(result["X"].shape[1]))
        st.write("**Selected quantum features:** "+", ".join(result["features"]))
        st.dataframe(result["X"].head(12),use_container_width=True)
        st.download_button("Download sample dataset CSV",result["X"].head(100).to_csv(index=False).encode(),file_name="biovision_dataset_sample.csv",mime="text/csv")
        pdf=build_report(disease+" benchmark evaluation",result["source"],result["metrics"],st.session_state.get("last_screen"),"Research prototype; not clinically validated.")
        st.download_button("Download PDF research report",pdf,file_name="BioVision_AI_Research_Report.pdf",mime="application/pdf")
        st.markdown("### Methodology")
        st.write("Median imputation, standard scaling, ANOVA feature selection, stratified 75/25 split, three classical baselines, PennyLane VQC and equal-weight RF/VQC score fusion.")

if __name__=="__main__": main()
