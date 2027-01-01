from __future__ import annotations
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, roc_curve
from utils.hybrid_quantum import load_dataset, train_models

def _show_results(st,bundle,label):
    st.markdown("### Benchmark results")
    st.caption(f"{label} · {bundle['source']} · {bundle['split_label']}")
    st.warning("Research-only outputs. Benchmark scores are not a diagnosis, calibrated patient risk, or evidence of clinical early-detection benefit.")
    frame=pd.DataFrame(bundle["metrics"]).T
    st.dataframe(frame.style.format("{:.3f}",na_rep="—"),use_container_width=True)
    cols=st.columns(4)
    for col,key in zip(cols,["Accuracy","Precision","Recall","F1"]):
        col.metric("Best "+key,f"{max(v.get(key,0) for v in bundle['metrics'].values())*100:.1f}%")
    chart=frame.reset_index(names="Model").melt(id_vars="Model",value_vars=["Accuracy","Precision","Recall","F1"],var_name="Metric",value_name="Score")
    st.plotly_chart(px.bar(chart,x="Model",y="Score",color="Metric",barmode="group",range_y=[0,1],template="plotly_dark",title="Classical vs quantum vs hybrid"),use_container_width=True)
    if bundle.get("quantum_error"): st.warning("Classical baselines completed, but VQC did not: "+bundle["quantum_error"])
    elif bundle.get("quantum_model") is not None: st.success(f"Four-qubit VQC trained on PennyLane simulator in {bundle['quantum_seconds']:.2f}s. No quantum hardware or quantum advantage is claimed.")
    names=list(bundle["probabilities"])
    selected=st.selectbox("Confusion matrix model",names,key=label+"_cm")
    cm=confusion_matrix(bundle["y_test"],(bundle["probabilities"][selected]>=.5).astype(int),labels=[0,1])
    st.plotly_chart(px.imshow(cm,text_auto=True,x=["Predicted negative","Predicted positive"],y=["Actual negative","Actual positive"],color_continuous_scale="Blues",template="plotly_dark",title=selected+" confusion matrix"),use_container_width=True)
    roc=go.Figure()
    for name,p in bundle["probabilities"].items():
        fpr,tpr,_=roc_curve(bundle["y_test"],p); roc.add_trace(go.Scatter(x=fpr,y=tpr,mode="lines",name=name))
    roc.add_trace(go.Scatter(x=[0,1],y=[0,1],mode="lines",name="Chance",line={"dash":"dash"}))
    roc.update_layout(title="ROC curves on held-out set",xaxis_title="False positive rate",yaxis_title="True positive rate",template="plotly_dark")
    st.plotly_chart(roc,use_container_width=True)
    st.download_button("Download model comparison CSV",frame.to_csv().encode(), "biovision_quantum_model_comparison.csv","text/csv")
    st.caption(f"Rows {bundle['n_rows']} · train {bundle['n_train']} · test {bundle['n_test']} · selected features: {', '.join(bundle['selected_features'])}")

def render_quantum_platform(st):
    st.markdown("## Hybrid Quantum Machine Learning")
    st.write("Train classical baselines and a variational quantum classifier on the same split, then compare held-out predictions. This module complements BioVision's multimodal image review, RAG, reports and history.")
    st.info("The four-qubit PennyLane circuit runs on a classical state-vector simulator. It is not quantum hardware.")
    public_tab,custom_tab,screen_tab=st.tabs(["Public datasets","Add a disease dataset","Feature screening demo"])
    with public_tab:
        name=st.selectbox("Public benchmark",["Breast Cancer (Wisconsin Diagnostic)","Heart Disease (UCI)","Diabetes Health Indicators (UCI)"])
        steps=st.slider("Quantum optimizer iterations",2,8,5,key="public_q_steps")
        if st.button("Train / refresh benchmark",type="primary",key="train_public_q"):
            try:
                with st.spinner("Loading dataset and training models…"):
                    X,y,source=load_dataset(name); bundle=train_models(X,y,steps)
                    bundle["source"]=source; bundle["dataset_name"]=name
                    st.session_state["biovision_quantum_public"]=bundle
                st.success("Benchmark training completed.")
            except Exception as exc: st.error("Training failed: "+str(exc))
        bundle=st.session_state.get("biovision_quantum_public")
        if bundle and bundle.get("dataset_name")==name: _show_results(st,bundle,"public")
        elif not bundle: st.caption("Select a dataset and train to populate the comparison dashboard.")
    with custom_tab:
        st.markdown("### Register a new disease benchmark")
        disease=st.text_input("Disease / task name",placeholder="e.g. anaemia screening research")
        train_file=st.file_uploader("Training CSV",type=["csv"],key="hybrid_train_csv")
        test_file=st.file_uploader("Independent testing CSV (optional)",type=["csv"],key="hybrid_test_csv")
        if train_file:
            try:
                df=pd.read_csv(train_file); st.caption(f"{len(df):,} rows · {len(df.columns)} columns")
                st.dataframe(df.head(8),use_container_width=True)
                target=st.selectbox("Target column",list(df.columns),key="hybrid_target")
                numeric=[c for c in df if c!=target and pd.api.types.is_numeric_dtype(df[c])]
                features=st.multiselect("Numeric feature columns",numeric,default=numeric[:min(12,len(numeric))],key="hybrid_features")
                test_df=pd.read_csv(test_file) if test_file else None
                if test_df is not None: st.caption(f"Independent test file: {len(test_df):,} rows")
                qsteps=st.slider("Quantum optimizer iterations",2,8,4,key="custom_q_steps")
                if st.button("Train and add disease",type="primary",disabled=not disease.strip() or not features):
                    try:
                        with st.spinner("Training classical and quantum models…"):
                            result=train_models(df[features],df[target],qsteps,test_df,target if test_df is not None else None)
                            result["source"]="User CSV · "+disease.strip(); result["dataset_name"]=disease.strip()
                            st.session_state.setdefault("biovision_quantum_custom",{})[disease.strip()]=result
                        st.success(disease.strip()+" was trained and added for this session.")
                    except Exception as exc: st.error("Could not train dataset: "+str(exc))
            except Exception as exc: st.error("Could not read CSV: "+str(exc))
        custom=st.session_state.get("biovision_quantum_custom",{})
        if custom:
            chosen=st.selectbox("View trained custom disease",list(custom),key="hybrid_custom_view")
            _show_results(st,custom[chosen],"custom_"+chosen)
        st.caption("Binary tabular CSV only; at least 24 labelled rows and eight per class. Models remain in the active session, not permanent storage.")
    with screen_tab:
        st.markdown("### Experimental feature screening")
        available={}
        public=st.session_state.get("biovision_quantum_public")
        if public: available[public.get("dataset_name","Public benchmark")]=public
        available.update(st.session_state.get("biovision_quantum_custom",{}))
        if not available: st.info("Train a public benchmark or add a custom disease dataset first.")
        else:
            chosen=st.selectbox("Trained model",list(available),key="hybrid_screen_model")
            bundle=available[chosen]; defaults=bundle["X_reference"].median(numeric_only=True); values={}
            with st.form("hybrid_feature_screening"):
                for feature in bundle["features"]:
                    values[feature]=st.number_input(feature,value=float(defaults.get(feature,0)),format="%.4f",key="hybrid_input_"+chosen+"_"+feature)
                submitted=st.form_submit_button("Run experimental screening",type="primary")
            if submitted:
                row=pd.DataFrame([{f:values[f] for f in bundle["features"]}])
                transformed=bundle["preprocessor"].transform(row).astype(float)
                cols=st.columns(3)
                rf=float(bundle["models"]["Random Forest"].predict_proba(transformed)[0,1])
                cols[0].metric("Random Forest score",f"{rf:.1%}")
                if bundle.get("quantum_model") is not None:
                    import numpy as np
                    qinput=np.pad(transformed,((0,0),(0,max(0,4-transformed.shape[1]))))[:,:4]
                    q=float(bundle["quantum_model"].predict_proba(qinput)[0]); cols[1].metric("Quantum VQC score",f"{q:.1%}")
                    cols[2].metric("Hybrid score",f"{(.5*(rf+q)):.1%}")
                else: cols[1].metric("Quantum VQC","Unavailable"); cols[2].metric("Hybrid","Unavailable")
                st.caption("Uncalibrated research model scores only; not an individual's probability of disease or a treatment recommendation.")
