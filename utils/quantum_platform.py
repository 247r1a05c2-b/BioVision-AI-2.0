from __future__ import annotations
import io
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix, roc_curve
from utils.hybrid_quantum import load_dataset, train_models
from utils.quantum_image import train_from_image_zip, predict_image, extract_image_features
from utils.quantum_artifacts import save_artifact, list_artifacts, load_artifact, delete_artifact
from utils.clinical_validation import evaluate_manifest

def _model_payload(bundle, name, kind, source_bytes=None):
    return {
        "schema_version": 1, "name": name, "kind": kind,
        "features": list(bundle["features"]), "classes": list(bundle["classes"]),
        "preprocessor": bundle["preprocessor"], "models": bundle["models"],
        "quantum_model": bundle.get("quantum_model"),
        "metrics": bundle.get("metrics", {}),
        "source": bundle.get("source", ""), "dataset_name": bundle.get("dataset_name", name),
        "image_feature_method": bundle.get("image_feature_method", ""),
        "source_bytes": source_bytes,
    }

def _save_control(bundle, name, kind, owner_id, authenticated, key, source_bytes=None):
    if not authenticated:
        st.info("Sign in is required to save models across browser sessions. Session-only models disappear when this session ends.")
        return
    if st.button("Save model to my account", key="save_"+key):
        try:
            artifact = _model_payload(bundle, name, kind, source_bytes)
            artifact_id = save_artifact(owner_id, name, kind, artifact, {
                "dataset_name": bundle.get("dataset_name", name),
                "rows": bundle.get("n_rows"), "metrics": bundle.get("metrics", {}),
                "features": bundle.get("features", []),
            })
            st.success(f"Saved model #{artifact_id} to your account.")
        except Exception as exc:
            st.error("Could not save model: "+str(exc))

def _show_results(bundle,label,owner_id,authenticated,kind="tabular",source_bytes=None):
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
    _save_control(bundle,bundle.get("dataset_name",label),kind,owner_id,authenticated,label,source_bytes)

def _predict_saved_tabular(artifact, values):
    row=pd.DataFrame([{f:values[f] for f in artifact["features"]}])
    transformed=artifact["preprocessor"].transform(row).astype(float)
    scores={name:float(model.predict_proba(transformed)[0,1]) for name,model in artifact["models"].items()}
    qmodel=artifact.get("quantum_model")
    if qmodel is not None:
        qinput=np.pad(transformed,((0,0),(0,max(0,4-transformed.shape[1]))))[:,:4]
        q=float(qmodel.predict_proba(qinput)[0]); scores["Quantum VQC"]=q
        if "Random Forest" in scores: scores["Hybrid RF + VQC"]=.5*(scores["Random Forest"]+q)
    return scores

def render_quantum_platform(st, owner_id="session:demo", authenticated=False):
    st.markdown("## Hybrid Quantum Machine Learning")
    st.write("Train classical baselines and a variational quantum classifier on tabular or labelled image-derived features. Evaluate on held-out data, connect to IBM Quantum hardware when credentials are available, and save trained artifacts to an authenticated account.")
    st.info("Simulator and hardware are distinct: the PennyLane VQC trains on a classical state-vector simulator. The optional IBM tab executes a real circuit on supported IBM Quantum hardware; it does not claim a clinically validated quantum disease classifier.")
    public_tab,custom_tab,screen_tab,image_tab,validation_tab,hardware_tab,saved_tab=st.tabs([
        "Public datasets","Add a disease dataset","Feature screening","Image → Quantum","Clinical validation","Quantum hardware","Saved models"
    ])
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
        if bundle and bundle.get("dataset_name")==name: _show_results(bundle,"public",owner_id,authenticated)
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
                            st.session_state["biovision_quantum_source_csv"]=train_file.getvalue()
                        st.success(disease.strip()+" was trained and added for this session.")
                    except Exception as exc: st.error("Could not train dataset: "+str(exc))
            except Exception as exc: st.error("Could not read CSV: "+str(exc))
        custom=st.session_state.get("biovision_quantum_custom",{})
        if custom:
            chosen=st.selectbox("View trained custom disease",list(custom),key="hybrid_custom_view")
            _show_results(custom[chosen],"custom_"+chosen,owner_id,authenticated,source_bytes=st.session_state.get("biovision_quantum_source_csv"))
        st.caption("Binary tabular CSV only; at least 24 labelled rows and eight per class. Persistent account storage is available after sign-in and database configuration.")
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
                    qinput=np.pad(transformed,((0,0),(0,max(0,4-transformed.shape[1]))))[:,:4]
                    q=float(bundle["quantum_model"].predict_proba(qinput)[0]); cols[1].metric("Quantum VQC score",f"{q:.1%}")
                    cols[2].metric("Hybrid score",f"{(.5*(rf+q)):.1%}")
                else: cols[1].metric("Quantum VQC","Unavailable"); cols[2].metric("Hybrid","Unavailable")
                st.caption("Uncalibrated research model scores only; not an individual's probability of disease or a treatment recommendation.")
    with image_tab:
        st.markdown("### Train the quantum pipeline from labelled images")
        st.write("Upload one ZIP containing exactly two class folders, for example healthy/ and disease/. The app extracts four transparent colour/texture features from each image and trains the same classical, VQC and hybrid models on those features.")
        st.code("image_dataset.zip\n  healthy/\n    image001.jpg\n    image002.jpg\n  disease/\n    image101.jpg\n    image102.jpg",language="text")
        st.warning("This handcrafted feature baseline is a demonstration of image-to-quantum integration, not a medical-grade image encoder. Use licensed, de-identified images and patient/subject-separated train/test splits.")
        image_zip=st.file_uploader("Labelled image dataset ZIP",type=["zip"],key="quantum_image_zip")
        image_steps=st.slider("Image VQC optimizer iterations",2,8,4,key="image_q_steps")
        if image_zip and st.button("Extract image features and train",type="primary",key="train_image_quantum"):
            try:
                with st.spinner("Safely extracting image features and training models…"):
                    bundle=train_from_image_zip(image_zip,image_steps)
                    bundle["dataset_name"]="Image dataset"
                    st.session_state["biovision_quantum_image_bundle"]=bundle
                    st.session_state["biovision_quantum_image_zip"]=image_zip.getvalue()
                st.success("Image-derived feature models trained.")
            except Exception as exc: st.error("Image training failed: "+str(exc))
        image_bundle=st.session_state.get("biovision_quantum_image_bundle")
        if image_bundle:
            st.write("Class counts:",image_bundle.get("image_class_counts",{}))
            st.write("Features:",image_bundle.get("image_feature_method"))
            _show_results(image_bundle,"image_quantum",owner_id,authenticated,kind="image",source_bytes=st.session_state.get("biovision_quantum_image_zip"))
            sample=st.file_uploader("Upload a new image to pass through the trained quantum pipeline",type=["jpg","jpeg","png","webp"],key="quantum_image_inference")
            if sample:
                from PIL import Image
                try:
                    with Image.open(sample) as im: prediction=predict_image(image_bundle,im.convert("RGB"))
                    st.markdown("#### Image → model scores")
                    st.caption("Scores refer to the second sorted training class; they are not calibrated disease probabilities.")
                    st.write("Positive class:",image_bundle["classes"][1])
                    st.dataframe(pd.DataFrame([{"Model":k,"Score":v} for k,v in prediction["scores"].items()]),hide_index=True,use_container_width=True)
                    st.json(prediction["features"])
                except Exception as exc: st.error("Image prediction failed: "+str(exc))
    with validation_tab:
        st.markdown("### Independent, adjudicated evaluation manifest")
        st.write("Upload a CSV with image_id, group_id, domain, split, true_label, predicted_label, reviewer_id, adjudicated and source_id. Group IDs must not cross train/validation/test splits.")
        st.download_button("Download manifest template",pd.DataFrame(columns=["image_id","group_id","domain","split","true_label","predicted_label","reviewer_id","adjudicated","source_id"]).to_csv(index=False).encode(),"clinical_validation_manifest_template.csv","text/csv")
        st.warning("This computes independent research benchmark metrics. It does not itself establish clinical validity, safety, regulatory clearance or early-detection benefit.")
        manifest=st.file_uploader("Adjudicated benchmark manifest CSV",type=["csv"],key="clinical_manifest")
        if manifest and st.button("Evaluate independent test cohort",type="primary",key="run_clinical_validation"):
            try:
                report,test=evaluate_manifest(manifest)
                st.session_state["biovision_independent_validation"]=report
                st.success("Independent held-out cohort metrics calculated.")
            except Exception as exc: st.error("Validation manifest rejected: "+str(exc))
        report=st.session_state.get("biovision_independent_validation")
        if report:
            cols=st.columns(4)
            for col,key in zip(cols,["accuracy","macro_precision","macro_recall","macro_f1"]):
                col.metric(key.replace("_"," ").title(),f"{report[key]*100:.1f}%")
            st.write(f"Adjudicated test rows: {report['n_test']} · independent groups: {report['n_groups']} · domains: {report['n_domains']}")
            st.dataframe(pd.DataFrame(report["confusion_matrix"],index=report["labels"],columns=report["labels"]),use_container_width=True)
            if report["subgroups"]: st.dataframe(pd.DataFrame(report["subgroups"]).T,use_container_width=True)
            st.error("Clinical validation status: NOT ESTABLISHED. This is a research benchmark report only.")
            st.caption(report["protocol_warning"])
    with hardware_tab:
        st.markdown("### Execute a circuit on real IBM Quantum hardware")
        st.write("This optional feature submits a four-qubit feature-encoding circuit to an operational IBM Quantum backend. It is a hardware execution demonstration, not hardware training of the disease classifier.")
        token=st.text_input("IBM Quantum API token (used only for this run)",type="password",key="ibm_quantum_token")
        backend=st.text_input("Backend name (optional; blank selects least-busy eligible hardware)",placeholder="e.g. ibm_brisbane")
        hardware_image=st.file_uploader("Optional image to encode",type=["jpg","jpeg","png","webp"],key="hardware_image")
        default_features=[0.2,0.4,0.6,0.8]
        if hardware_image:
            from PIL import Image
            with Image.open(hardware_image) as im: hardware_features=list(extract_image_features(im.convert("RGB")).values())
            st.caption("Image encoded as four handcrafted colour/texture features.")
        else:
            hardware_features=[st.slider(f"Feature {i+1}",-3.14,3.14,float(default_features[i]),key=f"ibm_feature_{i}") for i in range(4)]
        shots=st.slider("Shots",128,4096,1024,step=128,key="ibm_shots")
        if st.button("Submit circuit to IBM Quantum",type="primary",key="run_ibm_hardware"):
            try:
                from utils.quantum_hardware import run_ibm_hardware_circuit
                with st.spinner("Submitting circuit and waiting for hardware result…"):
                    output=run_ibm_hardware_circuit(token,hardware_features,backend,shots)
                st.session_state["biovision_ibm_hardware_result"]=output
                st.success("Hardware job completed.")
            except Exception as exc: st.error("Hardware execution unavailable: "+str(exc))
        output=st.session_state.get("biovision_ibm_hardware_result")
        if output:
            st.write(f"Backend: {output['backend']} · Job ID: {output['job_id']} · Shots: {output['shots']}")
            st.json(output["counts"])
            st.caption(output["note"])
        st.caption("Requires an IBM Quantum account, valid token, hardware access/available quota and the optional Qiskit dependencies. The token is not saved by this application.")
    with saved_tab:
        st.markdown("### Your saved models and datasets")
        if not authenticated:
            st.info("Sign in with Google to save and retrieve models across sessions. Configure the Streamlit OIDC secrets on Render first; demo mode keeps models only in the active session.")
            if st.button("Sign in to enable persistent model storage",key="quantum_signin"):
                try:
                    st.login()
                except Exception as exc:
                    st.error("Sign-in is not configured yet. Add the Google OIDC secrets described in docs/PERSISTENT_STORAGE.md. Details: "+str(exc)[:250])
        else:
            try:
                artifacts=list_artifacts(owner_id)
                if not artifacts: st.info("No saved models yet. Train a model and choose Save model to my account.")
                else:
                    st.dataframe(pd.DataFrame([{"ID":a["id"],"Name":a["name"],"Type":a["kind"],"Created":a["created_at"]} for a in artifacts]),hide_index=True,use_container_width=True)
                    ids=[a["id"] for a in artifacts]
                    selected_id=st.selectbox("Load saved model",ids,key="saved_quantum_model_id")
                    artifact=load_artifact(owner_id,int(selected_id))
                    if artifact["kind"]=="image":
                        st.session_state["biovision_loaded_quantum_image_model"]=artifact
                    st.success(f"Loaded {artifact['name']} · {artifact['kind']} model.")
                    if artifact["kind"]=="image":
                        from PIL import Image
                        saved_image=st.file_uploader("Image for saved image model",type=["jpg","jpeg","png","webp"],key="saved_image_model_input")
                        if saved_image:
                            with Image.open(saved_image) as im: pred=predict_image(artifact,im.convert("RGB"))
                            st.write("Positive class:",artifact["classes"][1])
                            st.dataframe(pd.DataFrame([{"Model":k,"Score":v} for k,v in pred["scores"].items()]),hide_index=True)
                    else:
                        values={}
                        with st.form("saved_tabular_prediction"):
                            for feature in artifact["features"]: values[feature]=st.number_input(feature,value=0.0,key="saved_feature_"+str(selected_id)+"_"+feature)
                            go_predict=st.form_submit_button("Run saved model")
                        if go_predict:
                            scores=_predict_saved_tabular(artifact,values)
                            st.dataframe(pd.DataFrame([{"Model":k,"Score":v} for k,v in scores.items()]),hide_index=True)
                    if st.button("Delete selected saved model",key="delete_saved_quantum_model"):
                        delete_artifact(owner_id,int(selected_id)); st.success("Saved model deleted."); st.rerun()
            except Exception as exc: st.error("Saved model storage error: "+str(exc))
