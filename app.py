from __future__ import annotations
import io
from pathlib import Path
import numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st
from PIL import Image
from sklearn.metrics import confusion_matrix, roc_curve
from utils.hybrid_quantum import load_dataset, train_models
from utils.quantum_image import train_from_image_zip, predict_image
from utils.quantum_hardware import run_ibm_hardware_circuit
from utils.quantum_artifacts import save_artifact, list_artifacts, load_artifact, delete_artifact
from utils.clinical_validation import evaluate_manifest
from utils.platform_store import init_store, register, authenticate, add_disease, list_diseases, record_event, get_events
from utils.dataset_store import save_dataset, list_datasets, get_dataset, delete_dataset, MAX_DATASET_BYTES, MAX_DATASET_BYTES
from utils.rag_engine import retrieve_disease_knowledge

st.set_page_config(page_title="Hybrid Quantum Machine Learning Platform for Early Disease Detection",page_icon="⚛️",layout="wide")
st.markdown("""
<style>
.stApp{background:linear-gradient(145deg,#071629,#0b2038 55%,#102d3c);color:#edf6ff}
[data-testid="stSidebar"]{background:#0b2941}.block-container{padding-top:1rem;max-width:1500px}
.hero{padding:25px;border:1px solid #28658b;border-radius:20px;background:linear-gradient(110deg,#0c3656,#102c4b 65%,#12465a);margin-bottom:18px}
.hero h1{font-size:2.1rem;color:white;margin:0}.hero p{color:#c8e6ff;margin:.3rem 0}
div[data-testid="stMetric"]{background:#102f4a;border:1px solid #285775;padding:12px;border-radius:12px}
</style>""",unsafe_allow_html=True)

def banner():
 st.markdown('<div class="hero"><h1>⚛️ Hybrid Quantum Machine Learning Platform</h1><h2 style="color:#f7dc58">for Early Disease Detection</h2><p>MedTech · BioTech · HealthTech · AI/ML · Healthcare & BioTech</p><p>Smarter Detection. Healthier Tomorrow.</p></div>',unsafe_allow_html=True)

def auth_page():
 banner()
 st.title("Platform access")
 a,b=st.tabs(["Sign in","Create account"])
 with a:
  with st.form("signin"):
   u=st.text_input("Username"); p=st.text_input("Password",type="password"); ok=st.form_submit_button("Sign in")
  if ok:
   user=authenticate(u,p)
   if user: st.session_state.user=user; st.rerun()
   else: st.error("Incorrect username or password.")
 with b:
  with st.form("signup"):
   u=st.text_input("Create username"); p=st.text_input("Password (10+ characters)",type="password"); q=st.text_input("Confirm password",type="password"); ok=st.form_submit_button("Create account")
  if ok:
   try:
    if p!=q: raise ValueError("Passwords do not match.")
    register(u,p); st.success("Account created. Sign in.")
   except Exception as e: st.error(str(e))
 st.caption("Passwords use salted scrypt hashes. Use a unique password.")

def save_model(user,bundle,name,kind,source):
 payload={"schema_version":1,"name":name,"kind":kind,"features":bundle.get("features",[]),"classes":bundle["classes"],"preprocessor":bundle["preprocessor"],"models":bundle["models"],"quantum_model":bundle.get("quantum_model"),"metrics":bundle["metrics"],"source":bundle.get("source",""),"dataset_name":name,"image_feature_method":bundle.get("image_feature_method",""),"source_bytes":source}
 return save_artifact(user,name,kind,payload,{"metrics":bundle["metrics"],"features":bundle.get("features",[]),"rows":bundle.get("n_rows")})

def results(bundle,title):
 st.subheader(title); st.warning("Research prototype only. Scores are not calibrated patient risks, diagnoses or treatment advice.")
 frame=pd.DataFrame(bundle["metrics"]).T
 st.dataframe(frame.style.format("{:.3f}",na_rep="—"),use_container_width=True)
 long=frame.reset_index(names="Model").melt(id_vars="Model",value_vars=["Accuracy","Precision","Recall","F1"],var_name="Metric",value_name="Score")
 st.plotly_chart(px.bar(long,x="Model",y="Score",color="Metric",barmode="group",range_y=[0,1],template="plotly_dark"),use_container_width=True)
 model=st.selectbox("Confusion matrix model",list(bundle["probabilities"]),key="cm_"+title)
 cm=confusion_matrix(bundle["y_test"],(bundle["probabilities"][model]>=.5).astype(int),labels=[0,1])
 st.plotly_chart(px.imshow(cm,text_auto=True,template="plotly_dark",title=model+" confusion matrix"),use_container_width=True)
 fig=go.Figure()
 for name,p in bundle["probabilities"].items():
  x,y,_=roc_curve(bundle["y_test"],p); fig.add_trace(go.Scatter(x=x,y=y,mode="lines",name=name))
 fig.add_trace(go.Scatter(x=[0,1],y=[0,1],name="Chance",line={"dash":"dash"}))
 fig.update_layout(template="plotly_dark",title="ROC curve",xaxis_title="False positive rate",yaxis_title="True positive rate")
 st.plotly_chart(fig,use_container_width=True)
 st.caption(f"{bundle['n_rows']} rows · {bundle['n_train']} train · {bundle['n_test']} test · features: {', '.join(bundle['selected_features'])}")
 if bundle.get("quantum_error"): st.warning("VQC unavailable: "+bundle["quantum_error"])
 elif bundle.get("quantum_model"): st.success(f"Four-qubit PennyLane VQC trained on CPU simulator in {bundle['quantum_seconds']:.1f}s. No quantum advantage claimed.")
 st.download_button("Download metrics CSV",frame.to_csv().encode(),"model_metrics.csv","text/csv")

def dashboard(user):
 banner(); events=get_events(user); diseases=list_diseases(user); models=list_artifacts(user)
 a,b,c,d,e=st.columns(5); a.metric("Diseases",len(diseases)); b.metric("Datasets",len(list_datasets(user))); c.metric("Saved models",len(models)); d.metric("Analyses",sum(x["event_type"]=="prediction" for x in events)); e.metric("Feedback",sum(x["event_type"]=="feedback" for x in events))
 st.subheader("Platform workflow")
 cols=st.columns(5)
 for col,ico,name,desc in zip(cols,["📥","🧹","⚛️","🩺","📊"],["Data collection","Preprocessing","Hybrid AI/Quantum","Disease detection","Analytics"],["Images · clinical · signals","Cleaning · augmentation · features","Classical + VQC fusion","Evidence & explainability","Metrics · feedback"]):
  with col: st.markdown(f"### {ico}\n**{name}**\n\n{desc}")
 if events: st.dataframe(pd.DataFrame(events).head(12),use_container_width=True)
 st.caption("PennyLane training uses a classical state-vector simulator. IBM hardware execution is a separate optional circuit test. Clinical validity is not established.")

def data_page():
 st.title("📥 Data Collection — Multi-Modal")
 st.write("Collect labelled medical/biological images, clinical data, vital signs and ECG/EEG/PPG measurements. Use licensed, de-identified data.")
 t1,t2,t3=st.tabs(["Images","Clinical / biosignal CSV","Public datasets"])
 with t1:
  z=st.file_uploader("Two-class labelled image ZIP",type=["zip"])
  if z: st.session_state.image_zip=z.getvalue(); st.success(f"Received {z.name} ({z.size/1024/1024:.1f} MB). Train it in Preprocessing & Training.")
 with t2:
  f=st.file_uploader("Clinical / ECG / EEG / PPG CSV",type=["csv"])
  if f:
   df=pd.read_csv(f); st.write(f"{len(df)} rows · {len(df.columns)} columns"); st.dataframe(df.head(10)); st.session_state.clinical_csv=f.getvalue()
   st.caption("Signal CSVs are currently treated as numeric tabular/window features; a dedicated LSTM/Transformer trainer is not included.")
 with t3:
  choice=st.selectbox("Benchmark",["Wisconsin Diagnostic Breast Cancer","Heart Disease (UCI)","Diabetes Health Indicators (UCI)"])
  if st.button("Load public benchmark"):
   try:
    nm={"Wisconsin Diagnostic Breast Cancer":"Breast Cancer (Wisconsin Diagnostic)","Heart Disease (UCI)":"Heart Disease (UCI)","Diabetes Health Indicators (UCI)":"Diabetes Health Indicators (UCI)"}[choice]
    X,y,src=load_dataset(nm); st.session_state.public=(X,y,src,nm); st.success(f"Loaded {len(X)} rows · {src}")
   except Exception as e: st.error(str(e))
  if "public" in st.session_state: st.dataframe(st.session_state.public[0].head())

def dataset_library_page(user):
 st.title("🗂️ Dataset Library")
 st.write("Upload CSV or labelled-image ZIP files. They are stored in your account database and remain available after sign-out and restart when PostgreSQL is configured for the hosted app.")
 with st.form("save_dataset_form",clear_on_submit=True):
  uploaded=st.file_uploader("Choose a CSV dataset or ZIP of labelled images",type=["csv","zip"])
  dataset_name=st.text_input("Dataset name",placeholder="e.g. Heart disease training set")
  disease_name=st.text_input("Disease / research task",placeholder="e.g. Heart Disease")
  domain=st.selectbox("Domain",["Human","Animal","Plant","Other"])
  save=st.form_submit_button("Save dataset permanently",type="primary")
 if save:
  try:
   if uploaded is None: raise ValueError("Choose a CSV or ZIP file first.")
   if uploaded.size>MAX_DATASET_BYTES: raise ValueError("File exceeds the 200 MB upload limit.")
   did=save_dataset(user,dataset_name,disease_name,domain,uploaded.name,uploaded.getvalue())
   if disease_name.strip().lower() not in {d["name"].lower() for d in list_diseases(user)}:
    add_disease(user,disease_name,domain,"Dataset-linked research entry. Add reviewed disease information in Add New Disease.","","")
   record_event(user,"dataset",disease_name,f"Saved dataset #{did}: {uploaded.name}")
   st.success(f"Dataset saved to your account as #{did}.")
  except Exception as e: st.error(str(e))
 st.divider()
 rows=list_datasets(user)
 st.subheader(f"Your saved datasets ({len(rows)})")
 if not rows:
  st.info("No saved datasets yet. Upload a CSV or ZIP above.")
  return
 for item in rows:
  with st.expander(f"#{item['id']} · {item['dataset_name']} · {item['file_type']}"):
   st.write(f"**Disease/task:** {item['disease_name']} · **Domain:** {item['domain']}")
   st.caption(f"{item['file_name']} · {item['size_bytes']/1024/1024:.2f} MB · SHA-256: {item['sha256']}")
   saved=get_dataset(user,int(item["id"]))
   c1,c2=st.columns(2)
   c1.download_button("Download original",saved["payload"],file_name=item["file_name"],key=f"dataset_dl_{item['id']}")
   if item["file_type"]=="csv":
    try: st.dataframe(pd.read_csv(io.BytesIO(saved["payload"])).head(20),use_container_width=True)
    except Exception as e: st.warning(f"CSV preview unavailable: {e}")
   else: st.caption("Image ZIP is stored unchanged. Use class_name/image.jpg folders.")
   if c2.button("Delete dataset",key=f"dataset_del_{item['id']}"):
    delete_dataset(user,int(item["id"])); st.success("Dataset deleted."); st.rerun()

def training_page(user):
 st.title("🧹 Data Preprocessing & Hybrid Model Training")
 st.caption("Use a dataset already saved in Dataset Library, or upload one just for this training run.")
 t1,t2=st.tabs(["Clinical / tabular CSV","Medical / biological image ZIP"])
 with t1:
  mode=st.radio("Dataset source",["Use saved dataset","Upload for this run"],horizontal=True,key="tab_source_mode")
  raw=None; fname=""
  if mode=="Use saved dataset":
   choices=[d for d in list_datasets(user) if d["file_type"]=="csv"]
   if choices:
    did=st.selectbox("Saved CSV",[d["id"] for d in choices],format_func=lambda x:next(f"#{d['id']} · {d['dataset_name']} · {d['disease_name']}" for d in choices if d["id"]==x),key="saved_csv_id")
    saved=get_dataset(user,int(did)); raw=saved["payload"]; fname=saved["file_name"]
   else: st.info("No saved CSV yet. Upload one in Dataset Library or choose Upload for this run.")
  else:
   f=st.file_uploader("Training CSV",type=["csv"],key="tabtrain")
   if f: raw=f.getvalue(); fname=f.name
  if raw:
   try:
    df=pd.read_csv(io.BytesIO(raw)); st.write(f"{len(df)} rows · {len(df.columns)} columns · {fname}"); st.dataframe(df.head(8))
    target=st.selectbox("Target column",list(df.columns),key="tab_target")
    nums=[x for x in df if x!=target and pd.api.types.is_numeric_dtype(df[x])]
    features=st.multiselect("Feature columns",nums,default=nums[:min(20,len(nums))],key="tab_features")
    testfile=st.file_uploader("Independent test CSV (optional)",type=["csv"],key="tabtest")
    testdf=pd.read_csv(testfile) if testfile else None
    meta=next((d for d in list_datasets(user) if d["file_name"]==fname),None)
    default_name=meta["disease_name"] if meta else Path(fname).stem
    name=st.text_input("Disease / research task name",value=default_name,key="tabname")
    steps=st.slider("VQC optimizer iterations",2,8,4,key="tabsteps")
    if st.button("Preprocess and train",type="primary",disabled=not features or not name.strip(),key="train_tab"):
     try:
      with st.spinner("Training classical and quantum models…"):
       bundle=train_models(df[features],df[target],steps,testdf,target if testdf is not None else None)
       bundle["source"]="Saved/uploaded clinical or tabular CSV"; bundle["dataset_name"]=name
       mid=save_model(user,bundle,name,"tabular",raw)
       st.session_state.last_bundle=bundle; st.session_state.last_kind="tabular"; st.session_state.last_name=name
       record_event(user,"training",name,"trained")
      st.success(f"Trained and saved model #{mid}.")
     except Exception as e: st.error(str(e))
   except Exception as e: st.error(f"Could not read CSV: {e}")
 with t2:
  mode=st.radio("Dataset source",["Use saved dataset","Upload for this run"],horizontal=True,key="img_source_mode")
  rawzip=None; fname=""
  if mode=="Use saved dataset":
   choices=[d for d in list_datasets(user) if d["file_type"]=="image_zip"]
   if choices:
    did=st.selectbox("Saved image ZIP",[d["id"] for d in choices],format_func=lambda x:next(f"#{d['id']} · {d['dataset_name']} · {d['disease_name']}" for d in choices if d["id"]==x),key="saved_zip_id")
    saved=get_dataset(user,int(did)); rawzip=saved["payload"]; fname=saved["file_name"]
   else: st.info("No saved image ZIP yet. Upload one in Dataset Library or choose Upload for this run.")
  else:
   z=st.file_uploader("ZIP with two labelled class folders",type=["zip"],key="imagetrain")
   if z: rawzip=z.getvalue(); fname=z.name
  if rawzip:
   meta=next((d for d in list_datasets(user) if d["file_name"]==fname),None)
   name=st.text_input("Disease / image task name",value=meta["disease_name"] if meta else Path(fname).stem,key="imgname")
   steps=st.slider("Image VQC iterations",2,8,4,key="imgsteps")
   if st.button("Extract features and train image models",type="primary",disabled=not name.strip(),key="train_img"):
    try:
     with st.spinner("Extracting image features and training…"):
      bundle=train_from_image_zip(rawzip,steps); bundle["dataset_name"]=name
      mid=save_model(user,bundle,name,"image",rawzip)
      st.session_state.last_bundle=bundle; st.session_state.last_kind="image"; st.session_state.last_name=name
      record_event(user,"training",name,"trained")
     st.success(f"Image model saved as #{mid}.")
    except Exception as e: st.error(str(e))
 if st.session_state.get("last_kind") in ("tabular","image"):
  results(st.session_state.last_bundle,"Latest training results")

def detection_page(user):
 st.title("🩺 Disease Detection & Explainability"); models=list_artifacts(user)
 if not models: st.info("Train a model first."); return
 chosen=st.selectbox("Trained model",models,format_func=lambda x:f"#{x['id']} · {x['name']} · {x['kind']}")
 bundle=load_artifact(user,int(chosen["id"])); st.caption("Model classes: "+", ".join(bundle["classes"]))
 if chosen["kind"]=="image":
  f=st.file_uploader("Upload image",type=["jpg","jpeg","png","webp"])
  if f:
   im=Image.open(f).convert("RGB"); st.image(im,width=350)
   if st.button("Analyse image",type="primary"):
    try:
     pred=predict_image(bundle,im); st.dataframe(pd.DataFrame([{"Model":k,"Positive class score":v} for k,v in pred["scores"].items()]),hide_index=True)
     score=pred["scores"].get("Hybrid RF + VQC",pred["scores"].get("Random Forest",0)); st.metric("Experimental score",f"{score:.1%}"); st.json(pred["features"])
     record_event(user,"prediction",bundle["name"],bundle["classes"][1] if score>=.5 else bundle["classes"][0],score)
     st.warning("Not a diagnosis or calibrated probability. Seek qualified expert interpretation.")
    except Exception as e: st.error(str(e))
 elif chosen["kind"]=="resnet18":
  from utils.deep_learning import predict_resnet18, gradcam_resnet18
  f=st.file_uploader("Upload image for ResNet18",type=["jpg","jpeg","png","webp"],key="resnet_infer")
  if f:
   im=Image.open(f).convert("RGB"); st.image(im,width=350)
   if st.button("Run ResNet18 + Grad-CAM",type="primary"):
    try:
     scores=predict_resnet18(bundle,im); pred=max({k:scores[k] for k in bundle["classes"]},key=lambda k:scores[k]); st.metric("Predicted research class",pred); st.dataframe(pd.DataFrame([{"Class":k,"Score":v} for k,v in scores.items()]),hide_index=True)
     cam,_=gradcam_resnet18(bundle,im); heat=Image.fromarray(np.uint8(np.clip(cam,0,1)*255)).resize(im.size); overlay=Image.blend(im.convert("RGBA"),Image.merge("RGBA",(heat,Image.new("L",heat.size,0),Image.new("L",heat.size,0),Image.new("L",heat.size,110))),.35)
     st.image(overlay.convert("RGB"),caption="Grad-CAM attention overlay — not an infected-region segmentation mask.")
     record_event(user,"prediction",bundle["name"],pred,float(scores[pred]))
     st.warning("Grad-CAM shows model attention, not proof of a lesion or disease location.")
    except Exception as e: st.error(str(e))
 elif chosen["kind"]=="lstm":
  from utils.deep_learning import predict_lstm_csv
  f=st.file_uploader("Upload signal CSV with sequence and time columns",type=["csv"],key="lstm_infer")
  if f:
   df=pd.read_csv(f); st.dataframe(df.head())
   group=st.selectbox("Sequence / recording ID",list(df.columns),key="lstm_group"); timecol=st.selectbox("Time-step column",[x for x in df.columns if x!=group],key="lstm_time")
   if st.button("Analyse signal sequences",type="primary"):
    try:
     results_l=predict_lstm_csv(bundle,df,group,timecol); st.dataframe(pd.DataFrame([{"Sequence":r["group"],"Prediction":r["prediction"],"Scores":str(r["scores"])} for r in results_l]),hide_index=True)
     for r in results_l: record_event(user,"prediction",bundle["name"],r["prediction"],max(r["scores"].values()))
     st.warning("Experimental sequence classification only; not a diagnosis.")
    except Exception as e: st.error(str(e))
 else:
  with st.form("predict"):
   vals={f:st.number_input(f,value=0.0,key="x"+str(chosen["id"])+f) for f in bundle["features"]}; submit=st.form_submit_button("Run hybrid analysis")
  if submit:
   x=bundle["preprocessor"].transform(pd.DataFrame([vals])).astype(float)
   scores={k:float(m.predict_proba(x)[0,1]) for k,m in bundle["models"].items()}
   if bundle.get("quantum_model") is not None:
    qx=np.pad(x,((0,0),(0,max(0,4-x.shape[1]))))[:,:4]; q=float(bundle["quantum_model"].predict_proba(qx)[0]); scores["Quantum VQC"]=q; scores["Hybrid RF + VQC"]=.5*(scores.get("Random Forest",q)+q)
   score=scores.get("Hybrid RF + VQC",scores.get("Random Forest",0)); st.dataframe(pd.DataFrame([{"Model":k,"Score":v} for k,v in scores.items()]),hide_index=True); st.metric("Experimental score",f"{score:.1%}")
   record_event(user,"prediction",bundle["name"],bundle["classes"][1] if score>=.5 else bundle["classes"][0],score); st.warning("Research score only, not a diagnosis or calibrated risk.")
 with st.expander("Symptom context — supporting information only"):
  text=st.text_area("Symptoms / signs")
  if text:
   terms=set(text.lower().split())
   for d in list_diseases(user):
    words=set((d["name"]+" "+d["symptoms"]+" "+d["description"]).lower().split()); overlap=len(terms&words)/max(1,len(terms))
    if overlap: st.write(f"{d['name']} · keyword overlap {overlap:.0%}")
   st.caption("Keyword overlap is not a diagnostic probability.")

def add_disease_page(user):
 st.title("➕ Add New Disease — Continuous Learning")
 with st.form("newdisease"):
  name=st.text_input("Disease name"); category=st.selectbox("Category",["Human","Animal","Plant","Other"]); desc=st.text_area("Description"); symptoms=st.text_area("Symptoms / signs"); knowledge=st.text_area("Prevention and expert reference notes")
  ok=st.form_submit_button("Add disease",type="primary")
 if ok:
  try: add_disease(user,name,category,desc,symptoms,knowledge); st.success("Disease added to your private catalogue.")
  except Exception as e: st.error(str(e))
 ds=list_diseases(user)
 if ds: st.dataframe(pd.DataFrame(ds)[["name","category","description","symptoms"]],hide_index=True)
 st.caption("To train a detector for a new disease, upload its labelled two-class dataset in Preprocessing & Training. Adding a name does not automatically create a trained classifier.")

def analytics_page(user):
 st.title("📊 Analytics Dashboard"); ev=get_events(user,5000)
 if not ev: st.info("Analytics appear after training and predictions."); return
 df=pd.DataFrame(ev); preds=df[df.event_type=="prediction"]
 a,b,c=st.columns(3); a.metric("Total events",len(df)); b.metric("Predictions",len(preds)); c.metric("Diseases",len(list_diseases(user)))
 if len(preds):
  st.plotly_chart(px.pie(preds,names="result",hole=.4,template="plotly_dark",title="Predicted class distribution"),use_container_width=True)
  if preds.score.notna().any(): st.plotly_chart(px.histogram(preds,x="score",color="result",template="plotly_dark",title="Model score distribution"),use_container_width=True)
 st.dataframe(df.head(100),use_container_width=True,hide_index=True)

def feedback_page(user):
 st.title("🔄 Feedback Loop")
 with st.form("feedback"):
  disease=st.text_input("Disease / model"); old=st.text_input("System output"); corrected=st.text_input("Expert-corrected output"); note=st.text_area("Evidence / comments"); ok=st.form_submit_button("Save feedback")
 if ok: record_event(user,"feedback",disease,f"{old} → {corrected}. {note}"); st.success("Feedback saved. It does not retrain automatically.")
 rows=[x for x in get_events(user) if x["event_type"]=="feedback"]
 if rows: st.dataframe(pd.DataFrame(rows),hide_index=True)

def hardware_page():
 st.title("⚛️ Real Quantum Hardware")
 st.write("Runs a four-qubit encoded circuit on IBM Quantum hardware; this is not hardware training of the disease model.")
 token=st.text_input("IBM Quantum API token (not stored)",type="password"); backend=st.text_input("Backend (optional)")
 features=[st.slider(f"Feature {i+1}",-3.14,3.14,float(v),key="q"+str(i)) for i,v in enumerate([.2,.4,.6,.8])]
 shots=st.slider("Shots",128,4096,1024,step=128)
 if st.button("Submit to IBM Quantum",type="primary"):
  try:
   with st.spinner("Waiting for hardware job…"): r=run_ibm_hardware_circuit(token,features,backend,shots)
   st.success(f"Job {r['job_id']} completed on {r['backend']}"); st.json(r["counts"])
  except Exception as e: st.error(str(e))


def deep_learning_page(user):
 st.title("🧠 Deep Learning Studio — ResNet18 & LSTM")
 st.warning("Install optional dependencies locally with: pip install -r requirements-deep-learning.txt. The hosted free instance may not have enough memory for PyTorch training.")
 t1,t2=st.tabs(["Medical image CNN / ResNet18","ECG / EEG / PPG sequence LSTM"])
 with t1:
  z=st.file_uploader("Image ZIP with exactly two class folders",type=["zip"],key="resnet_zip")
  epochs=st.slider("Training epochs",1,12,4,key="resnet_epochs")
  if z and st.button("Train ResNet18",type="primary"):
   try:
    from utils.deep_learning import train_resnet18_zip
    with st.spinner("Training ResNet18 from scratch; CPU training may take several minutes…"): model=train_resnet18_zip(z,epochs=epochs)
    model["source_bytes"]=z.getvalue(); mid=save_artifact(user,z.name,"resnet18",model,{"history":model["history"],"counts":model["counts"],"architecture":model["architecture"]})
    record_event(user,"training",z.name,"ResNet18 trained")
    st.success(f"ResNet18 model saved as #{mid}."); st.line_chart(pd.DataFrame(model["history"]).set_index("epoch"))
    st.json({"classes":model["classes"],"counts":model["counts"],"device":model["device_used"],"architecture":model["architecture"]})
    if model.get("hybrid_bundle"):
     st.dataframe(pd.DataFrame(model["hybrid_bundle"]["metrics"]).T)
     st.caption("CNN embeddings evaluated with classical and VQC models.")
    elif model.get("hybrid_error"): st.info("CNN-to-quantum fusion not trained: "+model["hybrid_error"])
   except Exception as e: st.error(str(e))
 with t2:
  f=st.file_uploader("Long-form labelled signal CSV",type=["csv"],key="lstm_csv")
  if f:
   df=pd.read_csv(f); st.write(f"{len(df)} rows · {len(df.columns)} columns"); st.dataframe(df.head())
   group=st.selectbox("Recording / patient-group ID",list(df.columns),key="lstm_group_train")
   timecol=st.selectbox("Time-step column",[x for x in df.columns if x!=group],key="lstm_time_train")
   target=st.selectbox("Binary sequence target",[x for x in df.columns if x not in [group,timecol]],key="lstm_target")
   nums=[x for x in df.columns if x not in [group,timecol,target] and pd.api.types.is_numeric_dtype(df[x])]
   features=st.multiselect("Signal features",nums,default=nums[:min(8,len(nums))],key="lstm_features")
   epochs=st.slider("LSTM epochs",1,40,12,key="lstm_epochs")
   if st.button("Train LSTM sequence model",type="primary",disabled=not features):
    try:
     from utils.deep_learning import train_lstm_csv
     with st.spinner("Training grouped-sequence LSTM…"): model=train_lstm_csv(df,target,group,timecol,features,epochs=epochs)
     model["source_bytes"]=f.getvalue(); mid=save_artifact(user,f.name,"lstm",model,{"history":model["history"],"n_sequences":model["n_sequences"],"architecture":model["architecture"]})
     record_event(user,"training",f.name,"LSTM trained")
     st.success(f"LSTM model saved as #{mid}."); st.line_chart(pd.DataFrame(model["history"]).set_index("epoch"))
     st.json({"classes":model["classes"],"sequences":model["n_sequences"],"architecture":model["architecture"]})
     if model.get("hybrid_bundle"):
      st.dataframe(pd.DataFrame(model["hybrid_bundle"]["metrics"]).T)
      st.caption("LSTM embeddings evaluated with classical and VQC models.")
     elif model.get("hybrid_error"): st.info("LSTM-to-quantum fusion not trained: "+model["hybrid_error"])
    except Exception as e: st.error(str(e))
 st.caption("For defensible results, group all windows from the same patient/recording into a single split. This implementation splits by recording ID; use de-identified, licensed data.")

def knowledge_rag_page(user):
 st.title("📚 Disease Knowledge Retrieval (RAG)")
 st.write("Search your account's disease descriptions, symptoms and prevention/reference notes using TF-IDF retrieval.")
 q=st.text_area("Describe the question or symptoms to retrieve relevant notes")
 if st.button("Retrieve knowledge",type="primary",disabled=not q.strip()):
  rows=retrieve_disease_knowledge(q,list_diseases(user))
  if not rows: st.info("No matching notes found. Add a disease and reviewed knowledge notes first.")
  else:
   from utils.llm_guidance import generate_grounded_guidance
   answer,status=generate_grounded_guidance(q,rows)
   if answer: st.markdown("### Grounded guidance"); st.write(answer); st.caption(status)
   else: st.info(status)
  for item in rows:
   with st.expander(f"{item['disease']} · relevance {item['score']:.2f}",expanded=True):
    st.write(item["retrieved_context"]); st.caption(item["source"])
  st.warning("This is retrieval of user-entered notes, not an LLM diagnosis or a validated treatment recommendation. Verify all guidance with qualified professionals.")

def validation_page():
 st.title("Independent Clinical / Domain Validation"); st.warning("Software cannot declare clinical validity.")
 st.write("Manifest columns: image_id, group_id, domain, split, true_label, predicted_label, reviewer_id, adjudicated, source_id.")
 template=pd.DataFrame(columns=["image_id","group_id","domain","split","true_label","predicted_label","reviewer_id","adjudicated","source_id"])
 st.download_button("Download manifest template",template.to_csv(index=False).encode(),"validation_template.csv","text/csv")
 f=st.file_uploader("Adjudicated manifest CSV",type=["csv"])
 if f and st.button("Evaluate held-out cohort"):
  try: st.session_state.report=evaluate_manifest(f)[0]
  except Exception as e: st.error(str(e))
 if "report" in st.session_state:
  r=st.session_state.report; cols=st.columns(4)
  for col,key in zip(cols,["accuracy","macro_precision","macro_recall","macro_f1"]): col.metric(key,f"{r[key]*100:.1f}%")
  st.dataframe(pd.DataFrame(r["confusion_matrix"],index=r["labels"],columns=r["labels"])); st.error("Clinical validity NOT ESTABLISHED. "+r["protocol_warning"])

def main():
 init_store()
 if "user" not in st.session_state: auth_page(); return
 user=st.session_state.user["username"]
 with st.sidebar:
  st.markdown("## ⚛️ Hybrid Quantum Platform"); st.caption("Account: "+user)
  page=st.radio("Navigation",["Dashboard","Data Collection","Dataset Library","Preprocessing & Training","Disease Detection","Add New Disease","Analytics Dashboard","Feedback Loop","Quantum Hardware","Clinical Validation","Deep Learning Studio","Disease Knowledge RAG","Saved Models","Architecture"])
  if st.button("Sign out"): del st.session_state.user; st.rerun()
 if page=="Dashboard": dashboard(user)
 elif page=="Data Collection": data_page()
 elif page=="Dataset Library": dataset_library_page(user)
 elif page=="Preprocessing & Training": training_page(user)
 elif page=="Disease Detection": detection_page(user)
 elif page=="Add New Disease": add_disease_page(user)
 elif page=="Analytics Dashboard": analytics_page(user)
 elif page=="Feedback Loop": feedback_page(user)
 elif page=="Quantum Hardware": hardware_page()
 elif page=="Clinical Validation": validation_page()
 elif page=="Deep Learning Studio": deep_learning_page(user)
 elif page=="Disease Knowledge RAG": knowledge_rag_page(user)
 elif page=="Saved Models":
  st.title("Saved Models"); rows=list_artifacts(user)
  if rows:
   st.dataframe(pd.DataFrame([{"ID":x["id"],"Name":x["name"],"Type":x["kind"],"Created":x["created_at"]} for x in rows]),hide_index=True)
   selected=st.selectbox("Model ID",[x["id"] for x in rows])
   if st.button("Delete selected model"): delete_artifact(user,int(selected)); st.rerun()
  else: st.info("No saved models.")
 else:
  banner(); st.title("Architecture & About")
  st.markdown("""
**Implemented pipeline**
- Multi-modal data collection: image ZIPs, clinical CSVs, public tabular benchmarks.
- Preprocessing: missing-value imputation, scaling, feature selection and safe image extraction.
- Classical models: Logistic Regression, Random Forest and SVM.
- Quantum ML: four-qubit PennyLane VQC, angle embedding and trainable entangling layers.
- Hybrid fusion: 50/50 Random Forest and VQC score comparison.
- Explainability: selected features, confusion matrix, ROC curves and per-class metrics.
- Continuous learning: private disease catalogue, feedback and explicit retraining.
- Analytics: prediction distribution, score distribution and account history.
- Security: account registration, salted scrypt password hashes, private account-scoped records and PostgreSQL/SQLite.

**Architecture elements not yet implemented:** production CNN/ResNet training, LSTM/Transformer sequence models, automated segmentation/heatmaps and prospective clinical validation. Image learning currently uses transparent handcrafted colour/texture features; biosignal CSVs are treated as numeric tabular features. PennyLane VQC runs on a classical simulator. IBM Quantum is an optional real-circuit execution test. No quantum advantage or clinical diagnosis is claimed.
  """)
if __name__=="__main__": main()
