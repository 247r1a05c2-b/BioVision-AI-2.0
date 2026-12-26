from __future__ import annotations

import io
import json
import os
import uuid
from pathlib import Path
from collections import Counter

import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from utils.vision_rag import analyze_image, get_api_key, get_model_name, ask_assistant, test_gemini_connection, load_knowledge_base
from utils.trained_classifier import predict_domain
from utils.segmentation import segment_region
from utils.auth import identity, render_auth_gate
from utils.image_similarity import compare_images
from utils.evaluation import add_review, calculate_metrics, load_reviews, export_reviews
from utils.report_generator import build_pdf
from utils.storage import (
    init_db, history_enabled, save_history, history_rows,
    get_history_record, clear_history, export_history_csv, upsert_user,
)
from utils.voice import get_assistant, render_voice_controls

ROOT = Path(__file__).resolve().parent
MAX_UPLOAD_MB = int(os.getenv("BIOVISION_MAX_UPLOAD_MB", "15"))
MAX_IMAGE_SIDE = int(os.getenv("BIOVISION_MAX_IMAGE_SIDE", "1600"))

st.set_page_config(
    page_title="BioVision AI 2.0",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
:root{--bg:#071426;--panel:#0d2038;--panel2:#102944;--line:#1d4770;--cyan:#37c8f4;--blue:#397de5;--text:#e8f2ff;--muted:#9bb3cf;--green:#39d6a1}
.stApp{background:linear-gradient(rgba(4,13,27,.88),rgba(4,13,27,.94)),url("https://images.unsplash.com/photo-1532187863486-abf9dbad1b69?auto=format&fit=crop&w=2200&q=85") center/cover fixed;color:var(--text)}
[data-testid="stHeader"]{background:rgba(5,14,29,.72);backdrop-filter:blur(14px)}
[data-testid="stSidebar"]{background:linear-gradient(180deg,rgba(7,25,47,.97),rgba(4,14,29,.98));border-right:1px solid #24527d}
[data-testid="stSidebar"] *{color:#e8f2ff}
.block-container{padding-top:1.2rem;padding-bottom:2.5rem;max-width:1500px}
.hero{position:relative;overflow:hidden;min-height:250px;padding:2.5rem 2.6rem;border:1px solid rgba(91,190,238,.5);border-radius:26px;background:linear-gradient(90deg,rgba(4,19,39,.97) 0%,rgba(5,28,52,.82) 52%,rgba(5,22,43,.35) 100%),url("https://images.unsplash.com/photo-1579154341098-e4e158cc7f55?auto=format&fit=crop&w=2000&q=90") center 42%/cover;box-shadow:0 22px 65px #020914a8;margin-bottom:1.5rem}
.hero:after{content:"";position:absolute;inset:auto -5% -90px 35%;height:180px;background:radial-gradient(ellipse,rgba(28,178,232,.25),transparent 68%);pointer-events:none}
.hero h1{font-size:clamp(2.5rem,5vw,4rem);margin:.35rem 0;color:#f6fbff;letter-spacing:-2px;font-weight:800;text-shadow:0 4px 22px #001}
.hero h1 span{color:#53d8ff}
.hero p{color:#d2e8f8;margin:.65rem 0 0;font-size:1.08rem;max-width:700px;line-height:1.6}
.kicker{color:#70e0ff;text-transform:uppercase;letter-spacing:2.4px;font-size:.76rem;font-weight:800}
.panel{background:linear-gradient(145deg,rgba(16,43,69,.94),rgba(7,24,44,.94));backdrop-filter:blur(12px);border:1px solid rgba(75,151,203,.38);border-radius:18px;padding:1.15rem 1.3rem;margin:.35rem 0;box-shadow:0 12px 30px rgba(0,0,0,.16)}
.panel-title{color:#78ddff;font-weight:750;font-size:1.08rem;margin-bottom:.5rem}
.domain-card{min-height:170px;padding:1.25rem;border-radius:20px;border:1px solid rgba(99,190,235,.42);background-position:center;background-size:cover;box-shadow:0 14px 34px rgba(0,0,0,.24);display:flex;flex-direction:column;justify-content:flex-end}
.domain-card h3{color:white;font-size:1.35rem;margin:0 0 .35rem;text-shadow:0 2px 12px #000}
.domain-card p{color:#e4f4ff;margin:0;text-shadow:0 2px 10px #000}
.stButton>button{transition:all .2s ease}
.stButton>button:hover{border-color:#53d8ff;box-shadow:0 0 0 1px #53d8ff55,0 8px 22px #0018;transform:translateY(-1px)}
.small-muted{color:#9bb3cf;font-size:.85rem}
div[data-testid="stMetric"]{background:#0d2340;border:1px solid #244b73;padding:12px 14px;border-radius:14px}
div[data-testid="stMetric"] label{color:#9bb3cf}
.stButton>button[kind="primary"]{background:linear-gradient(90deg,#167fc1,#2563d9);border:1px solid #4bbde9;color:white;border-radius:10px;font-weight:700}
.stButton>button{border-radius:10px;border:1px solid #2a527b}
div[data-baseweb="select"]>div,div[data-baseweb="input"]>div,div[data-baseweb="textarea"]>div{background:#0b1e34;border-color:#244b73}
hr{border-color:#244463}
[data-testid="stExpander"]{border:1px solid #23496f;border-radius:12px;background:#0b1e34}
[data-testid="stFileUploader"]{background:#0b1e34;border:1px dashed #2b6591;border-radius:12px;padding:10px}
footer{visibility:hidden}
</style>
""", unsafe_allow_html=True)

AUTH_IDENTITY = render_auth_gate()
if AUTH_IDENTITY["authenticated"]:
    OWNER_ID = AUTH_IDENTITY["owner_id"]
    upsert_user(OWNER_ID, AUTH_IDENTITY["email"], AUTH_IDENTITY["name"])
else:
    if "biovision_owner_id" not in st.session_state:
        st.session_state["biovision_owner_id"] = uuid.uuid4().hex
    OWNER_ID = "session:" + st.session_state["biovision_owner_id"]
init_db()
CAN_SAVE_HISTORY = history_enabled()

def prepare_image(uploaded_file) -> Image.Image:
    if uploaded_file is None:
        raise ValueError("Choose an image first.")
    size = getattr(uploaded_file, "size", None)
    if size is not None and size > MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"Image is larger than the {MAX_UPLOAD_MB} MB upload limit.")
    try:
        uploaded_file.seek(0)
        with Image.open(uploaded_file) as source:
            if source.width * source.height > 30_000_000:
                raise ValueError("Image dimensions are too large. Use an image under 30 megapixels.")
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Upload a valid JPG, PNG, or WEBP image.") from exc
    image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    return image.copy()

def render_evidence(result: dict) -> None:
    refs = result.get("retrieved_references", [])
    if not refs:
        st.info("No matching local references were retrieved.")
        return
    for ref in refs:
        st.markdown(f"**{ref.get('id', 'Reference')} · {ref.get('title', 'Untitled')}**")
        st.write(ref.get("content", ""))
        if ref.get("source"):
            st.caption(ref["source"])

def render_result(result: dict, image: Image.Image, domain: str, include_review: bool = False) -> None:
    findings = result.get("possible_findings", [])
    st.markdown("### Analysis result")
    classifier = result.get("trained_classifier", {})
    if classifier.get("available"):
        st.markdown("#### Trained domain classifier · experimental")
        score_rows = classifier.get("scores", [])
        if score_rows:
            score_frame = pd.DataFrame({
                "Class": [str(item.get("class", "Unknown")).replace("_", " ") for item in score_rows],
                "Uncalibrated model score (%)": [round(float(item.get("score", 0))*100, 2) for item in score_rows],
            })
            fig = px.bar(score_frame, x="Uncalibrated model score (%)", y="Class", orientation="h",
                         range_x=[0, 100], template="plotly_dark", title="Top model outputs · not diagnostic probabilities")
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", yaxis={"categoryorder":"total ascending"})
            st.plotly_chart(fig, use_container_width=True)
        st.caption(classifier.get("interpretation", "Uncalibrated classifier scores; not diagnostic probabilities."))
    else:
        st.info(classifier.get("message", "No trained domain classifier checkpoint is installed yet. Gemini Vision + RAG analysis remains available."))
    c1,c2,c3 = st.columns(3)
    c1.metric("Domain verification", "Matched" if result.get("image_relevant") else "Uncertain")
    c2.metric("Image quality", str(result.get("image_quality","limited")).title())
    c3.metric("Retrieved references", len(result.get("retrieved_references",[])))
    st.info(result.get("verification_reason","No verification explanation was returned."))

    a,b = st.columns([1,1])
    with a:
        st.markdown("#### Visible observations")
        for item in result.get("visible_observations",[]) or ["No specific observations returned."]:
            st.write("• "+str(item))
        st.markdown("#### Best-supported finding")
        if findings:
            for finding in findings:
                st.markdown(f"**{finding.get('name','Observation')}**")
                st.write(finding.get("supporting_visual_evidence",""))
                if finding.get("caution"):
                    st.caption(finding["caution"])
        else:
            st.info("No supported possible finding. The system will not force a disease label.")
    with b:
        st.markdown("#### Preventive / next-step guidance")
        for step in result.get("recommended_next_steps",[]) or ["Seek an appropriate professional review if the concern persists."]:
            st.write("• "+str(step))
        st.markdown("#### Disease information · educational context")
        info = result.get("disease_information", {}) or {}
        if info.get("description"):
            st.write(info["description"])
        if info.get("common_causes"):
            st.write("**Possible causes:** " + "; ".join(info["common_causes"]))
        if info.get("risk_factors"):
            st.write("**Risk factors:** " + "; ".join(info["risk_factors"]))
        if result.get("preventive_guidance"):
            st.markdown("**Prevention guidance**")
            for item in result["preventive_guidance"]:
                st.write("• " + str(item))
        st.markdown("#### Severity")
        st.warning("Not clinically or agronomically graded. This version does not calculate a validated severity percentage.")
        st.markdown("#### Verification & matching")
        st.write("The AI returns one best-supported possible finding, or no disease name when evidence is insufficient. Image-domain relevance is checked by Gemini. The optional reference panel compares the uploaded image with a reference image supplied in this session using perceptual hashing. Its score is visual resemblance only—not disease probability, diagnostic confidence, or proof that the reference is verified. An automatically curated, independently verified disease-image library and semantic disease matcher are not yet configured.")

    with st.expander("Disease-region segmentation"):
        overlay, percentage, method = segment_region(image, domain)
        if overlay is not None:
            st.image(overlay, caption="Predicted region from the installed segmentation checkpoint.", use_container_width=True)
            st.metric("Pixels in predicted mask", f"{percentage:.1f}%")
        else:
            st.info("No validated segmentation mask is available for this image.")
        st.caption(method)
    with st.expander("RAG evidence and source trail", expanded=True):
        render_evidence(result)
    with st.expander("Uncertainty and limitations"):
        for item in result.get("limitations",[]) or ["A photo alone cannot establish a diagnosis."]:
            st.write("• "+str(item))
        st.caption("The language model is not a calibrated classifier. Findings are hypotheses for educational review only.")

    st.caption(f"Model: {result.get('model',get_model_name())} · Retrieval: local lexical RAG")
    st.warning("BioVision AI is an educational prototype, not a medical, veterinary, or agricultural diagnostic device. Do not use it for emergencies, medication decisions, or pesticide selection. Consult a qualified professional.")
    pdf = build_pdf(image, domain, result)
    st.download_button("⬇ Download PDF report", pdf, "BioVision_AI_2_Report.pdf", "application/pdf", key=f"pdf_{domain}_{len(json.dumps(result,default=str))}")

    if include_review:
        with st.expander("Add independent reviewer label"):
            truth = st.text_input("Reviewer-confirmed label", key=f"truth_{domain}")
            if st.button("Save reviewed label", key=f"review_{domain}"):
                if truth.strip():
                    prediction = findings[0].get("name","Uncertain") if findings else "No supported finding"
                    add_review(domain, truth.strip(), prediction)
                    st.success("Saved. Evaluation metrics will include this reviewed pair.")
                else:
                    st.error("Enter a reviewer-confirmed label.")

def render_dashboard():
    st.markdown("### Analytical dashboard")
    rows = history_rows(500, OWNER_ID) if CAN_SAVE_HISTORY else []
    reviews = load_reviews()
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Saved analyses",len(rows))
    c2.metric("Reviewed labels",len(reviews))
    c3.metric("Domains",len({r.get("domain") for r in rows}) if rows else 0)
    c4.metric("AI model",get_model_name())
    if rows:
        df = pd.DataFrame(rows)
        left,right=st.columns(2)
        with left:
            counts=df["domain"].value_counts().rename_axis("Domain").reset_index(name="Analyses")
            fig=px.pie(counts,names="Domain",values="Analyses",hole=.55,title="Analysis distribution",template="plotly_dark")
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig,use_container_width=True)
        with right:
            df["created"]=pd.to_datetime(df["created"],errors="coerce")
            trend=df.dropna(subset=["created"]).assign(Date=lambda x:x["created"].dt.date).groupby("Date").size().reset_index(name="Analyses")
            fig=px.line(trend,x="Date",y="Analyses",markers=True,title="Analysis trend",template="plotly_dark")
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig,use_container_width=True)
        if "finding" in df.columns:
            finding_counts = df["finding"].fillna("Unspecified").replace("", "Unspecified").value_counts().head(10).rename_axis("Recorded finding").reset_index(name="Saved analyses")
            fig = px.bar(finding_counts, x="Saved analyses", y="Recorded finding", orientation="h", title="Most frequent recorded findings", template="plotly_dark")
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", yaxis={"categoryorder":"total ascending"})
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Counts reflect this application's saved analysis history only; they are not disease prevalence or population statistics.")
    else:
        st.info("No saved history is available for this account/session yet.")
    metrics=calculate_metrics(reviews)
    if metrics:
        st.markdown("#### Human-reviewed evaluation")
        cols=st.columns(4)
        for col,key in zip(cols,["accuracy","precision_macro","recall_macro","f1_macro"]):
            col.metric(key.replace("_"," ").title(),f"{metrics[key]*100:.1f}%")
        st.caption(metrics.get("interpretation","Metrics are calculated only from reviewed labels."))
    else:
        st.info("Model metrics are hidden until at least two independent review records exist. No sample accuracy is fabricated.")

st.sidebar.markdown("## 🧬 BioVision AI")
st.sidebar.caption("MULTIMODAL ANALYSIS WORKSPACE")
page=st.sidebar.radio("Navigation",["Overview","Image Analysis","AI Assistant","Analytics Dashboard","Evaluation Lab","Dataset & Validation","History & Reports","Privacy & Safety","About"])
selected_domain = st.sidebar.selectbox(
    "Choose analysis domain",
    ["plant", "human", "animal"],
    format_func=lambda x: {"plant": "🌿 Plant / Agriculture", "human": "🧑 Human / Health", "animal": "🐾 Animal / Veterinary"}[x],
    key="domain_selector",
)
voice_on=st.sidebar.toggle("Voice assistant",value=True)
get_assistant().enabled=voice_on
st.sidebar.markdown("---")
st.sidebar.caption("Gemini Vision · Local RAG · Python 3.12")
st.markdown("""
<div class="hero">
 <div class="kicker">✦ Multimodal intelligence · Humans · Animals · Plants</div>
 <h1>BioVision <span>AI 2.0</span></h1>
 <p>See beyond the image. Explore AI-assisted observations, trusted reference evidence and responsible preventive guidance in one intelligent workspace.</p>
 <div style="margin-top:1.15rem;color:#a9dff5;font-size:.88rem;letter-spacing:.4px">GEMINI VISION&nbsp; · &nbsp;RETRIEVAL-AUGMENTED GENERATION&nbsp; · &nbsp;RESPONSIBLE AI</div>
</div>
""",unsafe_allow_html=True)

if page=="Overview":
    st.markdown("### System workflow")
    stages=[
        ("01","User input","Domain, subject/species name, main image and optional symptoms"),
        ("02","Preprocessing","Format validation, EXIF orientation, resize and normalization"),
        ("03","Domain routing","Separate plant, human and animal workflows"),
        ("04","Image quality","Check image clarity and suitability before analysis"),
        ("05","Trained classifier","Optional domain-specific model; top class scores when weights exist"),
        ("06","Gemini Vision","Multimodal image observations with contextual prompts"),
        ("07","Symptom context","Combine user-entered symptoms and affected-area details"),
        ("08","RAG retrieval","Retrieve relevant trusted local knowledge-base records"),
        ("09","LLM explanation","Generate cautious, evidence-grounded educational explanations"),
        ("10","Confidence gate","Allow uncertainty; do not force a disease label"),
        ("11","Image verification","Check domain relevance and visual quality"),
        ("12","Reference matching","Optional user-supplied reference-image similarity"),
        ("13","Severity review","No numeric severity claim until validated per domain"),
        ("14","Preventive guidance","Safe, non-prescriptive next steps and professional referral"),
        ("15","Final report","Findings, sources, limitations and PDF export"),
        ("16","Analytics","History, distributions and independently reviewed metrics"),
    ]
    cols=st.columns(4)
    for i,(num,title,desc) in enumerate(stages):
        with cols[i%4]:
            st.markdown(f'<div class="panel"><div class="kicker">{num}</div><div class="panel-title">{title}</div><div class="small-muted">{desc}</div></div>',unsafe_allow_html=True)
    st.markdown("### Explore BioVision")
    st.markdown("""
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px;margin:.4rem 0 1.2rem">
      <div class="domain-card" style="background-image:linear-gradient(0deg,rgba(3,13,25,.88),rgba(3,13,25,.05)),url('https://images.unsplash.com/photo-1501004318641-b39e6451bec6?auto=format&fit=crop&w=850&q=85')"><h3>🌿 Plant intelligence</h3><p>Crop, leaf and plant image review</p></div>
      <div class="domain-card" style="background-image:linear-gradient(0deg,rgba(3,13,25,.88),rgba(3,13,25,.05)),url('https://images.unsplash.com/photo-1559757175-0eb30cd8c063?auto=format&fit=crop&w=850&q=85')"><h3>🧑 Human health</h3><p>Educational visual observations</p></div>
      <div class="domain-card" style="background-image:linear-gradient(0deg,rgba(3,13,25,.88),rgba(3,13,25,.05)),url('https://images.unsplash.com/photo-1548199973-03cce0bbc87b?auto=format&fit=crop&w=850&q=85')"><h3>🐾 Animal wellness</h3><p>Preliminary veterinary image review</p></div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("### Quick start")
    st.write("Choose a domain, enter the species or subject type, and upload a clear image. Symptoms and extra details are optional—add them only when they help distinguish similar conditions.")
    st.markdown("### Voice-guided quick start")
    guide = {
        "plant": "You selected the plant and agriculture domain. Choose a clear image and enter the plant or crop name. That is enough to start. Add symptoms or soil details only if they are known and may help distinguish similar issues. Confirm permission, run image review, and read the possible findings and preventive next steps. Do not apply pesticides based only on this AI result; consult an agricultural expert.",
        "human": "You selected the human health education domain. Upload an appropriate, non-identifying image only with permission and enter a general subject description, not a person's name. Extra symptoms are optional. This is educational information, not a medical diagnosis. Do not use it for emergencies, medication or treatment decisions. Contact a qualified clinician for medical concerns.",
        "animal": "You selected the animal and veterinary domain. Upload a clear image and enter the animal species or breed. That is enough to start. Add symptoms, age group or affected area only if relevant and known. Confirm permission before sending the image to Gemini. This is not a veterinary diagnosis; contact a qualified veterinarian and do not give medicines based only on this result."
    }[selected_domain]
    render_voice_controls(guide, key="overview_guide")
    a,b=st.columns(2)
    with a:
        st.markdown('<div class="panel"><div class="panel-title">Available now</div>Gemini Vision · local evidence retrieval (RAG) · follow-up LLM assistant · image upload and camera · PDF reports · voice helper · PostgreSQL history · evaluation and review tools</div>',unsafe_allow_html=True)
    with b:
        st.markdown('<div class="panel"><div class="panel-title">Validation still required</div>Verified disease-image corpus · trained segmentation weights · independent benchmark · expert-approved guidance · Google account credentials for private sign-in</div>',unsafe_allow_html=True)
    kb_count = len(load_knowledge_base())
    st.caption(f"RAG knowledge base: {kb_count} curated reference records · configured Gemini model: {get_model_name()}")
    if get_api_key():
        st.success("Gemini API key is present in the server environment. Run a connection check before image analysis.")
        if st.button("Test Gemini API connection", key="test_gemini_connection"):
            with st.spinner("Testing Gemini API without sending an image…"):
                try:
                    health = test_gemini_connection()
                    st.success(f"{health['message']} Active model: {health['model']}")
                except Exception as exc:
                    st.error(f"Gemini connection test failed: {exc}")
    else:
        st.error("GEMINI_API_KEY is not configured. Add it to Render environment variables to enable image analysis and the AI assistant.")

elif page=="Image Analysis":
    st.markdown("### 01 · User input layer")
    left,right=st.columns([1.05,.95],gap="large")
    with left:
        domain=st.session_state.get("domain_selector", "plant")
        st.markdown("**Selected domain:** " + {"plant":"🌿 Plant / Agriculture","human":"🧑 Human / Medical education","animal":"🐾 Animal / Veterinary"}[domain])
        subject_label = {"plant":"Plant / crop name","human":"Person / affected subject name (avoid personal identifiers)","animal":"Animal species / breed"}[domain]
        subject_name=st.text_input(subject_label,placeholder={"plant":"e.g. Tomato, Rose, Mango","human":"e.g. Adult / child (do not enter a person's name)","animal":"e.g. Dog, Cat, Cow"}[domain])
        st.caption("Required: choose a domain, enter the species / subject type, and upload a clear image. All other details are optional.")
        symptoms = ""
        affected_part = ""
        extra = ""
        with st.expander("Add optional details (only if known or relevant)"):
            symptoms=st.text_area("Symptoms / visible changes (optional)",placeholder="Only add details that may help distinguish similar conditions…",height=85,max_chars=1000)
            affected_part=st.text_input("Affected area / plant part (optional)",placeholder="e.g. leaf, stem, skin, paw")
            extra=""
            if domain == "plant":
                soil=st.selectbox("Soil / growing medium (optional)",["Not provided","Sandy","Clay","Loamy","Silty","Peaty","Chalky","Potting mix","Hydroponic"])
                if soil != "Not provided":
                    extra += f"Soil type: {soil}. "
            if domain == "animal":
                age_group=st.selectbox("Animal age group (optional)",["Not provided","Young","Adult","Senior"])
                if age_group != "Not provided":
                    extra += f"Age group: {age_group}. "
        upload=st.file_uploader(f"Upload image · JPG / PNG / WEBP · max {MAX_UPLOAD_MB} MB",type=["jpg","jpeg","png","webp"])
        camera=st.camera_input("Or capture an image")
        selected=upload or camera
        image=None
        if selected:
            try:
                image=prepare_image(selected)
                st.image(image,caption="Prepared image · orientation corrected · metadata stripped",use_container_width=True)
            except ValueError as exc:
                st.error(str(exc))
        with st.expander("Reference image similarity · optional", expanded=False):
            st.caption("This feature is completely optional. You can run the plant / subject image analysis using only the subject name and your uploaded image. Reference comparison is not used by the AI analysis.")
            enable_reference_check = st.checkbox(
                "I want to compare with a separate reference image",
                value=False,
                key="enable_reference_similarity",
            )
            if enable_reference_check:
                reference_file = st.file_uploader(
                    "Upload a reference image (optional comparison)",
                    type=["jpg", "jpeg", "png", "webp"],
                    key="reference_image",
                )
                reference_source = st.text_input(
                    "Reference source / URL (optional)",
                    placeholder="Institution, publication, or source URL",
                    key="reference_image_source",
                )
                if image is not None and reference_file is not None:
                    try:
                        reference_image = prepare_image(reference_file)
                        comparison = compare_images(image, reference_image)
                        st.image([image, reference_image], caption=["Uploaded image", "Reference image"], use_container_width=True)
                        st.metric("Perceptual visual similarity", f"{comparison['similarity_percent']:.1f}%")
                        st.caption(f"Method: {comparison['method']} · Hamming distance: {comparison['hamming_distance']}/64")
                        st.info(comparison["interpretation"])
                        if reference_source.strip():
                            st.caption("Reference supplied by user: " + reference_source.strip())
                    except Exception as exc:
                        st.error(f"Could not compare the two images: {exc}")
                elif image is None:
                    st.info("Upload your main image first. The reference image is only needed if you choose to compare.")

        context_query=" ".join(x for x in [
            f"Subject/species: {subject_name}" if subject_name.strip() else "",
            f"Optional symptoms: {symptoms}" if symptoms.strip() else "",
            f"Optional affected part: {affected_part}" if affected_part.strip() else "",
            extra,
        ] if x)
        consent=st.checkbox("I have permission to upload this image and understand it will be sent to Google's Gemini API.")
        save_requested=False
        if CAN_SAVE_HISTORY:
            save_requested=st.checkbox("Save this analysis to your session history (includes the image)",value=False)
        else:
            st.caption("History is scoped to your signed-in OIDC subject." if AUTH_IDENTITY["authenticated"] else "Demo mode: history is scoped to this browser session. Sign-in is not configured; do not treat this as a private account.")
        api_ready=bool(get_api_key())
        if not api_ready:
            st.warning("Gemini API key is missing. Add GEMINI_API_KEY to enable analysis.")
        run=st.button("🔍 Run image review + RAG",type="primary",disabled=(image is None or not subject_name.strip() or not consent or not api_ready),use_container_width=True)
        if image is not None and not subject_name.strip():
            st.info("Enter the species / subject type to continue.")
    with right:
        st.markdown("### 02 · Preprocessing and routing")
        st.markdown('<div class="panel">✓ Image format and size validation<br>✓ EXIF orientation correction<br>✓ RGB normalization and resize<br>✓ Metadata-stripping re-encode<br>✓ Human / Animal / Plant domain routing</div>',unsafe_allow_html=True)
        if run and image is not None:
            with st.spinner("Checking image quality, reviewing visible features and retrieving references…"):
                try:
                    result=analyze_image(image,domain,context_query=context_query)
                    try:
                        result["trained_classifier"]=predict_domain(image,domain)
                    except Exception as classifier_exc:
                        result["trained_classifier"]={"available":False,"message":f"Optional classifier unavailable: {classifier_exc}"}
                    st.session_state["last_result"]=result
                    st.session_state["last_image"]=image.copy()
                    st.session_state["last_domain"]=domain
                    st.session_state["last_context"]=context_query
                    if save_requested and CAN_SAVE_HISTORY:
                        record_id=save_history(domain,result,image,OWNER_ID)
                        st.success(f"Saved analysis #{record_id}")
                except Exception as exc:
                    st.error(f"Analysis failed: {exc}")
                    result=None
        else:
            result=st.session_state.get("last_result")
            if result and st.session_state.get("last_domain")!=domain:
                result=None
        if result:
            render_result(result,st.session_state.get("last_image",image),st.session_state.get("last_domain",domain),True)

elif page=="AI Assistant":
    st.markdown("### RAG + LLM guided assistant")
    domain=st.session_state.get("last_domain", st.session_state.get("domain_selector","plant"))
    analysis=st.session_state.get("last_result")
    st.caption(f"Current context domain: {domain.title()}")
    st.markdown("### Voice guide")
    guide_text = {
        "plant": "For plant concerns, upload a clear photo, enter the plant species, describe the symptoms and affected plant part, and optionally provide soil type. Review the AI suggestions as preliminary information. Ask a local agricultural extension officer or plant pathologist before using any pesticide.",
        "human": "For human health concerns, avoid uploading identifying information. Describe symptoms and the affected area. This tool provides educational information only and cannot diagnose. Contact a qualified clinician and seek emergency help for urgent symptoms.",
        "animal": "For animal concerns, identify the species, describe symptoms and upload a clear photo of the affected area. The result is preliminary information only. Contact a qualified veterinarian and do not administer medication based on AI output."
    }[domain]
    render_voice_controls(guide_text, key="assistant_guide")
    if "chat" not in st.session_state:
        st.session_state.chat=[]
    for message in st.session_state.chat:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    question=st.chat_input("Ask about the observations, references or safe next steps…")
    if question:
        st.session_state.chat.append({"role":"user","content":question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Retrieving references and preparing an answer…"):
                try:
                    answer=ask_assistant(question,domain,analysis)
                except Exception as exc:
                    answer=f"Assistant unavailable: {exc}"
                st.markdown(answer)
        st.session_state.chat.append({"role":"assistant","content":answer})
        if voice_on:
            get_assistant().speak(answer[:900])
        render_voice_controls(answer[:1800], key="assistant_answer")

elif page=="Analytics Dashboard":
    render_dashboard()

elif page=="Evaluation Lab":
    st.markdown("### Model evaluation · reviewer-verified records")
    reviews=load_reviews()
    st.write(f"Reviewed image-label pairs: **{len(reviews)}**")
    metrics=calculate_metrics(reviews)
    if metrics:
        cols=st.columns(4)
        for col,key in zip(cols,["accuracy","precision_macro","recall_macro","f1_macro"]):
            col.metric(key.replace("_"," ").title(),f"{metrics[key]*100:.1f}%")
        st.caption(metrics["interpretation"])
        with st.expander("Confusion matrix and per-class metrics"):
            st.write("Labels:",metrics["labels"])
            st.dataframe(pd.DataFrame(metrics["confusion_matrix"],index=metrics["labels"],columns=metrics["labels"]))
            st.json(metrics.get("per_class",{}))
    else:
        st.info("At least two independently reviewed labels are required. Metrics are not invented.")
    st.download_button("Download reviewed labels CSV",export_reviews(),"biovision_reviewed_labels.csv","text/csv")

elif page=="Dataset & Validation":
    st.markdown("### Dataset provenance register")
    catalog_path = ROOT / "data" / "reference_catalog.json"
    try:
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    except Exception:
        catalog = {"sources": []}
    catalog_rows = []
    for source in catalog.get("sources", []):
        catalog_rows.append({
            "Domain": source.get("domain"),
            "Dataset": source.get("title"),
            "Labels": source.get("label_type"),
            "Images": str(source.get("image_count") or "Not specified"),
            "Licence": source.get("license"),
            "Status": source.get("status"),
            "Source": source.get("url"),
        })
    if catalog_rows:
        st.dataframe(pd.DataFrame(catalog_rows), use_container_width=True, hide_index=True)
    st.warning("A listed source is not automatically imported, licensed for redistribution, expert-approved, or suitable for every disease task. Read docs/DATA_GOVERNANCE.md before use.")
    st.markdown("### Independent benchmark")
    benchmark_path = ROOT / "benchmark_metrics.json"
    if benchmark_path.is_file():
        try:
            metrics = json.loads(benchmark_path.read_text(encoding="utf-8"))
            st.write(f"Status: {metrics.get('status')} · held-out test rows: {metrics.get('n_test')}")
            cols = st.columns(4)
            for col, key in zip(cols, ["accuracy", "precision_macro", "recall_macro", "f1_macro"]):
                col.metric(key.replace("_", " ").title(), f"{metrics[key]*100:.2f}%")
            st.caption(metrics.get("warning", "See docs/BENCHMARK_PROTOCOL.md for the evaluation protocol."))
        except Exception as exc:
            st.error("Benchmark file could not be read: " + str(exc))
    else:
        st.info("No independently labelled, adjudicated held-out benchmark is installed. Accuracy, precision, recall and F1 are therefore not reported.")
    st.markdown("### Segmentation readiness")
    checkpoint = os.getenv("BIOVISION_SEGMENTATION_MODEL", str(ROOT / "models" / "lesion_segmenter.pt"))
    st.write("Segmentation checkpoint:", "Installed" if Path(checkpoint).is_file() else "Not installed")
    st.caption("A checkpoint must be trained and independently evaluated against domain-specific pixel masks. See docs/SEGMENTATION.md.")

elif page=="History & Reports":
    st.markdown("### Analysis history")
    if not CAN_SAVE_HISTORY:
        st.info("History is scoped to this active browser session, not an authenticated account. Use a private device and avoid identifying or highly sensitive images.")
    else:
        rows=history_rows(owner_id=OWNER_ID)
        if rows:
            st.dataframe([{"ID":r["id"],"Date":r["created"],"Domain":r["domain"],"Finding":r["finding"],"References":r["refs"]} for r in rows],use_container_width=True,hide_index=True)
            st.download_button("Export history CSV",export_history_csv(OWNER_ID),"biovision_history.csv","text/csv")
            selected_id=st.selectbox("Open saved report",[r["id"] for r in rows])
            record=get_history_record(selected_id,OWNER_ID)
            if record:
                try:
                    stored_result=record.get("result_json") or "{}"
                    result=stored_result if isinstance(stored_result,dict) else json.loads(stored_result)
                    saved=Image.open(io.BytesIO(record["image"])).convert("RGB")
                    if result:
                        st.image(saved,use_container_width=True)
                        render_result(result,saved,record["domain"])
                    else:
                        st.warning("Legacy record does not contain the complete result.")
                except Exception as exc:
                    st.error(f"Could not restore report: {exc}")
            confirm=st.checkbox("I understand this permanently deletes all local history.")
            if st.button("Delete all history",disabled=not confirm):
                st.success(f"Deleted {clear_history(OWNER_ID)} records.")
                st.rerun()
        else:
            st.info("No saved analyses yet.")

elif page=="Privacy & Safety":
    st.markdown("### Privacy, consent and responsible use")
    st.markdown("""
    - Images are sent to Google's Gemini API only after the user chooses to run analysis and confirms permission.
    - Avoid names, addresses, faces, patient identifiers and other unnecessary personal details.
    - EXIF metadata is stripped from the image sent for analysis.
    - When OIDC is configured and enabled, saved records are scoped to the authenticated provider subject. Without sign-in, demo history is scoped only to the active browser session.
    - Do not use this application for emergency decisions, diagnosis, prescriptions or pesticide selection.
    - Human and animal concerns must be reviewed by qualified professionals.
    """)
    st.warning("A photo cannot reliably confirm or rule out a human or animal condition. Plant issues also require species, environment and local expert context.")
    st.markdown("[Google Gemini API terms and privacy](https://ai.google.dev/gemini-api/terms)")

elif page=="About":
    st.markdown("### Architecture and implementation status")
    st.write("BioVision AI 2.0 is a separate, lightweight Streamlit application. It uses Gemini Vision plus a transparent local lexical reference retriever. It does not import BioVision 1's TensorFlow models or training datasets.")
    st.markdown("""
    | Diagram layer | Current implementation |
    |---|---|
    | User input | Required domain, species / subject type and image; optional symptoms and relevant context |
    | Preprocessing | Validation, EXIF correction, resize, RGB conversion, metadata stripping |
    | Domain routing | Human / animal / plant selection |
    | AI analysis | Gemini multimodal image review |
    | Verification | Domain relevance, image quality, local evidence trail, optional pHash visual comparison against a user-supplied reference image |
    | Known / unknown handling | Possible findings or explicit uncertainty; RAG context either way |
    | Severity | Not validated; no numeric severity score |
    | Knowledge layer | Local JSON references with source URLs; lexical ranking |
    | Dashboard | Saved-history distribution/trend and reviewed-label metrics |
    | Reporting | PDF and CSV export |
    """)
    st.markdown("### IOMP project details · Batch 21")
    st.markdown("""
    **Tentative title:** BioVision AI — A Multimodal AI-Based Disease Identification, Image Verification and Intelligent Preventive Guidance System

    **Domain:** Artificial Intelligence and Machine Learning (AIML) · Healthcare

    **Problem statement:** Identifying diseases in humans, animals and plants is challenging because symptoms and visual signs may be similar, while access to reliable diagnostic guidance is limited. BioVision AI combines Computer Vision, Machine Learning, RAG and LLMs to review images and symptoms, compare visual evidence with optional references, and provide cautious preventive guidance.

    **Objectives**
    - Identify possible conditions using images, subject/species names and optional symptoms.
    - Analyze images with domain-specific computer vision and multimodal AI.
    - Retrieve relevant information from trusted references and generate evidence-grounded explanations.
    - Present model outputs, matching information and reviewed performance metrics in an analytical dashboard.
    - Compare the uploaded image with a separate reference image only when the user opts in.

    **Proposed technologies:** Python, Machine Learning, Computer Vision, Multimodal AI, RAG, LLMs, Gemini Vision and Data Visualization.

    **Keywords:** Multimodal AI, Disease Identification, Computer Vision, Image Processing, Image Similarity Analysis, Symptom Analysis, RAG, LLMs, Generative AI, Preventive Guidance, Visual Verification.

    **Expected outcome:** An interactive preliminary guidance system for human, animal and plant image review. It is an educational support prototype, not a replacement for professional diagnosis.
    """)
    st.markdown("**Project team**")
    st.write("1. Shaik Irfan Hussain — 247R1A05C2")
    st.write("2. Vigneshwar — 257R5A0507")
    st.write("3. Vinay — 247R1A0568")
    st.info("Production prerequisites: train and install domain-specific classifiers using correctly licensed labelled datasets; install a domain-validated segmentation checkpoint; obtain expert-reviewed guidance; and run an independent held-out benchmark. The repository includes the RAG/LLM pipeline and evaluation tools, not fabricated model results.")
    st.code(f"Python runtime: 3.12\nGemini model: {get_model_name()}\nAPI key configured: {'Yes' if get_api_key() else 'No'}\nHistory enabled: {'Yes' if CAN_SAVE_HISTORY else 'No'}")
