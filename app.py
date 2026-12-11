from __future__ import annotations

import io
import json
import os
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from utils.vision_rag import analyze_image, get_api_key, get_model_name, ask_assistant
from utils.visual_analysis import create_overlay
from utils.evaluation import add_review, calculate_metrics, load_reviews, export_reviews
from utils.report_generator import build_pdf
from utils.storage import (
    init_db, history_enabled, save_history, history_rows,
    get_history_record, clear_history, export_history_csv,
)
from utils.voice import get_assistant

ROOT = Path(__file__).resolve().parent
MAX_UPLOAD_MB = int(os.getenv("BIOVISION_MAX_UPLOAD_MB", "15"))
MAX_IMAGE_SIDE = int(os.getenv("BIOVISION_MAX_IMAGE_SIDE", "1600"))

st.set_page_config(page_title="BioVision AI 2.0", page_icon="🧬", layout="wide")
st.markdown(
    """
    <style>
    .stApp{background:linear-gradient(145deg,#071521,#0b2027 55%,#102c2b);color:#edf7f5}
    [data-testid="stSidebar"]{background:#0b1b25}
    .hero{padding:1.5rem;border:1px solid #2b655b;border-radius:18px;background:linear-gradient(110deg,#123b39,#102b3b)}
    .small{color:#a9c6c1;font-size:.9rem}
    </style>
    """,
    unsafe_allow_html=True,
)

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
                raise ValueError("Image dimensions are too large. Please use an image under 30 megapixels.")
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("This image could not be read. Upload a valid JPG, PNG, or WEBP file.") from exc
    image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    return image.copy()


def render_evidence(result: dict) -> None:
    references = result.get("retrieved_references", [])
    if not references:
        st.info("No matching local references were retrieved for this analysis.")
        return
    for reference in references:
        st.markdown(f"**{reference.get('id', 'Reference')} · {reference.get('title', 'Untitled')}**")
        st.write(reference.get("content", ""))
        source = reference.get("source", "")
        if source:
            st.caption(source)


def render_result(result: dict, image: Image.Image, domain: str, include_review: bool = False) -> None:
    st.subheader("Image verification")
    relevant = "Yes" if result.get("image_relevant") else "Uncertain / no"
    quality = str(result.get("image_quality", "limited")).upper()
    st.write(f"**Domain match:** {relevant}  ·  **Image quality:** {quality}")
    st.write(result.get("verification_reason", ""))

    observations = result.get("visible_observations", [])
    st.markdown("**Visible observations**")
    if observations:
        for observation in observations:
            st.write(f"• {observation}")
    else:
        st.info("No specific visible observations were returned.")

    st.markdown("**Possible findings — not a diagnosis**")
    findings = result.get("possible_findings", [])
    if findings:
        for finding in findings:
            st.markdown(f"**{finding.get('name', 'Observation')}** — {finding.get('supporting_visual_evidence', '')}")
            if finding.get("caution"):
                st.caption(finding["caution"])
    else:
        st.info("No supported possible finding was returned for this image.")

    st.markdown("**Recommended next steps**")
    for step in result.get("recommended_next_steps", []):
        st.write(f"• {step}")

    if result.get("limitations"):
        with st.expander("Limitations and uncertainty"):
            for item in result["limitations"]:
                st.write(f"• {item}")

    with st.expander("RAG evidence trail", expanded=True):
        render_evidence(result)

    with st.expander("Visual region overlay — heuristic only"):
        overlay, percentage, method = create_overlay(image, domain)
        st.image(
            overlay,
            caption="Highlighted local colour outliers; not confirmed disease or infection regions.",
            use_container_width=True,
        )
        st.metric("Pixels flagged by visual heuristic", f"{percentage:.1f}%")
        st.caption(method)

    st.caption(
        f"Model: {result.get('model', get_model_name())} · "
        f"Retrieval: local lexical ranking · "
        f"References retrieved: {len(result.get('retrieved_references', []))}"
    )
    st.warning(
        "BioVision is an educational decision-support prototype, not a diagnostic device. "
        "Gemini output is not a calibrated probability and may be wrong. A photo cannot "
        "confirm or rule out a human or animal condition. Seek a qualified clinician, "
        "veterinarian, or plant-health professional."
    )

    pdf = build_pdf(image, domain, result)
    st.download_button(
        "⬇️ Download analysis PDF",
        data=pdf,
        file_name="BioVision_AI_2_Report.pdf",
        mime="application/pdf",
        key=f"pdf_{domain}_{len(json.dumps(result, default=str))}",
    )

    if include_review:
        st.markdown("**Was this result independently reviewed?**")
        truth = st.text_input(
            "Human reviewer-confirmed label (optional)",
            key=f"truth_label_{domain}",
        )
        if st.button("Save reviewed label", key=f"save_review_{domain}"):
            if not truth.strip():
                st.info("Enter a reviewer-confirmed label first.")
            else:
                prediction = findings[0].get("name", "Uncertain") if findings else "No supported finding"
                add_review(domain, truth.strip(), prediction)
                st.success("Reviewed label saved. Evaluation metrics now include this record.")


st.sidebar.title("🧬 BioVision AI 2.0")
page = st.sidebar.radio(
    "Workspace",
    ["Image Analysis", "AI Assistant", "Evaluation Lab", "History & Reports", "Privacy & Safety", "About"],
)
voice_on = st.sidebar.toggle("Voice assistant", value=False)
get_assistant().enabled = voice_on
st.sidebar.caption("Gemini Vision + local RAG · no disease classifier training")
st.markdown(
    """
    <div class="hero">
      <h1>BioVision AI 2.0</h1>
      <p>Multidomain image review for plants, humans, and animals — with a transparent local evidence trail.</p>
      <span class="small">Educational decision support · not a medical, veterinary, or agricultural diagnosis</span>
    </div>
    """,
    unsafe_allow_html=True,
)

if page == "Image Analysis":
    left, right = st.columns([1, 1])
    with left:
        domain = st.selectbox("Choose image domain", ["plant", "human", "animal"])
        upload = st.file_uploader(
            f"Upload an image (JPG, PNG, WEBP; max {MAX_UPLOAD_MB} MB)",
            type=["jpg", "jpeg", "png", "webp"],
        )
        camera = st.camera_input("Or capture using camera")
        selected_file = upload or camera
        image = None
        if selected_file:
            try:
                image = prepare_image(selected_file)
            except ValueError as exc:
                st.error(str(exc))
        if image is not None:
            st.image(image, caption="Image prepared for review (metadata removed)", use_container_width=True)

        context_query = st.text_area(
            "Optional context to improve evidence retrieval",
            placeholder="Example: tomato leaf with yellow spots after heavy rain",
            help="Describe the visible concern or context. Do not include names, addresses, or other personal details.",
            max_chars=600,
        )
        consent = st.checkbox(
            "I have permission to upload this image and understand it will be sent to Google's Gemini API for analysis."
        )
        save_requested = False
        if CAN_SAVE_HISTORY:
            save_requested = st.checkbox(
                "Save this analysis and image in this deployment's local history",
                value=True,
            )
        else:
            st.info(
                "Server-side history is disabled in this deployment to avoid storing visitors' "
                "images in a shared public database."
            )

        api_ready = bool(get_api_key())
        if not api_ready:
            st.warning("Gemini API key is not configured. Add GEMINI_API_KEY to enable image analysis.")
        run = st.button(
            "🔍 Analyze with Gemini Vision + RAG",
            type="primary",
            disabled=(image is None or not consent or not api_ready),
        )

    with right:
        if run and image is not None:
            with st.spinner("Verifying image and retrieving relevant evidence…"):
                try:
                    result = analyze_image(image, domain, context_query=context_query)
                    st.session_state["last_result"] = result
                    st.session_state["last_image"] = image.copy()
                    st.session_state["last_domain"] = domain
                    if save_requested and CAN_SAVE_HISTORY:
                        record_id = save_history(domain, result, image)
                        st.success(f"Analysis saved to local history (record #{record_id}).")
                except Exception as exc:
                    st.error(f"Analysis could not be completed: {exc}")
                    result = None
        else:
            result = st.session_state.get("last_result")
            if result and st.session_state.get("last_domain") != domain:
                result = None

        if result:
            last_image = st.session_state.get("last_image", image)
            render_result(result, last_image, st.session_state.get("last_domain", domain), include_review=True)

elif page == "AI Assistant":
    st.subheader("BioVision guided assistant")
    st.write(
        "Ask about the current image review, evidence sources, image quality, safe next steps, "
        "or how the application works."
    )
    domain = st.session_state.get("last_domain", "plant")
    analysis = st.session_state.get("last_result")
    if "chat" not in st.session_state:
        st.session_state.chat = []
    for message in st.session_state.chat:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    question = st.chat_input("Ask BioVision…")
    if question:
        st.session_state.chat.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                try:
                    answer = ask_assistant(question, domain, analysis)
                except Exception as exc:
                    answer = f"Assistant unavailable: {exc}"
                st.markdown(answer)
        st.session_state.chat.append({"role": "assistant", "content": answer})
        if voice_on:
            get_assistant().speak(answer[:900])

elif page == "Evaluation Lab":
    st.subheader("Evaluation metrics — human-reviewed labels only")
    reviews = load_reviews()
    st.write(f"Reviewed image-label pairs: **{len(reviews)}**")
    metrics = calculate_metrics(reviews)
    if metrics:
        columns = st.columns(4)
        for column, key in zip(columns, ["accuracy", "precision_macro", "recall_macro", "f1_macro"]):
            column.metric(key.replace("_", " ").title(), f"{metrics[key] * 100:.1f}%")
        st.caption(
            "Metrics measure agreement with the labels entered by reviewers. They are not "
            "clinical accuracy, a certified benchmark, or evidence of diagnostic validity."
        )
        st.write("**Per-domain results**")
        for domain_name, values in metrics.get("by_domain", {}).items():
            with st.expander(f"{domain_name.title()} · {values['sample_count']} reviewed pairs"):
                cols = st.columns(4)
                for col, key in zip(cols, ["accuracy", "precision_macro", "recall_macro", "f1_macro"]):
                    col.metric(key.replace("_", " ").title(), f"{values[key] * 100:.1f}%")
        with st.expander("Class-level metrics"):
            st.json(metrics.get("per_class", {}))
    else:
        st.info(
            "At least two reviewed examples are required. Metrics remain unavailable rather "
            "than being fabricated. Add independently reviewed labels after image analysis."
        )
    st.download_button(
        "Download reviewed labels CSV",
        data=export_reviews(),
        file_name="biovision_reviewed_labels.csv",
        mime="text/csv",
    )

elif page == "History & Reports":
    st.subheader("Analysis history and saved reports")
    if not CAN_SAVE_HISTORY:
        st.info(
            "History is disabled on this public deployment because the app does not yet have "
            "user accounts or per-user data isolation. Enable it only for a private/local instance."
        )
    else:
        rows = history_rows()
        if rows:
            st.dataframe(
                [
                    {
                        "ID": row["id"],
                        "Date": row["created"],
                        "Domain": row["domain"],
                        "Finding": row["finding"],
                        "RAG IDs": row["refs"],
                    }
                    for row in rows
                ],
                use_container_width=True,
                hide_index=True,
            )
            st.download_button(
                "Export history CSV",
                data=export_history_csv(),
                file_name="biovision_history.csv",
                mime="text/csv",
            )
            selected_id = st.selectbox(
                "Open a saved analysis",
                options=[row["id"] for row in rows],
                format_func=lambda value: next(
                    (
                        f"#{row['id']} · {row['created']} · {row['domain']} · {row['finding']}"
                        for row in rows if row["id"] == value
                    ),
                    str(value),
                ),
            )
            record = get_history_record(selected_id)
            if record:
                try:
                    result = json.loads(record.get("result_json") or "{}")
                    saved_image = Image.open(io.BytesIO(record["image"])).convert("RGB")
                    if not result:
                        st.warning("This is a legacy record. Its original full analysis was not stored.")
                    else:
                        st.image(saved_image, caption=f"Saved image · record #{selected_id}", use_container_width=True)
                        render_result(result, saved_image, record["domain"])
                except Exception as exc:
                    st.error(f"Could not restore this report: {exc}")
            st.divider()
            confirm_delete = st.checkbox("I understand this permanently deletes all locally saved history.")
            if st.button("Delete all saved history", disabled=not confirm_delete):
                deleted = clear_history()
                st.success(f"Deleted {deleted} history record(s).")
                st.rerun()
        else:
            st.info("No saved analyses yet.")

elif page == "Privacy & Safety":
    st.subheader("Privacy, consent, and safe use")
    st.markdown(
        """
        - Images are sent to Google's Gemini API when you choose to run an analysis.
        - The app does not need names, addresses, patient identifiers, or account numbers. Do not upload them.
        - Local history is optional and stores the processed image, analysis JSON, and retrieved reference details in SQLite.
        - Public Render deployments disable shared history by default because this version does not implement user login or per-user isolation.
        - Do not upload sensitive human or animal health images unless you have the appropriate consent and authority.
        - Delete local history from the History & Reports page when it is no longer needed.
        """
    )
    st.warning(
        "This prototype is not intended for emergency decisions, diagnosis, prescribing, "
        "treatment selection, or pesticide recommendations. Seek qualified professional advice."
    )
    st.markdown("[Google AI terms and privacy information](https://ai.google.dev/gemini-api/terms)")

elif page == "About":
    st.subheader("How BioVision AI 2.0 works")
    st.markdown(
        """
        1. **Image preparation:** validates file type and size, applies EXIF orientation, resizes large images, and strips metadata by re-encoding.
        2. **Image review:** Gemini Vision checks the selected domain, image quality, and visible observations.
        3. **Local RAG:** a transparent TF-IDF-style lexical ranker retrieves domain-relevant text from the local reference library.
        4. **Grounded explanation:** Gemini receives the retrieved material and is instructed to separate observations, possibilities, and uncertainty.
        5. **Visual overlay:** a local colour-deviation heuristic highlights outlier pixels. It is not disease segmentation.
        6. **Evaluation:** metrics are calculated only from labels entered after human review.
        """
    )
    st.info(
        "The included reference library is small and educational. It is not a comprehensive "
        "disease database. The application has no disease classifier, pretrained disease "
        "weights, training dataset, or validated diagnostic model."
    )
    st.markdown("**Runtime configuration**")
    st.code(
        f"Model: {get_model_name()}\n"
        f"Gemini key configured: {'Yes' if get_api_key() else 'No'}\n"
        f"Local history enabled: {'Yes' if CAN_SAVE_HISTORY else 'No'}",
        language="text",
    )
