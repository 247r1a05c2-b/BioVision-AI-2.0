from __future__ import annotations
import io, json, os, sqlite3, datetime
from pathlib import Path
import streamlit as st
from PIL import Image
from utils.vision_rag import analyze_image, get_api_key, retrieve_context, ask_assistant
from utils.visual_analysis import create_overlay
from utils.evaluation import add_review, calculate_metrics, load_reviews
from utils.report_generator import build_pdf
from utils.voice import get_assistant

ROOT = Path(__file__).resolve().parent
DB = ROOT / 'database' / 'biovision.db'
DB.parent.mkdir(exist_ok=True)
st.set_page_config(page_title='BioVision AI 2.0', page_icon='🧬', layout='wide')
st.markdown('''<style>
.stApp{background:linear-gradient(145deg,#071521,#0b2027 55%,#102c2b);color:#edf7f5}
[data-testid="stSidebar"]{background:#0b1b25}.hero{padding:1.5rem;border:1px solid #2b655b;border-radius:18px;background:linear-gradient(110deg,#123b39,#102b3b)}
.small{color:#a9c6c1;font-size:.9rem}
</style>''', unsafe_allow_html=True)

def init_db():
    with sqlite3.connect(DB) as c:
        c.execute('''CREATE TABLE IF NOT EXISTS history(id INTEGER PRIMARY KEY, created TEXT, domain TEXT, finding TEXT, observations TEXT, refs TEXT, image BLOB)''')
init_db()

def save_history(domain, result, image):
    buf=io.BytesIO(); image.save(buf, format='JPEG', quality=88)
    finding=(result.get('possible_findings') or [{'name':'No specific finding'}])[0].get('name','No specific finding')
    with sqlite3.connect(DB) as c:
        c.execute('INSERT INTO history(created,domain,finding,observations,refs,image) VALUES(?,?,?,?,?,?)',
          (datetime.datetime.now().isoformat(timespec='seconds'),domain,finding,json.dumps(result.get('visible_observations',[])),json.dumps(result.get('used_reference_ids',[])),buf.getvalue()))

def history_rows():
    with sqlite3.connect(DB) as c: return c.execute('SELECT id,created,domain,finding,observations,refs FROM history ORDER BY id DESC LIMIT 100').fetchall()

st.sidebar.title('🧬 BioVision AI 2.0')
page=st.sidebar.radio('Workspace',['Image Analysis','AI Assistant','Evaluation Lab','History & Reports','About'])
voice_on=st.sidebar.toggle('Voice assistant', value=False)
if voice_on:
    assistant=get_assistant(); assistant.enabled=True
st.sidebar.caption('Gemini Vision + local RAG · no disease classifier training')
st.markdown('<div class="hero"><h1>BioVision AI 2.0</h1><p>Multidomain image review for plants, humans and animals — grounded with a transparent local knowledge base.</p><span class="small">Educational decision support · not a medical or veterinary diagnosis</span></div>',unsafe_allow_html=True)

if page=='Image Analysis':
    left,right=st.columns([1,1])
    with left:
        domain=st.selectbox('Choose image domain',['plant','human','animal'])
        upload=st.file_uploader('Upload an image',type=['jpg','jpeg','png','webp'])
        camera=st.camera_input('Or capture using camera')
        image_file=upload or camera
        if image_file:
            try: img=Image.open(image_file).convert('RGB')
            except Exception: st.error('Could not read this image. Please upload a valid JPG or PNG.'); img=None
        else: img=None
        if img: st.image(img,caption='Input image',use_container_width=True)
        run=st.button('🔍 Analyze with Gemini Vision + RAG',type='primary',disabled=(img is None or not get_api_key()))
        if not get_api_key(): st.warning('Add GEMINI_API_KEY to your environment or Streamlit secrets to enable analysis.')
    with right:
        if run and img:
            with st.spinner('Verifying image and retrieving relevant evidence…'):
                try:
                    result=analyze_image(img,domain)
                    st.session_state['last_result']=result; st.session_state['last_image']=img; st.session_state['last_domain']=domain
                    save_history(domain,result,img)
                except Exception as e: st.error(f'Analysis failed: {e}'); result=None
        else: result=st.session_state.get('last_result')
        if result:
            st.subheader('Image verification')
            st.write(f"**Domain match:** {'Yes' if result['image_relevant'] else 'Uncertain / no'}  ·  **Image quality:** {result['image_quality'].upper()}")
            st.write(result.get('verification_reason',''))
            if result.get('visible_observations'):
                st.markdown('**Visible observations**')
                for x in result['visible_observations']: st.write('• '+x)
            st.markdown('**Possible findings — not a diagnosis**')
            if result.get('possible_findings'):
                for x in result['possible_findings']:
                    st.markdown(f"**{x.get('name','Observation')}** — {x.get('supporting_visual_evidence','')}")
                    st.caption(x.get('caution',''))
            else: st.info('No supported possible finding was returned for this image.')
            st.markdown('**Recommended next steps**')
            for x in result.get('recommended_next_steps',[]): st.write('• '+x)
            with st.expander('RAG evidence trail'):
                for ref in result.get('retrieved_references',[]):
                    st.markdown(f"**{ref.get('id')} · {ref.get('title')}**")
                    st.write(ref.get('content','')); st.caption(ref.get('source',''))
            with st.expander('Visual region overlay (heuristic, not AI segmentation)'):
                overlay,pct,method=create_overlay(st.session_state.get('last_image',img),domain)
                st.image(overlay,caption='Highlighted colour/texture outliers; not a confirmed infected area',use_container_width=True)
                st.metric('Pixels flagged by heuristic',f'{pct:.1f}%')
                st.caption(method)
            st.caption(f"Model: {result.get('model')} · RAG: local lexical retrieval · Retrieved references: {len(result.get('retrieved_references',[]))}")
            st.warning('Gemini output is not a calibrated probability. It can be wrong and cannot replace a clinician, veterinarian, or agricultural specialist. Images are sent to Gemini when analysis is enabled.')
            if voice_on:
                get_assistant().speak('Image review complete. Please read the visible observations and safety limitations.')
            pdf=build_pdf(st.session_state.get('last_image',img),domain,result)
            st.download_button('⬇️ Download analysis PDF',pdf,file_name='BioVision_AI_2_Report.pdf',mime='application/pdf')
            st.markdown('**Was this result correct?** Add a reviewed label to build an honest evaluation set.')
            truth=st.text_input('Expert / reviewer confirmed label (optional)',key='truth_label')
            if st.button('Save reviewed label'):
                if truth.strip(): add_review(domain,truth.strip(),(result.get('possible_findings') or [{'name':'Uncertain'}])[0].get('name','Uncertain')); st.success('Review saved. Metrics update when enough reviewed examples exist.')
                else: st.info('Enter a reviewed label first.')

elif page=='AI Assistant':
    st.subheader('BioVision guided assistant')
    st.write('Ask for a step-by-step explanation of the current result, image quality, RAG references, safe next steps, or project workflow.')
    domain=st.session_state.get('last_domain','plant'); result=st.session_state.get('last_result')
    if 'chat' not in st.session_state: st.session_state.chat=[]
    for m in st.session_state.chat:
        with st.chat_message(m['role']): st.markdown(m['content'])
    q=st.chat_input('Ask BioVision…')
    if q:
        st.session_state.chat.append({'role':'user','content':q})
        with st.chat_message('user'): st.markdown(q)
        with st.chat_message('assistant'):
            with st.spinner('Thinking…'):
                try: answer=ask_assistant(q,domain,result)
                except Exception as e: answer=f'Assistant unavailable: {e}'
                st.markdown(answer)
        st.session_state.chat.append({'role':'assistant','content':answer})
        if voice_on: get_assistant().speak(answer[:900])

elif page=='Evaluation Lab':
    st.subheader('Evaluation metrics — evidence-based only')
    reviews=load_reviews(); st.write(f'Reviewed image-label pairs: **{len(reviews)}**')
    metrics=calculate_metrics(reviews)
    if metrics:
        cols=st.columns(4)
        for col,key in zip(cols,['accuracy','precision_macro','recall_macro','f1_macro']): col.metric(key.replace('_',' ').title(),f"{metrics[key]*100:.1f}%")
        st.caption('Computed from manually reviewed labels stored locally. This measures agreement with those labels, not clinical diagnostic validity.')
        st.json(metrics['per_class'])
    else: st.info('No valid reviewed pairs yet. Metrics are intentionally unavailable rather than fabricated. Add expert/reviewer labels after image analysis.')
    from utils.evaluation import export_reviews
    st.download_button('Download reviewed labels CSV',data=export_reviews(),file_name='biovision_reviewed_labels.csv',mime='text/csv')

elif page=='History & Reports':
    st.subheader('Recent analysis history')
    rows=history_rows()
    if rows:
        st.dataframe([{'ID':r[0],'Date':r[1],'Domain':r[2],'Finding':r[3],'Observations':r[4],'RAG IDs':r[5]} for r in rows],use_container_width=True)
    else: st.info('No saved analyses yet.')

elif page=='About':
    st.subheader('How BioVision AI 2.0 works')
    st.markdown('''1. **Image verification:** Gemini Vision checks whether the image matches the selected domain and whether it is assessable.
2. **RAG retrieval:** A local, inspectable reference library is searched for domain-relevant guidance.
3. **Grounded explanation:** Gemini receives the image and retrieved references, and must distinguish observations from uncertain possibilities.
4. **Visual overlay:** A simple colour/texture outlier heuristic highlights candidate pixels. It is not a trained segmentation model.
5. **Evaluation:** Accuracy, precision, recall and F1 are calculated only from labels entered after human review.

No disease classifier, pretrained disease weights, training dataset or model-training pipeline is used by this version.''')
    st.info('No reference-image collection is bundled, so the app does not claim image-to-reference visual similarity scores. RAG references are textual sources.')
