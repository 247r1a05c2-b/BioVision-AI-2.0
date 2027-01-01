from __future__ import annotations
"""Optional grounded answer generation over retrieved user-owned knowledge notes."""
import os

def generate_grounded_guidance(question,retrieved):
    api_key=os.getenv("GEMINI_API_KEY","").strip()
    if not api_key:
        return None,"Set GEMINI_API_KEY in your deployment environment to enable optional Gemini grounded-answer generation. Retrieval remains available without a key."
    if not retrieved:
        return None,"No retrieved reference notes were available; refusing to generate an unsupported answer."
    try:
        from google import genai
    except ImportError as exc:
        return None,"Install google-genai to enable the optional LLM feature."
    context="\n\n".join([f"Source {i+1} — {r['disease']} ({r['category']}):\n{r['retrieved_context']}" for i,r in enumerate(retrieved)])
    prompt=f"""You are a cautious health research assistant for a student prototype. Answer only using the supplied reference notes. Do not diagnose, prescribe medicines, recommend dosages, or invent treatment instructions. If the notes do not answer the question, say so. Encourage consultation with a qualified clinician, veterinarian or agronomist as appropriate. Keep the response concise and clearly separate supported notes from missing information.

USER QUESTION:
{question}

RETRIEVED USER-ENTERED NOTES:
{context}
"""
    try:
        client=genai.Client(api_key=api_key)
        response=client.models.generate_content(model=os.getenv("GEMINI_MODEL","gemini-2.5-flash"),contents=prompt)
        answer=(getattr(response,"text",None) or "").strip()
        if not answer: return None,"The language model returned no text."
        return answer,"Generated from the displayed retrieved notes. Review source notes; this is not medical advice."
    except Exception as exc:
        return None,f"LLM request failed: {str(exc)[:240]}"
