from __future__ import annotations
"""Local, account-scoped TF-IDF retrieval over user-entered disease knowledge notes.

This is retrieval (RAG context preparation), not an LLM answer generator. It never invents
treatment instructions and always surfaces source notes for human review.
"""
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def retrieve_disease_knowledge(query,diseases,top_k=4):
    q=" ".join(str(query or "").split())
    if not q.strip() or not diseases: return []
    docs=[]
    for d in diseases:
        text="\n".join([d.get("name",""),d.get("category",""),d.get("description",""),d.get("symptoms",""),d.get("knowledge","")]).strip()
        if text: docs.append((d,text))
    if not docs: return []
    corpus=[x[1] for x in docs]
    vectorizer=TfidfVectorizer(ngram_range=(1,2),stop_words="english",max_features=5000)
    try: matrix=vectorizer.fit_transform(corpus+[q]); scores=cosine_similarity(matrix[-1],matrix[:-1]).ravel()
    except ValueError: return []
    ranked=sorted(enumerate(scores),key=lambda x:x[1],reverse=True)[:max(1,min(int(top_k),10))]
    return [{"disease":docs[i][0].get("name",""),"category":docs[i][0].get("category",""),"score":float(s),"retrieved_context":docs[i][1],"source":"User-entered private disease knowledge notes"} for i,s in ranked if s>0]
