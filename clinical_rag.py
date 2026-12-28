from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

KNOWLEDGE=[
("Diabetes screening","Diabetes screening may involve blood glucose, HbA1c and clinician assessment. A risk model trained on a public dataset is not a diagnosis. Discuss abnormal readings with a qualified healthcare professional. Lifestyle guidance can include balanced meals, regular physical activity, sleep and follow-up with a clinician."),
("Heart health","Cardiovascular assessment depends on symptoms, history, examination and appropriate tests such as ECG and laboratory tests. Sudden chest pain, breathlessness, fainting or stroke-like symptoms require urgent medical care. A machine-learning score cannot rule out a heart emergency."),
("Breast findings","A breast lump or imaging finding requires assessment by a qualified clinician. Screening and diagnosis may involve clinical examination, imaging and biopsy when indicated. A benchmark classifier cannot diagnose an individual or replace radiology and pathology review."),
("General prevention","General preventive health measures include avoiding tobacco, regular physical activity, balanced nutrition, adequate sleep, vaccination where appropriate and age-appropriate screening. Individual recommendations depend on medical history and local clinical guidance."),
("Model limitations","Public datasets can contain sampling bias, missing values, outdated practices and label limitations. Test metrics estimate performance only on the selected held-out dataset. They do not establish clinical safety, generalizability, calibration or early-detection benefit.")
]
class LocalHealthRAG:
    def __init__(self):
        self.docs=[x[1] for x in KNOWLEDGE]
        self.vectorizer=TfidfVectorizer(stop_words="english")
        self.matrix=self.vectorizer.fit_transform(self.docs)
    def retrieve(self,query,k=2):
        q=self.vectorizer.transform([query])
        scores=cosine_similarity(q,self.matrix)[0]
        ids=scores.argsort()[::-1][:k]
        return [{"topic":KNOWLEDGE[i][0],"text":self.docs[i],"score":float(scores[i])} for i in ids]
    def answer(self,query):
        hits=self.retrieve(query)
        return " ".join(x["text"] for x in hits),hits
