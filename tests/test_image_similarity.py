import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from clinical_rag import LocalHealthRAG

def test_local_rag_returns_relevant_health_context():
    rag=LocalHealthRAG()
    answer, sources=rag.answer("What should I know about heart disease screening?")
    assert answer
    assert sources
    assert sources[0]["topic"] in {"Heart health","General prevention","Model limitations"}
