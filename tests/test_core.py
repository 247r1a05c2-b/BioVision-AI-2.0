import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from utils.hybrid_quantum import QuantumClassifier, train_models
import utils.platform_store as store
from utils.platform_store import init_store, register, authenticate, add_disease, list_diseases

def test_quantum_classifier_outputs_bounded_scores():
    X,y=make_classification(n_samples=16,n_features=4,n_informative=3,n_redundant=0,random_state=9)
    model=QuantumClassifier(steps=1).fit(X,y)
    scores=model.predict_proba(X[:3])
    assert scores.shape==(3,)
    assert np.all(scores>=0) and np.all(scores<=1)

def test_training_bundle_contains_classical_and_quantum_comparison():
    X,y=make_classification(n_samples=48,n_features=6,n_informative=3,random_state=11)
    bundle=train_models(pd.DataFrame(X,columns=[f"feature_{i}" for i in range(6)]),pd.Series(y),steps=1)
    assert bundle["n_rows"]==48
    assert "Random Forest" in bundle["metrics"]
    assert "Logistic Regression" in bundle["metrics"]
    assert len(bundle["selected_features"])==4

def test_private_disease_catalogue_and_password_auth(tmp_path,monkeypatch):
    monkeypatch.setattr(store,"DB_PATH",tmp_path/"platform.db")
    init_store()
    register("researcher_1","a-unique-password-123")
    assert authenticate("researcher_1","a-unique-password-123")["username"]=="researcher_1"
    assert authenticate("researcher_1","wrong-password") is None
    add_disease("researcher_1","Test condition","Human","Description","Cough","Reviewed notes")
    assert list_diseases("researcher_1")[0]["name"]=="Test condition"
    assert list_diseases("another_user")==[]

def test_account_scoped_rag_retrieves_only_matching_notes():
    from utils.rag_engine import retrieve_disease_knowledge
    diseases=[
        {"name":"Leaf rust","category":"Plant","description":"fungal leaf disease","symptoms":"orange pustules on leaves","knowledge":"Remove infected leaves and consult an agronomist."},
        {"name":"Canine cough","category":"Animal","description":"respiratory illness","symptoms":"dry cough","knowledge":"Veterinary assessment is recommended."}
    ]
    rows=retrieve_disease_knowledge("orange pustules on plant leaves",diseases)
    assert rows
    assert rows[0]["disease"]=="Leaf rust"
    assert "agronomist" in rows[0]["retrieved_context"]

def test_optional_deep_learning_module_imports_without_torch():
    import utils.deep_learning as dl
    assert callable(dl.train_resnet18_zip)
    assert callable(dl.train_lstm_csv)
    assert callable(dl.gradcam_resnet18)

def test_artifact_store_uses_same_database_filename():
    from utils import quantum_artifacts as artifacts
    assert artifacts.DB_PATH.name=="platform.db"
    assert store.DB_PATH.name=="platform.db"

def test_optional_llm_module_imports_without_api_key(monkeypatch):
    from utils.llm_guidance import generate_grounded_guidance
    monkeypatch.delenv("GEMINI_API_KEY",raising=False)
    answer,status=generate_grounded_guidance("What is this?",[{"disease":"Example","category":"Plant","retrieved_context":"Example notes"}])
    assert answer is None
    assert "GEMINI_API_KEY" in status


def test_dataset_store_roundtrip_and_account_isolation(tmp_path,monkeypatch):
    from utils import dataset_store
    monkeypatch.setattr(dataset_store,"DB_PATH",tmp_path/"platform.db")
    dataset_id=dataset_store.save_dataset(
        "researcher_1","Heart training CSV","Heart Disease","Human",
        "heart.csv",b"age,target\n45,0\n52,1\n"
    )
    rows=dataset_store.list_datasets("researcher_1")
    assert len(rows)==1
    assert rows[0]["id"]==dataset_id
    saved=dataset_store.get_dataset("researcher_1",dataset_id)
    assert saved["payload"]==b"age,target\n45,0\n52,1\n"
    assert dataset_store.list_datasets("another_user")==[]
    assert dataset_store.delete_dataset("researcher_1",dataset_id)==1
    assert dataset_store.list_datasets("researcher_1")==[]

def test_dataset_store_rejects_unsupported_and_oversized_files(tmp_path,monkeypatch):
    from utils import dataset_store
    monkeypatch.setattr(dataset_store,"DB_PATH",tmp_path/"platform.db")
    import pytest
    with pytest.raises(ValueError):
        dataset_store.save_dataset("user","bad","Disease","Human","data.exe",b"abc")
    with pytest.raises(ValueError):
        dataset_store.save_dataset("user","large","Disease","Human","data.csv",b"x"*(dataset_store.MAX_DATASET_BYTES+1))


def test_dataset_store_rejects_temporary_session_owner(tmp_path,monkeypatch):
    from utils import dataset_store
    monkeypatch.setattr(dataset_store,"DB_PATH",tmp_path/"platform.db")
    import pytest
    with pytest.raises(ValueError,match="persistent account"):
        dataset_store.save_dataset("session:temporary","demo","Disease","Human","demo.csv",b"x,y\\n1,0\\n")

def test_artifact_store_roundtrip_and_account_isolation(tmp_path,monkeypatch):
    from utils import quantum_artifacts as artifacts
    monkeypatch.setattr(artifacts,"DB_PATH",tmp_path/"platform.db")
    model_id=artifacts.save_artifact("researcher_1","test model","tabular",{"classes":["no","yes"],"weights":[1,2]},{"accuracy":0.8})
    loaded=artifacts.load_artifact("researcher_1",model_id)
    assert loaded["classes"]==["no","yes"]
    assert artifacts.list_artifacts("another_user")==[]
    assert artifacts.delete_artifact("researcher_1",model_id)==1
