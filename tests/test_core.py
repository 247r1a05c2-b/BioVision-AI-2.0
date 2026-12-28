import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from data_pipeline import prepare_dataset
from quantum_engine import QuantumClassifier

def test_preprocessing_splits_and_selects_four_features():
    X,y=make_classification(n_samples=120,n_features=6,n_informative=3,random_state=7)
    frame=pd.DataFrame(X,columns=[f"f{i}" for i in range(6)])
    train,test,ytrain,ytest,prep,encoder,features=prepare_dataset(frame,pd.Series(y))
    assert train.shape==(90,4)
    assert test.shape==(30,4)
    assert len(ytrain)+len(ytest)==120
    assert len(features)==4

def test_quantum_classifier_returns_bounded_probabilities():
    X,y=make_classification(n_samples=16,n_features=4,n_informative=3,n_redundant=0,random_state=9)
    model=QuantumClassifier(n_qubits=4,steps=1)
    model.fit(X,y)
    scores=model.predict_proba(X[:3])
    assert scores.shape==(3,)
    assert np.all(scores>=0) and np.all(scores<=1)
