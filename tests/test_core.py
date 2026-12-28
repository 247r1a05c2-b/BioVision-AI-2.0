import unittest
from PIL import Image

from utils import vision_rag
from utils.visual_analysis import create_overlay
from utils.evaluation import calculate_metrics


class CoreTests(unittest.TestCase):
    def test_domain_retrieval(self):
        refs = vision_rag.retrieve_context("plant", "tomato leaf blight")
        self.assertTrue(refs)
        self.assertTrue(all(x.get("domain") in ("plant", "all") for x in refs))

    def test_retrieval_prefers_relevant_plant_reference(self):
        refs = vision_rag.retrieve_context("plant", "leaf spots yellowing powdery mildew")
        self.assertTrue(refs)
        self.assertIn("plant", {x.get("domain") for x in refs})

    def test_invalid_domain(self):
        with self.assertRaises(ValueError):
            vision_rag.retrieve_context("unknown", "symptom")

    def test_overlay_is_visual_only(self):
        image = Image.new("RGB", (40, 40), (80, 150, 70))
        overlay, percentage, method = create_overlay(image, "plant")
        self.assertEqual(overlay.size, image.size)
        self.assertGreaterEqual(percentage, 0)
        self.assertIn("not", method.lower())

    def test_metrics_from_reviewed_rows(self):
        result = calculate_metrics([
            {"domain": "plant", "truth": "a", "prediction": "a"},
            {"domain": "plant", "truth": "b", "prediction": "a"},
        ])
        self.assertAlmostEqual(result["accuracy"], 0.5)
        self.assertIn("f1_macro", result)
        self.assertIn("plant", result["by_domain"])

    def test_metrics_separate_domains(self):
        result = calculate_metrics([
            {"domain": "plant", "truth": "healthy", "prediction": "healthy"},
            {"domain": "human", "truth": "healthy", "prediction": "rash"},
        ])
        self.assertNotIn("plant", result["by_domain"])
        self.assertNotIn("human", result["by_domain"])

    def test_metrics_absent_without_enough_labels(self):
        self.assertIsNone(calculate_metrics([{"truth": "a", "prediction": "a"}]))

    def test_json_extraction(self):
        parsed = vision_rag._extract_json('{"image_relevant": true}')
        self.assertTrue(parsed["image_relevant"])

    def test_all_domains_have_retrievable_references(self):
        for domain, query in (("plant", "leaf spots plant stress"), ("human", "changing bleeding skin spot"), ("animal", "pet veterinary teletriage")):
            with self.subTest(domain=domain):
                refs = vision_rag.retrieve_context(domain, query, 5)
                self.assertTrue(refs)
                self.assertTrue(any(x.get("domain") == domain for x in refs))

    def test_reference_corpus_has_source_trails(self):
        refs = vision_rag.load_knowledge_base()
        self.assertGreaterEqual(len(refs), 10)
        self.assertTrue(all(x.get("source") for x in refs))


if __name__ == "__main__":
    unittest.main()


class HybridQuantumPipelineTests(unittest.TestCase):
    def test_binary_preprocessing_selects_four_features(self):
        import numpy as np
        import pandas as pd
        from sklearn.datasets import make_classification
        from data_pipeline import prepare_dataset
        X,y=make_classification(n_samples=120,n_features=6,n_informative=3,random_state=7)
        frame=pd.DataFrame(X,columns=[f"f{i}" for i in range(6)])
        train,test,ytrain,ytest,prep,encoder,features=prepare_dataset(frame,pd.Series(y))
        self.assertEqual(train.shape[1],4)
        self.assertEqual(test.shape[1],4)
        self.assertEqual(len(ytrain)+len(ytest),120)
        self.assertEqual(len(features),4)
