import unittest
from PIL import Image
from utils import vision_rag
from utils.visual_analysis import create_overlay
from utils.evaluation import calculate_metrics

class CoreTests(unittest.TestCase):
    def test_domain_retrieval(self):
        refs=vision_rag.retrieve_context('plant','tomato leaf blight')
        self.assertTrue(refs)
        self.assertTrue(all(x.get('domain') in ('plant','all') for x in refs))
    def test_invalid_domain(self):
        with self.assertRaises(ValueError): vision_rag.retrieve_context('unknown','symptom')
    def test_overlay_is_visual_only(self):
        img=Image.new('RGB',(40,40),(80,150,70))
        overlay,pct,method=create_overlay(img,'plant')
        self.assertEqual(overlay.size,img.size)
        self.assertGreaterEqual(pct,0)
        self.assertIn('not',method.lower())
    def test_metrics_from_reviewed_rows(self):
        result=calculate_metrics([{'truth':'a','prediction':'a'},{'truth':'b','prediction':'a'}])
        self.assertAlmostEqual(result['accuracy'],0.5)
        self.assertIn('f1_macro',result)
    def test_metrics_absent_without_enough_labels(self):
        self.assertIsNone(calculate_metrics([{'truth':'a','prediction':'a'}]))

if __name__=='__main__': unittest.main()
