import unittest
from PIL import Image, ImageDraw

from utils.image_similarity import compare_images, perceptual_hash


class ImageSimilarityTests(unittest.TestCase):
    def test_identical_images_have_full_similarity(self):
        image = Image.new("RGB", (128, 128), "green")
        result = compare_images(image, image.copy())
        self.assertEqual(result["similarity_percent"], 100.0)
        self.assertEqual(result["hamming_distance"], 0)

    def test_output_is_bounded(self):
        first = Image.new("RGB", (128, 128), "black")
        second = Image.new("RGB", (128, 128), "white")
        result = compare_images(first, second)
        self.assertGreaterEqual(result["similarity_percent"], 0.0)
        self.assertLessEqual(result["similarity_percent"], 100.0)
        self.assertIn("visual resemblance only", result["interpretation"])

    def test_hash_is_deterministic(self):
        image = Image.new("RGB", (64, 64), "blue")
        self.assertEqual(perceptual_hash(image), perceptual_hash(image.copy()))


if __name__ == "__main__":
    unittest.main()
