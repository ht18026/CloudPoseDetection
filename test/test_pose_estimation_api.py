import os
import shutil
import unittest
import tempfile
import numpy as np
import cv2
from fastapi.testclient import TestClient
from pose_estimation_api import app, base64_encode, base64_decode, predict_key_point, predict_annotated_image, load_model
class TestPoseEstimation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """
        Create a temporary directory to store test files.
        This will be executed once before all tests.
        """
        cls.model = load_model()
        cls.test_dir = tempfile.mkdtemp()
        cls.test_image_path = os.path.join(cls.test_dir, "test_image.jpg")

        # Create a dummy test image
        dummy_image = np.zeros((100, 100, 3), dtype=np.uint8)
        cv2.imwrite(cls.test_image_path, dummy_image)

    @classmethod
    def tearDownClass(cls):
        """
        Remove the temporary directory after all tests have run.
        """
        shutil.rmtree(cls.test_dir)

    def test_base64_encode_decode(self):
        """
        Test base64_encode and base64_decode functions.
        """
        # Read the dummy test image
        image = cv2.imread(self.test_image_path)

        # Encode the image to base64
        encoded_image = base64_encode(image)
        self.assertIsInstance(encoded_image, str)

        # Decode the base64 string back to an image
        decoded_image = base64_decode(encoded_image)
        self.assertIsInstance(decoded_image, np.ndarray)

        # Verify the decoded image is the same as the original
        self.assertTrue(np.array_equal(image, decoded_image))

    def test_predict_key_point(self):
        """
        Test the predict_key_point function.
        """
        # Read the dummy test image
        image = cv2.imread(self.test_image_path)

        # Run the keypoint prediction
        keypoints, boxes, count = predict_key_point(self.model, image)

        # Validate the outputs
        self.assertIsInstance(keypoints, np.ndarray)
        self.assertIsInstance(boxes, list)
        self.assertIsInstance(count, int)


        # Check if keypoints and boxes have the expected shapes
        self.assertEqual(3,len(keypoints.shape))
        self.assertEqual(keypoints.shape[0], 1)
        self.assertEqual(keypoints.shape[1], 17)
        self.assertEqual(keypoints.shape[2], 3)
        self.assertEqual(len(boxes), count)  # Number of boxes should match count

    def test_pose_estimation_endpoint(self):
        """
        Test the /api/pose-estimation endpoint using FastAPI's TestClient.
        """
        client = TestClient(app)

        # Read the dummy test image and encode it to base64
        image = cv2.imread(self.test_image_path)
        encoded_image = base64_encode(image)

        # Mock the request payload
        payload = {
            "id": "test_id",
            "image": encoded_image,
        }

        # Send a POST request to the endpoint
        response = client.post("/api/pose-estimation", json=payload)

        # Validate the response
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["id"], "test_id")
        self.assertIsInstance(data["count"], int)
        self.assertIsInstance(data["boxes"], list)
        self.assertIsInstance(data["keypoints"], list)
        self.assertIsInstance(data["speed_preprocess"], float)
        self.assertIsInstance(data["speed_inference"], float)
        self.assertIsInstance(data["speed_postprocess"], float)

    def test_predict_annotated_image(self):
        """
        Test the predict_annotated_image function.
        """
        # Call the function to get the annotated image
        image = cv2.imread(self.test_image_path)
        annotated_image = predict_annotated_image(self.model, image)

        # Validate the output type
        self.assertIsInstance(annotated_image, np.ndarray)

        # Validate the output dimensions
        self.assertEqual(annotated_image.shape, image.shape)

        # Check if the output image is different from the input (indicating annotation was performed)
        # Note: This assumes that the function modifies the image by drawing keypoints or connections.
        self.assertFalse(np.array_equal(image, annotated_image), "Annotated image should differ from the input.")

    def test_pose_estimation_annotated_endpoint(self):
        """
        Test the /api/pose-estimation endpoint using FastAPI's TestClient.
        """
        client = TestClient(app)

        # Read the dummy test image and encode it to base64
        image = cv2.imread(self.test_image_path)
        encoded_image = base64_encode(image)

        # Mock the request payload
        payload = {
            "id": "test_id",
            "image": encoded_image,
        }

        # Send a POST request to the endpoint
        response = client.post("/api/pose-estimation-annotated", json=payload)

        # Validate the response
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["id"], "test_id")

    @unittest.skip("This is a manual test to check annotated result")
    def test_manual_annotated(self):
        image = cv2.imread("../model/test.jpg")
        annotated_image = predict_annotated_image(self.model, image)
        cv2.imwrite("test_demo.jpg",annotated_image)

    @unittest.skip("This is a manual tool to get test.jpg str")
    def test_get_test_str(self):
        image = cv2.imread("../model/test.jpg")
        f = open("demofile.txt", "w")
        f.write(base64_encode(image))
        f.close()
    @unittest.skip("This is a manual tool to decode response str")
    def test_get_test_pic(self):
        response_str = "PUT_YOUR_B64_STR_HERE"
        image = cv2.imwrite("result.jpg",base64_decode(response_str))






# Run the tests
if __name__ == "__main__":
    unittest.main()