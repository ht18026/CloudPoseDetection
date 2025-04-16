import unittest

import post_estimation_api


class MyTestCase(unittest.TestCase):
    def test_something(self):
        api = post_estimation_api
        image = api.base64_decode("")

        base64_str = ""
        self.assertEqual("True", "False")  # add assertion here


if __name__ == '__main__':
    unittest.main()
