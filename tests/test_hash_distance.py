import unittest

import numpy as np

import imagehash


class TestHashDistance(unittest.TestCase):

	def test_compare_different_shapes_in_row_order(self):
		bits = np.array([[True, False], [True, False], [False, True]]).T
		image_hash = imagehash.ImageHash(bits)
		same_bits = imagehash.ImageHash(np.array([True, True, False, False, False, True]))
		different_bits = imagehash.ImageHash(np.array([True, False, False, False, False, True]))

		self.assertEqual(image_hash - same_bits, 0)
		self.assertEqual(image_hash - different_bits, 1)
		self.assertEqual(different_bits - image_hash, 1)
