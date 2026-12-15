===========
ImageHash
===========

An image hashing library written in Python. ImageHash supports:

* Average hashing
* Perceptual hashing
* Difference hashing
* Wavelet hashing
* HSV color hashing (colorhash)
* Crop-resistant hashing

|CI|_ |Coveralls|_ 

Rationale
=========

Image hashes tell whether two images look nearly identical.
This is different from cryptographic hashing algorithms (like MD5, SHA-1)
where tiny changes in the image give completely different hashes.
In image fingerprinting, we actually want our similar inputs to have
similar output hashes as well.

The image hash algorithms (average, perceptual, difference, wavelet)
analyse the image structure on luminance (without color information).
The color hash algorithm analyses the color distribution and
black & gray fractions (without position information).

Installation
============

Based on PIL/Pillow Image, numpy and scipy.fftpack (for pHash)
Easy installation through `pypi <https://pypi.python.org/pypi/ImageHash>`_::

	pip install imagehash

Basic usage
===========
::

	>>> from PIL import Image
	>>> import imagehash
	>>> hash = imagehash.average_hash(Image.open('tests/data/imagehash.png'))
	>>> print(hash)
	ffd7918181c9ffff
	>>> otherhash = imagehash.average_hash(Image.open('tests/data/peppers.png'))
	>>> print(otherhash)
	9f172786e71f1e00
	>>> print(hash == otherhash)
	False
	>>> print(hash - otherhash)  # hamming distance
	33

See `Storing hashes`_ to load a saved hexadecimal string for comparison.

Each algorithm can also have its hash size adjusted (or in the case of
colorhash, its :code:`binbits`). Increasing the hash size allows an
algorithm to store more detail in its hash, increasing its sensitivity
to changes in detail. For wavelet hashing (:code:`whash`), the output
dimensions also depend on the wavelet. With :code:`hash_size=16` and
:code:`image_scale=256`, Haar produces a 16 x 16 hash and Daubechies
:code:`db4` produces a 22 x 22 hash.

The demo script **find_similar_images** illustrates how to find similar
images in a directory.

Source hosted at GitHub: https://github.com/JohannesBuchner/imagehash

Why are pHash distances often even?
-----------------------------------

:code:`phash` sets a bit when a low-frequency DCT coefficient is strictly
greater than the median. With the default :code:`hash_size=8`, and no ties
at the median, this gives 32 set bits out of 64. Two hashes with the same
number of set bits differ in equally many 1-to-0 and 0-to-1 positions, so
their Hamming distance is even.

This is not guaranteed: ties at the median can change the number of set
bits. For example, these constant images have distance 1::

	>>> from PIL import Image
	>>> import imagehash
	>>> black_hash = imagehash.phash(Image.new('L', (32, 32), 0))
	>>> white_hash = imagehash.phash(Image.new('L', (32, 32), 255))
	>>> assert black_hash - white_hash == 1

:code:`phash_simple` uses a mean threshold and a different DCT calculation
and coefficient block, so it does not enforce the same set-bit count.
Even distances do not mean half of the bit positions can be discarded:
the positions still carry information. Changing :code:`hash_size` also
changes the selected coefficients, so keep hash settings consistent when
comparing images or stored hashes.

References
-----------

* Average hashing (`aHashref`_)
* Perceptual hashing (`pHashref`_)
* Difference hashing (`dHashref`_)
* Wavelet hashing (`wHashref`_)
* Crop-resistant hashing (`crop_resistant_hashref`_)

.. _aHashref: https://www.hackerfactor.com/blog/index.php?/archives/432-Looks-Like-It.html
.. _pHashref: https://www.hackerfactor.com/blog/index.php?/archives/432-Looks-Like-It.html
.. _dHashref: https://www.hackerfactor.com/blog/index.php?/archives/529-Kind-of-Like-That.html
.. _wHashref: https://fullstackml.com/wavelet-image-hash-in-python-3504fdd282b5
.. _pypi: https://pypi.python.org/pypi/ImageHash
.. _crop_resistant_hashref: https://ieeexplore.ieee.org/document/6980335

Preparing images
================

The hash functions take a Pillow image and convert it themselves: to grayscale
for the luminance hashes, to HSV for colorhash. A few kinds of input need
preparation first, otherwise the hash describes something other than the picture
you see.

* **Transparency**: the alpha channel is dropped in the conversion, so a
  transparent pixel contributes whatever colour is stored underneath it (often
  black or white). Two images that look the same can then hash differently.
  Here is how to remove transparency, assuming a white background::

	>>> image = Image.open('tests/data/imagehash.png').convert('RGBA')
	>>> background = Image.new('RGBA', image.size, (255, 255, 255, 255))
	>>> image = Image.alpha_composite(background, image)

  For a black background use :code:`(0, 0, 0, 255)` instead. The background
  colour becomes part of the hash, so pick one and use it for every image you
  compare, or compute a hash on each background and compare both.

* **EXIF orientation**: Pillow does not apply the orientation tag of JPEG
  photos, and the hashes are not rotation invariant (a 90 degree rotation
  changes about half of the bits). Apply it with
  :code:`PIL.ImageOps.exif_transpose(image)` before hashing.

* **High bit depth**: Pillow clips 16-bit (mode ``I;16``), 32-bit integer
  (``I``) and float (``F``) images at 255 when converting them to grayscale,
  which turns most of the image white. Scale them to 0-255 yourself, for
  example :code:`Image.fromarray((numpy.asarray(image) >> 8).astype(numpy.uint8))`
  for 16-bit data.

* **Colour profiles**: an embedded ICC profile describes how a file's stored
  pixel values map to real colours, so that a viewer can show the same colours
  on different screens and printers. The hashes ignore it and use the stored
  values as they are. If two images differ only by their profile and that
  matters to you, convert both to sRGB first::

	>>> import io
	>>> from PIL import ImageCms
	>>> image = Image.open('tests/data/peppers.png')
	>>> profile = io.BytesIO(image.info['icc_profile'])
	>>> image = ImageCms.profileToProfile(image, profile, ImageCms.createProfile('sRGB'))

* **Animated and multi-page images** (GIF, APNG, TIFF): only the currently
  selected frame is hashed, which is the first one unless you call
  :code:`image.seek(n)`. Use :code:`PIL.ImageSequence.Iterator(image)` to hash
  every frame. Video files are not covered: decode the frames with a video
  library and hash each frame as an image.

* **Large JPEGs**: :code:`image.draft(image.mode, (128, 128))`, called before
  any other operation on the image, makes Pillow decode a JPEG at 1/2, 1/4 or
  1/8 of its size, as long as both sides stay at 128 pixels or more. This is
  faster. It can change hash values, so use the same setting for every image
  you compare. :code:`image.draft("L", (128, 128))` also decodes a color JPEG
  to grayscale while loading it. This suits all hash functions except
  :code:`colorhash()`. See the Pillow documentation of `Image.draft()
  <https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.Image.draft>`_.

* **What does not need preparation**: resolution and moderate JPEG
  compression. The images are shrunk to a few pixels before hashing, so a
  half-size copy or a quality-50 JPEG of the same picture usually gets the same
  hash. Mirroring, rotating and cropping do change the hash; for crops see
  :code:`crop_resistant_hash`.

Examples
=========

To help evaluate how different hashing algorithms behave, below are a few hashes applied
to two datasets. This will let you know what images an algorithm thinks are basically identical.

Example 1: Icon dataset
-----------------------

Source: 7441 free icons on GitHub (see examples/github-urls.txt).

The following pages show groups of images with the same hash (the hashing method sees them as the same).

* `phash <https://johannesbuchner.github.io/imagehash/index3.html>`__ (or `with z-transform <https://johannesbuchner.github.io/imagehash/index9.html>`__)
* `dhash <https://johannesbuchner.github.io/imagehash/index4.html>`__ (or `with z-transform <https://johannesbuchner.github.io/imagehash/index10.html>`__)
* `colorhash <https://johannesbuchner.github.io/imagehash/index7.html>`__
* `average_hash <https://johannesbuchner.github.io/imagehash/index2.html>`__ (`with z-transform <https://johannesbuchner.github.io/imagehash/index8.html>`__)

The hashes use hashsize=8; colorhash uses binbits=3.
You may want to adjust the hashsize or require some manhattan distance (hash1 - hash2 < threshold).

Example 2: Art dataset
----------------------

Source: 109259 art pieces from https://www.parismuseescollections.paris.fr/en/recherche/image-libre/.

The following pages show groups of images with the same hash (the hashing method sees them as the same).

* `phash <https://johannesbuchner.github.io/imagehash/art3.html>`__ (or `with z-transform <https://johannesbuchner.github.io/imagehash/art9.html>`__)
* `dhash <https://johannesbuchner.github.io/imagehash/art4.html>`__ (or `with z-transform <https://johannesbuchner.github.io/imagehash/art10.html>`__)
* `colorhash <https://johannesbuchner.github.io/imagehash/art7.html>`__
* `average_hash <https://johannesbuchner.github.io/imagehash/art2.html>`__ (`with z-transform <https://johannesbuchner.github.io/imagehash/art8.html>`__)

For understanding hash distances, check out these excellent blog posts:

* https://tech.okcupid.com/evaluating-perceptual-image-hashes-at-okcupid-e98a3e74aa3a
* https://content-blockchain.org/research/testing-different-image-hash-functions/

Storing hashes
==============

As illustrated above, hashes can be turned into strings.
The strings can be turned back into a ImageHash object as follows.

For single perceptual hashes::

	>>> original_hash = imagehash.phash(Image.open('tests/data/imagehash.png'))
	>>> hash_as_str = str(original_hash)
	>>> print(hash_as_str)
	ba8c84536bd3c366
	>>> restored_hash = imagehash.hex_to_hash(hash_as_str)
	>>> print(restored_hash)
	ba8c84536bd3c366
	>>> assert restored_hash == original_hash
	>>> assert str(restored_hash) == hash_as_str

Keep leading zeros when saving the hexadecimal string. :code:`hex_to_hash` uses the string length to recover the dimensions of a square hash.

For crop_resistant_hash::

	>>> original_hash = imagehash.crop_resistant_hash(Image.open('tests/data/imagehash.png'), min_segment_size=500, segmentation_image_size=1000)
	>>> hash_as_str = str(original_hash)
	>>> restored_hash = imagehash.hex_to_multihash(hash_as_str)
	>>> assert restored_hash == original_hash
	>>> assert str(restored_hash) == hash_as_str

For colorhash::

	>>> original_hash = imagehash.colorhash(Image.open('tests/data/imagehash.png'), binbits=3)
	>>> hash_as_str = str(original_hash)
	>>> restored_hash = imagehash.hex_to_flathash(hash_as_str, hashsize=3)

Efficient database search
-------------------------

For storing the hashes in a database and using fast hamming distance
searches, see pointers at https://github.com/JohannesBuchner/imagehash/issues/127
(a blog post on how to do this would be a great contribution!)

@KDJDEV points to https://github.com/KDJDEV/imagehash-reverse-image-search-tutorial and writes:
In this tutorial I use PostgreSQL and `this extension <https://github.com/fake-name/pg-spgist_hamming>`_,
and show how you can create a reverse image search using hashes generated by this library.


Changelog
----------

* 5.0: colorhash bug fix, it had non-overlapping sets. https://github.com/JohannesBuchner/imagehash/pull/229 ; improved docs; Thanks to Dylan Pulver, Saeem Mehmood, Satyabrat Mishra, sunlishuo, Matthew J. Oldach, Mark Colley, Shivam Tiwari, Sergey Katsubo, Josh.

* 4.3: typing annotations by @Avasam @SpangleLabs and @nh2

* 4.2: Cropping-Resistant image hashing added by @SpangleLabs

* 4.1: Add examples and colorhash

* 4.0: Changed binary to hex implementation, because the previous one was broken for various hash sizes. This change breaks compatibility to previously stored hashes; to convert them from the old encoding, use the "old_hex_to_hash" function.

* 3.5: Image data handling speed-up

* 3.2: whash now also handles smaller-than-hash images

* 3.0: dhash had a bug: It computed pixel differences vertically, not horizontally.
       I modified it to follow `dHashref`_. The old function is available as dhash_vertical.

* 2.0: Added whash

* 1.0: Initial ahash, dhash, phash implementations.

Contributing
=============

Pull requests and new features are warmly welcome.

If you encounter a bug or have a question, please open a GitHub issue. You can also try Stack Overflow.

Other projects
==============

* https://github.com/commonsmachinery/blockhash-python
* https://github.com/acoomans/instagram-filters
* https://pippy360.github.io/transformationInvariantImageSearch/
* https://www.phash.org/
* https://pypi.org/project/dhash/
* https://github.com/thorn-oss/perception (based on imagehash code, depends on opencv)
* https://docs.opencv.org/3.4/d4/d93/group__img__hash.html

.. |CI| image:: https://github.com/JohannesBuchner/imagehash/actions/workflows/testing.yml/badge.svg
.. _CI: https://github.com/JohannesBuchner/imagehash/actions/workflows/testing.yml

.. |Coveralls| image:: https://coveralls.io/repos/github/JohannesBuchner/imagehash/badge.svg
.. _Coveralls: https://coveralls.io/github/JohannesBuchner/imagehash
