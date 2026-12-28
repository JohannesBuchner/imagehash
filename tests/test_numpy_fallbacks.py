"""Compatibility with the original scipy.fftpack and PyWavelets hashes."""

import sys
from pathlib import Path

import numpy
import pytest
from PIL import Image, ImageDraw

import imagehash
from imagehash import _transforms

SCIPY_MODULES = ('scipy', 'scipy.fft', 'scipy.fftpack')
HASH_SIZES = (2, 4, 8, 16, 32)
FACTORS = (1, 2, 4, 8)


def _hide(monkeypatch, modules):
	for name in modules:
		monkeypatch.setitem(sys.modules, name, None)


def _examples():
	for path in sorted(Path(__file__).with_name('data').glob('*')):
		with Image.open(path) as source:
			image = source.copy()
		yield path.name, image
		yield path.name + '-rotate', image.rotate(17)
		yield path.name + '-quarter', image.rotate(90)
		yield path.name + '-crop', image.crop((9, 7, image.width * 3 // 4, image.height // 2))

	for value in (0, 128, 255):
		yield 'flat-%d' % value, Image.new('L', (128, 128), value)
	y, x = numpy.indices((128, 128))
	yield 'ramp', Image.fromarray((2 * x).astype(numpy.uint8))
	yield 'gradient', Image.fromarray((x + y).astype(numpy.uint8))
	yield 'diagonal', Image.fromarray(((x > y) * 255).astype(numpy.uint8))
	for width in (1, 2, 8):
		checker = (x // width + y // width) % 2
		yield 'checker-%d' % width, Image.fromarray((checker * 255).astype(numpy.uint8))
	image = Image.new('RGBA', (143, 87), (51, 80, 73, 0))
	draw = ImageDraw.Draw(image)
	draw.polygon([(1, 7), (69, 31), (8, 68)], fill=(255, 100, 60, 120))
	draw.text((41, 45), 'ImageHash 217', fill='white')
	yield 'text-alpha', image


def _random_images():
	rng = numpy.random.default_rng(217)
	# Filter white noise with a 1/f amplitude spectrum for correlated textures.
	fy = numpy.fft.fftfreq(65)[:, None]
	fx = numpy.fft.rfftfreq(89)
	radius = numpy.hypot(fx, fy)
	radius[0, 0] = 1
	for i in range(104):
		noise = rng.integers(0, 256, size=(65, 89), dtype=numpy.uint8)
		yield 'noise-%d' % i, Image.fromarray(noise)
		spectrum = numpy.fft.rfft2(rng.standard_normal(noise.shape)) / radius
		texture = numpy.fft.irfft2(spectrum, s=noise.shape, axes=(0, 1))
		pixels = (texture - texture.min()) * (255 / numpy.ptp(texture))
		yield 'texture-%d' % i, Image.fromarray(pixels.astype(numpy.uint8))


def _hashes(image):
	for size in HASH_SIZES:
		for factor in FACTORS:
			yield ('phash', size, factor), imagehash.phash(image, size, factor)
			yield ('phash_simple', size, factor), imagehash.phash_simple(image, size, factor)
		for scale in (None, size, 128):
			for remove in (False, True):
				yield ('whash', size, scale, remove), imagehash.whash(image, size, scale, remove_max_haar_ll=remove)


@pytest.mark.parametrize('images', [_examples, _random_images])
def test_hash_parity(monkeypatch, images):
	pytest.importorskip('scipy.fftpack')
	pytest.importorskip('pywt')
	for name, image in images():
		expected = dict(_hashes(image))
		with monkeypatch.context() as patch:
			_hide(patch, SCIPY_MODULES + ('pywt',))
			for case, actual in _hashes(image):
				assert actual.hash.shape == expected[case].hash.shape, (name, case)
				assert actual - expected[case] == 0, (name, case)


@pytest.mark.parametrize('n', [2, 3, 5, 8, 12, 13, 15, 16, 28, 32, 55, 64, 103, 128, 191, 199, 256])
def test_dct(n):
	fftpack = pytest.importorskip('scipy.fftpack')
	fft = pytest.importorskip('scipy.fft')
	x = numpy.random.default_rng(217).integers(0, 256, size=(n, n), dtype=numpy.uint8)
	for axis in (-1, 0):
		ref = fftpack.dct(x, axis=axis)
		numpy.testing.assert_array_equal(fft.dct(x, axis=axis), ref)
		actual = _transforms._numpy_dct(x, axis=axis)
		assert actual.dtype == numpy.float64
		numpy.testing.assert_allclose(actual, ref, rtol=1e-11, atol=1e-11)
	ref2 = fftpack.dct(fftpack.dct(x, axis=0), axis=1)
	actual2 = _transforms._numpy_dct(_transforms._numpy_dct(x, axis=0), axis=1)
	numpy.testing.assert_allclose(actual2, ref2, rtol=1e-11, atol=1e-10)


@pytest.mark.parametrize('shape,axis', [((0,), -1), ((3, 0, 12), 1)])
def test_dct_empty_axis(shape, axis):
	fft = pytest.importorskip('scipy.fft')
	x = numpy.empty(shape)
	with pytest.raises(ValueError) as expected:
		fft.dct(x, axis=axis)
	with pytest.raises(ValueError) as actual:
		_transforms._numpy_dct(x, axis=axis)
	assert str(actual.value) == str(expected.value)


@pytest.mark.parametrize('shape,axis', [((1,), -1), ((3, 1, 12), 1), ((0, 7, 12), 2)])
def test_dct_singleton_or_empty_batch(shape, axis):
	fft = pytest.importorskip('scipy.fft')
	x = numpy.arange(5, 5 + numpy.prod(shape), dtype=numpy.uint8).reshape(shape)
	actual = _transforms._numpy_dct(x, axis=axis)
	assert actual.dtype == numpy.float64
	numpy.testing.assert_array_equal(actual, fft.dct(x, axis=axis))


@pytest.mark.parametrize('shape,axis', [
	((7,), 0), ((12,), -1), ((3, 7, 12), 0), ((3, 7, 12), 1), ((3, 7, 12), 2), ((3, 7, 12), -1),
])
def test_dct_axes(shape, axis):
	fft = pytest.importorskip('scipy.fft')
	x = numpy.random.default_rng(217).standard_normal(shape)
	actual = _transforms._numpy_dct(x, axis=axis)
	assert actual.shape == x.shape
	numpy.testing.assert_allclose(actual, fft.dct(x, axis=axis), rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize('size,factor', [(7, 4), (39, 1), (103, 1), (191, 1)])
def test_mixed_radix_ties(monkeypatch, size, factor):
	pytest.importorskip('scipy.fftpack')
	image = Image.fromarray(numpy.tile(numpy.arange(128, dtype=numpy.uint8), (128, 1)))
	expected = imagehash.phash(image, size, factor)
	_hide(monkeypatch, SCIPY_MODULES)
	assert imagehash.phash(image, size, factor) - expected == 0


@pytest.mark.parametrize('level', [0, 1, 3, 6])
def test_haar(level):
	pywt = pytest.importorskip('pywt')
	pixels = numpy.random.default_rng(217).random((64, 64))
	ref = pywt.wavedec2(pixels, 'haar', level=level)
	low, details = _transforms._numpy_haar_wavedec2(pixels, level)
	numpy.testing.assert_array_equal(low, ref[0])
	assert len(details) == level
	for actual, expected in zip(reversed(details), ref[1:]):
		numpy.testing.assert_array_equal(actual, expected)
	ref[0] = numpy.zeros_like(low)
	restored = _transforms._numpy_haar_waverec2(ref[0], details)
	numpy.testing.assert_array_equal(restored, pywt.waverec2(ref, 'haar'))


@pytest.mark.parametrize('remove', [False, True])
def test_db4(monkeypatch, remove):
	pywt = pytest.importorskip('pywt')
	image = Image.fromarray(numpy.arange(128 * 128).reshape(128, 128).astype(numpy.uint8))
	pixels = numpy.asarray(image) / 255.
	if remove:
		coeffs = pywt.wavedec2(pixels, 'haar', level=7)
		coeffs[0] *= 0
		pixels = pywt.waverec2(coeffs, 'haar')
	low = pywt.wavedec2(pixels, 'db4', level=4)[0]
	_hide(monkeypatch, SCIPY_MODULES)
	actual = imagehash.whash(image, mode='db4', remove_max_haar_ll=remove)
	numpy.testing.assert_array_equal(actual.hash, low > numpy.median(low))


def test_missing_pywavelets(monkeypatch):
	_hide(monkeypatch, ('pywt',))
	image = Image.new('L', (16, 16), 128)
	with pytest.raises(ImportError, match='PyWavelets .*pywt.*db4'):
		imagehash.whash(image, mode='db4')
	assert not imagehash.whash(image).hash.any()
	assert imagehash.phash(image).hash.sum() == 1


def test_minimal_install(monkeypatch):
	_hide(monkeypatch, SCIPY_MODULES + ('pywt',))
	image = Image.new('L', (32, 32), 128)
	assert str(imagehash.phash(image)) == '8000000000000000'
	assert not imagehash.phash_simple(image).hash.any()
	for func in (imagehash.average_hash, imagehash.dhash, imagehash.dhash_vertical, imagehash.whash):
		assert not func(image).hash.any()
	assert imagehash.colorhash(image).hash.any()
	multi = imagehash.crop_resistant_hash(image, hash_func=imagehash.phash, segmentation_image_size=32)
	assert multi.segment_hashes == [imagehash.phash(image)]


def test_legacy_scipy(monkeypatch):
	fftpack = pytest.importorskip('scipy.fftpack')
	_hide(monkeypatch, ('scipy.fft',))
	x = numpy.arange(15).reshape(3, 5)
	numpy.testing.assert_array_equal(imagehash._dct(x), fftpack.dct(x))
