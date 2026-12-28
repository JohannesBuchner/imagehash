"""NumPy transforms for installations without SciPy or PyWavelets.

The DCT follows the operation order of PocketFFT's real FFT and DCT-II
for reproducible threshold comparisons (https://github.com/scipy/pocketfft).
"""

import math
import sys
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from functools import lru_cache

import numpy


def _extended(value):
	# type: (Decimal) -> float
	"""Round an extended-precision (64-bit significand) constant to float64."""
	scale = 1 << (64 - math.frexp(float(value))[1])
	return round(value * scale) / scale


def _sincos(angle):
	# type: (float) -> tuple[float, float]
	"""First-octant constants for the cached FFT plan, independent of image data."""
	# On Linux x86-64, SciPy's float64 DCT matches libm. Rounding through
	# long double here changes median ties even for a length-39 ramp.
	if sys.platform != 'win32':
		return math.sin(angle), math.cos(angle)

	# Windows x86-64 SciPy wheels match extended rounding. The Windows
	# runtime's sin(pi/4) alone is one ulp higher. Evaluate the small angles
	# once per plan, rounding through extended precision before float64.
	with localcontext(Context(prec=32)):
		x = Decimal.from_float(angle)
		sine, cosine = x, Decimal(1)
		s, c = sine, cosine
		for k in range(2, 30, 2):
			s *= -x * x / (k * (k + 1))
			c *= -x * x / (k * (k - 1))
			sine += s
			cosine += c
		return _extended(sine), _extended(cosine)


@lru_cache(maxsize=16)
def _roots(n):
	# type: (int) -> tuple[numpy.ndarray, numpy.ndarray]
	"""Real and imaginary parts of exp(2 pi i k / n) for the upper half circle."""
	# Match PocketFFT's angle addition order. A direct cos(k * pi / (2*n))
	# changes the sign of near-zero DCT coefficients on symmetric images.
	# Round the step to double only after division.
	step = float(Fraction('6.283185307179586476925286766559') / n)
	stride = 1 << (((n // 2).bit_length() + 1) // 2)
	k = numpy.concatenate((numpy.arange(stride), numpy.arange(0, n // 2 + 1, stride)))
	reflect = 4 * k >= n
	j = numpy.where(reflect, n - 2 * k, 2 * k)
	swap = (4 * j > n) | ((4 * j == n) & ~reflect)
	angle = numpy.where(swap, n - 2 * j, 2 * j) * (step / 4)
	table = numpy.asarray([_sincos(float(t)) for t in angle], dtype=numpy.float64)
	sine, cosine = table[:, 0], table[:, 1]
	c, s = numpy.where(swap, sine, cosine), numpy.where(swap, cosine, sine)
	c[reflect] *= -1

	index = numpy.arange(n // 2 + 1)
	lo, hi = index % stride, stride + index // stride
	return c[lo] * c[hi] - s[lo] * s[hi], c[lo] * s[hi] + s[lo] * c[hi]


def _even_butterfly(spectrum, radix, width):
	# type: (numpy.ndarray, int, int) -> numpy.ndarray
	"""Split a batch of Hermitian spectra into two or four shorter transforms."""
	mid = width // 2
	shape = spectrum.shape[:-2] + (radix, spectrum.shape[-2], mid + 1)
	parts = numpy.empty(shape, dtype=numpy.complex128)
	a = spectrum[..., :mid + 1]
	c = spectrum[..., :-mid - 2:-1].conj()
	if radix == 2:
		parts[..., 0, :, :] = a + c
		parts[..., 1, :, :] = a - c
		if width % 2 == 0:
			parts[..., 1, :, mid] = -2 * a[..., mid].imag
	else:
		b = spectrum[..., width:width + mid + 1]
		d = spectrum[..., width:width - mid - 1:-1].conj()
		parts[..., 0, :, :] = (a + c) + (b + d)
		parts[..., 1, :, :] = (a - c) + 1j * (b - d)
		parts[..., 2, :, :] = (a + c) - (b + d)
		parts[..., 3, :, :] = (a - c) - 1j * (b - d)
		# The Nyquist bin is real, with rotations in multiples of pi/4.
		if width % 2 == 0:
			diff = a[..., mid].real - b[..., mid].real
			total = a[..., mid].imag + b[..., mid].imag
			parts[..., 1, :, mid] = numpy.sqrt(2) * (diff - total)
			parts[..., 2, :, mid] = 2 * (b[..., mid].imag - a[..., mid].imag)
			parts[..., 3, :, mid] = -numpy.sqrt(2) * (diff + total)
	return parts


def _odd_butterfly(spectrum, radix, width, n):
	# type: (numpy.ndarray, int, int, int) -> numpy.ndarray
	"""Combine conjugate pairs for DCT lengths with odd prime factors."""
	mid = width // 2
	if radix <= 5:
		# The three- and five-point FFTs have fixed rotations.
		i = numpy.arange(radix)[:, None] * width + numpy.arange(mid + 1)
		bins = spectrum[..., numpy.minimum(i, radix * width - i)]
		full = numpy.where(i > radix * width // 2, bins.conj(), bins)
		return numpy.fft.ifft(full, axis=-2, norm='forward').swapaxes(-3, -2)

	half = radix // 2
	frequencies = numpy.arange(1, half + 1)[:, None, None]
	c, s = _roots(n)
	dc = spectrum[..., :mid + 1]
	even = dc[..., None, :, :]
	odd = numpy.zeros_like(even)
	# Match the FFT's reduction order: two individual terms, groups of four,
	# then a pair and/or a single term for any remainder.
	ends = {1, 2, half, half - half % 2, *range(6, half + 1, 4)}
	cos_sum = sin_sum = 0
	for j in range(1, half + 1):
		k = j * width
		a = spectrum[..., k:k + mid + 1]
		b = spectrum[..., k:k - mid - 1:-1].conj()
		dc = dc + (a + b)
		phase = j * frequencies % radix
		index = numpy.minimum(phase, radix - phase) * (n // radix)
		cos_sum = cos_sum + c[index] * (a + b)[..., None, :, :]
		sin_sum = sin_sum + numpy.where(phase > half, -s[index], s[index]) * (a - b)[..., None, :, :]
		if j in ends:
			even, odd = even + cos_sum, odd + sin_sum
			cos_sum = sin_sum = 0
	return numpy.concatenate((dc[..., None, :, :], even + 1j * odd, (even - 1j * odd)[..., ::-1, :, :]), axis=-3)


def _factors(n):
	# type: (int) -> list[int]
	factors = []
	p = 2
	while p * p <= n:
		while n % p == 0:
			factors.append(p)
			n //= p
		p += 1
	if n > 1:
		factors.append(n)
	return factors


@lru_cache(maxsize=32)
def _convolution_length(n):
	# type: (int) -> int
	"""PocketFFT's real-transform cost comparison for large prime factors."""
	if n < 50 or max(_factors(n))**2 <= n:
		return 0

	def cost(size):
		return size * sum(p if p <= 5 else 1.1 * p for p in _factors(size))

	# Bluestein needs two complex FFTs, with a 1.5 overhead relative to
	# the real FFT (half the cost of a complex transform).
	length = 2 * n - 1
	while max(_factors(length)) > 11:
		length += 1
	return length if cost(n) > 6 * cost(length) else 0


def _rotation(n, indices):
	# type: (int, numpy.ndarray) -> numpy.ndarray
	c, s = _roots(n)
	phase = indices % n
	index = numpy.minimum(phase, n - phase)
	return c[index] + 1j * numpy.where(phase > n // 2, -s[index], s[index])


def _multiply(x, y):
	# type: (numpy.ndarray, numpy.ndarray) -> numpy.ndarray
	"""Keep the real products separate to avoid fused rounding."""
	return (x.real * y.real - x.imag * y.imag) + 1j * (x.real * y.imag + x.imag * y.real)


def _complex_fft(values, inverse=False):
	# type: (numpy.ndarray, bool) -> numpy.ndarray
	"""Batched complex FFT for the smooth convolution length used by Bluestein."""
	n = width = values.shape[-1]
	values = values[..., None, :]
	while width > 1:
		# Complex FFTs group powers of two into radix-8 butterflies.
		if (width & -width).bit_length() % 3 == 2:
			radix = 2
		elif width % 8 == 0:
			radix = 8
		elif width % 4 == 0:
			radix = 4
		else:
			radix = _factors(width)[0]
		width //= radix
		blocks = values.reshape(values.shape[:-1] + (radix, width))
		if inverse:
			blocks = numpy.fft.ifft(blocks, axis=-2, norm='forward')
		else:
			blocks = numpy.fft.fft(blocks, axis=-2)
		indices = values.shape[-2] * numpy.arange(radix)[:, None] * numpy.arange(width)
		phase = _rotation(n, indices)
		blocks = _multiply(blocks, phase if inverse else phase.conj())
		values = blocks.swapaxes(-3, -2).reshape(values.shape[:-2] + (-1, width))
	return values[..., 0]


def _bluestein(spectrum, n, length):
	# type: (numpy.ndarray, int, int) -> numpy.ndarray
	"""Inverse real FFT via a chirp convolution for large prime factors."""
	chirp = _rotation(2 * n, numpy.arange(n)**2)
	kernel = numpy.zeros(length, dtype=numpy.complex128)
	kernel[:n] = chirp * (1 / length)
	kernel[1 - n:] = kernel[n - 1:0:-1]
	indices = numpy.arange(length)
	weights = _complex_fft(kernel)[numpy.minimum(indices, length - indices)].conj()

	values = numpy.zeros(spectrum.shape[:-1] + (length,), dtype=numpy.complex128)
	mirror = spectrum[..., (n - 1) // 2:0:-1].conj()
	values[..., :n] = _multiply(numpy.concatenate((spectrum, mirror), axis=-1), chirp)
	result = _complex_fft(_multiply(_complex_fft(values), weights), inverse=True)
	return _multiply(result[..., :n], chirp).real


def _irfft(spectrum, n):
	# type: (numpy.ndarray, int) -> numpy.ndarray
	"""Unnormalized real inverse FFT using the same rotations as the DCT."""
	length = _convolution_length(n)
	if length:
		return _bluestein(spectrum, n, length)
	width = n
	spectrum = spectrum[..., None, :]
	while width > 5:
		if width % 2 == 0:
			# Use radix 2 first for an odd number of factors of 2.
			radix = 2 if (width & -width).bit_length() % 2 == 0 else 4
			width //= radix
			parts = _even_butterfly(spectrum, radix, width)
		else:
			radix = _factors(width)[0]
			width //= radix
			parts = _odd_butterfly(spectrum, radix, width, n)
		# Rotate the interior bins. Separate real products avoid fused rounding.
		stop = (width + 1) // 2
		indices = numpy.arange(1, radix)[:, None, None] * numpy.arange(1, stop) * spectrum.shape[-2]
		cosine, sine = _roots(n)
		c, s = cosine[indices], sine[indices]
		bins = parts[..., 1:, :, 1:stop]
		bins.real, bins.imag = bins.real * c - bins.imag * s, bins.imag * c + bins.real * s
		spectrum = parts.reshape(parts.shape[:-3] + (-1, width // 2 + 1))

	# Finish the small or odd-length transforms and interleave the results.
	values = numpy.fft.irfft(spectrum, n=width, norm='forward')
	return values.swapaxes(-2, -1).reshape(values.shape[:-2] + (n,))


def _numpy_dct(pixels, axis=-1):
	# type: (numpy.ndarray, int) -> numpy.ndarray
	"""Unnormalized DCT-II via a real inverse FFT, as in SciPy's PocketFFT."""
	pixels = numpy.asarray(pixels, dtype=numpy.float64)
	x = numpy.moveaxis(pixels, axis, -1)
	n = x.shape[-1]
	if n < 1:
		raise ValueError('invalid number of data points (0) specified')
	# A singleton has only a DC term. Empty batches have no transforms to run.
	if n == 1 or pixels.size == 0:
		return 2.0 * pixels

	mid = (n + 1) // 2
	# Pack adjacent samples as sums and differences, with unpaired endpoints.
	spectrum = numpy.empty(x.shape[:-1] + (n // 2 + 1,), dtype=numpy.complex128)
	spectrum[..., 0] = 2 * x[..., 0]
	odd, even = x[..., 1:-1:2], x[..., 2::2]
	spectrum[..., 1:mid].real = even + odd
	spectrum[..., 1:mid].imag = even - odd
	if n % 2 == 0:
		spectrum[..., -1] = 2 * x[..., -1]

	values = _irfft(spectrum, n)
	# Rotate paired frequencies k and n-k by pi*k/(2*n).
	weights = _roots(4 * n)[0][:n]
	left, right = values[..., 1:mid], values[..., :-mid:-1]
	c, s = weights[1:mid], weights[:-mid:-1]
	p = c * right + s * left
	q = c * left - s * right
	left[...] = (p + q) * 0.5
	right[...] = (p - q) * 0.5
	if n % 2 == 0:
		values[..., mid] *= weights[mid]
	return numpy.moveaxis(values, -1, axis)


# PyWavelets multiplies each sample by the filter tap before adding the pair.
_HAAR = numpy.sqrt(0.5)


def _haar_split(x):
	# type: (numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]
	even, odd = x[::2] * _HAAR, x[1::2] * _HAAR
	return even + odd, even - odd


def _haar_join(low, high):
	# type: (numpy.ndarray, numpy.ndarray) -> numpy.ndarray
	a, b = low * _HAAR, high * _HAAR
	result = numpy.empty((2 * a.shape[0], a.shape[1]), dtype=numpy.float64)
	result[::2], result[1::2] = a + b, a - b
	return result


def _numpy_haar_wavedec2(pixels, level):
	# type: (numpy.ndarray, int) -> tuple[numpy.ndarray, list[tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]]]
	"""Haar approximation and (horizontal, vertical, diagonal) details, finest first."""
	low = numpy.asarray(pixels, dtype=numpy.float64)
	details = []
	for _ in range(level):
		rows, edges = _haar_split(low)
		approx, vertical = _haar_split(rows.T)
		horizontal, diagonal = _haar_split(edges.T)
		details.append((horizontal.T, vertical.T, diagonal.T))
		low = approx.T
	return low, details


def _numpy_haar_waverec2(low, details):
	# type: (numpy.ndarray, list[tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]]) -> numpy.ndarray
	"""Undo the column and row filters in reverse order."""
	for horizontal, vertical, diagonal in reversed(details):
		rows = _haar_join(low.T, vertical.T).T
		edges = _haar_join(horizontal.T, diagonal.T).T
		low = _haar_join(rows, edges)
	return low


def _numpy_haar_ll(pixels, level, remove_level):
	# type: (numpy.ndarray, int, int) -> numpy.ndarray
	"""Compute only the Haar approximation needed by whash on power-of-two images."""
	if remove_level:
		# Subtracting the mean directly changes ties at the median.
		low, details = _numpy_haar_wavedec2(pixels, remove_level)
		pixels = _numpy_haar_waverec2(numpy.zeros_like(low), details)
	for _ in range(level):
		rows = pixels[::2] * _HAAR + pixels[1::2] * _HAAR
		pixels = rows[:, ::2] * _HAAR + rows[:, 1::2] * _HAAR
	return pixels
