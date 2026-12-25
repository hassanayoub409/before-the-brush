"""Checks the cost functions against plain NumPy versions of the formulas, and the image helpers.

Runs offline: the optimisation test builds VGG19 with random weights (weights=None).
"""

import numpy as np
import pytest
import tensorflow as tf
from PIL import Image

from src import nst, studio

rng = np.random.default_rng(0)


def acts(h=4, w=5, c=3):
    return rng.normal(1, 4, size=(1, h, w, c)).astype(np.float32)


def np_gram(a):
    A = a.reshape(-1, a.shape[-1]).T  # (n_C, n_H*n_W)
    return A @ A.T


def test_content_cost_matches_formula():
    a_C, a_G = acts(), acts()
    _, h, w, c = a_G.shape
    expected = ((a_C - a_G) ** 2).sum() / (4 * h * w * c)
    got = nst.compute_content_cost([tf.constant(a_C)], [tf.constant(a_G)])
    assert np.isclose(got, expected, rtol=1e-5)


def test_content_cost_zero_for_identical():
    a = tf.constant(acts())
    assert float(nst.compute_content_cost([a], [a])) == 0.0


def test_gram_matrix_is_symmetric_AAT():
    A = rng.normal(size=(3, 7)).astype(np.float32)
    G = nst.gram_matrix(tf.constant(A)).numpy()
    assert G.shape == (3, 3)
    assert np.allclose(G, A @ A.T, rtol=1e-5)
    assert np.allclose(G, G.T)


def test_layer_style_cost_matches_formula():
    a_S, a_G = acts(), acts()
    _, h, w, c = a_G.shape
    expected = ((np_gram(a_S) - np_gram(a_G)) ** 2).sum() / (4 * c**2 * (h * w) ** 2)
    got = nst.compute_layer_style_cost(tf.constant(a_S), tf.constant(a_G))
    assert np.isclose(got, expected, rtol=1e-4)
    assert float(nst.compute_layer_style_cost(tf.constant(a_G), tf.constant(a_G))) == 0.0


def test_style_cost_ignores_position():
    """The Gram matrix throws away layout: shuffling positions must not change the style cost."""
    a_S, a_G = acts(), acts()
    flat = a_G.reshape(-1, a_G.shape[-1])
    shuffled = flat[rng.permutation(len(flat))].reshape(a_G.shape)
    J1 = nst.compute_layer_style_cost(tf.constant(a_S), tf.constant(a_G))
    J2 = nst.compute_layer_style_cost(tf.constant(a_S), tf.constant(shuffled))
    assert np.isclose(J1, J2, rtol=1e-4)


def test_style_cost_weights_layers_and_skips_content_layer():
    layers = [("a", 0.25), ("b", 0.75)]
    S = [tf.constant(acts()), tf.constant(acts()), tf.constant(acts())]
    G = [tf.constant(acts()), tf.constant(acts()), tf.constant(acts(h=9))]  # last = content layer
    expected = 0.25 * nst.compute_layer_style_cost(S[0], G[0]) + 0.75 * nst.compute_layer_style_cost(S[1], G[1])
    assert np.isclose(nst.compute_style_cost(S, G, layers), expected)


def test_total_cost():
    assert nst.total_cost(2.0, 3.0, alpha=10, beta=40) == 140.0


def test_strength_scale_is_powers_of_ten():
    ratios = [studio.beta_for(i, alpha=10) / 10 for i in range(len(studio.STRENGTHS))]
    assert np.allclose(ratios, [1e-9, 1e-8, 1e-7, 1e-6, 1e-5])


def test_fit_and_crop_keep_aspect_ratio():
    photo = Image.new("RGB", (1200, 800))
    small = nst.fit_long_side(photo, 300)
    assert small.size == (300, 200)
    style = nst.crop_to_match(Image.new("RGB", (500, 900)), small.size)
    assert style.size == small.size


def test_tensor_to_image_round_trip():
    image = Image.fromarray(rng.integers(0, 256, size=(6, 8, 3), dtype=np.uint8))
    back = nst.tensor_to_image(nst.to_batch(image))
    assert np.abs(np.asarray(back, int) - np.asarray(image, int)).max() <= 1


@pytest.fixture(scope="module")
def random_vgg():
    tf.keras.utils.set_random_seed(0)
    return nst.get_layer_outputs(nst.load_vgg(weights=None), nst.STYLE_LAYERS + nst.CONTENT_LAYER)


def test_paint_lowers_style_cost(random_vgg):
    content = Image.fromarray(rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8))
    style = Image.fromarray(np.tile(np.array([[[230, 60, 30]], [[40, 80, 200]]], np.uint8), (24, 64, 1)))
    frames = list(nst.paint(random_vgg, content, style, steps=20, every=10))
    assert [f.step for f in frames] == [0, 10, 20]
    assert frames[0].J_content == 0.0
    assert frames[-1].J_style < frames[0].J_style
    assert frames[-1].image.size == content.size
