"""Neural Style Transfer (Gatys et al., 2015) on a frozen VGG19.

The cost functions follow the formulas of the Deep Learning Specialization
assignment: content cost on block5_conv4, style cost from Gram matrices of
five block*_conv1 layers, total cost J = alpha * J_content + beta * J_style,
and Adam updates applied directly to the pixels of the generated image.
"""

import os
from dataclasses import dataclass

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow's CPU-instruction banner

import numpy as np
import tensorflow as tf
from PIL import Image

STYLE_LAYERS = [
    ("block1_conv1", 0.2),
    ("block2_conv1", 0.2),
    ("block3_conv1", 0.2),
    ("block4_conv1", 0.2),
    ("block5_conv1", 0.2),
]
CONTENT_LAYER = [("block5_conv4", 1)]


# ---------------------------------------------------------------- costs

def compute_content_cost(content_output, generated_output):
    """J_content = 1 / (4 n_H n_W n_C) * sum((a_C - a_G)^2), on the last layer output."""
    a_C = content_output[-1]
    a_G = generated_output[-1]
    _, n_H, n_W, n_C = a_G.shape
    a_C_unrolled = tf.reshape(a_C, [-1, n_C])
    a_G_unrolled = tf.reshape(a_G, [-1, n_C])
    return tf.reduce_sum(tf.square(a_C_unrolled - a_G_unrolled)) / (4.0 * n_H * n_W * n_C)


def gram_matrix(A):
    """A has shape (n_C, n_H*n_W); returns the (n_C, n_C) matrix of channel correlations A A^T."""
    return tf.matmul(A, tf.transpose(A))


def compute_layer_style_cost(a_S, a_G):
    """J_style_layer = 1 / (4 n_C^2 (n_H n_W)^2) * sum((G_S - G_G)^2)."""
    _, n_H, n_W, n_C = a_G.shape
    a_S = tf.transpose(tf.reshape(a_S, [-1, n_C]))
    a_G = tf.transpose(tf.reshape(a_G, [-1, n_C]))
    GS = gram_matrix(a_S)
    GG = gram_matrix(a_G)
    return tf.reduce_sum(tf.square(GS - GG)) / (4.0 * n_C**2 * (n_H * n_W) ** 2)


def compute_style_cost(style_image_output, generated_image_output, style_layers=STYLE_LAYERS):
    """Weighted sum of the layer style costs. The last output is the content layer and is skipped."""
    a_S = style_image_output[:-1]
    a_G = generated_image_output[:-1]
    J_style = 0
    for i, (_, weight) in enumerate(style_layers):
        J_style += weight * compute_layer_style_cost(a_S[i], a_G[i])
    return J_style


def total_cost(J_content, J_style, alpha=10, beta=40):
    return alpha * J_content + beta * J_style


# ---------------------------------------------------------------- model

def load_vgg(weights="imagenet"):
    """VGG19 without its classifier. Input size is left open so any photo shape works."""
    vgg = tf.keras.applications.VGG19(include_top=False, input_shape=(None, None, 3), weights=weights)
    vgg.trainable = False
    return vgg


def get_layer_outputs(vgg, layer_names):
    """A model that returns the activations of the named layers, in order."""
    outputs = [vgg.get_layer(name).output for name, _ in layer_names]
    return tf.keras.Model([vgg.input], outputs)


# ---------------------------------------------------------------- images

def clip_0_1(image):
    return tf.clip_by_value(image, clip_value_min=0.0, clip_value_max=1.0)


def tensor_to_image(tensor):
    tensor = np.array(tensor * 255, dtype=np.uint8)
    if np.ndim(tensor) > 3:
        assert tensor.shape[0] == 1
        tensor = tensor[0]
    return Image.fromarray(tensor)


def fit_long_side(image, long_side):
    """Resize so the longer side equals long_side, keeping the aspect ratio."""
    image = image.convert("RGB")
    scale = long_side / max(image.size)
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    return image.resize(size, Image.Resampling.LANCZOS)


def crop_to_match(image, size):
    """Center-crop image to the aspect ratio of size (w, h), then resize to it, so nothing is stretched."""
    image = image.convert("RGB")
    w, h = size
    target = w / h
    if image.width / image.height > target:
        new_w = round(image.height * target)
        left = (image.width - new_w) // 2
        image = image.crop((left, 0, left + new_w, image.height))
    else:
        new_h = round(image.width / target)
        top = (image.height - new_h) // 2
        image = image.crop((0, top, image.width, top + new_h))
    return image.resize(size, Image.Resampling.LANCZOS)


def imagenet_preprocess(image):
    """[0, 1] RGB -> the mean-centred BGR, 0-255 input VGG19 was trained on."""
    return tf.keras.applications.vgg19.preprocess_input(image * 255.0)


def to_batch(image):
    """PIL image -> float32 tensor of shape (1, H, W, 3) in [0, 1]."""
    return tf.constant(np.asarray(image, dtype=np.float32)[None] / 255.0)


# ---------------------------------------------------------------- optimisation

@dataclass
class Frame:
    step: int
    image: Image.Image
    J: float
    J_content: float
    J_style: float


def paint(vgg_model_outputs, content, style, steps=150, alpha=10, beta=1e-6,
          learning_rate=0.02, noise=0.0, every=10, seed=272, preprocess=True):
    """Generator of Frames: the generated image is optimised so its content matches
    `content` and its Gram matrices match `style`. Both are PIL images of the same size.

    Yields the starting point as step 0, then a Frame every `every` steps and on the last one.

    Differences from the assignment's defaults, chosen for short CPU runs:
    - preprocess: images are fed to VGG19 the way it was trained (ImageNet mean-centred BGR)
      instead of raw [0, 1] pixels, which gives cleaner textures.
    - noise=0: start from the photo itself; with a few hundred steps the assignment's
      +-0.25 noise is never fully removed and leaves grain.
    - learning_rate=0.02 and a much smaller beta/alpha: with preprocessing the style cost
      is ~1e6 times larger than the content cost, so beta/alpha ~1e-7 is a balanced mix.
    """
    tf.random.set_seed(seed)
    encode = (lambda x: vgg_model_outputs(imagenet_preprocess(x))) if preprocess else vgg_model_outputs
    content_image = to_batch(content)
    style_image = to_batch(style)

    a_C = encode(content_image)
    a_S = encode(style_image)

    generated_image = content_image
    if noise:
        generated_image += tf.random.uniform(tf.shape(content_image), -noise, noise)
    generated_image = tf.Variable(clip_0_1(generated_image))

    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

    def costs(generated_image):
        a_G = encode(generated_image)
        J_style = compute_style_cost(a_S, a_G)
        J_content = compute_content_cost(a_C, a_G)
        return total_cost(J_content, J_style, alpha=alpha, beta=beta), J_content, J_style

    @tf.function()
    def train_step(generated_image):
        with tf.GradientTape() as tape:
            J, J_content, J_style = costs(generated_image)
        grad = tape.gradient(J, generated_image)
        optimizer.apply_gradients([(grad, generated_image)])
        generated_image.assign(clip_0_1(generated_image))
        return J, J_content, J_style

    J, J_content, J_style = costs(generated_image)
    yield Frame(0, tensor_to_image(generated_image), float(J), float(J_content), float(J_style))

    for i in range(1, steps + 1):
        J, J_content, J_style = train_step(generated_image)
        if i % every == 0 or i == steps:
            yield Frame(i, tensor_to_image(generated_image), float(J), float(J_content), float(J_style))


def style_fingerprint(vgg_model_outputs, image, layer=0):
    """Gram matrix of one style layer, divided by the number of positions:
    how strongly each pair of VGG filters fires together across the whole image."""
    a = vgg_model_outputs(imagenet_preprocess(to_batch(image)))[layer]
    n_C = a.shape[-1]
    A = tf.transpose(tf.reshape(a, [-1, n_C]))
    G = gram_matrix(A) / tf.cast(tf.shape(A)[1], tf.float32)
    return G.numpy()
