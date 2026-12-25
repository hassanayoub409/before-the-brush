# Before the Brush

**Preview a commissioned painting before it is painted.** Give the app a client's photo and one finished piece by an artist, and neural style transfer repaints the photo in that artist's colours and brushwork, live, in a couple of minutes on a laptop CPU.

![Demo: choosing a photo and an artwork, painting the preview live, comparing it with the photo, and the How it works tab](assets/demo.gif)

*The demo is sped up: painting this Quick preview took about 75 seconds on a laptop CPU.*

## The problem

Commissioned portraits of pets, homes and people are a big part of how independent artists earn a living. The awkward moment is the start: the client pays a deposit without knowing how *their* photo will look in *this* artist's style, and the artist often makes unpaid mock-up sketches to win the job.

Before the Brush gives both sides a quick, free preview from things they already have:

- **Clients** can try the same photo against several artists' samples before choosing one.
- **Artists** can send a rough preview with a quote, or use it to agree with the client on how stylised the final piece should be.

It is a mood board, not a promise: it copies palette and texture, not an artist's composition, judgement or hand.

## What's in the app

1. **Preview studio.** Three numbered inputs on the left: (1) the client's photo, (2) the artist's sample, each a built-in sample or your own upload, and (3) style strength and detail. The output panel on the right shows the painting forming step by step with a progress bar, then a **drag-to-compare** before/after view, how much of the style gap was closed, a PNG download and a strip of snapshots.
2. **How it works.** A plain-language explanation, then charts from *your last run*: style cost and content cost per step, and the Gram-matrix **style fingerprints** of the photo, the artwork and the preview side by side, with how much closer the preview's fingerprint got to the artwork's.
3. **About.** The problem, honest limits and credits.

![The preview studio after a run: photo and artwork on the left, the painted preview with a drag-to-compare slider on the right](assets/app.png)

![The How it works tab: a plain-language explanation and the style and content cost of your run, step by step](assets/how-it-works.png)

## Gallery

Sample photos (left) painted in three public-domain styles, at the app's *Quick* setting (256 px, 120 steps, Balanced strength) on a CPU:

![Gallery: a cat, a portrait and a coffee cup, each painted in the style of Van Gogh, Hokusai and Klimt](assets/gallery.jpg)

## Run it locally

No training is needed. VGG19 is used as-is with its ImageNet weights, which Keras downloads (80 MB) on first run.

```bash
git clone https://github.com/hassanayoub409/before-the-brush.git
cd before-the-brush
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Requires Python 3.9 to 3.12 (TensorFlow 2.16.2 has no 3.13 build). TensorFlow 2.16.2 is pinned because it is the last release with wheels for Intel Macs. Starlette is pinned to 1.4.1 because newer releases break image serving in Streamlit 1.60.

**macOS, python.org installer:** if the weight download fails with `CERTIFICATE_VERIFY_FAILED`, run `/Applications/Python 3.x/Install Certificates.command` once, or download the file yourself:

```bash
mkdir -p ~/.keras/models
curl -o ~/.keras/models/vgg19_weights_tf_dim_ordering_tf_kernels_notop.h5 \
  https://storage.googleapis.com/tensorflow/keras-applications/vgg19/vgg19_weights_tf_dim_ordering_tf_kernels_notop.h5
```

## How it works

The method is Gatys et al.'s neural style transfer, using the cost functions of the Deep Learning Specialization assignment:

- **Content cost.** Activations of VGG19's `block5_conv4` describe *what is where* in an image. J<sub>content</sub> is their squared difference between the photo and the generated image, divided by 4·n<sub>H</sub>·n<sub>W</sub>·n<sub>C</sub>.
- **Style cost.** At `block1_conv1` … `block5_conv1` (weights 0.2 each), the **Gram matrix** G = A·Aᵀ records how strongly every pair of filters fires together anywhere in the image. Position is thrown away, so it captures palette and brushwork but not layout. J<sub>style</sub> compares Gram matrices.
- **Optimisation.** Nothing is trained. Adam updates the **pixels** of the generated image to lower J = α·J<sub>content</sub> + β·J<sub>style</sub>, clipping to [0, 1] after every step.

What changed from the assignment, and why:

| | Assignment | This project | Why |
|---|---|---|---|
| Image shape | squashed to 400×400 | any shape, aspect ratio kept | Portraits and pets should not be stretched |
| Input to VGG19 | raw pixels in [0, 1] | ImageNet preprocessing | Matches how VGG19 was trained; cleaner textures |
| Starting image | photo + uniform noise ±0.25 | the photo itself | In a few hundred steps the noise never clears and leaves grain |
| Steps / learning rate | 2,500 / 0.01 | 120–300 / 0.02 | A preview has to finish in minutes on a CPU |
| α, β | 10, 40 | α = 10, β/α from 10⁻⁹ to 10⁻⁵ | With preprocessing the style cost is ~10⁶× the content cost, so the balance point moves |

Because Adam rescales gradients, only the *ratio* β/α matters, not the overall size of J. Each step on the app's style-strength scale is 10× more weight on style, with 10⁻⁷ as *Balanced*.

## Bigger renders: command line and Colab

```bash
python paint.py samples/photos/cat.jpg samples/styles/hokusai-great-wave.jpg --size 512 --steps 400 -o cat_wave.png
python paint.py photo.jpg artwork.jpg --strength Strong --frames frames/   # also saves a snapshot every 50 steps
python make_gallery.py --size 512 --steps 400                             # rebuilds assets/gallery.jpg
```

On a CPU, keep `--size` at 400 or below. For print-size images, open `notebooks/render_on_colab.ipynb` in Google Colab with a T4 GPU: it renders your own photo and artwork at 768 px, or rebuilds the gallery at higher resolution.

## Project structure

```
app.py                          # Streamlit app: preview studio, how it works, about
paint.py                        # Command-line renderer
make_gallery.py                 # Builds assets/gallery.jpg
src/nst.py                      # Cost functions, VGG19 feature model, the optimisation loop
src/studio.py                   # Samples, detail presets, style-strength scale, image loading
src/compare.py                  # Drag-to-compare before/after view
samples/photos, samples/styles  # Free-to-use demo images, see samples/CREDITS.md
notebooks/render_on_colab.ipynb # Optional GPU renders
assets/                         # README images
tests/                          # python -m pytest -q (offline, about 10 s)
```

The tests check every cost function against a plain NumPy version of its formula, check that the style cost ignores where things are in the image, and run a short optimisation with randomly initialised VGG19 weights, so they need no download.

## Limitations

- **Texture, not artistry.** It cannot plan a composition, simplify a busy background or flatter a face the way a painter does. Faces in particular can come out distorted at strong settings.
- **Small previews.** 256–400 px in the app so it finishes on a CPU. Use the command line or Colab for larger images.
- **The sample matters.** Artwork with strong, repeated texture (Van Gogh, Hokusai) transfers far better than smooth or sparse work.
- **Rights.** Only use artwork you have the right to use: your own, an artist's with their permission, or public-domain work.

## Data and acknowledgments

- **Method:** L. A. Gatys, A. S. Ecker, M. Bethge (2015), *A Neural Algorithm of Artistic Style*.
- **Network:** K. Simonyan, A. Zisserman (2014), *Very Deep Convolutional Networks for Large-Scale Image Recognition*. ImageNet weights from Keras Applications.
- **Sample images:** public-domain paintings via Wikimedia Commons and CC0 / public-domain photos from scikit-image's sample data. Full list in [samples/CREDITS.md](samples/CREDITS.md).
- **Course:** the concepts were learned in the *Convolutional Neural Networks* course of the Deep Learning Specialization by DeepLearning.AI on Coursera, whose Neural Style Transfer assignment defines the cost functions used here. All rights to the course materials remain with DeepLearning.AI and Coursera. This repository contains none of the course's notebooks, images or other files, and is not affiliated with or endorsed by Coursera or DeepLearning.AI.

## License

Sample images keep their own licences, see [samples/CREDITS.md](samples/CREDITS.md).
