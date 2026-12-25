"""Render the README gallery: every sample photo painted in several sample styles, as one grid image.

    python make_gallery.py                       # CPU-friendly: 256 px, 120 steps
    python make_gallery.py --size 512 --steps 400  # on a GPU (see notebooks/render_on_colab.ipynb)
"""

import argparse

from PIL import Image, ImageDraw, ImageFont

from src import nst, studio

PHOTOS = ["Pet portrait", "Person portrait", "Still life"]
STYLES = ["Swirling oil", "Woodblock print", "Gold leaf"]


def pick(samples, labels):
    return [s for s in samples if s.label in labels]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--out", default="assets/gallery.jpg")
    args = parser.parse_args()

    model = nst.get_layer_outputs(nst.load_vgg(), nst.STYLE_LAYERS + nst.CONTENT_LAYER)
    photos, styles = pick(studio.PHOTOS, PHOTOS), pick(studio.STYLES, STYLES)
    cell, pad, label_h = args.size, 8, 28
    font = ImageFont.load_default(size=max(12, args.size // 16))
    grid = Image.new("RGB", (pad + (cell + pad) * (len(styles) + 1), label_h + pad + (cell + pad) * len(photos)),
                     "white")
    draw = ImageDraw.Draw(grid)

    def place(image, row, col):
        image = image.copy()
        image.thumbnail((cell, cell))
        x = pad + col * (cell + pad) + (cell - image.width) // 2
        y = label_h + pad + row * (cell + pad) + (cell - image.height) // 2
        grid.paste(image, (x, y))

    draw.text((pad, 6), "Photo", fill="#222", font=font)
    for c, s in enumerate(styles, start=1):
        art = studio.open_image(studio.sample_path(s))
        draw.text((pad + c * (cell + pad), 6), s.label, fill="#4F7D32", font=font)
        for r, p in enumerate(photos):
            content = nst.fit_long_side(studio.open_image(studio.sample_path(p)), args.size)
            if c == 1:
                place(content, r, 0)
            style = nst.crop_to_match(art, content.size)
            for frame in nst.paint(model, content, style, steps=args.steps, every=args.steps):
                pass
            place(frame.image, r, c)
            print(f"{p.label} x {s.label} done", flush=True)
    grid.save(args.out, quality=90)
    print("Saved", args.out)


if __name__ == "__main__":
    main()
