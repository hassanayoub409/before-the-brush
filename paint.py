"""Render a preview from the command line, e.g. at a larger size on a GPU.

    python paint.py samples/photos/cat.jpg samples/styles/hokusai-great-wave.jpg -o cat_wave.png
    python paint.py photo.jpg artwork.jpg --size 768 --steps 600 --strength Strong
"""

import argparse
import time

from src import nst, studio


def main():
    parser = argparse.ArgumentParser(description="Paint a photo in the style of an artwork (neural style transfer).")
    parser.add_argument("photo", help="the photo to paint (content)")
    parser.add_argument("style", help="a sample of the artwork (style)")
    parser.add_argument("-o", "--out", default="preview.png", help="output file (default: preview.png)")
    parser.add_argument("--size", type=int, default=512, help="longer side of the output in pixels (default: 512)")
    parser.add_argument("--steps", type=int, default=400, help="optimisation steps (default: 400)")
    parser.add_argument("--strength", choices=studio.STRENGTHS, default="Balanced",
                        help="how strongly the style takes over (default: Balanced)")
    parser.add_argument("--frames", metavar="DIR", help="also save a snapshot every 50 steps into DIR")
    args = parser.parse_args()

    model = nst.get_layer_outputs(nst.load_vgg(), nst.STYLE_LAYERS + nst.CONTENT_LAYER)
    content = nst.fit_long_side(studio.open_image(args.photo), args.size)
    style = nst.crop_to_match(studio.open_image(args.style), content.size)
    beta = studio.beta_for(studio.STRENGTHS.index(args.strength))

    if args.frames:
        from pathlib import Path
        Path(args.frames).mkdir(parents=True, exist_ok=True)

    start = time.time()
    for frame in nst.paint(model, content, style, steps=args.steps, beta=beta, every=50):
        print(f"step {frame.step:4d}/{args.steps}  style cost {frame.J_style:.3e}  "
              f"content cost {frame.J_content:.3g}  {time.time() - start:6.1f}s", flush=True)
        if args.frames:
            frame.image.save(f"{args.frames}/step_{frame.step:04d}.png")
    frame.image.save(args.out)
    print(f"Saved {args.out} ({content.width}x{content.height})")


if __name__ == "__main__":
    main()
