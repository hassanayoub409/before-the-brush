"""A drag-to-compare before/after view, rendered as a small self-contained HTML snippet."""

import base64
import io


def _data_uri(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def before_after_html(before, after, width=560):
    """HTML for `components.html`. Both images must have the same size. Returns (html, height)."""
    height = round(width * after.height / after.width)
    html = f"""
<style>
  .ba {{ position: relative; width: {width}px; max-width: 100%; aspect-ratio: {after.width} / {after.height};
         margin: 0 auto; border-radius: 10px; overflow: hidden; user-select: none; touch-action: none;
         box-shadow: 0 2px 10px rgba(0,0,0,.12); font-family: system-ui, sans-serif; cursor: ew-resize; }}
  .ba img {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; pointer-events: none; }}
  .ba .top {{ clip-path: inset(0 50% 0 0); }}
  .ba .bar {{ position: absolute; top: 0; bottom: 0; left: 50%; width: 3px; margin-left: -1.5px; background: #FFD16A; }}
  .ba .knob {{ position: absolute; top: 50%; left: 50%; width: 34px; height: 34px; margin: -17px 0 0 -17px;
               border-radius: 50%; background: #FFD16A; border: 3px solid #fff; box-shadow: 0 1px 6px rgba(0,0,0,.3);
               display: flex; align-items: center; justify-content: center; color: #222; font-size: 14px; font-weight: 700; }}
  .ba .tag {{ position: absolute; top: 10px; padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 600;
              background: rgba(255,255,255,.88); color: #222; }}
  .ba .tag.l {{ left: 10px; }} .ba .tag.r {{ right: 10px; background: #4F7D32; color: #fff; }}
</style>
<div class="ba" id="ba" role="slider" aria-label="Drag to compare photo and painted preview"
     aria-valuemin="0" aria-valuemax="100" aria-valuenow="50" tabindex="0">
  <img src="{_data_uri(after)}" alt="Painted preview">
  <img class="top" src="{_data_uri(before)}" alt="Original photo">
  <div class="bar"></div><div class="knob">&lsaquo;&rsaquo;</div>
  <span class="tag l">Photo</span><span class="tag r">Preview</span>
</div>
<script>
(() => {{
  const box = document.getElementById("ba"), upper = box.querySelector(".top"),
        bar = box.querySelector(".bar"), knob = box.querySelector(".knob");
  function set(pct) {{
    pct = Math.max(0, Math.min(100, pct));
    upper.style.clipPath = `inset(0 ${{100 - pct}}% 0 0)`;
    bar.style.left = knob.style.left = pct + "%";
    box.setAttribute("aria-valuenow", Math.round(pct));
  }}
  function move(e) {{ const r = box.getBoundingClientRect(); set((e.clientX - r.left) / r.width * 100); }}
  let dragging = false;
  box.addEventListener("pointerdown", e => {{ dragging = true; box.setPointerCapture(e.pointerId); move(e); }});
  box.addEventListener("pointermove", e => {{ if (dragging) move(e); }});
  box.addEventListener("pointerup", () => dragging = false);
  box.addEventListener("keydown", e => {{
    const now = +box.getAttribute("aria-valuenow");
    if (e.key === "ArrowLeft") set(now - 5);
    if (e.key === "ArrowRight") set(now + 5);
  }});
}})();
</script>
"""
    return html, height + 8
