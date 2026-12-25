"""Before the Brush: preview a commissioned painting from a photo and one sample of the artist's work."""

import io
import time

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src import nst, studio
from src.compare import before_after_html

GREEN, YELLOW, AMBER, RED = "#4F7D32", "#FFD16A", "#F5B52E", "#D9361E"

st.set_page_config(page_title="Before the Brush", layout="wide")

st.markdown(f"""
<style>
  .block-container {{ padding-top: 2rem; max-width: 1200px; }}
  .hero h1 {{ font-size: 2.3rem; margin-bottom: .2rem; }}
  .hero p {{ font-size: 1.08rem; color: #555; margin-bottom: .6rem; max-width: 760px; }}
  .step {{ display: flex; align-items: center; gap: .6rem; font-size: 1.15rem; font-weight: 700; margin-bottom: .1rem; }}
  .badge {{ display: inline-flex; align-items: center; justify-content: center; width: 1.8rem; height: 1.8rem;
            border-radius: 50%; background: {GREEN}; color: #fff; font-size: .95rem; flex: none; }}
  .badge.out {{ background: {AMBER}; color: #222; }}
  .hint {{ color: #666; font-size: .9rem; margin: 0 0 .6rem 2.4rem; }}
  .empty {{ border: 2px dashed {AMBER}; border-radius: 14px; background: #FFFBEF; text-align: center;
            padding: 4.5rem 1.5rem; color: #555; }}
  .empty .canvas {{ width: 72px; height: 54px; margin: 0 auto 1rem; border: 3px solid {AMBER}; border-radius: 4px;
                    background: linear-gradient(135deg, #fff 0 60%, {YELLOW} 60% 100%); }}
  .empty b {{ color: #222; }}
  .stale {{ border-left: 4px solid {RED}; background: #FDF0EE; padding: .55rem .8rem; border-radius: 6px;
            font-size: .92rem; margin-bottom: .6rem; }}
  .stat {{ background: #F7F4EA; border-radius: 10px; padding: .6rem .8rem; }}
  .stat .v {{ font-size: 1.35rem; font-weight: 700; color: #222; }}
  .stat .l {{ font-size: .82rem; color: #555; }}
  .credit {{ color: #777; font-size: .78rem; margin-top: .3rem; }}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading VGG19 (first run downloads 80 MB of ImageNet weights)…")
def load_model():
    return nst.get_layer_outputs(nst.load_vgg(), nst.STYLE_LAYERS + nst.CONTENT_LAYER)


def step_header(number, title, hint, out=False):
    st.markdown(f'<div class="step"><span class="badge{" out" if out else ""}">{number}</span>{title}</div>'
                f'<p class="hint">{hint}</p>', unsafe_allow_html=True)


def image_picker(key, samples, upload_label):
    """Sample or upload. Returns (PIL image, identity string, credit or None)."""
    source = st.segmented_control("Source", ["Sample", "Upload"], default="Sample",
                                  key=f"{key}_source", label_visibility="collapsed")
    if source == "Upload":
        file = st.file_uploader(upload_label, type=["jpg", "jpeg", "png", "webp"], key=f"{key}_upload")
        if file is None:
            return None, None, None
        try:
            return studio.open_image(file), f"upload:{file.file_id}", None
        except Exception:
            st.error("That file could not be read as an image. Try a JPG or PNG.")
            return None, None, None
    labels = [s.label for s in samples]
    choice = st.pills("Sample", labels, default=labels[0], key=f"{key}_sample", label_visibility="collapsed")
    sample = next((s for s in samples if s.label == choice), samples[0])
    return studio.open_image(studio.sample_path(sample)), f"sample:{sample.file}", sample.credit


def show_input(image, credit, max_height=160):
    """Small preview of an input, capped in height so all three steps fit on one screen."""
    st.image(image, width=min(320, round(max_height * image.width / image.height)))
    if credit:
        st.markdown(f'<div class="credit">{credit}</div>', unsafe_allow_html=True)


def png_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def stat(value, label):
    return f'<div class="stat"><div class="v">{value}</div><div class="l">{label}</div></div>'


# ---------------------------------------------------------------- header

st.markdown("""
<div class="hero">
  <h1>Before the Brush</h1>
  <p>Commissioning a painting of your pet, home or family? See roughly how <b>your photo</b> would look in
  <b>an artist's style</b> before anyone picks up a brush, using neural style transfer.</p>
</div>
""", unsafe_allow_html=True)

tab_studio, tab_how, tab_about = st.tabs(["Preview studio", "How it works", "About"])

# ---------------------------------------------------------------- studio

with tab_studio:
    left, right = st.columns([1.2, 1], gap="large")

    with left:
        card_photo, card_style = st.columns(2, gap="small")
        with card_photo.container(border=True, height="stretch"):
            step_header(1, "Client photo", "The subject: a pet, a person, a house, a place.")
            photo, photo_id, photo_credit = image_picker("photo", studio.PHOTOS, "Upload the photo (JPG or PNG)")
            if photo is not None:
                show_input(photo, photo_credit)

        with card_style.container(border=True, height="stretch"):
            step_header(2, "Artist's style", "One finished piece. Its colours and strokes get copied, "
                                             "not its subject.")
            style, style_id, style_credit = image_picker("style", studio.STYLES, "Upload a sample of the artwork")
            if style is not None:
                show_input(style, style_credit)

        with st.container(border=True):
            step_header(3, "Paint", "How much style, how much detail, then paint.")
            col_strength, col_detail = st.columns([1.1, 1], gap="medium")
            strength = col_strength.select_slider(
                "Style strength", studio.STRENGTHS, value="Balanced",
                help="Light touch keeps the photo's detail; Bold lets the artwork's textures take over. "
                     "Each step is 10× more weight on style.")
            with col_detail:
                detail_label = st.segmented_control("Detail", [d.label for d in studio.DETAILS],
                                                    default=studio.DETAILS[0].label, key="detail",
                                                    help="Bigger previews look better but take longer: each "
                                                         "step of the optimisation runs the full VGG19 network.")
                detail = next((d for d in studio.DETAILS if d.label == detail_label), studio.DETAILS[0])
                st.caption(detail.hint)
            ready = photo is not None and style is not None
            go = st.button("Paint my preview", type="primary", width="stretch", disabled=not ready)
            if not ready:
                st.caption("Add both a photo and a style sample to enable painting.")

    settings_key = (photo_id, style_id, strength, detail.label)

    with right:
        with st.container(border=True):
            step_header(4, "Your preview", "The painted result appears here. Drag the slider to compare.",
                        out=True)
            output = st.empty()

            if go and ready:
                model = load_model()
                content = nst.fit_long_side(photo, detail.long_side)
                style_img = nst.crop_to_match(style, content.size)
                beta = studio.beta_for(studio.STRENGTHS.index(strength))

                with output.container():
                    live = st.empty()
                    bar = st.progress(0.0, text="Starting… (the first run also compiles the network)")
                frames, snapshots = [], []
                start = time.time()
                for frame in nst.paint(model, content, style_img, steps=detail.steps, beta=beta, every=10):
                    frames.append((frame.step, frame.J, frame.J_content, frame.J_style))
                    if frame.step % 30 == 0 or frame.step == detail.steps:
                        snapshots.append((frame.step, frame.image))
                    live.image(frame.image, width="stretch",
                               caption=f"Painting… step {frame.step} of {detail.steps}")
                    if frame.step:
                        per_step = (time.time() - start) / frame.step
                        left_s = per_step * (detail.steps - frame.step)
                        bar.progress(frame.step / detail.steps,
                                     text=f"Step {frame.step} / {detail.steps} · about {left_s:.0f} s left")

                st.session_state["result"] = dict(
                    key=settings_key, photo=content, style=style_img, image=frame.image, frames=frames,
                    snapshots=snapshots, seconds=time.time() - start, strength=strength, detail=detail.label)
                output.empty()

            result = st.session_state.get("result")
            with output.container():
                if result is None:
                    st.markdown("""
                    <div class="empty"><div class="canvas"></div>
                      <p><b>Your painted preview will appear here.</b></p>
                      <p>Pick a photo (1) and an artist's style (2) on the left,<br>then press
                      <b>Paint my preview</b> (3).</p>
                    </div>""", unsafe_allow_html=True)
                else:
                    if result["key"] != settings_key:
                        st.markdown('<div class="stale">You changed the photo, style or settings since this '
                                    'preview was painted. Press <b>Paint my preview</b> to update it.</div>',
                                    unsafe_allow_html=True)
                    html, _ = before_after_html(result["photo"], result["image"])
                    st.iframe(html, height="content")

                    J_start, J_end = result["frames"][0][3], result["frames"][-1][3]
                    c1, c2, c3 = st.columns(3)
                    c1.markdown(stat(f"{100 * (1 - J_end / J_start):.0f}%", "style gap closed"),
                                unsafe_allow_html=True)
                    c2.markdown(stat(result["strength"], "style strength"), unsafe_allow_html=True)
                    c3.markdown(stat(f"{result['seconds']:.0f} s", f"to paint ({result['detail'].lower()})"),
                                unsafe_allow_html=True)

                    st.download_button("Download preview (PNG)", png_bytes(result["image"]),
                                       file_name="before-the-brush-preview.png", mime="image/png",
                                       width="stretch")
                    with st.expander("Watch it paint, step by step"):
                        shots = result["snapshots"]
                        cols = st.columns(min(4, len(shots)))
                        for i, (step, image) in enumerate(shots):
                            cols[i % len(cols)].image(image, caption=f"step {step}", width="stretch")
                    st.caption("A preview, not the painting: it borrows the artist's palette and texture, "
                               "not their composition, judgement or hand.")

# ---------------------------------------------------------------- how it works

with tab_how:
    st.subheader("How a preview gets painted")
    a, b, c = st.columns(3, gap="medium")
    with a.container(border=True):
        st.markdown("**Content: what is in the photo**")
        st.markdown("A VGG19 network trained on ImageNet looks at both images. Deep in the network "
                    "(`block5_conv4`), activations describe *what and where* things are, not their exact colours. "
                    "The **content cost** is the squared difference of those activations.")
    with b.container(border=True):
        st.markdown("**Style: which textures go together**")
        st.markdown("At five shallower layers, a **Gram matrix** records how strongly every pair of filters "
                    "fires together anywhere in the image. Position is thrown away, so it captures brushwork "
                    "and palette but not layout. The **style cost** compares Gram matrices.")
    with c.container(border=True):
        st.markdown("**Painting: optimise the pixels**")
        st.markdown("Nothing is trained. Starting from the photo, Adam adjusts the **pixels** to lower "
                    "J = α·J<sub>content</sub> + β·J<sub>style</sub>. The style strength control sets β/α, "
                    "from 10⁻⁹ to 10⁻⁵.", unsafe_allow_html=True)

    result = st.session_state.get("result")
    if result is None:
        st.info("Paint a preview in the **Preview studio** tab and this page will show what happened during "
                "your run: how the costs fell, and how the result's style fingerprint moved towards the artwork's.")
    else:
        st.markdown("#### What happened in your last run")
        df = pd.DataFrame(result["frames"], columns=["step", "J", "J_content", "J_style"])
        g1, g2 = st.columns(2, gap="large")

        def cost_chart(column, title, color, note):
            data = df[df[column] > 0]  # log scale: the content cost is exactly 0 at step 0
            hover = alt.selection_point(fields=["step"], nearest=True, on="pointerover", empty=False)
            base = alt.Chart(data).encode(
                x=alt.X("step:Q", title="Optimisation step"),
                y=alt.Y(f"{column}:Q", title=None, scale=alt.Scale(type="log"),
                        axis=alt.Axis(format="~s", gridColor="#EEE", tickCount=4)),
            )
            line = base.mark_line(color=color, strokeWidth=2)
            points = base.mark_circle(color=color, size=80, stroke="white", strokeWidth=2).encode(
                opacity=alt.condition(hover, alt.value(1), alt.value(0)),
                tooltip=[alt.Tooltip("step:Q", title="Step"), alt.Tooltip(f"{column}:Q", title=title, format=".3~s")],
            ).add_params(hover)
            rule = alt.Chart(data).mark_rule(color="#999", strokeDash=[3, 3]).encode(
                x="step:Q",
                opacity=alt.condition(hover, alt.value(0.8), alt.value(0)))
            chart = (line + rule + points).properties(
                height=240, title=alt.Title(title, subtitle=note, anchor="start"))
            st.altair_chart(chart.configure_view(strokeWidth=0), width="stretch")

        with g1:
            cost_chart("J_style", "Style cost", RED, "How far the image's textures are from the artwork's (log scale)")
        with g2:
            cost_chart("J_content", "Content cost", GREEN, "How far the image has drifted from the photo's layout")
        peak = df.loc[df["J_content"].idxmax()]
        last = df.iloc[-1]
        st.caption(f"The content cost is zero at step 0 (the image *is* the photo). The first big style updates "
                   f"push it up to {peak.J_content:.3g} by step {int(peak.step)}; the optimiser then wins back "
                   f"the layout ({last.J_content:.3g} at the end) while the style cost keeps falling. "
                   f"Hover a line for exact values.")

        st.markdown("#### Style fingerprints")
        st.markdown("Each square is a Gram matrix from the first style layer (`block1_conv1`, first 32 of 64 "
                    "filters): a fingerprint of colours and fine texture with all position information removed. "
                    "The preview's fingerprint should look like the artwork's, even though its layout is the photo's.")
        model = load_model()
        names = [("Photo", result["photo"]), ("Artist's style", result["style"]), ("Preview", result["image"])]
        grams = {name: np.log10(1 + nst.style_fingerprint(model, img)[:32, :32]) for name, img in names}
        vmax = max(float(g.max()) for g in grams.values())
        cols = st.columns(3)
        for col, (name, _) in zip(cols, names):
            g = grams[name]
            i, j = np.meshgrid(range(32), range(32), indexing="ij")
            cells = pd.DataFrame({"filter_a": i.ravel(), "filter_b": j.ravel(), "value": g.ravel()})
            heat = alt.Chart(cells).mark_rect().encode(
                x=alt.X("filter_b:O", axis=None), y=alt.Y("filter_a:O", axis=None),
                color=alt.Color("value:Q", scale=alt.Scale(domain=[0, vmax], range=["#F4F7EF", GREEN, "#22381A"]),
                                legend=None),
                tooltip=[alt.Tooltip("filter_a:O", title="Filter"), alt.Tooltip("filter_b:O", title="with filter"),
                         alt.Tooltip("value:Q", title="log₁₀(1 + co-activation)", format=".2f")],
            ).properties(height=260, title=name)
            with col:
                st.altair_chart(heat.configure_view(strokeWidth=0), width="stretch")
        d_photo = float(np.abs(grams["Photo"] - grams["Artist's style"]).mean())
        d_prev = float(np.abs(grams["Preview"] - grams["Artist's style"]).mean())
        st.caption(f"Darker = the two filters fire together more strongly. Shared colour scale. Mean difference from "
                   f"the artwork's fingerprint: photo {d_photo:.2f}, preview {d_prev:.2f} "
                   f"({100 * (1 - d_prev / d_photo):.0f}% closer).")

    with st.expander("What is different from the course assignment, and why"):
        st.markdown("""
| | Assignment | This app | Why |
|---|---|---|---|
| Image shape | squashed to 400×400 | any shape, aspect ratio kept | Portraits and pets should not be stretched |
| Input to VGG19 | raw pixels in [0, 1] | ImageNet preprocessing (mean-centred BGR) | Matches how VGG19 was trained; cleaner textures |
| Starting image | photo + uniform noise ±0.25 | the photo itself | In a few hundred CPU steps the noise never fully clears and leaves grain |
| Steps / learning rate | 2,500 / 0.01 | 120–300 / 0.02 | A preview has to finish in minutes on a CPU |
| α, β | 10, 40 | α = 10, β/α from 10⁻⁹ to 10⁻⁵ | With preprocessing the style cost is ~10⁶× the content cost, so the balance point moves |

The cost functions themselves (content cost, Gram matrix, layer style cost, weighted style cost, total cost)
and the layer choices are exactly those of the assignment.
""")

# ---------------------------------------------------------------- about

with tab_about:
    st.subheader("The problem")
    st.markdown("""
Commissioned portraits of pets, homes and people are a big part of how independent artists earn a living.
The awkward moment is the start: the client pays a deposit without knowing how *their* photo will look in
*this* artist's style, and the artist often makes unpaid mock-up sketches to win the job.

**Before the Brush** gives both sides a quick, free preview from things they already have: the client's photo and
one finished piece from the artist's portfolio.

- **Clients** can try the same photo against several artists' samples before choosing one.
- **Artists** can send a rough preview with a quote, or use it to agree on how stylised the result should be.

#### Honest limits
- It is a *texture and palette* transfer. It cannot plan a composition, simplify a busy background or flatter a face
  the way a painter does, so treat it as a mood board, not a promise.
- Previews are small (256–400 px) so they finish on a CPU. `paint.py` and the Colab notebook render larger images
  on a GPU.
- Results depend on the sample: a piece with strong, repeated texture transfers better than a smooth one.
- Only use artwork you have the right to use: your own, the artist's with permission, or public domain.
""")
    st.subheader("Credits")
    st.markdown("""
- **Method:** L. A. Gatys, A. S. Ecker, M. Bethge (2015), *A Neural Algorithm of Artistic Style*.
- **Network:** VGG19 (K. Simonyan, A. Zisserman, 2014) with ImageNet weights from Keras Applications.
- **Learning:** the concepts and the structure of the cost functions come from the *Convolutional Neural Networks*
  course of the Deep Learning Specialization by DeepLearning.AI on Coursera. All rights to the course materials
  belong to their owners; this project uses none of the course's images or files and is not affiliated with or
  endorsed by Coursera or DeepLearning.AI.
- **Sample images:** public-domain paintings via Wikimedia Commons and CC0 / public-domain photos from scikit-image's
  sample data. Full list in `samples/CREDITS.md`.
""")
