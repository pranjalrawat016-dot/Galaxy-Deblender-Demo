"""app.py  -  Streamlit demo.   Run:  streamlit run app.py"""
import glob
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from data import make_galaxy, make_blend, load_uploaded_image
from model import load_checkpoint, predict_batch
from evaluate import evaluate_one, show_result

st.set_page_config(page_title="Galaxy Deblender", layout="wide")
st.title("Galaxy Deblender")
st.write("A U-Net separates two overlapping galaxies and we check how accurate their brightness is.")


@st.cache_resource
def get_model(path):
    return load_checkpoint(path)


ckpts = sorted(glob.glob("checkpoints/*.pt"))
if not ckpts:
    st.error("No checkpoint found. Run `python train.py` first.")
    st.stop()

st.sidebar.header("Controls")
ckpt = st.sidebar.selectbox("Model", ckpts)
model, cfg = get_model(ckpt)
size = cfg["size"]
separation = st.sidebar.slider("Separation (pixels) - small = more overlap", 0, int(0.4 * size), int(0.1 * size))
ratio = st.sidebar.slider("Brightness ratio B / A", 0.1, 10.0, 1.0, step=0.1)
noise = st.sidebar.slider("Noise (fraction of peak)", 0.0, 0.10, 0.02, step=0.005)
seed = st.sidebar.number_input("Galaxy seed (new pair of galaxies)", 0, 9999, 1)

mode = st.sidebar.radio("Input", ["Simulated blend", "Upload an image"])

if mode == "Upload an image":
    st.subheader("Deblend your own image")
    st.warning("The model was trained on simulated galaxies. For photos or processed pictures the result is only "
               "an illustration: there is no true answer to compare with, so no flux *error* can be computed.")
    f = st.file_uploader("Image (.jpg, .jpeg, .png or 2D .npy)", type=["jpg", "jpeg", "png", "npy"])
    invert = st.checkbox("Invert (use if the galaxies are DARK on a light background)")
    if f is None:
        st.info("Upload an image to continue. Best input: a grayscale picture of two overlapping blobs on a dark background.")
        st.stop()
    try:
        img = load_uploaded_image(f, size, invert)
    except Exception as e:
        st.error(f"Could not read the image: {e}")
        st.stop()
    if img.max() <= 0:
        st.error("The image is empty after background removal. Try the invert checkbox.")
        st.stop()
    scale = float(img.max())
    blend = img / scale
    p1, p2 = predict_batch(model, blend[None])[0]

    c1, c2, c3 = st.columns(3)
    c1.metric("Estimated flux A (relative units)", f"{p1.sum() * scale:.1f}")
    c2.metric("Estimated flux B (relative units)", f"{p2.sum() * scale:.1f}")
    c3.metric("(A + B) / blend total", f"{(p1.sum() + p2.sum()) / blend.sum() * 100:.0f}%")

    cons = blend - p1 - p2
    lim = max(np.abs(cons).max(), 1e-6)
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.6))
    ax[0].imshow(blend, cmap="gray", origin="lower"); ax[0].set_title(f"Input ({size}x{size})")
    ax[1].imshow(p1, cmap="gray", vmin=0, vmax=1, origin="lower"); ax[1].set_title("Predicted galaxy 1")
    ax[2].imshow(p2, cmap="gray", vmin=0, vmax=1, origin="lower"); ax[2].set_title("Predicted galaxy 2")
    ax[3].imshow(cons, cmap="RdBu", vmin=-lim, vmax=lim, origin="lower"); ax[3].set_title("Input - (1+2)  (should look like noise)")
    for a in ax:
        a.axis("off")
    st.pyplot(fig); plt.close(fig)
    st.caption("If the last panel shows a galaxy shape instead of noise, the model is adding or losing light. "
               "Image values are not real flux unless the image is a calibrated single-band astronomy image.")
    st.stop()

rng = np.random.default_rng(int(seed))
ga, gb = make_galaxy(rng, size), make_galaxy(rng, size)
ex = make_blend(ga, gb, rng, separation=separation, flux_ratio=ratio, noise_frac=noise, flux_a=1000.0, angle=0.0)

pred = predict_batch(model, ex["blend"][None])[0]
m, p1, p2 = evaluate_one(ex["blend"], ex["a"], ex["b"], pred[0], pred[1], ex["scale"])

c1, c2, c3, c4 = st.columns(4)
c1.metric("Galaxy A flux error", f"{m['flux_err_a'] * 100:+.1f}%")
c2.metric("Galaxy B flux error", f"{m['flux_err_b'] * 100:+.1f}%")
c3.metric("Overlap", f"{ex['overlap'] * 100:.0f}%")
c4.metric("SSIM (shape match)", f"{m['ssim']:.3f}")

fig = show_result(ex["blend"], ex["a"], ex["b"], p1, p2)
st.pyplot(fig); plt.close(fig)

if st.checkbox("Show numbers"):
    st.write({k: (round(float(v), 4) if not isinstance(v, bool) else v) for k, v in m.items()})
st.caption("Flux error = (predicted - true) / true.  Residual = true - predicted: blue/red = model got it wrong there.")
