import numpy as np
import streamlit as st
import torch

st.title("NumPy Lifetime Test")

if "arrays" not in st.session_state:
    st.session_state.arrays = []

if "rng" not in st.session_state:
    st.session_state.rng = np.random.default_rng()

if st.button("Process"):
    st.write("Button clicked")
    pixels = st.session_state.rng.random((1, 28, 28), dtype=np.float32)
    tensor = torch.tensor(pixels)
    st.session_state.arrays.append(pixels)
    st.write("Tensor created:", tuple(tensor.shape))
    st.write("Stored arrays:", len(st.session_state.arrays))
    st.success("Processing completed")