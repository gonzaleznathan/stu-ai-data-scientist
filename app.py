"""Streamlit entry point: streamlit run app.py --server.address localhost"""

import os

import streamlit as st

from src import config
from src.ui import about, ask, evaluation, examples

# Safe by default: real models are available only when the server is reachable just from this computer.
if "STU_PUBLIC_DEMO" not in os.environ:
    private = st.get_option("server.address") in ("localhost", "127.0.0.1", "::1")
    os.environ["STU_PUBLIC_DEMO"] = "0" if private else "1"

st.set_page_config(page_title=f"{config.NAME}: {config.TAGLINE}", page_icon="🎓", layout="centered")
st.title(f"🎓 {config.NAME}")
st.markdown(f"**{config.TAGLINE}**")

PAGES = {"Ask Stu": ask.page, "Real AI answers": examples.page, "Evaluation": evaluation.page, "How it works": about.page}
with st.sidebar:
    st.markdown(f"### 🎓 {config.NAME}")
    st.caption(config.TAGLINE)
    choice = st.radio("Screen", list(PAGES), key="page", label_visibility="collapsed")
    st.caption("Public demo: no AI model" if config.public_demo() else "Runs on this computer")
PAGES[choice]()
