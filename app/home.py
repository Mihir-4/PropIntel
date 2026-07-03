import streamlit as st

st.set_page_config(page_title="Debug")

st.write("Started")

from app.theme import inject_css

st.write("Theme imported")