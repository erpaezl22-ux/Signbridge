"""Panel en vivo de SignBridge.  Ejecutar:  streamlit run dashboard.py"""
import requests
import streamlit as st

st.set_page_config(page_title="SignBridge", layout="centered")
url = st.sidebar.text_input("Servidor", "http://127.0.0.1:5000")
st.title("SignBridge Edge")


def post(path):
    try:
        requests.post(url + path, timeout=2)
    except requests.RequestException:
        st.sidebar.error("Sin conexion con el servidor")


c1, c2, c3 = st.sidebar.columns(3)
if c1.button("Borrar"):
    post("/backspace")
if c2.button("Cerrar"):
    post("/commit")
if c3.button("Reiniciar"):
    post("/reset")


@st.fragment(run_every=1)
def live():
    try:
        s = requests.get(url + "/state", timeout=2).json()
    except requests.RequestException:
        st.warning("Esperando al servidor (python server.py)...")
        return
    st.caption("Palabra en construccion")
    st.markdown(f"## {s['current'] or '·'}")
    if s["suggestions"]:
        st.caption("Sugerencias: " + "  |  ".join(s["suggestions"]))
    st.divider()
    st.caption("Palabras recientes")
    if s["words"]:
        st.table([{"Palabra": w["word"], "En diccionario": "si" if w["known"] else "no"} for w in s["words"]])
    else:
        st.write("Aun no hay palabras.")
    st.caption(f"Letras reconocidas: {s['total_letters']}")
    if s["recent_letters"]:
        st.write("Ultimas: " + " ".join(f"{x['letter']}({x['conf']})" for x in s["recent_letters"]))


live()
