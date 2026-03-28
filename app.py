import streamlit as st
import requests

# 1. Configuración de la página
st.set_page_config(page_title="FinDocs Oracle", page_icon="📊", layout="centered")

st.title("📊 FinDocs Oracle")
st.caption("Tu Analista Financiero con RAG Avanzado (Híbrido + Re-ranking)")

# 2. Inicializar el historial de chat en la "memoria" de Streamlit
if "mensajes" not in st.session_state:
    st.session_state.mensajes = [
        {
            "role": "assistant",
            "content": "¡Hola! He analizado los reportes financieros. ¿Qué dato específico necesitas encontrar?",
        }
    ]

# 3. Mostrar el historial de mensajes en pantalla
for mensaje in st.session_state.mensajes:
    with st.chat_message(mensaje["role"]):
        st.markdown(mensaje["content"])

# 4. Capturar la entrada del usuario
pregunta_usuario = st.chat_input(
    "Escribe tu pregunta aquí (ej. ¿Cuál fue el Free cash flow en Q4?)..."
)

if pregunta_usuario:
    # A. Mostrar la pregunta del usuario en el chat y guardarla
    with st.chat_message("user"):
        st.markdown(pregunta_usuario)
    st.session_state.mensajes.append({"role": "user", "content": pregunta_usuario})

    # B. Preparar la respuesta del asistente
    with st.chat_message("assistant"):
        # Un pequeño spinner visual mientras esperamos a la API
        with st.spinner("Buscando en la base de datos vectorial y re-ordenando..."):
            try:
                # C. HACER LA LLAMADA A TU API (FastAPI)
                url_api = "http://127.0.0.1:8000/consultar"
                payload = {"pregunta": pregunta_usuario}

                respuesta = requests.post(url_api, json=payload)

                # Si la API responde correctamente (código 200)
                if respuesta.status_code == 200:
                    datos = respuesta.json()
                    texto_llm = datos["respuesta_llm"]
                    fuentes = datos["fuentes_utilizadas"]

                    # Formateamos la respuesta añadiendo un pequeño aviso de las fuentes
                    respuesta_final = f"{texto_llm}\n\n---\n*🔍 Basado en los {fuentes} mejores fragmentos recuperados.*"

                    st.markdown(respuesta_final)

                    # Guardamos la respuesta en el historial
                    st.session_state.mensajes.append(
                        {"role": "assistant", "content": respuesta_final}
                    )

                else:
                    st.error(
                        f"Error de la API: {respuesta.status_code} - {respuesta.text}"
                    )

            except requests.exceptions.ConnectionError:
                st.error(
                    "🚨 ¡No me pude conectar a la API! ¿Te aseguraste de tener uvicorn corriendo en otra terminal?"
                )
