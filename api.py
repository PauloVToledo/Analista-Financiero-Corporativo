import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from contextlib import asynccontextmanager

# Librerías de nuestro pipeline RAG
from llama_index.core import VectorStoreIndex, QueryBundle, Settings
from llama_index.embeddings.gemini import GeminiEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.llms.gemini import Gemini
from dotenv import load_dotenv

load_dotenv()


# 1. Definimos los modelos de datos (Pydantic)
# Esto asegura que el Frontend nos envíe el formato correcto
class PeticionUsuario(BaseModel):
    pregunta: str


class RespuestaAPI(BaseModel):
    respuesta_llm: str
    fuentes_utilizadas: int


# Variables globales para no recargar los modelos en cada pregunta
index = None
reranker = None
llm = None


# 2. Ciclo de vida de la API (Lo que pasa al encender el servidor)
@asynccontextmanager
async def lifespan(app: FastAPI):
    global index, reranker, llm
    print("🚀 Iniciando servidor y cargando modelos en memoria...")

    try:
        # A. Configuramos Gemini Embeddings
        Settings.embed_model = GeminiEmbedding(model_name="models/gemini-embedding-001")

        # B. Conectamos a Qdrant (Asumiendo que ./qdrant_db ya existe de la Fase 3)
        print("🔗 Conectando a Qdrant...")
        cliente_qdrant = QdrantClient(path="./qdrant_db")
        vector_store = QdrantVectorStore(
            client=cliente_qdrant,
            collection_name="reportes_hibridos",
            enable_hybrid=True,
        )
        index = VectorStoreIndex.from_vector_store(vector_store=vector_store)

        # C. Cargamos el Re-ranker
        print("🧠 Cargando Re-ranker...")
        reranker = SentenceTransformerRerank(model="BAAI/bge-reranker-base", top_n=2)

        # D. Cargamos Gemini LLM
        print("🤖 Cargando gemini-3.1-flash-lite-preview...")
        llm = Gemini(model="models/gemini-3.1-flash-lite-preview")

        print("✅ ¡API lista para recibir peticiones!")
        yield  # Aquí la API se queda escuchando peticiones

    except Exception as e:
        print(f"❌ Error al iniciar: {e}")
        raise e
    finally:
        print("🛑 Apagando servidor...")


# 3. Inicializamos FastAPI
app = FastAPI(
    title="FinDocs Oracle API",
    description="API RAG Avanzada para análisis corporativo",
    lifespan=lifespan,
)


# 4. El Endpoint Principal (Donde ocurre la magia de las Fases 3, 4 y 5)
@app.post("/consultar", response_model=RespuestaAPI)
async def consultar_documentos(peticion: PeticionUsuario):
    try:
        # FASE 3: Recuperación Híbrida
        retriever = index.as_retriever(
            similarity_top_k=3,
            sparse_top_k=3,
            vector_store_kwargs={"query_mode": "hybrid"},
        )
        nodos_iniciales = retriever.retrieve(peticion.pregunta)

        # FASE 4: Re-ranking
        query_bundle = QueryBundle(peticion.pregunta)
        nodos_filtrados = reranker.postprocess_nodes(
            nodos_iniciales, query_bundle=query_bundle
        )

        # FASE 5: Generación
        contextos = [nodo.text.strip() for nodo in nodos_filtrados]
        contexto_final = "\n\n---\n\n".join(contextos)

        prompt_corporativo = f"""
        Eres un analista financiero experto. Responde a la pregunta utilizando ÚNICAMENTE este contexto:
        {contexto_final}
        
        PREGUNTA: {peticion.pregunta}
        Si la respuesta no está en el contexto, di "No tengo suficiente información."
        """

        respuesta = llm.complete(prompt_corporativo)

        # Devolvemos un JSON estructurado al Frontend
        return RespuestaAPI(
            respuesta_llm=respuesta.text, fuentes_utilizadas=len(nodos_filtrados)
        )

    except Exception as e:
        # Si algo falla, le enviamos un error 500 claro al frontend
        raise HTTPException(status_code=500, detail=str(e))


# uvicorn api:app --reload
# streamlit run app.py
