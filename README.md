# 📊 FinDocs Oracle - Advanced Corporate RAG Pipeline

FinDocs Oracle es un sistema de Retrieval-Augmented Generation (RAG) de grado corporativo, diseñado para analizar y extraer información precisa de documentos densos como reportes financieros (Form 10-K).

A diferencia de los sistemas RAG básicos, este proyecto implementa una arquitectura avanzada que elimina alucinaciones y mejora drásticamente la precisión en la recuperación de acrónimos, cifras exactas y jerga técnica.

## ✨ Características Principales (Arquitectura Avanzada)

- **Importante:** Crea una carpeta /documentos, coloca tus PDFs financieros allí y ejecuta: python ingest.py
  Esto creará la base de datos local en Qdrant.

- **ETL con Semantic Chunking:** Evita cortar oraciones por la mitad. Utiliza embeddings para agrupar fragmentos de texto basándose en la similitud de su significado.
- **Búsqueda Híbrida (Hybrid Search):** Combina la recuperación semántica (Dense Vectors vía Gemini) con la búsqueda exacta por palabras clave (Sparse Vectors vía FastEmbed/BM25) en una sola base de datos vectorial (Qdrant).
- **Re-ranking (Cross-Encoder):** Implementa un modelo local (`BAAI/bge-reranker-base`) para re-evaluar y filtrar los resultados de la búsqueda híbrida, entregando solo el "contexto de oro" al LLM.
- **Context-Grounding Estricto:** Prompt engineering diseñado para evitar alucinaciones. Si el dato no está en el documento, el sistema se niega a responder.
- **Full-Stack API & UI:** Desacoplado en un backend robusto (`FastAPI`) y una interfaz de usuario interactiva (`Streamlit`).

---

## 🛠️ Stack Tecnológico

- **Lenguaje:** Python 3.10+
- **Orquestación RAG:** LlamaIndex
- **LLM (Generación):** Gemini 1.5 Flash (Google)
- **Embeddings (Semántico):** Gemini `embedding-001`
- **Embeddings (Sparse/Palabras Clave):** FastEmbed (Local)
- **Base de Datos Vectorial:** Qdrant (Local Persistent Mode)
- **Re-ranker:** Sentence-Transformers (`BAAI/bge-reranker-base`)
- **Backend Web:** FastAPI + Uvicorn
- **Frontend:** Streamlit

---

## 🚀 Instalación y Configuración local

### 1. Clonar el repositorio y crear entorno virtual

```bash
git clone [https://github.com/tu-usuario/findocs-oracle.git](https://github.com/tu-usuario/findocs-oracle.git)
cd findocs-oracle
python -m venv venv
source venv/bin/activate  # En Windows usa: venv\Scripts\activate
```
