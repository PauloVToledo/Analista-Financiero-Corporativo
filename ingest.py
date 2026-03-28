import os
from dotenv import load_dotenv
from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex,
    StorageContext,
    Settings,
)
from llama_index.embeddings.gemini import GeminiEmbedding
from llama_index.core.node_parser import SemanticSplitterNodeParser
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

# 1. Cargar variables de entorno (tu GOOGLE_API_KEY o GEMINI_API_KEY)
load_dotenv()


def main():
    print("📥 Iniciando proceso de ingesta de documentos...")

    # 2. Configurar el modelo de Embeddings (¡El mismo que pusimos en api.py!)
    embed_model = GeminiEmbedding(model_name="models/gemini-embedding-001")
    Settings.embed_model = embed_model

    # 3. Leer los documentos PDF
    dir_docs = "./datos"
    if not os.path.exists(dir_docs):
        os.makedirs(dir_docs)
        print(
            f"⚠️ Se creó la carpeta '{dir_docs}'. Por favor, coloca tus PDFs ahí y vuelve a ejecutar."
        )
        return

    print(f"📄 Leyendo PDFs desde {dir_docs}...")
    documents = SimpleDirectoryReader(dir_docs).load_data()

    if not documents:
        print(
            "❌ No se encontraron documentos. Agrega al menos un PDF a la carpeta './documentos'."
        )
        return

    # 4. FASE 1: Configurar Semantic Chunking (Fragmentación basada en significado)
    print("✂️ Configurando Semantic Chunking...")
    splitter = SemanticSplitterNodeParser(
        buffer_size=1, breakpoint_percentile_threshold=95, embed_model=embed_model
    )
    Settings.transformations = [splitter]

    # 5. FASE 2: Configurar Qdrant con Búsqueda Híbrida
    print("💾 Conectando a Qdrant y configurando Búsqueda Híbrida...")
    # Creamos/conectamos a la base de datos local
    client = QdrantClient(path="./qdrant_db")

    # Configuramos la colección (habilitar hybrid hace que use FastEmbed para vectores Sparse)
    vector_store = QdrantVectorStore(
        client=client, collection_name="reportes_hibridos", enable_hybrid=True
    )
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # 6. FASE 3: Crear el índice (Esto procesa el texto, llama a la API de Gemini y guarda en Qdrant)
    print(
        "🧠 Generando embeddings y guardando en la base de datos (Esto puede tardar unos minutos)..."
    )
    index = VectorStoreIndex.from_documents(
        documents, storage_context=storage_context, show_progress=True
    )

    print(
        "✅ ¡Ingesta completada con éxito! La base de datos está lista en ./qdrant_db"
    )


if __name__ == "__main__":
    main()
