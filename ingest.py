import os
import time
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext, Settings
from llama_index.core.node_parser import MarkdownNodeParser
from llama_index.embeddings.cohere import CohereEmbedding
from llama_index.vector_stores.pinecone import PineconeVectorStore

# 1. טעינת משתני סביבה מקובץ .env
load_dotenv()

COHERE_API_KEY = os.getenv("COHERE_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
INDEX_NAME = "agentic-docs-vec"  # שם חדש לאינדקס וקטורי סטנדרטי

embed_model = CohereEmbedding(
    api_key=COHERE_API_KEY,
    model_name="embed-multilingual-v3.0",
    input_type="search_document",
)
Settings.embed_model = embed_model

BASE_PROJECT_PATH = r"C:\Users\micha\לימודים שנה ב\Malka Brook\Angular_Learning_center"

def load_dir_if_has_md(dir_path, tool_name):
    if not os.path.exists(dir_path):
        return []
    try:
        return SimpleDirectoryReader(
            input_dir=dir_path,
            recursive=True,
            required_exts=[".md"],
            exclude_hidden=False,
            file_metadata=lambda path: {
                "tool": tool_name,
                "file_name": os.path.basename(path),
                "source_path": path,
            },
        ).load_data()
    except ValueError:
        return []

def load_all_markdown_docs():
    claude_dir_docs = load_dir_if_has_md(os.path.join(BASE_PROJECT_PATH, ".claude"), "Claude Code")

    claude_root_path = os.path.join(BASE_PROJECT_PATH, "CLAUDE.md")
    claude_root_doc = []
    if os.path.exists(claude_root_path):
        claude_root_doc = SimpleDirectoryReader(
            input_files=[claude_root_path],
            file_metadata=lambda path: {
                "tool": "Claude Code",
                "file_name": os.path.basename(path),
                "source_path": path,
            },
        ).load_data()

    copilot_docs = load_dir_if_has_md(os.path.join(BASE_PROJECT_PATH, ".github"), "GitHub Copilot")

    all_docs = claude_dir_docs + claude_root_doc + copilot_docs
    print(f"נטענו בהצלחה {len(all_docs)} מסמכי Markdown.")
    for doc in all_docs:
        print(f"  - [{doc.metadata['tool']}] {doc.metadata['file_name']}")
    return all_docs

def run_ingestion():
    documents = load_all_markdown_docs()
    if not documents:
        print("לא נמצאו קבצי Markdown לטעינה. בדקי את הנתיבים.")
        return

    parser = MarkdownNodeParser()
    nodes = parser.get_nodes_from_documents(documents)
    print(f"המסמכים נחתכו ל-{len(nodes)} מקטעים (Chunks/Nodes).")

    pc = Pinecone(api_key=PINECONE_API_KEY)

    # יצירת Vector Index סטנדרטי אוטומטית (בלי Document Schema)
    if not pc.has_index(INDEX_NAME):
        print(f"יוצר אינדקס וקטורי חדש בשם '{INDEX_NAME}' ב-Pinecone...")
        pc.create_index(
            name=INDEX_NAME,
            dimension=1024,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        while not pc.describe_index(INDEX_NAME).status["ready"]:
            time.sleep(1)

    pinecone_index = pc.Index(INDEX_NAME)
    vector_store = PineconeVectorStore(pinecone_index=pinecone_index)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    print("מייצר Embeddings ושומר ב-Pinecone...")
    VectorStoreIndex(
        nodes=nodes,
        storage_context=storage_context,
        show_progress=True,
    )
    print("האינדוקס הסתיים בהצלחה! הנתונים שמורים כעת ב-Pinecone.")

if __name__ == "__main__":
    run_ingestion()