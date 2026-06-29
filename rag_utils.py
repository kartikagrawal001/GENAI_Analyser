from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


def split_text_into_chunks(text: str, chunk_size: int = 700, overlap: int = 120) -> list[str]:
    clean_text = " ".join(text.split()).strip()
    if not clean_text:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_text(clean_text)


_embedding_model = None


def get_embedding_model() -> HuggingFaceEmbeddings:
    global _embedding_model

    if _embedding_model is None:
        _embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    return _embedding_model


def create_vector_store(chunks: list[str]):
    if not chunks:
        return None

    return FAISS.from_texts(chunks, embedding=get_embedding_model())


def retrieve_relevant_chunks(query: str, vector_store, top_k: int = 4) -> list[str]:
    if vector_store is None:
        return []

    docs = vector_store.similarity_search(query, k=top_k)
    return [doc.page_content for doc in docs]
