import os
import shutil
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI

# will be set via env - fallback to 2-preview if 001 quota exceeded (1000/day)
EMBED_MODEL = "gemini-embedding-2-preview"
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 100
EMBED_FALLBACK = "gemini-embedding-001"

PROMPTS = {
    "ask": """Use the following context from a GitHub repository to answer the user's question.
If the answer is not present, say "I don't know based on the repository."
Always cite sources like [filename] when relevant.

Context:
{context}

Question:
{question}

Answer (with citations):""",
    "explain": """You are a code explainer. Use the repository context to explain the code or file the user asks about.
Explain in simple beginner-friendly terms, step-by-step, with comments if code is involved.
If context is insufficient, say what's missing.

Context:
{context}

Request:
{question}

Explanation:""",
    "docs": """You are a documentation generator. Given repository context, generate clean documentation / docstring / README section for what the user asks.
Include purpose, parameters, usage example if applicable. Use markdown formatting.

Context:
{context}

Request:
{question}

Documentation:"""
}

def get_embeddings(model=None):
    # Use Gemini if quota available, else fallback
    model = model or EMBED_MODEL
    try:
        return GoogleGenerativeAIEmbeddings(model=model)
    except Exception as e:
        # try fallback
        if model != EMBED_FALLBACK:
            try:
                return GoogleGenerativeAIEmbeddings(model=EMBED_FALLBACK)
            except:
                pass
        # local fallback if available
        try:
            from langchain_community.embeddings import HuggingFaceEmbeddings
            return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        except:
            return GoogleGenerativeAIEmbeddings(model=EMBED_FALLBACK)

def build_vectorstore(documents, persist_dir):
    """Chunk + embed documents into Chroma at persist_dir. Returns vectorstore."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(documents)
    # clean old
    if os.path.exists(persist_dir):
        shutil.rmtree(persist_dir)
    os.makedirs(persist_dir, exist_ok=True)
    embeddings = get_embeddings()
    vector_db = Chroma(persist_directory=persist_dir, embedding_function=embeddings)
    # batch add to respect quota (free tier 100 req/min)
    batch_size = 80
    import time, re
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i+batch_size]
        # retry with backoff on 429
        for attempt in range(3):
            try:
                vector_db.add_documents(batch)
                break
            except Exception as e:
                msg = str(e)
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    # parse retry delay
                    m = re.search(r"retry in (\d+\.?\d*)s", msg)
                    delay = int(float(m.group(1)) + 2) if m else 60
                    print(f"Quota hit, sleeping {delay}s (attempt {attempt+1})")
                    time.sleep(delay)
                    if attempt == 2:
                        raise
                else:
                    raise
        if i + batch_size < len(chunks):
            time.sleep(5)  # small gap
    return vector_db, len(documents), len(chunks)

def load_vectorstore(persist_dir):
    embeddings = get_embeddings()
    return Chroma(persist_directory=persist_dir, embedding_function=embeddings)

def get_chain(vectorstore, mode="ask", model_id=None):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    template = PROMPTS.get(mode, PROMPTS["ask"])
    prompt = PromptTemplate.from_template(template)
    # fix model id: must be valid openrouter id (tested free models)
    def get_llm(mid):
        return ChatOpenAI(
            model=mid,
            api_key=os.getenv("OPENROUTER_API_KEY", "").strip().strip('"').strip("'"),
            base_url="https://openrouter.ai/api/v1",
            temperature=0.2,
        )
    # primary + fallback
    llm = get_llm(model_id or "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free")
    def format_docs(docs):
        out = []
        for d in docs:
            src = d.metadata.get("source", "unknown")
            out.append(f"Source: {src}\nContent:\n{d.page_content}")
        return "\n\n---\n\n".join(out)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
    )
    return rag_chain, retriever
