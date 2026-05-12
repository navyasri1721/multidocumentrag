import streamlit as st
from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    UnstructuredPowerPointLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from rank_bm25 import BM25Okapi

import tempfile
import os

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------

st.set_page_config(
    page_title="LangGraph BM25 RAG Assistant",
    layout="wide"
)

st.title("LangGraph-Based BM25 RAG Assistant")

# ---------------------------------------------------
# SESSION STATE
# ---------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "bm25" not in st.session_state:
    st.session_state.bm25 = None

if "chunks" not in st.session_state:
    st.session_state.chunks = []

# ---------------------------------------------------
# CLEAR DOCUMENTS BUTTON
# ---------------------------------------------------

if st.sidebar.button("Clear Documents"):

    st.session_state.bm25 = None
    st.session_state.chunks = []
    st.session_state.messages = []

    st.rerun()

# ---------------------------------------------------
# CACHE LLM
# ---------------------------------------------------

@st.cache_resource
def load_llm():

    return ChatGroq(
        groq_api_key=st.secrets["GROQ_API_KEY"],
        model_name="llama-3.3-70b-versatile"
    )

llm = load_llm()

# ---------------------------------------------------
# FILE UPLOADER
# ---------------------------------------------------

uploaded_files = st.sidebar.file_uploader(
    "Upload Files",
    type=["pdf", "txt", "docx", "pptx"],
    accept_multiple_files=True
)

# ---------------------------------------------------
# DOCUMENT LOADER
# ---------------------------------------------------

def load_document(file_path, extension):

    if extension == ".pdf":
        loader = PyPDFLoader(file_path)
        return loader.load()

    elif extension == ".txt":
        loader = TextLoader(file_path)
        return loader.load()

    elif extension == ".docx":
        loader = Docx2txtLoader(file_path)
        return loader.load()

    elif extension == ".pptx":
        loader = UnstructuredPowerPointLoader(file_path)
        return loader.load()

    return []

# ---------------------------------------------------
# CACHE BM25 INDEX
# ---------------------------------------------------

@st.cache_resource
def create_bm25_index(chunk_texts):

    tokenized_chunks = [
        text.split()
        for text in chunk_texts
    ]

    return BM25Okapi(tokenized_chunks)

# ---------------------------------------------------
# PROCESS DOCUMENTS ONLY ONCE
# ---------------------------------------------------

if uploaded_files and st.session_state.bm25 is None:

    all_docs = []

    with st.spinner("Processing Documents..."):

        for uploaded_file in uploaded_files:

            extension = os.path.splitext(
                uploaded_file.name
            )[1]

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=extension
            ) as temp_file:

                temp_file.write(
                    uploaded_file.read()
                )

                temp_path = temp_file.name

            docs = load_document(
                temp_path,
                extension
            )

            for doc in docs:
                doc.metadata["source"] = uploaded_file.name

            all_docs.extend(docs)

        # TEXT SPLITTING

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        split_docs = splitter.split_documents(all_docs)

        # BM25 INDEX

        chunk_texts = [
            doc.page_content
            for doc in split_docs
        ]

        bm25 = create_bm25_index(
            chunk_texts
        )

        st.session_state.bm25 = bm25
        st.session_state.chunks = split_docs

    st.success("Documents Processed Successfully!")

# ---------------------------------------------------
# DISPLAY CHAT HISTORY
# ---------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ---------------------------------------------------
# LANGGRAPH STATE
# ---------------------------------------------------

class GraphState(TypedDict):

    question: str
    retrieved_docs: list
    context: str
    answer: str

# ---------------------------------------------------
# RETRIEVER NODE
# ---------------------------------------------------

def retrieve_node(state):

    question = state["question"]

    bm25 = st.session_state.bm25
    chunks = st.session_state.chunks

    retrieved_docs = bm25.get_top_n(
        question.split(),
        chunks,
        n=5
    )

    return {
        "retrieved_docs": retrieved_docs
    }

# ---------------------------------------------------
# CONTEXT BUILDER NODE
# ---------------------------------------------------

def context_node(state):

    docs = state["retrieved_docs"]

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    return {
        "context": context
    }

# ---------------------------------------------------
# GENERATOR NODE
# ---------------------------------------------------

def generation_node(state):

    question = state["question"]
    context = state["context"]

    prompt_template = """
You are an AI Learning Assistant.

Answer ONLY from the provided context.

Rules:
- Explain clearly
- Mention important points
- Mention source references
- If answer is unavailable say:
'I could not find this information in uploaded documents.'

Context:
{context}

Question:
{question}

Answer:
"""

    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=[
            "context",
            "question"
        ]
    )

    final_prompt = prompt.format(
        context=context,
        question=question
    )

    response = llm.invoke(
        final_prompt
    )

    return {
        "answer": response.content
    }

# ---------------------------------------------------
# BUILD LANGGRAPH WORKFLOW
# ---------------------------------------------------

workflow = StateGraph(GraphState)

workflow.add_node(
    "Retriever",
    retrieve_node
)

workflow.add_node(
    "ContextBuilder",
    context_node
)

workflow.add_node(
    "Generator",
    generation_node
)

workflow.set_entry_point(
    "Retriever"
)

workflow.add_edge(
    "Retriever",
    "ContextBuilder"
)

workflow.add_edge(
    "ContextBuilder",
    "Generator"
)

workflow.add_edge(
    "Generator",
    END
)

app_graph = workflow.compile()

# ---------------------------------------------------
# USER INPUT
# ---------------------------------------------------

user_question = st.chat_input(
    "Ask questions from uploaded files..."
)

# ---------------------------------------------------
# EXECUTE GRAPH
# ---------------------------------------------------

if user_question:

    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })

    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):

        if st.session_state.bm25 is None:

            st.warning(
                "Please upload files first."
            )

        else:

            with st.spinner(
                "Running LangGraph Workflow..."
            ):

                result = app_graph.invoke({
                    "question": user_question
                })

                answer = result["answer"]

                st.markdown(answer)

                # SOURCES

                st.markdown("---")
                st.markdown("### Sources")

                shown = set()

                for doc in result["retrieved_docs"]:

                    source = doc.metadata.get(
                        "source",
                        "Unknown File"
                    )

                    page = doc.metadata.get(
                        "page",
                        "Unknown Page"
                    )

                    source_text = (
                        f"📄 {source} — "
                        f"Page {page + 1}"
                    )

                    if source_text not in shown:

                        st.markdown(
                            f"- {source_text}"
                        )

                        shown.add(source_text)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })