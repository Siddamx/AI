
import os
import pandas as pd
import pdfplumber

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_milvus import Milvus

load_dotenv()

app = FastAPI(title="Healthcare RAG")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost",
        "http://127.0.0.1",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
docs = []

os.makedirs("Documents", exist_ok=True)

for file in os.listdir("Documents"):

    path = os.path.join("Documents", file)

    if file.lower().endswith(".pdf"):

        with pdfplumber.open(path) as pdf:

            for page_no, page in enumerate(pdf.pages, start=1):

                text = page.extract_text()

                if text:
                    docs.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": file,
                                "page": page_no,
                                "sheet": "",
                                "row": 0,
                                "type": "pdf_text"
                            }
                        )
                    )

                tables = page.extract_tables()

                for table in tables:

                    if not table:
                        continue

                    headers = [
                        str(col).strip() if col else f"Column_{i+1}"
                        for i, col in enumerate(table[0])
                    ]

                    for row_no, row in enumerate(table[1:], start=1):

                        row_text = "\n".join(
                            f"{headers[i]}: {value}"
                            for i, value in enumerate(row)
                            if i < len(headers)
                            and value is not None
                            and str(value).strip()
                        )

                        if row_text:
                            docs.append(
                                Document(
                                    page_content=row_text,
                                    metadata={
                                        "source": file,
                                        "page": page_no,
                                        "sheet": "",
                                        "row": row_no,
                                        "type": "pdf_table"
                                    }
                                )
                            )

    elif file.lower().endswith((".xlsx", ".xls")):

        excel = pd.read_excel(path, sheet_name=None)

        for sheet, df in excel.items():

            for index, row in df.iterrows():

                row_text = "\n".join(
                    f"{col}: {value}"
                    for col, value in row.items()
                    if pd.notna(value)
                )

                if row_text:
                    docs.append(
                        Document(
                            page_content=row_text,
                            metadata={
                                "source": file,
                                "page": 0,
                                "sheet": str(sheet),
                                "row": int(index) + 2,
                                "type": "excel"
                            }
                        )
                    )

if not docs:
    raise ValueError("No documents found in Documents folder")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500,
    chunk_overlap=500
)

splits = splitter.split_documents(docs)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = Milvus.from_documents(
    documents=splits,
    embedding=embeddings,
    collection_name="Domain_Healthcare",
    connection_args={
        "uri": os.getenv("MILVUS_URI"),
        "token": os.getenv("MILVUS_TOKEN")
    },
    drop_old=True
)

retriever = vector_store.as_retriever(
    search_kwargs={"k": 4}
)

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

prompt = ChatPromptTemplate.from_template(
"""
You are a healthcare assistant.

Answer only using the given context.

If the answer is unavailable, say:
Information not available 
and check the excel data and give disease medicine details if available
Context:
{context}

Question:
{question}

Answer:
"""
)

class Question(BaseModel):
    question: str = Field(min_length=1)


def rag_answer(question):

    retrieved_docs = retriever.invoke(question)

    if not retrieved_docs:
        return "Information not available in the documents."

    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    chain = prompt | llm

    response = chain.invoke({
        "context": context,
        "question": question
    })

    return response.content


@app.get("/")
def home():
    return {
        "message": "Healthcare RAG API Running"
    }


@app.post("/ask")
def ask_question(request: Question):

    try:
        if not request.question.strip():
            raise HTTPException(
                status_code=400,
                detail="Question cannot be empty"
            )

        answer = rag_answer(request.question)

        return {
            "answer": answer
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
