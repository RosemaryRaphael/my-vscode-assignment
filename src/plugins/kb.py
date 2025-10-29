import os
from semantic_kernel.functions import kernel_function
import pymupdf as fitz 
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.docstore.document import Document
from langchain_community.embeddings import HuggingFaceEmbeddings


def extract_text_from_pdf(pdf_path: str) -> str:
    text = ""
    try:
        with fitz.open(pdf_path) as doc:
            for page in doc:
                text += page.get_text()
    except Exception as e:
        raise RuntimeError(f"Failed to read PDF file: {e}")
    
    if not text.strip():
        raise ValueError("Extracted text is empty. Check the PDF content.")
    return text


def text_to_chunk(text: str) -> list:
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_text(text)

    if not chunks:
        raise ValueError("Text splitting returned no chunks.")
    return chunks


def create_vectorstore(chunks):
    """Creates and returns a FAISS vectorstore from text chunks."""
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    documents = [Document(page_content=chunk) for chunk in chunks]
    vectorstore = FAISS.from_documents(documents, embeddings)
    return vectorstore


def format_search_result(search_results) -> str:
    """Formats search results"""
    formatted_results = []
    try:
        for i, doc in enumerate(search_results):
            content = doc.page_content if hasattr(doc, 'page_content') else str(doc)
            formatted_results.append(f"Result {i+1}:\nContent: {content}\n")
    except Exception as e:
        formatted_results.append(f"Error formatting search results: {e}")
    
    return "\n".join(formatted_results)


class KBPlugin:
    """Knowledge base Plugin."""
    
    def __init__(self, pdf_path: str):
        """
        Initialize the plugin with a PDF file path.
        The vectorstore is created once during initialization.
        
        Args:
            pdf_path: Path to the PDF file to load into the knowledge base
        """
        print(f"Initializing KB Plugin with PDF: {pdf_path}")
        
        try:
            pdf_text = extract_text_from_pdf(pdf_path)
            print(f"Extracted {len(pdf_text)} characters from PDF")
            
            chunks = text_to_chunk(pdf_text)
            print(f"Created {len(chunks)} chunks")
            
            self.vectorstore = create_vectorstore(chunks)
            print("Vectorstore created successfully")
            
        except Exception as e:
            print(f"Error initializing KB Plugin: {e}")
            self.vectorstore = None

    @kernel_function(
        name="kb_retrieval",
        description="Searches the knowledge base for policies, procedures, benefits and company information. Use this when users ask about company policies, benefits or procedures."
    )
    def kb_retrieval(self, query: str) -> str:
        """
        Searches the vectorstore for information related to the query.
        
        Args:
            query: The search query from the user
            
        Returns:
            Formatted search results as a string
        """
        if self.vectorstore is None:
            return "Knowledge base is not available. The PDF could not be loaded."
        
        try:
            print(f"Searching KB for: {query}")
            
            retriever = self.vectorstore.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 4}
            )
            
            results = retriever.get_relevant_documents(query)
            print(f"Found {len(results)} relevant results")
            
            return format_search_result(results)
            
        except Exception as e:
            print(f"Error searching KB: {e}")
            return f"Unable to search for results: {str(e)}"