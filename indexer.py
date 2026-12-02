import shutil
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
load_dotenv() # lit GOOGLE_API_KEY dans le fichier .env
PDF_PATH = "data/catalogue_produits.pdf"
CHROMA_DIR = "chroma_db"
COLLECTION = "catalogue"

def main():
    # 1) Charger le PDF (un Document par page)
    pages = PyPDFLoader(PDF_PATH).load()
    print(f"Pages chargées : {len(pages)}")
    # 2) Découper le texte en petits morceaux (chunks) 
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50) 
    chunks = splitter.split_documents(pages) 
    print(f"Chunks créés : {len(chunks)}") 
    # 3) Repartir d'une base vide à chaque indexation 
    if Path(CHROMA_DIR).exists(): 
        shutil.rmtree(CHROMA_DIR) 
    # 4) Calculer les embeddings avec Gemini et les stocker dans Chroma 
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001") 
    Chroma.from_documents( 
        documents=chunks, 
        embedding=embeddings, 
        collection_name=COLLECTION, 
        persist_directory=CHROMA_DIR, 
    ) 
    print(f"Indexation terminée : base enregistrée dans '{CHROMA_DIR}/'") 
if __name__ == "__main__": 
    main()