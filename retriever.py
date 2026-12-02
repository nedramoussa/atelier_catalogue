from dotenv import load_dotenv 
from langchain_chroma import Chroma 
from langchain_google_genai import GoogleGenerativeAIEmbeddings,ChatGoogleGenerativeAI 
from langchain_core.prompts import ChatPromptTemplate 
from langchain_core.output_parsers import StrOutputParser 
load_dotenv() 
CHROMA_DIR = "chroma_db" 
COLLECTION = "catalogue" 
# 1) Ouvrir la base Chroma créée par indexer.py 
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001") 
vectorstore = Chroma( 
    collection_name=COLLECTION, 
    embedding_function=embeddings, 
    persist_directory=CHROMA_DIR, 
) 
# 2) Le retriever renvoie les 4 chunks les plus proches de la question 
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
# 3) Le modèle de langage Gemini 
llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash", temperature=0) 
  
# 4) Le prompt : on donne le contexte trouvé + la question 
prompt = ChatPromptTemplate.from_template( 
    """Tu es un assistant commercial. Réponds en français, uniquement 
à partir du contexte ci-dessous (extraits du catalogue). 
Si l'information n'y est pas, dis : "Je ne trouve pas cette information 
dans le catalogue." Cite la référence et le prix des produits mentionnés. 
  
Contexte : 
{context} 
  
Question : {question} 
""" 
) 
  
chain = prompt | llm | StrOutputParser() 
  
  
def rechercher(question: str): 
    """Retourne la liste des chunks pertinents.""" 
    return retriever.invoke(question) 
  
  
def repondre(question: str): 
    """Retourne (réponse du modèle, chunks utilisés).""" 
    docs = rechercher(question) 
    context = "\n\n".join(doc.page_content for doc in docs) 
    reponse = chain.invoke({"context": context, "question": question}) 
    return reponse, docs 
  
  
if __name__ == "__main__": 
    question = "Quels produits proposez-vous pour faire du sport ?" 
    reponse, docs = repondre(question) 
    print("Question :", question) 
    print("\nRéponse :\n", reponse) 
    print("\nSources utilisées :") 
    for doc in docs: 
        print(" - page", doc.metadata.get("page", 0) + 1, ":", 
doc.page_content[:60], "...") 