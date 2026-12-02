"""app.py : interface web Streamlit pour discuter avec le catalogue.""" 
import streamlit as st 
from retriever import repondre 
st.set_page_config(page_title="Assistant Catalogue", page_icon="🛒") 
st.title("🛒 Assistant Catalogue") 
st.caption("Posez vos questions sur les produits du catalogue (RAG Gemini + Chroma)") 
# Historique de la conversation, conservé entre les interactions 
if "messages" not in st.session_state: 
    st.session_state.messages = [] 
# Réafficher les anciens messages 
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]): 
        st.markdown(msg["content"]) 
# Zone de saisie en bas de page 
question = st.chat_input("Ex. : Avez-vous une gourde isotherme ?") 
if question: 
    st.session_state.messages.append({"role": "user", "content": question}) 
    with st.chat_message("user"): 
        st.markdown(question) 
    with st.chat_message("assistant"): 
        with st.spinner("Recherche dans le catalogue..."): 
            reponse, docs = repondre(question) 
        st.markdown(reponse) 
        with st.expander("Voir les extraits utilisés"): 
            for i, doc in enumerate(docs, 1): 
                page = doc.metadata.get("page", 0) + 1 
                st.markdown(f"**Extrait {i}** (page {page})") 
                st.text(doc.page_content) 
    st.session_state.messages.append({"role": "assistant", "content": reponse}) 