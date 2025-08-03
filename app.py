import os
import streamlit as st
from langchain_community.embeddings import OpenAIEmbeddings as lc_embeddings
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain.chains import RetrievalQA
from langchain_community.llms import OpenAI
from pytube import YouTube
from youtube_transcript_api import (
    YouTubeTranscriptApi)
from dotenv import load_dotenv
load_dotenv()

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

def get_youtube_transcript(video_url):
    try:
        video_id = YouTube(video_url).video_id
        transcript = YouTubeTranscriptApi.get_transcript(video_id)
        text = " ".join([entry['text'] for entry in transcript])
        return text
    except Exception as e:
        st.error("Transcript not found for this video.")
        return None
    

def save_transcript_to_file(text, filename="transcript.txt"):
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(text)

st.title("YouTube Video Transcript QA")
st.write("Enter a YouTube video URL to get the transcript and ask questions about it.")
video_url = st.text_input("Enter YouTube Video URL")
if st.button("Process Video"):
    if video_url:
        transcript_text = get_youtube_transcript(video_url)
    if transcript_text:
        save_transcript_to_file(transcript_text)
        __loader__ = TextLoader("transcript.txt", encoding="utf-8")   
        documents = __loader__.load()
        ## RAG Architecture

        ##chunk seperation
        splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)                  
        docs = splitter.split_documents(documents)

        ##Embedding using openai
        embeddings = lc_embeddings.OpenAIEmbeddings()
        vectorstore = FAISS.from_documents(docs, embeddings, "faiss_index")

        ##Retriever
        retieval = vectorstore.as_retriever()

        ##open AI llm used for chatbot
        qa_chain = RetrievalQA.from_chain_type(
            llm=OpenAI,
            chain_type="stuff",
            retriever=retieval,
            return_source_documents=True
        )
        st.session_state.qa_chain = qa_chain
        st.success("Transcript processed and ready for questions.")

    else:
            st.error("Please enter a valid YouTube video URL.")
        
if 'qa_chain' in st.session_state:
    question = st.text_input("Ask a question about the transcript:")
    if st.button("Get Answer"):
        if question:
            with st.spinner("Getting answer..."):
                result = st.session_state.qa_chain({"query": question})
                st.write("Answer:", result['result'])
                if 'source_documents' in result:
                    st.write("Source Documents:")
                    for doc in result['source_documents']:
                        st.write(doc.page_content)
        else:
            st.error("Please enter a question.")