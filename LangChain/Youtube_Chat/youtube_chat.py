from langchain_community.vectorstores import FAISS
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chat_models.base import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
import os
from dotenv import load_dotenv
from urllib.parse import urlparse, parse_qs
from rich import print

load_dotenv()

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY") or ""
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY") or ""

def parse_video_url(url: str) -> str:
    parsed_url = urlparse(url)
    query_params = parse_qs(parsed_url.query)
    video_id = query_params.get("v", "")[0]
    return video_id

def format_docs(docs):
    return "\n\n".join([doc.page_content for doc in docs])


llm = init_chat_model(
    "gemini-2.5-flash",
    model_provider="google_genai",
)

url = input("Enter YouTube video URL: ")

video_id = parse_video_url(url)

ytt_api = YouTubeTranscriptApi()
transcript_list = ytt_api.fetch(video_id=video_id, languages=["en"])

transcript = " ".join([snippet.text for snippet in transcript_list.snippets])

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.create_documents([transcript])

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = FAISS.from_documents(chunks, embeddings)

retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 5})

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an helpful assistant for answering questions about the YouTube video transcript."),
    ("human", """
    Answer only from the provided transcript context.
    If the context is insufficient to answer the question, say you don't know.
    
    Context: {context}
    Question: {question}
    """)
]
)

chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)

print("This is an interactive youtube chat assistant. Ask any questions about the video")
while True:
    question = input('You: ').strip()
    if question.lower() in ['exit', 'quit', 'q']:
        print("Goodbye!!!")
        break
    if not question:
        continue
    answer = chain.invoke(question)
    print("AI assistant: ", answer)

