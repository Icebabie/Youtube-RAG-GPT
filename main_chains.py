from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from youtube_transcript_api import YouTubeTranscriptApi
# from youtube_transcript_api.proxies import GenericProxyConfig
from youtube_transcript_api._errors import TranscriptsDisabled
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
load_dotenv()

video_id = "CnXdddeZ4tQ"
try:
    # If you don’t care which language, this returns the “best” one
    youtubeapi = YouTubeTranscriptApi()
    transcript_list = youtubeapi.fetch(video_id, languages=["en"])

    # Flatten it to plain text
    transcript = " ".join(chunk.text for chunk in transcript_list)

except TranscriptsDisabled:
    print("No captions available for this video.")


splitter = RecursiveCharacterTextSplitter(chunk_size=1900, chunk_overlap=50)
chunks = splitter.create_documents([transcript])

# print(f"Number of chunks: {len(chunks)}")

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")
vector_store = FAISS.from_documents(chunks, embeddings)

retriever = vector_store.as_retriever(search_kwargs={"k": 3})
# result = retriever.invoke("What are the different elements in Langgraph")
# print(result)
print("embeddings created and retriever initialized.")
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash", temperature=0.2)

prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="You are a helpful assistant. Use ONLY the following context to answer the question, if context is not sufficient, just say you don't know answer.\n\nContext: {context}\n\nQuestion: {question}\n\nAnswer:"
)

question = "What is langgraph?"
# retrieved_docs = retriever.invoke(question)
def format_docs(retrieved_docs):
    context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
    return context_text

# print(f"Number of retrieved docs: {len(retrieved_docs)}")

# context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
# print("context text created.")

# final_prompt = prompt.invoke({"context": context_text, "question": question})
# answer = llm.invoke(final_prompt)
# print("llm invoked")
# print(answer.content)

parallel_chain = RunnableParallel({
    'context' : retriever | RunnableLambda(format_docs),
    'question' : RunnablePassthrough()
}
)

parser = StrOutputParser()

main_chain = parallel_chain | prompt | llm | parser
result = main_chain.invoke("can you summarize the video in 3 points?")
print(result)