from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os

load_dotenv()

def basic_chat():
    api_key = os.getenv("GROQ_API_KEY")


    #CHATPROMPTTEMPLATE

    chat_prompt = ChatPromptTemplate.from_messages([
        ("system","You are helpful writing assistant who provides creative feedback."),
        ("user","Please review this text and give me 3 suggestions to improve it :{text}")
    ])

    llm = ChatGroq(
        model= "llama-3.3-70b-versatile",
        temperature=0.7,
        api_key=api_key
    )

    chain = chat_prompt|llm

    user_text = input("Enter text you want feedback on: ")

    response = chain.invoke({"text":user_text})

    print("\n==Writing Feedback ==")
    print(response.content)

if __name__ == "__main__":
    basic_chat()