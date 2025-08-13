from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os

load_dotenv()

def main():

    api_key = os.getenv("GROQ_API_KEY")
    user_input = input("Enter A Paragraph to summarize: ")

    #from template

    prompts = PromptTemplate.from_template(
        "Summarize this paragraph in one sentence:\n\n{paragraph}"
    )

    formatted_prompt = prompts.format(paragraph=user_input)

    llm = ChatGroq(
        model='llama-3.3-70b-versatile',
        temperature =0.0,
        api_key = api_key
    )

    response = llm.invoke(formatted_prompt)

    print("\n===Summary===")
    print(response.content)

if __name__ == "__main__":
    main()