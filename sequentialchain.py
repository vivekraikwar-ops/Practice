from langchain.chains import LLMChain,SimpleSequentialChain
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os

load_dotenv()

def summarizetotweet():
    api_key = os.getenv("GROQ_API_KEY")

    llm = ChatGroq(
        model='llama-3.3-70b-versatile',
        temperature = 0.4,
        api_key = api_key        
    )


    #summarization chain 

    summary_prompt = PromptTemplate(
        input_varibles=['text'],
        template = "Summarize the following text in 2-3 sentences ,capturing the main points :\n\n{text}"
    )

    summary_chain = LLMChain(llm=llm,prompt=summary_prompt)

    #tweet chain

    tweet_prompt =PromptTemplate(
        input_varibles=['text'],
        template = """Based on the summary ,write an engaging tweet that:
        - is under 280 characters
        -Includes  relevant hashtags
        -Has an engaging tone 
        -captures the key message 

        Summary: {text}
        Tweet:"""
    )

    tweet_chain = LLMChain(llm=llm,prompt=tweet_prompt)


    summarize_tweet_chain = SimpleSequentialChain(
        chains=[summary_chain,tweet_chain],
        verbose=True
    )

    print("==Summarize to Tweet Gen==")
    user_text = input ("Enter text to summarize and tweet: ")

    print("\nProcessing through chains")
    result = summarize_tweet_chain.invoke({"input":user_text})

    print(result["output"])


if __name__ == "__main__":
    summarizetotweet()