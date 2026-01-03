from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
import os
from dotenv import load_dotenv


load_dotenv()


class Chat:

    def __init__(self):
       self.llm = ChatGoogleGenerativeAI(
            model="gemini-3-flash-preview",
            temperature=1.0,
            api_key=os.getenv("GOOGLE_API_KEY"),
            streaming=False)
       
       self.messages = ChatPromptTemplate.from_template(
           """
        You are a helpful assistant.
        Answer the question using ONLY the context below.

        Context:
        {context}

        Question:
        {question}
        """)
       
    def get_response(self, prompt_str: str) -> str:
        response = ""
        try:
            response = self.llm.invoke(prompt_str).text
            
            if isinstance(response, dict):
                response = response.get("text", str(response))
            elif not isinstance(response, str):
                response = str(response)
        except Exception as e:
            response = f"Error: in LLM response: {e}"
        
        return response


chat = Chat()

        


