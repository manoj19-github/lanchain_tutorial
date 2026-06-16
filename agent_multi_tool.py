
import os
from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.messages import HumanMessage
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel,Field
from langchain.tools import tool 
from typing import TypedDict
from langchain.agents import create_agent
from langchain_tavily import TavilySearch
from langchain.tools import tool 
from langchain.agents import create_agent
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
load_dotenv()


os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN")
os.environ["TAVILY_API_KEY"] = os.getenv("TAVILY_API_KEY")


llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    huggingfacehub_api_token=os.getenv("HF_TOKEN"),
)

chat_model = ChatHuggingFace(llm=llm)

@tool 
def get_weather(location:str)->str:
    """ Get the current weather at a location  """
    return f"It's a rainy in {location}"


tavily_tool = TavilySearch(api_key=os.getenv("TAVILY_API_KEY"),max_results=5,topic="general")


@tool("calculator",description="Useful for when you need to answer questions about math")
def calculate(expression:str)->str:
    """ Calculate the result of an expression """
    return f"The result of {expression} is {eval(expression)}"


class Actor(BaseModel):
    name:str = Field(default=None,description="The name of the actor")
    role:str = Field(default=None,description="The role of the actor")
class MovieDetails(BaseModel):
    name:str = Field( default=None,description="The name of the movie")
    year:int = Field( default=None,description="The year the movie was released")
    genre:str = Field( default=None,description="The genre of the movie")
    actors:list[Actor] = Field( default=None,description="The actors in the movie")
    director:str = Field( default=None,description="The director of the movie")


# user_input=input("Enter your question: ")

# agent = create_agent(
#     tools=[get_weather,tavily_tool,calculate],

#     model=chat_model,
# )

# response = agent.invoke(
#     {
#         "messages": [
#             {
#                 "role": "user",
#                 "content": user_input
#             }
#         ]
#     }
# )

# model_with_structure = chat_model.with_structured_output(MovieDetails)
# response = model_with_structure.invoke("Provide me with the details of the movie 'Dilwale Dulhania Le Jayenge'")
# print(response)

# parser = PydanticOutputParser(
#     pydantic_object=MovieDetails
# )

# prompt = PromptTemplate(
#     template="""
# Provide details about the movie.

# {format_instructions}

# Movie: {movie}
# """,
#     input_variables=["movie"],
#     partial_variables={
#         "format_instructions": parser.get_format_instructions()
#     },
# )

# chain = prompt | chat_model

# response = chain.invoke(
#     {"movie": "Dilwale Dulhania Le Jayenge"}
# )

# print(response.content)

class ContactInfo(BaseModel):
    name:str = Field(default=None,description="The name of the contact")
    email:str = Field(default=None,description="The email of the contact")
    phone:str = Field(default=None,description="The phone number of the contact")
    address:str = Field(default=None,description="The address of the contact")
    pincode:str = Field(default=None,description="The pincode of the contact")
    nationality:str = Field(default=None,description="The nationality of the contact")
    techStack:list[str] = Field(default=None,description="The tech stack of the contact")
    role:str = Field(default=None,description="The role of the contact")
    

agent = create_agent(
    model=chat_model,
    response_format=ContactInfo,
)


my_info="""

Hello, I'm Manoj Santra, a software developer with a strong interest in building scalable web and mobile applications. Over the past few years, I have worked extensively with technologies such as React, React Native, Node.js, Express.js, and MongoDB, developing solutions across various domains.

While most professional discussions happen digitally, colleagues usually reach me through the mailbox I created years ago under the name "santramanoj1997" on Gmail. For urgent matters, friends often prefer calling me directly on my long-standing mobile number ending in 9148. I currently reside in the Singur region of Hooghly district, and any official correspondence sent to my locality should reference the postal area identified by the code 735345.

I enjoy solving complex technical problems, learning new technologies, and building products that create meaningful impact for users.


"""

result = agent.invoke({
    "messages":[
        {"role":"user","content":my_info},
    ]
})

print(result["structured_response"].model_dump_json(indent=4))
