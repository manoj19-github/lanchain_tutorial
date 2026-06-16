
import os
from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.messages import HumanMessage
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel,Field
from langchain.tools import tool 
from typing import TypedDict
from langchain.agents import create_agent
load_dotenv()




llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    huggingfacehub_api_toke=os.getenv("HF_TOKEN"),
)

chat_model = ChatHuggingFace(llm=llm)

# response = chat_model.invoke(
#     [HumanMessage(content="Tell me a joke about programmers")]
# )

# print(response.content)
# user_input  = input("Enter your question: ")

# prompt = PromptTemplate.from_template(
#    "Tell me a joke about {user_input}"
# )

# ready_prompt = prompt.invoke({"topic": user_input})

# response = chat_model.invoke({"topic": ready_prompt})

# # response = llm(prompt.format(input=user_input))

# print(response.content)



@tool 
def get_weather(location:str)->str:
    """ Get the current weather at a location  """
    return f"It's a rainy in {location}"

model_with_tools = chat_model.bind_tools([get_weather])

user_input  = input("Enter your location to get the current weather: ")
message=[{"role": "user", "content": f"Tell me the weather in {user_input}"}]
response = model_with_tools.invoke(user_input)
message.append(response) 


# for tool_call in response.tool_calls:
#     tool_result = get_weather.invoke(tool_call)
#     message.append(tool_result)

# final_response = model_with_tools.invoke(message)

# print(final_response.text)





# for chunk in chat_model.stream(user_input):
#     print(chunk.text, end="", flush=True)

# print(result.content)


user_input = input("Enter your question: ")

# prompt = PromptTemplate.from_template(
#     "Tell me a joke about {input}"
# )

# formatted_prompt = prompt.format(
#     input=user_input
# )

# response = chat_model.invoke(formatted_prompt)

# print(response.content)



# class LLMSchema(TypedDict):
#     user_input: str = Field(description="The setup for the joke")
#     topic: str  = Field(description="The topic of the joke")
#     response: str = Field(description="The response of the joke")
    



# from langchain_core.output_parsers import PydanticOutputParser

# parser = PydanticOutputParser(pydantic_object=LLMSchema)

# prompt = PromptTemplate(
#     template="""
# {format_instructions}

# Question: {question}
# """,
#     input_variables=["question"],
#     partial_variables={
#         "format_instructions": parser.get_format_instructions()
#     }
# )

# chain = prompt | chat_model | parser

# result = chain.invoke({
#     "question": "What is the capital of France?"
# })


agent = create_agent(
    tools=[get_weather],
    llm=chat_model,
    model="Qwen/Qwen2.5-7B-Instruct"
)

response = agent.invoke({"message":[{
    "role": "user",
    "content": f"Tell me the weather {user_input}"
}]})

print(response["messages"[-1].content])s


    
    

