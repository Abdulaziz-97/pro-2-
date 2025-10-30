# Test script for DirectPromptAgent class

from workflow_agents.base_agents import DirectPromptAgent
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Load the OpenAI API key from the environment variables
openai_api_key = os.getenv("OPENAI_API_KEY") or "voc-1142372955159874450535868fa2c751ba597.80273989"

prompt = "What is the Capital of France?"

# Instantiate the DirectPromptAgent as direct_agent
direct_agent = DirectPromptAgent(openai_api_key)

# Use direct_agent to send the prompt defined above and store the response
direct_agent_response = direct_agent.respond(prompt)

# Print the response from the agent
print("Direct Agent Response:")
print(direct_agent_response)

# Print an explanatory message describing the knowledge source used by the agent to generate the response
print("\nKnowledge Source Explanation:")
print("The DirectPromptAgent uses the general knowledge embedded in the gpt-3.5-turbo LLM model.")
print("It does not use any external knowledge base, persona, or additional context.")
print("The response is generated solely from the model's pre-trained knowledge.")
