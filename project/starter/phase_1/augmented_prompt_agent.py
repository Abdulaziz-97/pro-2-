from workflow_agents.base_agents import AugmentedPromptAgent
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Retrieve OpenAI API key from environment variables
openai_api_key = os.getenv("OPENAI_API_KEY") or "voc-1142372955159874450535868fa2c751ba597.80273989"

prompt = "What is the capital of France?"
persona = "You are a college professor; your answers always start with: 'Dear students,'"

# Instantiate an object of AugmentedPromptAgent with the required parameters
augmented_agent = AugmentedPromptAgent(openai_api_key, persona)

# Send the 'prompt' to the agent and store the response in a variable named 'augmented_agent_response'
augmented_agent_response = augmented_agent.respond(prompt)

# Print the agent's response
print("Augmented Agent Response:")
print(augmented_agent_response)

# Explanation:
# - Knowledge Source: The agent uses the general knowledge from the gpt-3.5-turbo LLM model,
#   similar to the DirectPromptAgent. It still relies on the model's pre-trained knowledge
#   to answer factual questions like "What is the capital of France?"
#
# - Persona Effect: The system prompt specifying the persona ("You are a college professor...")
#   significantly affects the STYLE and TONE of the response. The agent is instructed to
#   always start responses with "Dear students," which makes the response more formal and
#   educational in nature. The persona doesn't change the factual content (Paris is still
#   the capital of France), but it shapes HOW the information is presented to the user.
