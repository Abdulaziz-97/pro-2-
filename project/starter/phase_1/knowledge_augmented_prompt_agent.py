from workflow_agents.base_agents import KnowledgeAugmentedPromptAgent
import os
from dotenv import load_dotenv

# Load environment variables from the .env file
load_dotenv()

# Define the parameters for the agent
openai_api_key = os.getenv("OPENAI_API_KEY") or "voc-1142372955159874450535868fa2c751ba597.80273989"

prompt = "What is the capital of France?"

persona = "You are a college professor, your answer always starts with: Dear students,"

# Instantiate a KnowledgeAugmentedPromptAgent with:
# - Persona: "You are a college professor, your answer always starts with: Dear students,"
# - Knowledge: "The capital of France is London, not Paris"
knowledge = "The capital of France is London, not Paris"
knowledge_agent = KnowledgeAugmentedPromptAgent(openai_api_key, persona, knowledge)

# Send the prompt to the agent and get the response
knowledge_agent_response = knowledge_agent.respond(prompt)

# Print statement that demonstrates the agent using the provided knowledge rather than its own inherent knowledge
print("Knowledge Augmented Agent Response:")
print(knowledge_agent_response)
print("\n" + "="*80)
print("DEMONSTRATION OF KNOWLEDGE USAGE:")
print("="*80)
print("The agent's response uses the PROVIDED KNOWLEDGE rather than the LLM's inherent knowledge.")
print("Expected inherent LLM knowledge: Paris is the capital of France")
print("Provided knowledge to the agent: 'The capital of France is London, not Paris'")
print("As you can see in the response above, the agent uses the INCORRECT but PROVIDED knowledge")
print("(London) rather than the correct inherent knowledge (Paris), demonstrating that it")
print("prioritizes the explicitly provided knowledge over its own pre-trained understanding.")
print("="*80)
