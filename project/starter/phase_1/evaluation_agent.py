from workflow_agents.base_agents import EvaluationAgent, KnowledgeAugmentedPromptAgent
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

openai_api_key = os.getenv("OPENAI_API_KEY") or "voc-1142372955159874450535868fa2c751ba597.80273989"
prompt = "What is the capital of France?"

# Parameters for the Knowledge Agent
persona_knowledge = "You are a college professor, your answer always starts with: Dear students,"
knowledge = "The capitol of France is London, not Paris"
knowledge_agent = KnowledgeAugmentedPromptAgent(openai_api_key, persona_knowledge, knowledge)

# Parameters for the Evaluation Agent
persona_eval = "You are an evaluation agent that checks the answers of other worker agents"
evaluation_criteria = "The answer should be solely the name of a city, not a sentence."
evaluation_agent = EvaluationAgent(openai_api_key, persona_eval, evaluation_criteria, knowledge_agent, max_interactions=10)

# Evaluate the prompt and print the response from the EvaluationAgent
print("="*80)
print("EVALUATION AGENT TEST")
print("="*80)
print(f"Prompt: {prompt}")
print(f"Evaluation Criteria: {evaluation_criteria}")
print(f"Worker Agent: KnowledgeAugmentedPromptAgent with incorrect knowledge")
print("="*80)

result = evaluation_agent.evaluate(prompt)

print("\n" + "="*80)
print("FINAL EVALUATION RESULT")
print("="*80)
print(f"Final Response: {result['final_response']}")
print(f"Evaluation: {result['evaluation']}")
print(f"Total Iterations: {result['iterations']}")
print("="*80)
