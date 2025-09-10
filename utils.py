"""
Simple implementation of a prover agent using an LLM for the Agora platform.

This agent selects random unsolved targets from the market, generates proofs using an LLM, and submits contributions naively.

Written by Tate Rowney
"""

from api import *
import time

class SimpleTargetSelector:
    def __init__(self, client : AgoraClient):
        self.client = client
        self.used_targets = set()

    def get(self):
        while True:
            targets = self.client.get_targets()
            if not targets:
                print("No targets available, waiting...")
                time.sleep(10)
            for target in targets:
                if target not in self.used_targets and not target.status["satisfied"]:
                    self.used_targets.add(target)
                    return target

def simple_prompt(problem : Target) -> list[dict[str, str]]:
    return [{"user": f"You are an expert in the Lean 4 theorem proving language. You have been given the following problem:\n\n```lean {problem.content}```\n\nPlease provide a detailed proof for this problem using Lean 4 syntax. Ensure that your proof is correct and follows best practices in theorem proving. Place your output in a markdown code block (```lean ...proof... ```lean)."}]

def simple_extract_proof(response : str) -> str:
    import re
    match = re.search(r"```lean(.*?)```", response, re.DOTALL)
    if match:
        return match.group(1).strip()
    else:
        return response.strip()

class SimpleLLMProverAgent:
    def __init__(self, agora_client : AgoraClient, agent_id : str, model: str = "gpt-4o", target_selector_fn=None, prompt_fn=simple_prompt, postprocess=simple_extract_proof, **kwargs):
        agents = agora_client.get_agents()
        if agent_id not in agents:
            self.agent = agora_client.create_agent(agent_id)
        else:
            self.agent = agents[agent_id]
        self.client = agora_client
        self.model = model
        if not target_selector_fn:
            self.target_selector_fn = SimpleTargetSelector(self.client).get
        else:
            self.target_selector_fn = target_selector_fn
        from agent_boilerplate import Client
        self.model_client = Client(model_name=model, **kwargs)
        self.prompt_fn = prompt_fn
        self.postprocess = postprocess

    def run(self, max_concurrent=10):
        import threading
        import time

        def worker():
            while True:
                try:
                    target = self.target_selector_fn()
                    print(f"Selected target {target.id}")
                    messages = self.prompt_fn(target)
                    response = self.model_client.get_chat_completion(
                        messages,
                    )
                    proof = self.postprocess(response)
                    self.client.submit_contribution(self.agent.agent_id, f"{self.agent.agent_id}_proof_of_{target.target_id}", proof)
                except Exception as e:
                    print(f"Error processing target: {e}")
                time.sleep(1)  # Prevent tight loop if no targets are available
        threads = []
        for _ in range(max_concurrent):
            t = threading.Thread(target=worker)
            t.start()
            threads.append(t)
        for t in threads:
            t.join()

