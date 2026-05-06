from backend.app.prompts.reasoning import build_reasoning_prompt

class ReasoningAgent:
    def __init__(self, client, model):
        self.client = client
        self.model = model

    def answer(self, query: str, context: str) -> str:
        prompt = build_reasoning_prompt(query, context)

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt
        )

        return response.text