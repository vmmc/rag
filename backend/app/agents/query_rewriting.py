from backend.app.prompts.rewrite import build_rewrite_prompt

class QueryRewritingAgent:
    def __init__(self, client, model):
        self.client = client
        self.model = model

    def rewrite(self, query: str) -> str:
        prompt = build_reasoning_prompt(query)

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt
        )

        return response.text.strip()