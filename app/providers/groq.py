from openai import OpenAI

from app.providers.prompts import GROUNDING_SYSTEM_PROMPT

GROQ_BASE_URL = "https://api.groq.com/openai/v1"


class GroqAnswerProvider:
    def __init__(self, api_key: str, model: str, timeout: float = 60.0) -> None:
        self.model_name = model
        self._client = OpenAI(api_key=api_key, base_url=GROQ_BASE_URL, timeout=timeout)

    def generate(self, prompt: str) -> str:
        response = self._client.chat.completions.create(
            model=self.model_name,
            temperature=0.1,
            max_tokens=800,
            messages=[
                {"role": "system", "content": GROUNDING_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        return (response.choices[0].message.content or "").strip()
