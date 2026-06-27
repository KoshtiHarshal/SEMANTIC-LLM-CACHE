"""
Load test: mix of repeated prompts (should hit cache) and novel prompts (misses).
Run: locust -f tests/locustfile.py --host http://localhost:8000
"""

import random
from locust import HttpUser, task, between

# These will be seeded into cache before the test — all subsequent hits
WARM_PROMPTS = [
    "What is the capital of France?",
    "Who wrote Romeo and Juliet?",
    "What is the boiling point of water?",
    "What is the speed of light?",
    "Who was the first president of the United States?",
    "What is the Pythagorean theorem?",
    "What is DNA?",
    "How does a neural network work?",
    "What is the tallest mountain in the world?",
    "What is the chemical formula for water?",
]

# Paraphrases of warm prompts — will hit via semantic similarity
PARAPHRASE_PROMPTS = [
    "What's France's capital city?",
    "Who is the author of Romeo and Juliet?",
    "At what temperature does water boil?",
    "How fast does light travel?",
    "Name the first US president",
    "Explain the Pythagorean theorem",
    "Explain what DNA is",
    "What is a neural network and how does it function?",
    "Which mountain has the highest peak on Earth?",
    "What molecules make up water?",
]

# Novel prompts — will always miss
NOVEL_PROMPTS = [
    f"Tell me about topic number {i} in computer science"
    for i in range(1, 51)
]


class CacheUser(HttpUser):
    wait_time = between(0.05, 0.2)

    @task(5)
    def paraphrase_hit(self):
        prompt = random.choice(PARAPHRASE_PROMPTS)
        self.client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": prompt}]},
            name="/v1/chat/completions [paraphrase]",
        )

    @task(2)
    def warm_exact_hit(self):
        prompt = random.choice(WARM_PROMPTS)
        self.client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": prompt}]},
            name="/v1/chat/completions [warm]",
        )

    @task(3)
    def novel_miss(self):
        prompt = random.choice(NOVEL_PROMPTS)
        self.client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": prompt}]},
            name="/v1/chat/completions [novel]",
        )
