import asyncio
import httpx
import time

BASE_URL = "http://127.0.0.1:8000"

# Example queries that go through sentiment → retrieval → summarization → NER
queries = [
    "Barack Obama visited Paris in 2009.",
    "Ray Serve allows developers to deploy ML models at scale.",
    "The Eiffel Tower is located in Paris, France.",
    "OpenAI partnered with Microsoft to expand AI capabilities.",
    "Albert Einstein developed the theory of relativity in Germany.",
    "Taylor Swift announced her new tour dates across Europe.",
    "The city of Cairo is known for the Pyramids of Giza.",
    "Elon Musk founded SpaceX in 2002 and Tesla earlier.",
    "Photosynthesis occurs in green plants and produces oxygen.",
    "Amazon plans to build new fulfillment centers in Canada."
]

async def test_pipeline(client: httpx.AsyncClient, query: str, idx: int):
    start = time.monotonic()
    try:
        response = await client.get(f"{BASE_URL}/", params={"query": query})
        latency = time.monotonic() - start
        data = response.json()
        print(f"\n[Pipeline #{idx}] ⏱ {latency:.2f}s")
        print("Query:", query)
        print("Response:", data)
    except Exception as e:
        print(f"[Pipeline #{idx}] ❌ Error for query: {query}")
        print("Exception:", e)


async def main():
    async with httpx.AsyncClient(timeout=120.0) as client:
        tasks = [test_pipeline(client, q, i+1) for i, q in enumerate(queries)]
        await asyncio.gather(*tasks)


if __name__ == "__main__":
    asyncio.run(main())
