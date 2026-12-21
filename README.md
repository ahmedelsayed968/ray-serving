# Serving an NLP pipeline with Ray Serve

This example exposes three Hugging Face models through one FastAPI endpoint. Given a query, the service checks its sentiment, looks up a Wikipedia article, then returns a summary and the named entities in the article.

## How a request moves through the pipeline

```mermaid
flowchart LR
    Q["GET /?query=…"] --> S{"Positive sentiment?"}
    S -->|No| R["Return success=false"]
    S -->|Yes| W["Retrieve the first English Wikipedia result"]
    W --> A["Summarize"]
    W --> B["Extract entities"]
    A --> J["Return JSON"]
    B --> J
```

The [controller](src/nlp/app.py) runs [sentiment analysis](src/nlp/sentiment.py) first. Only queries labeled `POSITIVE` reach [Wikipedia](src/nlp/retrieve.py), so even a valid factual query can stop early. The [entity recognizer](src/nlp/ner.py) keeps detections with a confidence score above 0.9.

## Why the last two stages run in parallel

The [summarizer](src/nlp/summarize.py) and entity recognizer both read the retrieved article. Neither needs the other model’s output. The controller sends both requests before awaiting either result. This lets the models run concurrently and preserves entities that a shorter summary might leave out.

Each model runs in a separate Ray Serve deployment with two replicas. Each replica can batch up to 10 requests and wait up to 100 ms to fill a batch. That wait can improve throughput under load while adding latency for an isolated request.

## Run locally

Use Python 3.11 and [uv](https://github.com/astral-sh/uv). The current configuration requests one third of a GPU per model replica, for **two GPUs in total** across six replicas. The first run needs network access to download the models. Retrieval also needs access to Wikipedia.

From the repository root, run

```sh
uv sync --locked
uv run serve run nlp.app:pipeline
```

In another terminal, send a request

```sh
curl --get http://127.0.0.1:8000/ --data-urlencode "query=I love Paris"
```

Check `success` in the response. A successful request includes `summary` and `named_entities`. When the sentiment check rejects a query, the service returns `success: false` with a message.

To send ten queries concurrently and print the responses and elapsed times, run

```sh
uv run python src/nlp/test_pipeline.py
```

The [test client](src/nlp/test_pipeline.py) prints measurements for inspection. It makes no assertions. The retriever currently indexes the first result directly, so an empty result list can raise an error.
