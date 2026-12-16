# HN Reads: Book and Article Recommendations from Hacker News

This is a small project to recommend books and articles, using Hacker News as the data source.

The idea is simple. HN has years of good discussions where people share the books and articles they actually liked. I wanted to pull all that out and make it searchable, so you can ask something like "good books on distributed systems" and get back suggestions that real people on HN have recommended, along with the threads they came from.

## How it works

1. Fetch stories and comments from Hacker News.
2. Pick out the books and article links that people are recommending.
3. Store them in a vector index.
4. When you ask a question, fetch the closest matches (RAG) and give back recommendations with links to the original HN discussions.
5. Use it from the command line, or from a small web UI and API (`hnrag serve`).
6. Check the quality of both retrieval and the generated answers with `hnrag eval` (simple metrics plus Ragas).

## Docs

Detailed notes for each stage are in the [docs](docs/) folder:

1. [Data collection](docs/01_data_collection.md)
2. [Chunking, resource extraction and indexing](docs/02-chunking-and-indexing.md)
3. [Retrieval](docs/03-retrieval.md)
4. [Generation](docs/04-generation.md)
5. [Web UI and API](docs/05-ui-and-api.md)
6. [Evaluation](docs/06-evaluation.md), with a sample report in [evals/example_report](evals/example_report/)

## Status

Still work in progress. For now, please check the docs above for the commands of each stage.

## Data

All data comes from Hacker News. Credit for the recommendations goes to the HN community. This project only collects and organises them.

## License

MIT. Please see [LICENSE](LICENSE) for details.
