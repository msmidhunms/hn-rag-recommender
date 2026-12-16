# HN Reads: Book and Article Recommendations from Hacker News

This is a small project to recommend books and articles, using Hacker News as the data source.

The idea is simple. HN has years of good discussions where people share the books and articles they actually liked. I wanted to pull all that out and make it searchable, so you can ask something like "good books on distributed systems" and get back suggestions that real people on HN have recommended, along with the threads they came from.

## How it works

1. Fetch stories and comments from Hacker News.
2. Pick out the books and article links that people are recommending.
3. Store them in a vector index.
4. When you ask a question, fetch the closest matches (RAG) and give back recommendations with links to the original HN discussions.

## Status

Still work in progress. Setup and usage steps will be added once the first version is ready.

## Data

All data comes from Hacker News. Credit for the recommendations goes to the HN community. This project only collects and organises them.

## License

MIT. Please see [LICENSE](LICENSE) for details.
