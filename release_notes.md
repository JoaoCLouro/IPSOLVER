# Initial release with the base app

## What's supported

Configuration of the harness environment in a local state, multi container environment interacting via HTTP requests.
Choosing specific models and parameters to increase performance of the Ollama interface.
Simple querying to the Ollama model pulled.
Use of tools such as write/read file in a sand-boxed environment as prompted by an Ollama request.

## Next improvements

- Streaming requests to and by the Ollama interface container using ollama's streaming API's (currently just used ChatResponses with the stream attribute on);
- Increase the expressiveness of the `repl` disclaiming what the model is doing or requesting;
- Add more tools;
- Add memory storing to the end  of either (or both) the repl cycle or the agent loop.

## Contributors

- @SebilleK: [GH_SebilleK](https://github.com/SebilleK)
- @aliien15: [GH_allien15](https://github.com/aliien15)
- @JoaoCLouro: [GH](https://github.com/JoaoCLouro)

**Full Changelog**: [GITHUB](https://github.com/JoaoCLouro/IPSOLVER/commits/MVP)
