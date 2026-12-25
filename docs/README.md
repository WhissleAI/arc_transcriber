# Documentation

## 1step Arc Mini, Full and Large (current)

| page | what it covers |
|---|---|
| [Developer guide](v2/README.md) | install, then a recipe per use case, in C and Python |
| [C API](v2/api-c.md) | `arc_at2_*`: calls, load settings, streams, errors, thread safety |
| [Python API](v2/api-python.md) | `import arc_at2` |
| [Tag catalogue](v2/tags.md) | every head, its labels, an example, what a score means |
| [Server](../deploy/README.md) | `arc-serve`: HTTP, WebSocket, settings |
| [Prebuilt binaries](v2/prebuilt.md) | download, or build a release yourself |
| [Docker](v2/docker.md) | optional |
| [libarc folder guide](../c/README.md) | build targets, tools, source layout |

**For people working on libarc:** [how the C runtime works](../c/docs/at2_internals.md),
[model file format](../c/docs/at2_contract.md), [calibration and steady live tags](../c/docs/at2_calibration.md).

## Previous generation (Arc v1 and Arc Transcriber Space)

Start at [V1.md](V1.md), which links to everything below.

| page | what it covers |
|---|---|
| [USAGE.md](USAGE.md) | the `arc-transcribe` command and the `arc_audio` Python package |
| [libarc v1 calls](../c/docs/v1.md) | `arc_create`, `arc_stream_*`, `arc_nft2_*` |
| [LIBARC.md](LIBARC.md) | how the v1 C port was checked, Space reference, n-gram LM, what is not ported |
| [SPACE.md](SPACE.md), [NAMES_LISTS.md](NAMES_LISTS.md) | Arc Transcriber Space, and building names lists for it |
| [PORTING.md](PORTING.md), [WEIGHTS_FORMAT.md](WEIGHTS_FORMAT.md) | other runtimes, and the packed 4-bit weights |
| [Cloud recognisers](../arc_audio/integrations/README.md) | Arc v1 read-outs on Deepgram, AssemblyAI or Speechmatics words |
| [Raspberry Pi](../raspberry-pi/README.md), [macOS / Android](../macos/README.md) | Arc v1 Mini on devices |
| [Cloud platforms](../deploy/platforms/README.md) | SageMaker, Snowflake, Hugging Face, NVIDIA NIM: status and checklists |
