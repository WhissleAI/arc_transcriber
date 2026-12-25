# Optional: Docker

Nothing here needs Docker. The C library, the command-line tools, `arc-serve` and the Python binding
build and run natively ([README.md](README.md#install-native)), or come prebuilt ([prebuilt.md](prebuilt.md)). Use a
container only if your deployment wants one.

- **The images in `deploy/`** (`Dockerfile`, `Dockerfile.combined`, `Dockerfile.cuda`) are the hosted-service
  images described in [deploy/README.md](../../deploy/README.md). `deploy/Dockerfile` builds libarc without ONNX
  Runtime and is set up for Arc v1 Mini.
- **1step Arc in a container.** `arc-serve` built with ONNX Runtime serves a 1step Arc model from a model folder (routes and fields in
  [deploy/README.md](../../deploy/README.md#1step-arc-models)). The simplest image copies a Linux
  tarball that you built with [`release/build_release.sh`](prebuilt.md#build-one-yourself) into a glibc base and mounts the model. This is a sketch, not a file in the repo:

  ```dockerfile
  FROM debian:bookworm-slim
  ADD arc-transcriber-v2-1.8.2-linux-x86_64.tar.gz /opt/
  EXPOSE 8080
  ENTRYPOINT ["/opt/arc-transcriber-v2-1.8.2-linux-x86_64/bin/arc-serve", "--host", "0.0.0.0", "--port", "8080", "--model", "/model"]
  ```

  ```bash
  docker run -p 8080:8080 -v /path/to/at2-full:/model:ro arc-v2
  ```

The container adds nothing to the model: it gives the same output as the native binary on the same folder.
