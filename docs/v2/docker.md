# Optional: Docker

Nothing in Arc Transcriber v2 needs Docker. The C library, the command-line tools, `arc-serve` and the Python binding
build and run natively ([README.md](README.md#install-native)), or come prebuilt ([prebuilt.md](prebuilt.md)). Use a
container only if your deployment wants one.

- **The images in `deploy/`** (`Dockerfile`, `Dockerfile.combined`, `Dockerfile.cuda`) are the hosted-service
  images described in [deploy/README.md](../../deploy/README.md). `deploy/Dockerfile` builds libarc without ONNX
  Runtime, so it serves Arc Mini (v1), not v2's audio path.
- **v2 in a container.** `arc-serve` built with ONNX Runtime serves v2 from a model folder (routes and fields in
  [deploy/README.md](../../deploy/README.md#arc-transcriber-v2)). The simplest image copies the Linux prebuilt
  tarball into a glibc base and mounts the model. This is a sketch, not a file in the repo:

  ```dockerfile
  FROM debian:bookworm-slim
  ADD arc-transcriber-v2-1.6.0-linux-x86_64.tar.gz /opt/
  EXPOSE 8080
  ENTRYPOINT ["/opt/arc-transcriber-v2-1.6.0-linux-x86_64/bin/arc-serve", "--host", "0.0.0.0", "--port", "8080", "--model", "/model"]
  ```

  ```bash
  docker run -p 8080:8080 -v /path/to/at2-v2-int8:/model:ro arc-v2
  ```

The container adds nothing to the model: it gives the same output as the native binary on the same folder.
