# arc-at2: 1step Arc models for Python

A thin ctypes layer over libarc's `arc_at2_*` API (`c/include/arc.h`). It needs NumPy and nothing else: no PyTorch, no Docker.

```bash
make -C c shared ARC_ORT=/path/to/onnxruntime   # leave out ARC_ORT for 1step Arc Mini without Hindi, or typed text only
pip install -e bindings/python                   # finds c/build[/nft2]/libarc.* in the checkout
```

A prebuilt release has `lib/libarc.dylib` (or `.so`) with ONNX Runtime beside it. Point `ARC_LIB` at that file,
or copy both files into `arc_at2/lib/` before you install.

```python
import arc_at2
m = arc_at2.Model("at2-full")                    # registry name (scripts/fetch_model.sh) or a folder
m.set_names(["Jabari Smith", ("Los Angeles Lakers", "team", ["Lakers"])])
r = m.transcribe("clip.wav")
print(r.utterance.text, r.utterance.tags, r.names, r.utterance.intent)
```

There are recipes, the tag catalogue and the full API in [docs/v2](../../docs/v2/README.md). To run the tests:

```bash
ARC_AT2_MODEL=/path/to/at2-full python -m pytest bindings/python/tests
```
