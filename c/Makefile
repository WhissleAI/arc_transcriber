# libarc: `make` builds build/libarc.a, the tools (arc-transcribe, arc-stream, arc-score, arc-parity, arc-trim) and the tests.
# `make test` runs the unit tests that need no weights. C11; libc, libm and threads only.
# Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE.
CC ?= cc
CFLAGS ?= -O2
# Raspberry Pi presets: make PI=5 (Cortex-A76) or PI=4 (Cortex-A72); CPU=... for another -mcpu
ifeq ($(PI),5)
CPU ?= cortex-a76
endif
ifeq ($(PI),4)
CPU ?= cortex-a72
endif
ifneq ($(CPU),)
CFLAGS += -mcpu=$(CPU)
endif
CFLAGS += -std=c11 -Iinclude -Isrc -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -pthread -fPIC
# a function that the system headers do not declare returns int: its pointer would be cut in half. Never build that.
CFLAGS += -Werror=implicit-function-declaration -Werror=int-conversion
LDLIBS += -lm
# NFT2 (Arc Transcriber Space) encoder + RNNT backend: make ARC_ORT=/path/to/onnxruntime (its include/ and lib/) links
# ONNX Runtime and builds into build/nft2/; without it the library stays dependency-free and arc_nft2_create reports that no backend is built in.
ARC_ORT ?=
ifneq ($(ARC_ORT),)
NFT2_BE := src/arc_nft2_ort.c
B ?= build/nft2
CFLAGS += -I$(ARC_ORT)/include -I$(ARC_ORT)/include/onnxruntime -DARC_HAVE_ORT   # release tarball layout, or Homebrew's include/onnxruntime/
LDLIBS += -L$(ARC_ORT)/lib -lonnxruntime -Wl,-rpath,$(abspath $(ARC_ORT))/lib
LINKDIR := test_at2_linkdir test_at2_clip_end
else
NFT2_BE := src/arc_nft2_none.c
B ?= build
endif
# Arc Tagger on each final (arc_nft2_set_tagger): make ARC_WITH_ARCTAG=/path/to/arc-tagger-c (its include/ and a built
# build/libarctag.a; the tagger's native backend needs nothing else)
ARC_WITH_ARCTAG ?=
ifneq ($(ARC_WITH_ARCTAG),)
CFLAGS += -DARC_WITH_ARCTAG -I$(ARC_WITH_ARCTAG)/include
LDLIBS := $(ARC_WITH_ARCTAG)/build/libarctag.a $(LDLIBS)
endif
SRC := $(filter-out src/arc_nft2_ort.c src/arc_nft2_none.c,$(wildcard src/*.c)) $(NFT2_BE)
HDR := $(wildcard src/*.h include/*.h)
OBJ := $(patsubst src/%.c,$(B)/%.o,$(SRC))
UNIT := test_num test_ntext test_tidy test_date test_post test_echo test_speaker test_alias test_lm test_at2_hnum test_at2_numbers test_at2_threads test_at2_config test_at2_live test_voiced test_heads $(LINKDIR)
TESTS := $(UNIT) test_moon test_tok test_transcribe test_full store_hash test_whole_long test_score test_stream test_at2_asr test_at2_tags test_at2_link test_at2_api test_at2_hindi test_at2_hindi_api test_at2_live_hindi test_at2_listen

all: $(B)/libarc.a $(B)/arc-transcribe $(B)/arc-stream $(B)/arc-score $(B)/arc-parity $(B)/arc-trim $(B)/arc-nft2 $(B)/arc-at2 $(B)/arc-heads $(B)/arc-at2-stream $(B)/arc-at2-live-eval $(B)/nft2-app-example $(B)/at2-live-example $(addprefix $(B)/,$(TESTS))

# the shared library (bindings: Python ctypes, ...): make shared [ARC_ORT=...] -> build[/nft2]/libarc.dylib or .so
ifeq ($(shell uname -s),Darwin)
SO := dylib
SOFLAGS := -dynamiclib -install_name @rpath/libarc.dylib -Wl,-rpath,@loader_path
else
SO := so
SOFLAGS := -shared -Wl,-soname,libarc.so -Wl,-rpath,'$$ORIGIN'
endif
shared: $(B)/libarc.$(SO)
$(B)/libarc.$(SO): $(OBJ)
	$(CC) $(CFLAGS) $(SOFLAGS) $^ $(LDLIBS) -o $@

$(B)/%.o: src/%.c $(HDR) | $(B)
	$(CC) $(CFLAGS) -c $< -o $@
$(B)/libarc.a: $(OBJ)
	rm -f $@ && ar rcs $@ $^
$(B)/arc-transcribe: tools/arc_transcribe.c tools/json_out.h $(B)/libarc.a
	$(CC) $(CFLAGS) $< $(B)/libarc.a $(LDLIBS) -o $@
$(B)/arc-stream: tools/arc_stream.c tools/json_out.h $(B)/libarc.a
	$(CC) $(CFLAGS) $< $(B)/libarc.a $(LDLIBS) -o $@
$(B)/arc-score: tools/arc_score.c $(B)/libarc.a
	$(CC) $(CFLAGS) $< $(B)/libarc.a $(LDLIBS) -o $@
$(B)/arc-trim: tools/arc_trim.c $(B)/libarc.a
	$(CC) $(CFLAGS) $< $(B)/libarc.a $(LDLIBS) -o $@
$(B)/arc-parity: tools/arc_parity.c tools/json_out.h $(B)/libarc.a
	$(CC) $(CFLAGS) $< $(B)/libarc.a $(LDLIBS) -o $@
$(B)/arc-nft2: tools/arc_nft2.c tools/json_out.h $(B)/libarc.a
	$(CC) $(CFLAGS) $< $(B)/libarc.a $(LDLIBS) -o $@
$(B)/arc-at2: tools/arc_at2.c tools/arc_model_name.h $(B)/libarc.a
	$(CC) $(CFLAGS) $< $(B)/libarc.a $(LDLIBS) -o $@
$(B)/arc-heads: tools/arc_heads.c tests/wav.h include/arc.h $(B)/libarc.a
	$(CC) $(CFLAGS) $< $(B)/libarc.a $(LDLIBS) -o $@
$(B)/arc-at2-stream: tools/arc_at2_stream.c tools/arc_model_name.h $(B)/libarc.a
	$(CC) $(CFLAGS) $< $(B)/libarc.a $(LDLIBS) -o $@
$(B)/arc-at2-live-eval: tools/arc_at2_live_eval.c $(B)/libarc.a
	$(CC) $(CFLAGS) $< $(B)/libarc.a $(LDLIBS) -o $@
$(B)/nft2-app-example: examples/nft2_app.c include/arc.h $(B)/libarc.a
	$(CC) $(CFLAGS) $< $(B)/libarc.a $(LDLIBS) -o $@
$(B)/at2-live-example: examples/at2_live.c include/arc.h $(B)/libarc.a
	$(CC) $(CFLAGS) $< $(B)/libarc.a $(LDLIBS) -o $@
$(B)/test_%: tests/test_%.c $(B)/libarc.a
	$(CC) $(CFLAGS) $< $(B)/libarc.a $(LDLIBS) -o $@
$(B)/test_at2_linkdir: tests/test_at2_linkdir.c src/arc_nft2_ort.c $(B)/libarc.a
	$(CC) $(CFLAGS) $< $(B)/libarc.a $(LDLIBS) -o $@
$(B)/store_hash: tests/store_hash.c $(B)/libarc.a
	$(CC) $(CFLAGS) $< $(B)/libarc.a $(LDLIBS) -o $@
$(B):
	mkdir -p $(B)

# AT2=/path/to/arc-transcriber-v2 adds test_at2_config's checks on real weights (heads, blobs, ASR-only, streams)
AT2 ?=
# unit tests against arc_audio's own outputs (fixtures in tests/data, made by tools/dump_{num,ntext,tidy,date,post,echo,speakers,alias}.py)
test: $(addprefix $(B)/,$(UNIT))
	$(B)/test_num tests/data/num.jsonl
	$(B)/test_ntext tests/data/ntext.jsonl
	$(B)/test_tidy tests/data/tidy.jsonl
	$(B)/test_date tests/data/date.jsonl
	$(B)/test_post tests/data/post.jsonl
	$(B)/test_echo tests/data/echo.json ../examples/example_synth.wav
	$(B)/test_speaker tests/data/speakers.jsonl
	$(B)/test_alias tests/data/alias.jsonl
	$(B)/test_lm $(B)
	$(B)/test_at2_hnum tests/data/hnum.jsonl
	$(B)/test_at2_numbers
	$(B)/test_at2_threads
	$(B)/test_at2_config $(AT2) $(if $(AT2),../examples/example_synth.wav)
	$(B)/test_at2_live
	$(B)/test_voiced
	$(B)/test_heads $(HEADS) $(if $(HEADS),../examples/example_synth.wav)
	$(if $(LINKDIR),$(B)/test_at2_linkdir $(AT2) $(if $(AT2),../examples/example_synth.wav))
	$(if $(LINKDIR),$(B)/test_at2_clip_end $(AT2) $(if $(AT2),../examples/example_synth.wav))
	@if command -v $(PY) >/dev/null 2>&1; then CC="$(CC)" $(PY) ../bindings/python/tests/test_struct_layout.py; else echo "SKIP test_struct_layout: no $(PY)"; fi

# the release's golden check (needs the weights): make parity MINI=/path/arc-v1/mini (revision v1.2.0) [ARC=..] [PY=python]
ARC ?= ..
PY ?= python3
parity: $(B)/arc-parity
	$(B)/arc-parity $(MINI) $(ARC)/examples/example_synth.wav $(ARC)/examples/example_names.json > $(B)/candidate.json
	cd $(ARC) && $(PY) scripts/check_parity.py --backbone mini --candidate $(CURDIR)/$(B)/candidate.json
# install: PREFIX/lib/libarc.a, PREFIX/include/arc.h, PREFIX/bin/arc-transcribe, arc-stream
PREFIX ?= /usr/local
install: $(B)/libarc.a $(B)/arc-transcribe $(B)/arc-stream
	mkdir -p $(PREFIX)/lib $(PREFIX)/include $(PREFIX)/bin
	cp $(B)/libarc.a $(PREFIX)/lib/
	cp include/arc.h $(PREFIX)/include/
	cp $(B)/arc-transcribe $(B)/arc-stream $(PREFIX)/bin/
# the first use of the shared tables by several threads, under the thread sanitizer (Linux, "unexpected memory mapping": setarch -R make tsan)
tsan:
	CFLAGS="-O1 -g -fsanitize=thread" $(MAKE) B=build/tsan build/tsan/test_at2_threads
	build/tsan/test_at2_threads
clean:
	rm -rf build
.PHONY: all clean test tsan parity install shared
