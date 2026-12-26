"""Results of Arc Transcriber v2 as plain dataclasses (copied out of libarc: they outlive the call and the model).

Every class has to_dict() (JSON-ready: numpy arrays become lists). Part of arc_transcriber (Whissle Inc.),
CC BY-NC 4.0; see LICENSE.
"""
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

import numpy as np


def _plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x


class _Dict:
    def to_dict(self):
        return _plain(asdict(self))


@dataclass
class Word(_Dict):
    text: str
    start: Optional[float]     # seconds; None for typed text (no times)
    end: Optional[float]
    tag: Optional[str] = None  # the span label covering this word ("entity.mention.person"), first head in
    tag_begin: bool = False    # ent, num, pii, tox, claim_w order wins


@dataclass
class Span(_Dict):
    """a word head's span: words [word_begin, word_end) of the utterance"""
    tag: str
    word_begin: int
    word_end: int
    text: str


@dataclass
class Label(_Dict):
    label: str
    p: float


@dataclass
class Head(_Dict):
    """one tag head's read-out. p has shape (rows, len(labels)): rows = 1 (utterance heads), words, 80 ms encoder
    frames or seconds, by kind. Probabilities (softmax for word / cls / soft, sigmoid otherwise); reg heads give values in
    the label's units. label / label_p: the best label of a cls head, else None / -1."""
    name: str
    kind: str
    labels: List[str]
    p: np.ndarray
    label: Optional[str] = None
    label_p: float = -1.0

    def top(self, k=3, row=0):
        """the k most likely labels of a row, as Label"""
        r = self.p[row]
        idx = np.argsort(-r)[:k]
        return [Label(self.labels[i], float(r[i])) for i in idx]


@dataclass
class Utterance(_Dict):
    text: str
    start: float
    end: float
    words: List[Word] = field(default_factory=list)
    tags: List[Span] = field(default_factory=list)
    intent: Optional[Label] = None    # the intent2 head's best label
    act: Optional[Label] = None       # the act head's best label (none: no act)
    heads: Dict[str, Head] = field(default_factory=dict)
    hindi: Optional[str] = None       # the Hindi line, when the model has Hindi on
    hindi_why: Optional[str] = None   # why there is none although Hindi is on: "numbers_differ", "too_many_numbers"


@dataclass
class Name(_Dict):
    """a name heard in the transcript and its decision against the names list (Model.set_names)"""
    heard: str
    tag: str                 # the entity label it was tagged with
    state: str               # "linked", "not_in_list", "abstain"
    entity: Optional[str]    # the list's name when linked
    kb_index: int            # its index in the list, else -1
    p: float                 # the decision's probability
    start: Optional[float]
    end: Optional[float]
    via: Optional[str] = None   # None (the model), "alias", "partial", "snap"


@dataclass
class Event(_Dict):
    label: str
    start: float
    end: float
    p: float


@dataclass
class Result(_Dict):
    utterances: List[Utterance]
    names: List[Name] = field(default_factory=list)
    events: List[Event] = field(default_factory=list)
    audio_s: float = 0.0
    wall_ms: float = 0.0

    @property
    def text(self):
        return " ".join(u.text for u in self.utterances if u.text)

    @property
    def utterance(self):
        """the first (for one-utterance calls: the only) utterance"""
        return self.utterances[0] if self.utterances else None


@dataclass
class StreamEvent(_Dict):
    """one record of a stream. kind: "partial" (the open utterance's words so far), "tags" (provisional tags on them,
    with per-word stability), "live" (provisional tags / Hindi every live_every_s), "final" (the closed utterance)."""
    kind: str
    id: int                       # utterance number in the stream, from 0
    text: str
    start: float
    end: float
    words: List[Word]
    result: Optional[Result] = None      # final / live / tags: the tag layer's read-out
    hindi: Optional[str] = None
    hindi_stable: Optional[str] = None   # live: the committed prefix
    stable: Optional[List[bool]] = None  # tags: per word, 1 once its tag settled
    audio_s: float = 0.0
    ms: float = 0.0


@dataclass
class HeadInfo(_Dict):
    name: str
    kind: str
    labels: List[str]
    enabled: bool     # reported
    computed: bool    # computed (enabled, or read by the linker / Hindi)


@dataclass
class ModelInfo(_Dict):
    dir: Optional[str]
    name: str
    model_version: str
    min_libarc: str
    libarc_version: str
    components: List[str]
    asr_on_first_use: bool
    lookahead: str
    hindi_int8: Optional[bool]
    load: str
    threads: int
    n_heads: int
    n_heads_on: int
    backend: str
    library: str = ""
