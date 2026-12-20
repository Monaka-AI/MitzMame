"""解析の形（MCP 設計書 3.3）

解析器（Monaka など）が変わっても、MitzMame の中ではこの形だけを使う。
文字位置は文頭からの文字数で、end は含まない。
"""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator, model_validator


class CharSpan(BaseModel):
    start: int = Field(ge=0)
    end: int = Field(ge=0)

    @model_validator(mode="after")
    def _check(self) -> "CharSpan":
        if self.end < self.start:
            raise ValueError(f"end ({self.end}) < start ({self.start})")
        return self

    def overlaps(self, other: "CharSpan") -> bool:
        return self.start < other.end and other.start < self.end

    def covers(self, other: "CharSpan") -> bool:
        return self.start <= other.start and other.end <= self.end


class SentenceIn(BaseModel):
    """解析器に渡す1文"""

    id: str
    text: str


class Suw(BaseModel):
    """短単位"""

    start: int
    end: int
    surface: str
    lemma: str = ""
    lemma_reading: str = ""
    pos: str = ""
    ctype: str | None = None
    cform: str | None = None
    reading: str | None = None
    pron: str | None = None
    goshu: str | None = None
    orth_base: str | None = None
    unk: bool = False  # 未知語か（Monaka の analyze が返す）

    @field_validator("lemma", "lemma_reading", "pos", mode="before")
    @classmethod
    def _none_to_empty(cls, v):  # 記号などで Monaka が null を返す
        return "" if v is None else v

    @property
    def span(self) -> CharSpan:
        return CharSpan(start=self.start, end=self.end)


class Luw(BaseModel):
    """長単位（構成する短単位の番号の範囲。suw_to は含まない）"""

    suw_from: int
    suw_to: int
    surface: str
    lemma: str | None = None
    lemma_reading: str | None = None
    pos: str = ""
    ctype: str | None = None
    cform: str | None = None
    start: int | None = None  # 文字位置（Monaka の analyze が返す）
    end: int | None = None


class LuwLabel(BaseModel):
    label: str                 # モデルのラベル（文節の B/I ＋ 長単位の B/I ＋ 長単位品詞）
    bunsetsu: str | None = None
    luw: str | None = None
    pos: str | None = None
    prob: float


class LuwScore(BaseModel):
    """短単位ごとの長単位ラベルの確率（長単位の疑義の抽出に使う。MCP 設計書 6.2 luw_uncertain）"""

    suw: int
    luw_start_prob: float
    bunsetsu_start_prob: float
    labels: list[LuwLabel] = []


class AnalyzerInfo(BaseModel):
    """解析器の版。analysis_run に記録し、キャッシュのキーにも使う"""

    analyzer: str = "monaka"
    version: str | None = None
    model: str | None = None
    dic: str | None = None
    dic_version: str | None = None
    note: str | None = None  # 一時的な補い（fugashi）を使ったときなど

    def key(self) -> str:
        return "|".join(str(x) for x in (self.analyzer, self.version, self.model, self.dic, self.dic_version, self.note))


class Analysis(BaseModel):
    sentence_id: str
    text: str
    suw: list[Suw]
    luw: list[Luw] = []
    bunsetsu_starts: list[int] | None = None
    luw_scores: list[LuwScore] | None = None
    analyzer: AnalyzerInfo = AnalyzerInfo()

    @model_validator(mode="after")
    def _check_concat(self) -> "Analysis":
        check_suw_sequence(self.text, self.suw)
        return self


class ScoredAnalysis(BaseModel):
    rank: int
    cost: float | None = None
    suw: list[Suw]


class WordCandidate(Suw):
    marginal_prob: float | None = None
    best: bool = False  # 最良の解析に含まれるか


def check_suw_sequence(text: str, suws: list[Suw]) -> None:
    """短単位を連結すると文に戻ることを確かめる（短単位の間で読み飛ばしてよいのは空白だけ）"""
    pos = 0
    for i, s in enumerate(suws):
        if s.start < pos or text[pos:s.start].strip():
            raise ValueError(f"suw[{i}] starts at {s.start}, expected {pos} (only whitespace may be skipped)")
        if text[s.start:s.end] != s.surface:
            raise ValueError(f"suw[{i}] surface {s.surface!r} != text[{s.start}:{s.end}] {text[s.start:s.end]!r}")
        pos = s.end
    if text[pos:].strip():
        raise ValueError(f"suws end at {pos}, but text length is {len(text)}")


def attach_offsets(text: str, surfaces: list[str]) -> list[tuple[int, int]]:
    """表層形の列に文字位置を付ける。

    解析器は空白を短単位にしないことがあるので、表層形の間にある空白だけは読み飛ばす。
    それ以外で文と合わなければエラーにする。
    """
    out: list[tuple[int, int]] = []
    pos = 0
    for s in surfaces:
        while not text.startswith(s, pos) and pos < len(text) and text[pos].isspace():
            pos += 1
        if not text.startswith(s, pos):
            raise ValueError(f"surface {s!r} not found at {pos} in {text!r}")
        out.append((pos, pos + len(s)))
        pos += len(s)
    return out
