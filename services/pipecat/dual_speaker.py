"""Dual-speaker tag parsing and frames for Gradium multistream TTS.

``SpeakerStreamSplitter`` is pure-stdlib so it can be unit-tested without
Pipecat installed. ``SpeakerTextFrame`` and ``SpeakerTagParser`` are defined
when Pipecat is available (inside the Modal voice-bot container).
"""

from __future__ import annotations

from dataclasses import dataclass
import re

DEFAULT_SPEAKER_NAMES: tuple[str, ...] = ("Mo", "Dal")

# Common abbreviations that end with '.' and should not trigger a sentence split.
_ABBREVIATIONS: frozenset[str] = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "sr",
        "jr",
        "st",
        "vs",
        "etc",
        "fig",
        "no",
        "vol",
        "approx",
        "dept",
        "est",
        "inc",
        "ltd",
        "co",
        "corp",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
    }
)

# Canonical and defensive speaker tags inside brackets, e.g. [0], [1], [speaker 0].
_BRACKET_SPEAKER_RE = re.compile(r"^\[(?:speaker\s+)?([01])\]", re.IGNORECASE)
_BRACKET_SPEAKER_PREFIX_RE = re.compile(
    r"^\[(?:[01]|s(?:p(?:e(?:a(?:k(?:e(?:r(?:\s+[01]?)?)?)?)?)?)?)?)?$",
    re.IGNORECASE,
)

def _build_name_prefix_pattern(name: str) -> str:
    """Build a regex matching any non-empty prefix of ``name`` (plus trailing spaces)."""
    chars = [re.escape(ch) for ch in name]
    if not chars:
        return ""
    pattern = f"{chars[-1]}\\s*"
    for ch in reversed(chars[:-1]):
        pattern = f"{ch}(?:{pattern})?"
    return pattern


def _compile_name_regexes(
    speaker_names: tuple[str, ...],
) -> tuple[re.Pattern[str] | None, re.Pattern[str] | None]:
    names = [name.strip() for name in speaker_names if name and name.strip()]
    if not names:
        return None, None
    full_pattern = "|".join(re.escape(name) for name in names)
    prefix_pattern = "|".join(_build_name_prefix_pattern(name) for name in names)
    return (
        re.compile(rf"^({full_pattern})\s*:", re.IGNORECASE),
        re.compile(rf"^(?:{prefix_pattern})$", re.IGNORECASE),
    )


# Defensive name-prefix fallback at line/segment starts, e.g. "Mo:" / "Dal:".
_NAME_SPEAKER_RE, _NAME_SPEAKER_PREFIX_RE = _compile_name_regexes(DEFAULT_SPEAKER_NAMES)


@dataclass(frozen=True)
class SpeakerChunk:
    """A completed chunk of text attributed to one speaker."""

    text: str
    speaker_id: int
    speaker_changed: bool


class SpeakerStreamSplitter:
    """Streaming parser that turns ``[0]``/``[1]`` LLM tokens into speaker chunks.

    Preserves Gradium expressive markup (``[[backchannels]]``, ``[amused]``,
    ``[laughter]``, ``**emphasis**``, ``<break time="..."/>``), splits on
    sentence boundaries outside tags/numbers/abbreviations, and flushes
    immediately whenever the active speaker switches.
    """

    def __init__(
        self,
        *,
        num_speakers: int = 2,
        speaker_names: tuple[str, ...] = DEFAULT_SPEAKER_NAMES,
    ):
        self._num_speakers = max(1, num_speakers)
        active_names = tuple(speaker_names[: self._num_speakers])
        self._name_to_id = {name.lower(): idx for idx, name in enumerate(active_names)}
        self._name_speaker_re, self._name_speaker_prefix_re = _compile_name_regexes(
            active_names
        )
        self.reset()

    def reset(self) -> None:
        """Clear all buffers and reset speaker state for a new turn or interruption."""
        self._current_speaker: int = 0
        self._last_emitted_speaker: int | None = None
        # Pending characters not yet committed to spoken text (e.g. partial tag or lookahead).
        self._pending: str = ""
        # Whether we are at a position where a bare "Mo:" / "Dal:" label may appear.
        self._at_segment_start: bool = True

    def feed(self, text: str) -> list[SpeakerChunk]:
        """Consume an arbitrary streamed token chunk and return any ready chunks."""
        if not text:
            return []
        self._pending += text
        return self._drain(final=False)

    def flush(self) -> list[SpeakerChunk]:
        """Flush any remaining buffered text at the end of an LLM response."""
        chunks = self._drain(final=True)
        self._pending = ""
        self._at_segment_start = True
        return chunks

    def _emit(self, raw_text: str) -> SpeakerChunk | None:
        cleaned = _clean_chunk_text(raw_text)
        if not cleaned:
            return None
        changed = (
            self._last_emitted_speaker is None
            or self._current_speaker != self._last_emitted_speaker
        )
        self._last_emitted_speaker = self._current_speaker
        return SpeakerChunk(
            text=cleaned,
            speaker_id=self._current_speaker,
            speaker_changed=changed,
        )

    def _switch_speaker(self, speaker_id: int) -> None:
        if 0 <= speaker_id < self._num_speakers:
            self._current_speaker = speaker_id

    def _drain(self, *, final: bool) -> list[SpeakerChunk]:
        chunks: list[SpeakerChunk] = []
        buf = self._pending
        n = len(buf)

        # Scan buf, tracking committed text range [seg_start, i) and tag nesting.
        seg_start = 0
        i = 0
        bracket_depth = 0
        angle_depth = 0
        at_segment_start = self._at_segment_start

        while i < n:
            ch = buf[i]

            # 1. At segment start (or right after a newline), skip leading whitespace
            #    and check for defensive "Mo:" / "Dal:" prefixes.
            if bracket_depth == 0 and angle_depth == 0 and at_segment_start:
                if ch in " \t\r\n":
                    i += 1
                    continue

                if self._name_speaker_re is not None:
                    tail = buf[i:]
                    name_match = self._name_speaker_re.match(tail)
                    if name_match:
                        prefix_text = buf[seg_start:i]
                        emitted = self._emit(prefix_text)
                        if emitted is not None:
                            chunks.append(emitted)
                        speaker_id = self._name_to_id.get(name_match.group(1).lower(), 0)
                        self._switch_speaker(speaker_id)
                        i += name_match.end()
                        seg_start = i
                        at_segment_start = True
                        continue

                    if (
                        not final
                        and self._name_speaker_prefix_re is not None
                        and self._name_speaker_prefix_re.match(tail)
                    ):
                        # Could still complete into "Mo:" or "Dal:" on the next token.
                        break

            # 2. Check for bracketed speaker tags ([0], [1], [speaker 0], [speaker 1])
            #    outside <...> tags and outside nested [[...]] brackets.
            if angle_depth == 0 and bracket_depth == 0 and ch == "[":
                tail = buf[i:]
                tag_match = _BRACKET_SPEAKER_RE.match(tail)
                if tag_match:
                    prefix_text = buf[seg_start:i]
                    emitted = self._emit(prefix_text)
                    if emitted is not None:
                        chunks.append(emitted)
                    self._switch_speaker(int(tag_match.group(1)))
                    i += tag_match.end()
                    seg_start = i
                    at_segment_start = True
                    continue

                if not final and _BRACKET_SPEAKER_PREFIX_RE.match(tail):
                    # Wait for more characters to decide if this is a speaker tag or
                    # Gradium markup like [amused] or [[oh no]].
                    # Flush any already-safe text before '[' only if a speaker switch
                    # happens; otherwise hold from seg_start so we keep sentence intact.
                    break

                # Definitely Gradium markup ([amused], [[backchannel]], etc.).
                bracket_depth += 1
                at_segment_start = False
                i += 1
                continue

            # Track Gradium markup depth so punctuation inside [...] / [[...]] / <...>
            # never triggers a sentence split.
            if ch == "[" and angle_depth == 0:
                bracket_depth += 1
                at_segment_start = False
                i += 1
                continue
            if ch == "]" and bracket_depth > 0:
                bracket_depth -= 1
                i += 1
                continue
            if ch == "<" and bracket_depth == 0:
                angle_depth += 1
                at_segment_start = False
                i += 1
                continue
            if ch == ">" and angle_depth > 0:
                angle_depth -= 1
                i += 1
                continue

            if ch == "\n" and bracket_depth == 0 and angle_depth == 0:
                at_segment_start = True
                i += 1
                continue

            if ch not in " \t\r\n":
                at_segment_start = False

            # 3. Check for sentence boundaries at '.', '?', '!' outside tags.
            if bracket_depth == 0 and angle_depth == 0 and ch in ".?!":
                # Consume any consecutive sentence punctuation (e.g. '...', '?!', '!!').
                end_punc = i + 1
                while end_punc < n and buf[end_punc] in ".?!":
                    end_punc += 1

                # Consume trailing closing emphasis/quote/paren chars attached to punctuation.
                end_close = end_punc
                while end_close < n and buf[end_close] in "*\"')":
                    end_close += 1

                # Need at least 1 character of lookahead when not final to distinguish:
                # - decimals like "$4.50" or "3.14"
                # - ellipsis still streaming (".." + ".")
                # - closing emphasis ("**now.**")
                if end_close >= n and not final:
                    break

                # Decimal / version number check: '.' preceded or followed by a digit.
                if ch == "." and end_punc == i + 1:
                    next_ch = buf[end_close] if end_close < n else ""
                    if next_ch.isdigit():
                        i = end_close
                        continue
                    if _is_abbreviation(buf[seg_start : i + 1]):
                        i = end_close
                        continue

                next_ch = buf[end_close] if end_close < n else ""
                # Split when followed by whitespace, a speaker tag '[', or end-of-stream.
                if final and end_close >= n:
                    emitted = self._emit(buf[seg_start:end_close])
                    if emitted is not None:
                        chunks.append(emitted)
                    i = end_close
                    seg_start = i
                    at_segment_start = True
                    continue

                if next_ch in " \t\r\n[":
                    emitted = self._emit(buf[seg_start:end_close])
                    if emitted is not None:
                        chunks.append(emitted)
                    i = end_close
                    # Consume spaces right after sentence end, leaving '\n' or '[' to be seen.
                    while i < n and buf[i] in " \t\r":
                        i += 1
                    seg_start = i
                    at_segment_start = True
                    continue

                i = end_close
                continue

            i += 1

        if final:
            if seg_start < n:
                tail_text = _strip_trailing_unclosed_tag(buf[seg_start:n])
                emitted = self._emit(tail_text)
                if emitted is not None:
                    chunks.append(emitted)
            self._pending = ""
            self._at_segment_start = True
        else:
            self._pending = buf[seg_start:]
            # Re-evaluate whether the remaining buffer starts at a segment boundary.
            self._at_segment_start = not bool(self._pending.strip()) or at_segment_start

        return chunks


def _strip_trailing_unclosed_tag(text: str) -> str:
    """Drop an unclosed trailing ``[...`` or ``<...`` tag if an LLM stream truncated."""
    # Remove trailing unclosed square-bracket tag(s), e.g. "[amused" or "[[oh".
    last_open_bracket = text.rfind("[")
    if last_open_bracket != -1 and "]" not in text[last_open_bracket:]:
        # Walk back past any immediately preceding '[' from an unclosed '[['.
        while last_open_bracket > 0 and text[last_open_bracket - 1] == "[":
            last_open_bracket -= 1
        text = text[:last_open_bracket]

    last_open_angle = text.rfind("<")
    if last_open_angle != -1 and ">" not in text[last_open_angle:]:
        text = text[:last_open_angle]

    return text


_DOUBLE_BRACKET_RE = re.compile(r"\[\[[^\]]*\]\]")
_SINGLE_BRACKET_RE = re.compile(r"\[[^\]]*\]")
_ANGLE_TAG_RE = re.compile(r"<[^>]*>")
_BOLD_EMPHASIS_RE = re.compile(r"\*\*([^*]+)\*\*")


def strip_gradium_markup(text: str) -> str:
    """Strip Gradium expressive tags for clean human-readable UI transcripts."""
    cleaned = _DOUBLE_BRACKET_RE.sub("", text)
    cleaned = _SINGLE_BRACKET_RE.sub("", cleaned)
    cleaned = _ANGLE_TAG_RE.sub("", cleaned)
    cleaned = _BOLD_EMPHASIS_RE.sub(r"\1", cleaned)
    cleaned = _strip_trailing_unclosed_tag(cleaned)
    cleaned = re.sub(r"\s+([.,?!])", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _is_abbreviation(segment_through_dot: str) -> bool:
    """Return True if the token immediately before the trailing '.' is an abbreviation."""
    if not segment_through_dot.endswith("."):
        return False
    without_dot = segment_through_dot[:-1]
    match = re.search(r"([A-Za-z.]+)$", without_dot)
    if not match:
        return False
    word = match.group(1)
    # Multi-dot initialisms like "e.g." / "i.e." / "U.S." / "a.m." / "p.m."
    if "." in word:
        parts = [p for p in word.split(".") if p]
        if parts and all(len(p) == 1 for p in parts):
            return True
    # Single-letter middle initial like "J."
    if len(word) == 1 and word.isalpha():
        return True
    return word.lower() in _ABBREVIATIONS


def _clean_chunk_text(text: str) -> str:
    """Collapse internal line breaks and trim whitespace without touching Gradium tags."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    return cleaned


try:
    from pipecat.frames.frames import (
        AggregatedTextFrame,
        CancelFrame,
        EndFrame,
        Frame,
        InterruptionFrame,
        LLMFullResponseEndFrame,
        LLMFullResponseStartFrame,
        LLMTextFrame,
        TextType,
    )
    from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
except ModuleNotFoundError as _exc:
    if not (_exc.name and _exc.name.split(".")[0] == "pipecat"):
        raise
else:
    @dataclass
    class SpeakerTextFrame(AggregatedTextFrame):
        """Sentence-level text frame carrying a Gradium multistream ``speaker_id``."""

        text_type: TextType | str = TextType.SENTENCE
        speaker_id: int = 0
        speaker_changed: bool = False

    class SpeakerTagParser(FrameProcessor):
        """Parse streaming ``[0]``/``[1]`` LLM tokens into ``SpeakerTextFrame`` chunks.

        Sits between the LLM service and ``GradiumMultistreamTTSService``.
        Consumes ``LLMTextFrame`` tokens, emits ``SpeakerTextFrame`` chunks with
        ``raw_text`` preserving ``[0]``/``[1]`` prefixes for conversation context
        continuity, flushes before ``LLMFullResponseEndFrame``, and resets cleanly
        on ``InterruptionFrame``.
        """

        def __init__(
            self,
            *,
            num_speakers: int = 2,
            speaker_names: tuple[str, ...] = DEFAULT_SPEAKER_NAMES,
            **kwargs,
        ):
            super().__init__(**kwargs)
            self._splitter = SpeakerStreamSplitter(
                num_speakers=num_speakers,
                speaker_names=speaker_names,
            )

        async def _push_chunk(self, chunk: SpeakerChunk) -> None:
            raw_text = (
                f"[{chunk.speaker_id}] {chunk.text}"
                if chunk.speaker_changed
                else chunk.text
            )
            frame = SpeakerTextFrame(
                text=chunk.text,
                text_type=TextType.SENTENCE,
                raw_text=raw_text,
                speaker_id=chunk.speaker_id,
                speaker_changed=chunk.speaker_changed,
            )
            await self.push_frame(frame)

        async def process_frame(self, frame: Frame, direction: FrameDirection):
            await super().process_frame(frame, direction)

            if isinstance(frame, LLMFullResponseStartFrame):
                self._splitter.reset()
                await self.push_frame(frame, direction)
            elif isinstance(frame, LLMTextFrame):
                if frame.skip_tts:
                    await self.push_frame(frame, direction)
                else:
                    for chunk in self._splitter.feed(frame.text):
                        await self._push_chunk(chunk)
            elif isinstance(frame, LLMFullResponseEndFrame):
                for chunk in self._splitter.flush():
                    await self._push_chunk(chunk)
                await self.push_frame(frame, direction)
            elif isinstance(frame, InterruptionFrame):
                self._splitter.reset()
                await self.push_frame(frame, direction)
            elif isinstance(frame, CancelFrame):
                self._splitter.reset()
                await self.push_frame(frame, direction)
            elif isinstance(frame, EndFrame):
                for chunk in self._splitter.flush():
                    await self._push_chunk(chunk)
                await self.push_frame(frame, direction)
            else:
                await self.push_frame(frame, direction)
