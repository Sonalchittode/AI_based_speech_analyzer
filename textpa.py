"""
TextPA - zero-shot pronunciation scoring + feedback
Implementation of "Read to Hear: A Zero-Shot Pronunciation Assessment Using
Textual Descriptions and LLMs" (Chen, Ma, Hirschberg, arXiv:2509.14187).

Pipeline (paper Fig. 1)
  audio -> Whisper         -> transcript
        -> wav2vec2 (espeak)-> recognized IPA phoneme sequence
        -> Charsiu aligner  -> recognized CMU phones + pause durations
        -> LLM (GPT-4o-mini)-> accuracy (1-5), fluency (1-5), reasoning
  transcript -> phonemizer  -> canonical IPA
  IPA match scoring (Smith-Waterman: canonical vs recognized IPA)
  final accuracy = mean( normalized LLM accuracy , normalized SW similarity )

Extra (not in paper): word-level feedback derived from the SW alignment,
so the learner sees exactly which words/sounds did not match.

Usage
  export OPENAI_API_KEY=...
  python textpa.py speech.wav
  python textpa.py speech.wav --whisper medium.en --no-llm
"""

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple

import numpy as np

SAMPLE_RATE = 16_000
MIN_PAUSE_SEC = 0.10  # pauses shorter than this are not reported to the LLM
IPA_MODEL_ID = "facebook/wav2vec2-lv-60-espeak-cv-ft"  # same model as the paper

# characters ignored when comparing IPA strings (stress / length marks)
IGNORED_IPA_CHARS = set("ˈˌːˑ‿͡ ")

PROMPT = (
    "You are an expert evaluator of English pronunciation. Assess the accuracy and "
    "fluency of the given text input on a scale of 1 to 5, with higher scores "
    "indicating better performance. A score of 5 represents native-speaker-level "
    "proficiency.\n\n"
    "Input format:\n"
    '{"Transcript": "<Recognized ASR sentence>",\n'
    ' "Phonemes_CMU": "<Recognized CMU pronouncing phoneme sequence, with (time.s '
    'pause) indicating pauses in speech.>",\n'
    ' "Phonemes_IPA": "<Recognized IPA pronouncing phoneme sequence.>"}\n\n'
    "Task: Return a dictionary with the following format: "
    '{"Accuracy": <the assessment accuracy score>, "Fluency": <the assessment '
    'fluency score>, "Reasoning": <detailed reasoning for the assigned score>}\n\n'
    "Note: Do not include any other text other than the json object.\n"
    "Input:\n"
)


# --------------------------------------------------------------------------- #
# 1. Textual acoustic cues
# --------------------------------------------------------------------------- #
class AcousticDescriber:
    """Produces the three text descriptions of the speech signal."""

    def __init__(self, whisper_model: str = "medium.en", device: Optional[str] = None,
                 use_charsiu: bool = True):
        import torch
        import whisper
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[init] device={self.device}", file=sys.stderr)

        print(f"[init] loading Whisper '{whisper_model}'", file=sys.stderr)
        self.asr = whisper.load_model(whisper_model, device=self.device)

        print(f"[init] loading IPA recognizer {IPA_MODEL_ID}", file=sys.stderr)
        self.ipa_proc = Wav2Vec2Processor.from_pretrained(IPA_MODEL_ID)
        self.ipa_model = Wav2Vec2ForCTC.from_pretrained(IPA_MODEL_ID).to(self.device).eval()

        self.charsiu = self._load_charsiu() if use_charsiu else None

    # -- Charsiu (CMU phones + pauses) ------------------------------------- #
    def _load_charsiu(self):
        """
        Needs the Charsiu repo:  git clone https://github.com/lingjzhu/charsiu
        then set CHARSIU_PATH=/path/to/charsiu  (the folder that contains src/).
        If it is missing we fall back to pauses from Whisper word timestamps.
        """
        path = os.environ.get("CHARSIU_PATH")
        try:
            if path:
                sys.path.append(os.path.join(path, "src"))
            from Charsiu import charsiu_predictive_aligner  # type: ignore

            print("[init] loading Charsiu predictive aligner", file=sys.stderr)
            return charsiu_predictive_aligner(aligner="charsiu/en_w2v2_fc_10ms")
        except Exception as e:  # noqa: BLE001
            print(f"[warn] Charsiu unavailable ({e}); using Whisper word gaps "
                  "for pauses and omitting CMU phones.", file=sys.stderr)
            return None

    # -- transcript --------------------------------------------------------- #
    def transcribe(self, audio_path: str):
        res = self.asr.transcribe(audio_path, word_timestamps=True, fp16=(self.device == "cuda"))
        words = [w for seg in res["segments"] for w in seg.get("words", [])]
        return res["text"].strip(), words

    # -- recognized IPA ----------------------------------------------------- #
    def recognize_ipa(self, wav: np.ndarray) -> str:
        import torch

        inputs = self.ipa_proc(wav, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        with torch.no_grad():
            logits = self.ipa_model(inputs.input_values.to(self.device)).logits
        ids = torch.argmax(logits, dim=-1)
        return self.ipa_proc.batch_decode(ids)[0].strip()

    # -- recognized CMU + pauses ------------------------------------------- #
    def recognize_cmu_with_pauses(self, audio_path: str, words: list) -> Optional[str]:
        if self.charsiu is None:
            return None
        out = self.charsiu.align(audio=audio_path)
        segs = out[0] if isinstance(out, tuple) else out  # [(start, end, phone), ...]
        tokens: List[str] = []
        # trim leading/trailing silence
        while segs and segs[0][2] in ("[SIL]", "sil", "SIL"):
            segs = segs[1:]
        while segs and segs[-1][2] in ("[SIL]", "sil", "SIL"):
            segs = segs[:-1]
        for start, end, ph in segs:
            if ph in ("[SIL]", "sil", "SIL"):
                dur = end - start
                if dur >= MIN_PAUSE_SEC:
                    tokens.append(f"({dur:.2f}s pause)")
            else:
                tokens.append(ph)
        return " ".join(tokens)

    @staticmethod
    def transcript_with_gaps(words: list) -> str:
        """Fallback when Charsiu is not available: show pauses inside the transcript."""
        out = []
        for i, w in enumerate(words):
            out.append(w["word"].strip())
            if i + 1 < len(words):
                gap = words[i + 1]["start"] - w["end"]
                if gap >= MIN_PAUSE_SEC:
                    out.append(f"({gap:.2f}s pause)")
        return " ".join(out)

    def describe(self, audio_path: str) -> dict:
        import librosa

        wav, _ = librosa.load(audio_path, sr=SAMPLE_RATE)
        transcript, words = self.transcribe(audio_path)
        ipa = self.recognize_ipa(wav)
        cmu = self.recognize_cmu_with_pauses(audio_path, words)
        d = {"Transcript": transcript, "Phonemes_IPA": ipa}
        if cmu is not None:
            d["Phonemes_CMU"] = cmu
        else:
            d["Transcript"] = self.transcript_with_gaps(words)
        return d


# --------------------------------------------------------------------------- #
# 2. IPA match scoring (Smith-Waterman)
# --------------------------------------------------------------------------- #
def _clean_ipa(s: str) -> List[str]:
    return [c for c in s if c not in IGNORED_IPA_CHARS]


def canonical_ipa_by_word(transcript: str) -> List[Tuple[str, List[str]]]:
    """Transcript -> [(word, [ipa chars])] using espeak (phonemizer, en-us), as in the paper."""
    from phonemizer.backend import EspeakBackend
    from phonemizer.separator import Separator

    words = [w for w in re.findall(r"[A-Za-z']+", transcript)]
    if not words:
        return []
    backend = EspeakBackend("en-us", preserve_punctuation=False, with_stress=False)
    phones = backend.phonemize(words, separator=Separator(phone="", word=""), strip=True)
    return [(w, _clean_ipa(p)) for w, p in zip(words, phones)]


def smith_waterman(a: List[str], b: List[str], match=2, mismatch=-1, gap=-1):
    """Local alignment. Returns (score, list of (i, j, is_match)) with 0-based indices."""
    n, m = len(a), len(b)
    H = np.zeros((n + 1, m + 1), dtype=np.int32)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            s = match if a[i - 1] == b[j - 1] else mismatch
            H[i, j] = max(0, H[i - 1, j - 1] + s, H[i - 1, j] + gap, H[i, j - 1] + gap)
    score = int(H.max())
    if score == 0:
        return 0, []
    i, j = np.unravel_index(np.argmax(H), H.shape)
    pairs = []
    while i > 0 and j > 0 and H[i, j] > 0:
        s = match if a[i - 1] == b[j - 1] else mismatch
        if H[i, j] == H[i - 1, j - 1] + s:
            pairs.append((i - 1, j - 1, a[i - 1] == b[j - 1]))
            i, j = i - 1, j - 1
        elif H[i, j] == H[i - 1, j] + gap:
            i -= 1
        else:
            j -= 1
    return score, pairs[::-1]


@dataclass
class WordFeedback:
    word: str
    canonical_ipa: str
    match_ratio: float  # 0..1 share of expected sounds found in the recognized speech
    status: str         # good / unclear / mispronounced
    missing_sounds: List[str] = field(default_factory=list)


@dataclass
class IPAMatchResult:
    similarity: float  # normalized SW score in 0..1
    words: List[WordFeedback]


def ipa_match_score(transcript: str, recognized_ipa: str) -> IPAMatchResult:
    canon_words = canonical_ipa_by_word(transcript)
    canon_flat: List[str] = []
    owner: List[int] = []  # word index per canonical symbol
    for wi, (_, ph) in enumerate(canon_words):
        canon_flat += ph
        owner += [wi] * len(ph)
    rec = _clean_ipa(recognized_ipa)

    if not canon_flat or not rec:
        return IPAMatchResult(0.0, [])

    score, pairs = smith_waterman(canon_flat, rec)
    similarity = min(1.0, score / (2 * len(canon_flat)))  # 2 = match reward

    matched = {i for i, _, ok in pairs if ok}
    feedback = []
    for wi, (word, ph) in enumerate(canon_words):
        idx = [k for k, o in enumerate(owner) if o == wi]
        if not idx:
            continue
        ratio = sum(1 for k in idx if k in matched) / len(idx)
        status = "good" if ratio >= 0.85 else "unclear" if ratio >= 0.55 else "mispronounced"
        missing = [canon_flat[k] for k in idx if k not in matched]
        feedback.append(WordFeedback(word, "".join(ph), round(ratio, 2), status, missing))
    return IPAMatchResult(round(similarity, 3), feedback)


# --------------------------------------------------------------------------- #
# 3. LLM scoring with reasoning
# --------------------------------------------------------------------------- #
'''
def llm_assess(description: dict, model: str = "gemini-3.5-flash-lite", retries: int = 3) -> dict:
    from openai import OpenAI


    client = OpenAI()  # reads OPENAI_API_KEY

    msg = PROMPT + json.dumps(description, ensure_ascii=False)
    last_err = None
    for _ in range(retries):
        try:
            r = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": msg}],
                response_format={"type": "json_object"},
            )
            out = json.loads(r.choices[0].message.content)
            acc, flu = float(out["Accuracy"]), float(out["Fluency"])
            if 1 <= acc <= 5 and 1 <= flu <= 5:
                return {"accuracy": acc, "fluency": flu, "reasoning": out.get("Reasoning", "")}
        except Exception as e:  # noqa: BLE001
            last_err = e  # paper: re-run until a validly formatted answer is returned
    raise RuntimeError(f"LLM did not return a valid result: {last_err}")
'''

def llm_assess(description: dict, model: str = "gemini-3.5-flash-lite", retries: int = 3) -> dict:
    ####from openai import OpenAI
    from langchain_google_genai import ChatGoogleGenerativeAI

    ####client = OpenAI()  # reads OPENAI_API_KEY
    client = ChatGoogleGenerativeAI(
        model=model,                                  # model name yahan jaata hai, invoke mein nahi
        temperature=0,                                # same input pe stable score
        response_mime_type="application/json",        # Gemini ka JSON mode
    )                                                 # key GOOGLE_API_KEY env variable se padhta hai

    msg = PROMPT + json.dumps(description, ensure_ascii=False)
    last_err = None
    for _ in range(retries):
        try:
            r = client.invoke(msg)                    # OpenAI ke chat.completions.create ki jagah

            # newer versions mein content kabhi list hota hai, isliye dono handle kiye
            text = r.content
            if isinstance(text, list):
                text = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in text)
            text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()

            out = json.loads(text)
            acc, flu = float(out["Accuracy"]), float(out["Fluency"])
            if 1 <= acc <= 5 and 1 <= flu <= 5:
                return {"accuracy": acc, "fluency": flu, "reasoning": out.get("Reasoning", "")}
        except Exception as e:  # noqa: BLE001
            last_err = e  # paper: re-run until a validly formatted answer is returned
    raise RuntimeError(f"LLM did not return a valid result: {last_err}")


# --------------------------------------------------------------------------- #
# 4. Score fusion
# --------------------------------------------------------------------------- #
def fuse_accuracy(llm_acc_1to5: float, sw_similarity_0to1: float) -> float:
    """
    Paper: average of min-max normalized LLM score and normalized SW score.
    For a single utterance there is no test set to min-max over, so we use the
    fixed ranges (LLM: 1..5, SW: 0..1). For a batch use `fuse_accuracy_batch`.
    """
    llm_norm = (llm_acc_1to5 - 1) / 4
    return round(1 + 4 * (llm_norm + sw_similarity_0to1) / 2, 2)


def _minmax(x: np.ndarray) -> np.ndarray:
    rng = x.max() - x.min()
    return (x - x.min()) / rng if rng > 0 else np.zeros_like(x)


def fuse_accuracy_batch(llm_scores: List[float], sw_scores: List[float]) -> List[float]:
    """Exact paper formulation when you score a whole dataset / class at once."""
    a = _minmax(np.asarray(llm_scores, dtype=float))
    b = _minmax(np.asarray(sw_scores, dtype=float))
    return list(np.round(1 + 4 * (a + b) / 2, 2))


# --------------------------------------------------------------------------- #
# 5. Public API
# --------------------------------------------------------------------------- #
@dataclass
class Report:
    accuracy: float
    fluency: Optional[float]
    llm_accuracy: Optional[float]
    ipa_match_similarity: float
    transcript: str
    llm_reasoning: str
    word_feedback: List[WordFeedback]
    tips: List[str]
    cues: dict

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, ensure_ascii=False)


def make_tips(words: List[WordFeedback]) -> List[str]:
    tips = []
    for w in words:
        if w.status == "mispronounced":
            tips.append(f"'{w.word}' sounded different from the standard pronunciation "
                        f"/{w.canonical_ipa}/ - practise it slowly, then in a sentence.")
        elif w.status == "unclear":
            tips.append(f"'{w.word}' was partly unclear (target /{w.canonical_ipa}/); "
                        "check the sounds: " + " ".join(w.missing_sounds))
    return tips[:8] or ["Great job - no clear pronunciation problems found."]


def assess(audio_path: str, describer: AcousticDescriber, use_llm: bool = True,
           llm_model: str = "gemini-3.5-flash-lite") -> Report:
    cues = describer.describe(audio_path)
    match = ipa_match_score(cues["Transcript"], cues["Phonemes_IPA"])

    if use_llm:
        llm = llm_assess(cues, model=llm_model)
        accuracy = fuse_accuracy(llm["accuracy"], match.similarity)
        fluency, llm_acc, reasoning = llm["fluency"], llm["accuracy"], llm["reasoning"]
    else:  # offline mode: only IPA match scoring (still the paper's strongest non-LLM signal)
        accuracy = round(1 + 4 * match.similarity, 2)
        fluency, llm_acc, reasoning = None, None, "(LLM disabled)"

    return Report(accuracy, fluency, llm_acc, match.similarity, cues["Transcript"],
                  reasoning, match.words, make_tips(match.words), cues)


def main():
    ap = argparse.ArgumentParser(description="TextPA pronunciation assessment")
    ap.add_argument("audio", help="path to wav/mp3/flac file")
    ap.add_argument("--whisper", default="medium.en",
                    help="tiny.en/base.en/small.en/medium.en/large-v3 (paper: large-v3-en)")
    ap.add_argument("--llm", default="gpt-4o-mini")
    ap.add_argument("--no-llm", action="store_true", help="IPA match scoring only")
    ap.add_argument("--no-charsiu", action="store_true")
    ap.add_argument("--json", action="store_true", help="print raw JSON")
    args = ap.parse_args()

    describer = AcousticDescriber(args.whisper, use_charsiu=not args.no_charsiu)
    rep = assess(args.audio, describer, use_llm=not args.no_llm, llm_model=args.llm)

    if args.json:
        print(rep.to_json())
        return
    print(f"\nTranscript : {rep.transcript}")
    print(f"Accuracy   : {rep.accuracy} / 5")
    if rep.fluency is not None:
        print(f"Fluency    : {rep.fluency} / 5")
    print(f"IPA match  : {rep.ipa_match_similarity:.2f}")
    print(f"\nLLM feedback:\n{rep.llm_reasoning}\n")
    print("Word-level:")
    for w in rep.word_feedback:
        print(f"  {w.word:<12} /{w.canonical_ipa}/  {w.match_ratio:.2f}  {w.status}")
    print("\nTips:")
    for t in rep.tips:
        print(" -", t)


if __name__ == "__main__":
    main()
