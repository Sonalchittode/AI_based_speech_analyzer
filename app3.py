"""Unified Streamlit app for grammar and pronunciation feedback.

Run from this folder:
    streamlit run app3.py
"""

import html
import json
import os

import streamlit as st
import whisper
from dotenv import load_dotenv

from audio import cleanup, to_wav, validate_audio
from grammer import grammer_cehcker
from textpa import AcousticDescriber, assess
from pause_corr_check import analyze_pauses


st.set_page_config(page_title="Speech Analyzer", page_icon="🎙️", layout="wide")

STATUS_COLOR = {"good": "#2e9e5b", "unclear": "#e0a100", "mispronounced": "#d64545"}

# Application settings stay in code; they are intentionally not shown in the UI.
WHISPER_MODEL = "base.en"
USE_CHARSIU = False
USE_PRONUNCIATION_LLM = False
OPENAI_MODEL = "gpt-4o-mini"
GOOGLE_MODEL = 'gemini-3.5-flash-lite'
RUN_GRAMMAR = True


APP_CSS = """
<style>
    .stApp {
        background: radial-gradient(circle at 8% 2%, #dff4ff 0, transparent 28%),
                    radial-gradient(circle at 92% 10%, #eee5ff 0, transparent 26%),
                    #f7f9fc;
    }
    .block-container { max-width: 1080px; padding-top: 2.75rem; padding-bottom: 3rem; }
    .hero {
        padding: 2.25rem 2.4rem;
        border-radius: 24px;
        color: #ffffff;
        background: linear-gradient(120deg, #173b6c 0%, #27679f 55%, #31a8a1 100%);
        box-shadow: 0 14px 30px rgba(21, 57, 102, 0.22);
        margin-bottom: 1.6rem;
    }
    .hero h1 { font-size: 2.35rem; margin: 0 0 0.45rem; letter-spacing: -0.04em; }
    .hero p { font-size: 1.05rem; margin: 0; opacity: 0.92; }
    .section-label { color: #173b6c; font-weight: 700; font-size: 1.1rem; margin: 0.3rem 0 0.75rem; }
    [data-testid="stTabs"] [data-baseweb="tab-list"] { gap: 0.55rem; }
    [data-testid="stTabs"] button {
        background: #ffffff; border: 1px solid #dbe5f0; border-radius: 12px 12px 0 0;
        padding: 0.65rem 1.15rem;
    }
    [data-testid="stTabs"] button[aria-selected="true"] { background: #e5f6f4; color: #126b69; }
    [data-testid="stFileUploader"] { background: #ffffff; border-radius: 14px; padding: 0.6rem; }
    [data-testid="stAudioInput"] { background: #ffffff; border-radius: 14px; padding: 0.4rem; }
    [data-testid="stButton"] button {
        width: 100%; border: 0; border-radius: 12px; padding: 0.7rem 1rem;
        color: #ffffff; background: linear-gradient(90deg, #176d85, #249c8f);
        font-weight: 700; font-size: 1rem; box-shadow: 0 7px 14px rgba(23, 109, 133, 0.18);
    }
    [data-testid="stMetric"] {
        background: #ffffff; border: 1px solid #e2eaf2; border-radius: 16px;
        padding: 1rem 1.1rem; box-shadow: 0 6px 18px rgba(29, 56, 90, 0.07);
    }
    [data-testid="stMetricLabel"] { color: #61738a; }
    h2, h3 { color: #173b6c; }
    .stAlert { border-radius: 12px; }
</style>
"""


@st.cache_resource(show_spinner="Loading pronunciation models (first run can take a while)...")
def get_describer(whisper_model: str, use_charsiu: bool) -> AcousticDescriber:
    """Load the expensive speech models once per Streamlit server."""
    return AcousticDescriber(whisper_model, use_charsiu=use_charsiu)


def grammar_text(result: object) -> str:
    """Support both LangChain AIMessage results and plain-string responses."""
    return str(getattr(result, "content", result))


def show_pronunciation(report) -> None:
    st.subheader("Pronunciation analysis")
    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("Accuracy", f"{report.accuracy} / 5")
    metric2.metric("Fluency", f"{report.fluency} / 5" if report.fluency is not None else "Not scored")
    metric3.metric("IPA match", f"{report.ipa_match_similarity:.0%}")

    st.markdown("**What the system heard**")
    st.info(report.transcript or "No speech was detected.")

    st.markdown("**Word-level feedback**")
    if report.word_feedback:
        chips = " ".join(
            "<span style='background:{color};color:white;padding:4px 10px;"
            "border-radius:14px;margin:2px;display:inline-block'>{word}</span>".format(
                color=STATUS_COLOR[item.status], word=html.escape(item.word)
            )
            for item in report.word_feedback
        )
        st.markdown(chips, unsafe_allow_html=True)
        st.caption("Green = good · yellow = unclear · red = needs practice")

    else:
        st.warning("No word-level pronunciation feedback could be generated.")

    if report.llm_reasoning and report.llm_accuracy is not None:
        with st.expander("Pronunciation scorer reasoning"):
            st.write(report.llm_reasoning)


load_dotenv()
st.markdown(APP_CSS, unsafe_allow_html=True)
st.markdown(
    """
    <section class="hero">
        <h1>🎙️ SpeakSmart</h1>
        <p>Upload or record English speech for clear grammar and pronunciation feedback.</p>
    </section>
    """,
    unsafe_allow_html=True,
)
st.markdown('<p class="section-label">1. Add your speech</p>', unsafe_allow_html=True)

record_tab, upload_tab = st.tabs(["Record", "Upload"])
with record_tab:
    recorded_audio = st.audio_input("Record your English speech")
with upload_tab:
    uploaded_audio = st.file_uploader("Upload an audio file", type=["wav", "mp3", "m4a", "ogg"])

audio = recorded_audio or uploaded_audio
if audio is not None:
    st.audio(audio)

if st.button("Analyze my speech", type="primary", disabled=audio is None):
    if USE_PRONUNCIATION_LLM and not os.getenv("OPENAI_API_KEY"):
        st.error("OpenAI pronunciation scoring is enabled in app3.py, but OPENAI_API_KEY is missing.")
        st.stop()

    wav_path = None
    try:
        validate_audio(audio)
        wav_path = to_wav(audio)
        with st.spinner("Transcribing and analysing pronunciation..."):
            describer = get_describer(WHISPER_MODEL, USE_CHARSIU)
            # report = assess(wav_path, describer, use_llm=USE_PRONUNCIATION_LLM, llm_model=OPENAI_MODEL)
            report = assess(wav_path, describer, use_llm=USE_PRONUNCIATION_LLM, llm_model=GOOGLE_MODEL)

        # segments, _ = whisper.transcribe(wav_path, word_timestamps=True)
        # words = [w for seg in segments for w in (seg.words or [])]
        #
        # pause_result = analyze_pauses(words)
        # print(pause_result)

        st.session_state["speech_report"] = report
        st.session_state.pop("grammar_result", None)

        if RUN_GRAMMAR:
            with st.spinner("Checking grammar..."):
                st.session_state["grammar_result"] = grammar_text(grammer_cehcker(report.transcript))
    except ValueError as error:
        st.error(str(error))
    except Exception as error:  # Display app errors without exposing a full server traceback.
        st.error(f"Analysis failed: {error}")
    finally:
        if wav_path:
            cleanup(wav_path)

report = st.session_state.get("speech_report")
if report:
    st.divider()
    st.markdown('<p class="section-label">2. Your feedback</p>', unsafe_allow_html=True)
    if st.session_state.get("grammar_result"):
        st.subheader("Grammar correction")
        st.write(st.session_state["grammar_result"])
    elif RUN_GRAMMAR:
        st.info("Grammar analysis did not return a result.")

    show_pronunciation(report)

    export = json.loads(report.to_json())
    if st.session_state.get("grammar_result"):
        export["grammar_feedback"] = st.session_state["grammar_result"]
    st.download_button(
        "Download analysis (JSON)",
        data=json.dumps(export, indent=2, ensure_ascii=False),
        file_name="speech_analysis.json",
        mime="application/json",
    )

# segments, _ = whisper.transcribe(wav_path, word_timestamps=True)
# words = [w for seg in segments for w in (seg.words or [])]

