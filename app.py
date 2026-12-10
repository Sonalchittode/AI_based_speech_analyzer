"""
Streamlit UI for TextPA pronunciation assessment.
Run:  streamlit run app.py      (keep this file in the same folder as textpa.py)
"""

import os
import tempfile

import pandas as pd
import streamlit as st

from textpa import AcousticDescriber, assess

st.set_page_config(page_title="TextPA Pronunciation Coach", page_icon="🎙️", layout="wide")

STATUS_COLOR = {"good": "#2e9e5b", "unclear": "#e0a100", "mispronounced": "#d64545"}


# ----------------------------- model loading ------------------------------ #
@st.cache_resource(show_spinner="Models load ho rahe hain (pehli baar slow hoga)...")
def get_describer(whisper_model: str, use_charsiu: bool) -> AcousticDescriber:
    return AcousticDescriber(whisper_model, use_charsiu=use_charsiu)


# -------------------------------- sidebar --------------------------------- #
with st.sidebar:
    st.header("Settings")
    whisper_model = st.selectbox(
        "Whisper model",
        ["tiny.en", "base.en", "small.en", "medium.en", "large-v3"],
        index=2,
        help="Bada model = better transcript, par CPU pe slow. Paper: large-v3-en.",
    )
    use_charsiu = st.checkbox(
        "Charsiu (CMU phones + pauses)", value=False,
        help="CHARSIU_PATH set hona chahiye. Off ho to pauses Whisper timestamps se aate hain.",
    )
    use_llm = st.checkbox("LLM scoring + reasoning", value=True,
                          help="Off = sirf IPA match scoring (API key nahi chahiye).")
    llm_model = st.text_input("LLM model", "gemini-3.5-flash-lite", disabled=not use_llm)
    api_key = st.text_input("OpenAI API key", type="password", disabled=not use_llm,
                            value=os.environ.get("OPENAI_API_KEY", ""))
    st.caption("Method: Chen, Ma, Hirschberg - *Read to Hear* (arXiv:2509.14187)")

# --------------------------------- main ----------------------------------- #
st.title("🎙️ TextPA Pronunciation Coach")
st.write("Audio record karo ya upload karo. System accuracy, fluency aur word-level feedback dega.")

tab_rec, tab_up = st.tabs(["Record", "Upload"])
with tab_rec:
    rec = st.audio_input("Kuch English bolo (10-20 sec best hai)")
with tab_up:
    up = st.file_uploader("Audio file", type=["wav", "mp3", "flac", "m4a", "ogg"])

audio = rec or up
if audio is not None:
    st.audio(audio)

if st.button("Assess pronunciation", type="primary", disabled=audio is None):
    if use_llm:
        if not api_key:
            st.error("LLM scoring ke liye OpenAI API key chahiye (ya sidebar mein LLM off karo).")
            st.stop()
        os.environ["OPENAI_API_KEY"] = api_key

    suffix = os.path.splitext(getattr(audio, "name", "") or "")[1] or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(audio.getvalue())
        path = f.name

    try:
        describer = get_describer(whisper_model, use_charsiu)
        with st.spinner("Analyze ho raha hai..."):
            report = assess(path, describer, use_llm=use_llm, llm_model=llm_model)
        st.session_state["report"] = report
    except Exception as e:  # noqa: BLE001
        st.error(f"Error: {e}")
    finally:
        os.unlink(path)

report = st.session_state.get("report")
if report:
    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy (final)", f"{report.accuracy} / 5")
    c2.metric("Fluency", f"{report.fluency} / 5" if report.fluency is not None else "n/a")
    c3.metric("IPA match", f"{report.ipa_match_similarity:.0%}")

    st.subheader("What the system heard")
    st.info(report.transcript or "(empty)")

    st.subheader("Word-by-word feedback")
    if report.word_feedback:
        chips = " ".join(
            f"<span style='background:{STATUS_COLOR[w.status]};color:white;padding:4px 10px;"
            f"border-radius:14px;margin:2px;display:inline-block'>{w.word}</span>"
            for w in report.word_feedback
        )
        st.markdown(chips, unsafe_allow_html=True)
        st.caption("🟢 good   🟡 unclear   🔴 mispronounced")

        # st.dataframe(
        #     pd.DataFrame([{
        #         "Word": w.word,
        #         "Target (IPA)": f"/{w.canonical_ipa}/",
        #         "Match": f"{w.match_ratio:.0%}",
        #         "Status": w.status,
        #         "Missing sounds": " ".join(w.missing_sounds),
        #     } for w in report.word_feedback]),
        #     hide_index=True, use_container_width=True,
        # )

    else:
        st.warning("Koi word detect nahi hua.")

    # st.subheader("Tips")
    # for t in report.tips:
    #     st.markdown(f"- {t}")   

    if report.llm_reasoning and report.llm_accuracy is not None:
        st.subheader("LLM reasoning")
        st.write(report.llm_reasoning)
        st.caption(f"LLM raw accuracy: {report.llm_accuracy} / 5 "
                   "(final accuracy = LLM score aur IPA match ka average)")

    with st.expander("Text descriptions sent to the LLM (paper's 'textual acoustic cues')"):
        st.json(report.cues)
    st.download_button("Download report (JSON)", report.to_json(),
                       file_name="pronunciation_report.json", mime="application/json")

