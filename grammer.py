from langchain_google_genai import GoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate

load_dotenv()

def grammer_cehcker(transcript):
    llm = GoogleGenerativeAI(model="gemini-3.5-flash-lite")
    template = PromptTemplate(
        template="""Correct the following speech transcription.

            Fix grammatical errors, spelling mistakes, and sentence structure.
            Preserve the original meaning.
            Do not add information that was not spoken.
            
            Original transcription:
            {input}

            Return only this format. Do not add an error count, explanation,
            or any extra text.

            Your speech text:
            [the original transcription]

            Mistakes:
            - [mistake] → [corrected form]
            (Use one line per mistake. If there are no mistakes, write: - None)

            Corrected sentence:
            [corrected text]
            """,
        input_variables=['input']
    )
    prompt = template.invoke({
        'input': transcript
    })

    result = llm.invoke(prompt)

    return result
