"""
Gemini LLM wrapper using the google-generativeai legacy SDK.
This works with the package version you currently have (google-generativeai 0.x).
"""

import os
import google.generativeai as genai


def configure_client(api_key: str):
    """
    Configure the Gemini client using the correct environment variable.
    Works with legacy SDK: google.generativeai
    """

    if not api_key:
        raise ValueError("API key is empty. Provide GEMINI_API_KEY.")

    # Correct environment variable name
    os.environ["GEMINI_API_KEY"] = api_key

    # Configure the SDK
    genai.configure(api_key=api_key)


def generate_answer_from_context(context: str, question: str, model: str = "models/gemini-1.5-flash"):
    """
    Generate an answer using ONLY the provided context.
    """

    prompt = (
        "Answer the question strictly using ONLY the context provided below.\n"
        "If the answer is not in the context, reply: 'The context does not contain the answer.'\n\n"
        f"Context:\n{context}\n\n"
        f"Question:\n{question}\n\n"
        "Answer:\n"
    )

    # Legacy SDK call (this matches your installed version)
    response = genai.generate_text(
        model=model,
        prompt=prompt,
        temperature=0.2,
    )

    # Safety check
    if hasattr(response, "result") and response.result:
        return response.result.strip()

    if hasattr(response, "text") and response.text:
        return response.text.strip()

    return "LLM returned no text."
