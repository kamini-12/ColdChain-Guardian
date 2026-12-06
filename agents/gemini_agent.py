
import os
import json

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

GEMINI_MODEL = "gemini-3.5-flash-lite"


def explain_investigation(root_cause, affected_batches, recovery_plan):
    """
    Generates a Gemini investigation report with limited retries
    and a request timeout.
    """

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY not found. Check your .env file."
        )

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=60000,
            retry_options=types.HttpRetryOptions(
                attempts=2,
                initial_delay=2.0,
                max_delay=5.0,
                exp_base=2.0,
                jitter=0.2
            )
        )
    )

    investigation_data = {
        "root_cause": root_cause,
        "affected_batches": affected_batches,
        "recovery_plan": recovery_plan
    }

    prompt = f"""
    You are an AI assistant for a cold-chain supply chain
    monitoring system called ColdChain Guardian.

    Analyse the following investigation results:

    {json.dumps(investigation_data, indent=2, default=str)}

    Provide:
    1. A simple explanation of what happened.
    2. Why the shipment may be at risk.
    3. Which batches need attention.
    4. Recommended next steps.

    Important:
    - Use only the supplied investigation data.
    - Do not invent sensor readings or facts.
    - Clearly mention uncertainty.
    - Do not make final decisions about product safety.
    - Keep the explanation clear and professional.
    """

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt
        )

        if not response.text:
            return "Gemini returned an empty response. Please try again."

        return response.text

    except Exception as error:
        error_message = str(error)

        if "503" in error_message or "UNAVAILABLE" in error_message:
            return (
                "Gemini is temporarily experiencing high demand. "
                "Your five-agent investigation is complete. "
                "Please wait a little and click Generate AI Report again."
            )

        if "429" in error_message or "RESOURCE_EXHAUSTED" in error_message:
            return (
                "Gemini API quota or rate limit reached. "
                "Please try again later."
            )

        if "timeout" in error_message.lower():
            return (
                "Gemini took too long to respond. "
                "Please try generating the report again."
            )

        return f"Gemini report could not be generated: {error_message}"
