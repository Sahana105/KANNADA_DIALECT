import os
from typing import List, Tuple

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI


# Load variables from a local .env file if present.
load_dotenv()


MODEL_NAME = "gpt-4o-mini"


def get_openai_client() -> OpenAI:
    """Create an OpenAI client using the API key from environment variables."""
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY was not found. Add it to your environment or .env file."
        )

    return OpenAI(api_key=api_key)


def parse_argument_sections(text: str) -> Tuple[List[str], List[str]]:
    """Split the model response into FOR and AGAINST argument lists."""
    for_arguments: List[str] = []
    against_arguments: List[str] = []
    current_section = None

    for raw_line in text.splitlines():
        line = raw_line.strip()

        if not line:
            continue

        upper_line = line.upper()
        if upper_line.startswith("FOR"):
            current_section = "for"
            continue
        if upper_line.startswith("AGAINST"):
            current_section = "against"
            continue

        cleaned_line = line.lstrip("-*1234567890. )(").strip()
        if not cleaned_line:
            continue

        if current_section == "for":
            for_arguments.append(cleaned_line)
        elif current_section == "against":
            against_arguments.append(cleaned_line)

    return for_arguments[:3], against_arguments[:3]


def generate_arguments(client: OpenAI, topic: str) -> Tuple[List[str], List[str]]:
    """Ask the model for simple arguments on both sides of the topic."""
    prompt = (
        f"Give 3 strong arguments FOR and 3 strong arguments AGAINST: {topic}. "
        "Keep it simple and clear.\n\n"
        "Format exactly like this:\n"
        "FOR:\n"
        "1. ...\n"
        "2. ...\n"
        "3. ...\n\n"
        "AGAINST:\n"
        "1. ...\n"
        "2. ...\n"
        "3. ..."
    )

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful debate assistant. Be clear, balanced, and concise.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.7,
    )

    content = response.choices[0].message.content or ""
    for_arguments, against_arguments = parse_argument_sections(content)

    if len(for_arguments) < 3 or len(against_arguments) < 3:
        raise ValueError("The AI response could not be parsed into clear FOR and AGAINST sections.")

    return for_arguments, against_arguments


def generate_counterargument(client: OpenAI, side: str, user_argument: str) -> str:
    """Generate a respectful counterargument to the user's point."""
    prompt = (
        f"User supports {side}. Their argument: {user_argument}. "
        "Respond with a strong counterargument. Be logical, slightly challenging, but respectful."
    )

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an AI debate partner. Give a direct counterargument in simple language. "
                    "Keep it respectful and under 150 words."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.8,
    )

    content = response.choices[0].message.content
    if not content:
        raise ValueError("The AI did not return a debate response.")

    return content.strip()


def show_argument_list(arguments: List[str], empty_message: str) -> None:
    """Display a list of arguments or a placeholder message."""
    if arguments:
        for index, argument in enumerate(arguments, start=1):
            st.markdown(f"{index}. {argument}")
    else:
        st.info(empty_message)


def main() -> None:
    st.set_page_config(page_title="AI Debate Partner", layout="centered")

    st.title("AI Debate Partner")
    st.write("Enter a debate topic, explore both sides, then let the AI challenge your view.")
    st.write("")

    if "for_arguments" not in st.session_state:
        st.session_state.for_arguments = []
    if "against_arguments" not in st.session_state:
        st.session_state.against_arguments = []
    if "ai_reply" not in st.session_state:
        st.session_state.ai_reply = ""

    topic = st.text_input("Enter a debate topic")

    if st.button("Generate Arguments", type="primary"):
        if not topic.strip():
            st.warning("Please enter a debate topic before generating arguments.")
        else:
            try:
                client = get_openai_client()
                with st.spinner("Generating arguments..."):
                    for_arguments, against_arguments = generate_arguments(client, topic.strip())

                st.session_state.for_arguments = for_arguments
                st.session_state.against_arguments = against_arguments
                st.session_state.ai_reply = ""
            except Exception as error:
                st.error(f"Could not generate arguments: {error}")

    st.write("")
    st.subheader("Arguments FOR")
    show_argument_list(
        st.session_state.for_arguments,
        "Arguments for the topic will appear here after you click Generate Arguments.",
    )

    st.write("")
    st.subheader("Arguments AGAINST")
    show_argument_list(
        st.session_state.against_arguments,
        "Arguments against the topic will appear here after you click Generate Arguments.",
    )

    st.write("")
    st.subheader("Debate With the AI")

    side = st.selectbox("Choose your side", ["For", "Against"])
    user_argument = st.text_area("Enter your argument", height=140)

    if st.button("Respond to me"):
        if not topic.strip():
            st.warning("Please enter a debate topic first.")
        elif not user_argument.strip():
            st.warning("Please enter your argument before asking the AI to respond.")
        else:
            try:
                client = get_openai_client()
                with st.spinner("Preparing a counterargument..."):
                    st.session_state.ai_reply = generate_counterargument(
                        client=client,
                        side=side,
                        user_argument=user_argument.strip(),
                    )
            except Exception as error:
                st.error(f"Could not generate a response: {error}")

    if st.session_state.ai_reply:
        st.write("")
        st.subheader("AI Counterargument")
        st.write(st.session_state.ai_reply)


if __name__ == "__main__":
    main()
