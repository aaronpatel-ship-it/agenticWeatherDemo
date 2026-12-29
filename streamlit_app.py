import streamlit as st
from openai import RateLimitError

from main import ask

# Friendlier names for the tools in main.py
TOOL_NAMES = {
    "tavily_search_results_json": "Web search",
    "get_weather_data": "Weather lookup",
    "_Exception": "Badly formatted reply, so it tried again",
}

st.set_page_config(page_title="Search and weather agent", page_icon="🌦️")

st.title("🌦️ Search and weather agent")
st.write("Ask a question. The agent can search the web and check the current weather.")

# A form means the agent only runs when you press Ask, not on every keystroke
with st.form("question_form"):
    question = st.text_input(
        "Your question",
        placeholder="What's the weather in the capital of India?",
    )
    submitted = st.form_submit_button("Ask", type="primary")

if submitted and not question.strip():
    st.warning("Type a question first.")

elif submitted:
    try:
        with st.spinner("Working on it..."):
            result = ask(question)
    except RateLimitError:
        st.error("You've hit the model's free limit. Wait a minute and try again.")
        st.stop()

    st.subheader("Answer")
    st.write(result["output"])

    # Each step is a pair: what the agent decided to do, and what came back
    steps = result["intermediate_steps"]
    if steps:
        with st.expander("How the agent got there"):
            for number, (action, tool_result) in enumerate(steps, start=1):
                name = TOOL_NAMES.get(action.tool, action.tool)
                st.markdown(f"**{number}. {name}:** {action.tool_input}")
                st.write(tool_result)
