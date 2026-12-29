import os
import certifi
import requests

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_openai import ChatOpenAI
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain import hub
from langchain.agents import create_react_agent, AgentExecutor
from langchain.tools import tool
import requests

load_dotenv(override=True)

class GeminiChat(ChatOpenAI):
    """Removes two settings newer Gemini models don't use."""
    @property
    def _default_params(self):
        params = super()._default_params
        params.pop("n", None)
        params.pop("temperature", None)
        return params

llm = GeminiChat(
    model="gemini-3.5-flash-lite",
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    api_key=os.environ["GEMINI_API_KEY"]
)

os.environ["SSL_CERT_FILE"]=certifi.where()
load_dotenv()

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

search_tool = TavilySearchResults(max_results=2)

@tool
def get_weather_data(city: str) -> str:
    """Get the current weather for a given city."""

    places = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1},
        timeout=10,
    ).json().get("results")

    if not places:
        return f"Couldn't find a place called {city}."

    place = places[0]

    response = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "current": "temperature_2m,apparent_temperature,relative_humidity_2m,precipitation,wind_speed_10m",
            "timezone": "auto",
        },
        timeout=10,
    )
    response.raise_for_status()
    now = response.json()["current"]

    return (
        f"{place['name']}, {place.get('country', '')}: "
        f"{now['temperature_2m']}°C (feels like {now['apparent_temperature']}°C), "
        f"humidity {now['relative_humidity_2m']}%, "
        f"precipitation {now['precipitation']} mm, "
        f"wind {now['wind_speed_10m']} km/h"
    )

prompt = hub.pull("hwchase17/react")
tools = [search_tool,get_weather_data]

agent = create_react_agent(
    llm=llm,
    tools=tools,
    prompt=prompt # type: ignore
)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    max_iterations=8,                # stops it looping and using up your free requests
    handle_parsing_errors=True,      # lets it retry if the model's reply is badly formatted
    return_intermediate_steps=True,  # lets the front end show which tools were used
)

def ask(question: str) -> dict:
    """Send a question to the agent. Returns its answer and the steps it took."""
    return agent_executor.invoke({"input": question})


# Only runs when you run "python main.py", not when Streamlit imports this file
if __name__ == "__main__":
    result = ask("Find the capital of India and then find its current weather.")
    print(result["output"])