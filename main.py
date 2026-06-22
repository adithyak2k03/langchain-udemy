from typing import List
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import json
from datetime import datetime
import pytz

load_dotenv()

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch


class JobPosting(BaseModel):
    """Schema for a single job posting"""
    job_title: str = Field(description="Title of the job posting")
    company_name: str = Field(description="Name of the company")
    location: str = Field(description="Location or remote status")
    url: str = Field(description="Direct URL to the job posting")
    why_it_matches: str = Field(description="One line on why this matches the candidate")


class AgentResponse(BaseModel):
    """Schema for agent response"""
    jobs: List[JobPosting] = Field(default_factory=list, description="List of 10 job postings found")


llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
tools = [TavilySearch(max_results=10)]
agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)


def get_ist_timestamp() -> str:
    ist = pytz.timezone("Asia/Kolkata")
    now = datetime.now(ist)
    return now.strftime("%Y-%m-%d_%H-%M-%S")


def main():
    print("Starting job search...")

    prompt = """
    You are a job search assistant. Search for exactly 10 job postings that match the following candidate profile and return direct links to each posting.

    CANDIDATE PROFILE:
    - Role: Backend Engineer / Python Developer
    - Years of Experience: 1.5 years
    - Primary Skills: Python, FastAPI, SQLAlchemy, REST APIs
    - Databases: PostgreSQL, MongoDB
    - Cloud: Google Cloud Platform (Cloud Run, Cloud Workflows), Docker
    - Secondary Skills: LangChain, RAG, Generative AI, React
    - Current Company: Wipro (product: NZDPU climate data platform)

    SEARCH INSTRUCTIONS:
    Search for job postings on LinkedIn, Naukri, Wellfound (AngelList), and career pages of well-known product/tech companies.

    Target these specific role titles:
    1. Backend Engineer - Python
    2. Python Developer (FastAPI or SQLAlchemy or GCP)
    3. Software Engineer - Backend (Cloud Native)
    4. API Developer - Python
    5. Backend Engineer - AI/LLM (entry to mid level)

    Filters:
    - Experience level: 1-3 years
    - Must require Python as primary language
    - Prefer roles that mention FastAPI, GCP, MongoDB, or LangChain
    - Location: Remote, Bangalore, Chennai, Hyderabad, or Pune (India-based)
    - Avoid roles where Java, C#, or .NET is mandatory

    For each job posting return:
    - job_title
    - company_name
    - location (location or remote status)
    - url (direct URL to the job posting)
    - why_it_matches (1 line on why it suits this candidate)

    Return exactly 10 jobs. Respond only with structured data, no extra commentary.
    """

    result = agent.invoke({"messages": HumanMessage(content=prompt)})

    # Extract structured jobs from response
    jobs_data = []
    if hasattr(result, "structured_response") and result.structured_response:
        jobs = result.structured_response.jobs
        jobs_data = [job.model_dump() for job in jobs]
    else:
        # Fallback: dump whatever came back as raw
        jobs_data = {"raw_response": str(result)}

    output = {
        "generated_at_ist": get_ist_timestamp().replace("_", " "),
        "total_jobs": len(jobs_data) if isinstance(jobs_data, list) else 0,
        "jobs": jobs_data
    }

    filename = f"job_search_results_{get_ist_timestamp()}.json"
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"Done. Results saved to: {filename}")
    print(f"Total jobs found: {output['total_jobs']}")


if __name__ == "__main__":
    main()