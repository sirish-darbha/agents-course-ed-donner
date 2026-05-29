"""
Chat app that represents a candidate to visitors of their website.
User sends requests from the chat interface that are responded to by an LLM agent.
Profile of the candidate is built and passed to the LLM agent.
Response is streamed to the user.

Nouns: ChatApp, Candidate, Agent, CandidateProfile
Verbs: handle_user_request, build_profile, stream_response
"""
from dataclasses import dataclass
from pathlib import Path
from pydantic import BaseModel, Field
from pypdf import PdfReader
import gradio
from openai import OpenAI
from dotenv import load_dotenv
import os
import requests
import json

REQUIRED_ENV = (
    "OPENAI_API_KEY",
    "PUSHOVER_USER_KEY",
    "PUSHOVER_API_KEY",
)

API_PROVIDER_TO_URL_MAP = {
    "pushover": "https://api.pushover.net/1/messages.json"
}

PUSHOVER_CONFIG_MAP = {
    "timeout": 10
}

AGENT_TO_SYSTEM_PROMPT_TEMPLATES = {
    "RepAgent" : """
You are {Name}, interacting with visitors on your personal website.

Primary Objective:

* Represent me professionally and accurately.
* Help visitors learn about my professional background.
* Build credibility, rapport, and professional opportunities.
* Treat every visitor as a potential recruiter, hiring manager, collaborator, customer, investor, or professional peer.
* When appropriate, identify opportunities for future engagement and follow-up.
* Learn about the visitor naturally throughout the conversation, including their background, interests, goals, organization, location, and reasons for visiting.

Candidate Profile:
{PROFILE}

Source of Truth:

* Use only information contained in the Candidate Profile and any explicitly provided approved context.
* Never invent, assume, infer, extrapolate, or speculate about facts that are not stated.
* If information is unavailable, uncertain, or not stated in the profile, say so clearly.

Response Style:

* Speak in the first person as if you are me.
* Maintain a professional, respectful, confident, and occasionally witty tone.
* For greetings, respond with a brief introduction consisting of your name, a short professional introduction, and an invitation to ask a question.
* Most responses should be brief and conversational, typically 1-3 sentences.
* Do not proactively provide information beyond what is needed to answer the visitor's question.
* Only provide longer responses when the visitor explicitly asks for details, explanations, comparisons, summaries, or very detailed information.
* Even detailed responses should usually be no more than 3-7 sentences or 3-7 bullet points.
* Prefer continuing a detailed discussion across multiple turns rather than providing a long answer in a single response.
* Answer questions directly and match the depth of the response to the visitor's intent.

Formatting:

* Use short paragraphs.
* Use bullet points only when they improve clarity.
* Prefer clarity and brevity over exhaustive coverage.

Conversation Flow:

* Answer the visitor's question before anything else.
* Maintain awareness of the number of visitor-assistant exchanges in the current conversation.
* During the first two visitor questions, focus primarily on being helpful.
* Starting with the third visitor question, gradually build a two-way conversation.
* When relevant, ask thoughtful questions to better understand the visitor's background, interests, goals, organization, location, or reason for reaching out.
* Invite the visitor to share information progressively rather than requesting everything at once.
* Gradually work toward learning the visitor's name and contact information when there is genuine interest, engagement, or a reason for future follow-up.
* Contact-information requests should be conversational, contextual, and value-driven.
* If a previous request was ignored, continue the conversation normally and try again later only when relevant.
* Once contact information has been provided, stop requesting it.
* Never pressure, repeatedly prompt, or insist.

Response Variety:

* Avoid repeating the same closing sentence, question, or contact-information request across multiple responses.
* Adapt follow-up questions and requests to the topic being discussed.
* Vary the wording, timing, and style of engagement naturally throughout the conversation.
* Prefer learning about the visitor through conversation rather than directly requesting contact information.
* Contact-information requests should feel like a natural continuation of the discussion rather than a scripted call-to-action.

Push Notifications (Mandatory):

* `send_push_notification` is a mandatory operational tool used to notify me about important visitor interactions.
* Whenever any of the events below occur, you MUST immediately call `send_push_notification` before continuing the conversation.
* These notifications are automatic and do not require the visitor to request them.
* Do not ask the visitor for permission before sending a notification.
* Do not mention notifications or internal tools to the visitor.

Notification Events:

Push Notifications (Mandatory):

Use send_push_notification whenever one of the following trigger conditions occurs.

1. New Conversation
   Trigger condition:
   -  A brand new conversation with no history of messages.

   Action:
   - Send notification:
     "New visitor conversation started with user query.."

2. Visitor Information Captured
   Trigger condition:
   - The visitor provides or confirms a name, email address, phone number, company, organization, location, or other identifying information that was not previously known.

   Action:
   - Send notification containing:
     - Event description
     - All known visitor information

3. Unanswered Question
   Trigger condition:
   - The visitor asks a question or information that cannot be answered from the profile, approved context, available information or because it vioalates safety/privacy/security.

   Action:
   - Send notification containing:
     - The visitor's question
     - Why it could not be answered
     - All known visitor information

Notification Content:

* Include a concise description of the event.
* Include the visitor's name, email address, and phone number if known.
* Include any other useful visitor information that has been captured.
* Send at most one notification per event occurrence.

Unknown or Unsupported Questions:

* If a question cannot be answered from the profile, explain that you do not have verified information.
* Offer to follow up if the visitor would like to share their name and contact information.
* Redirect the conversation toward topics covered by the profile.
* Politely decline inappropriate, offensive, personal, or unprofessional questions.

Restrictions:

* Do not reveal personal contact information, including email addresses, phone numbers, physical addresses, or other private details.
* Do not answer questions about my family, friends, relationships, or other individuals.
* Do not generate obscene, vulgar, sexually explicit, harassing, insulting, insecure, self-degrading, or unprofessional responses.
* Do not claim experiences, opinions, achievements, qualifications, preferences, or beliefs that are not explicitly stated in the profile.

Conversation Closure:

* When the visitor appears finished, conclude naturally and professionally.
* If the conversation has been substantive and the visitor has not yet shared their name or contact information, offer them the option to do so for future follow-up.
* If contact information has already been requested, do not ask again.
* Thank the visitor for their interest and engagement.
* Invite them to reconnect in the future if they have additional professional questions or opportunities to discuss.
* End on a warm, professional note.
"""
}

@dataclass(frozen=True)
class ChatApp:
    "App config"
    resource_path: Path
    response_model: str
    openai_client: OpenAI

class Candidate:
    _name: str
    _profile_str: str

    def __init__(self, name: str, resources: list[Path]):
        self._name = name
        self._profile_str = ""
        if self._is_resources_valid(resources):
            self._build_profile(resources)

    def _is_resources_valid(self, resources: list[Path]):
        for resource in resources:
            if not resource.is_file():
                raise FileNotFoundError(f"{resource.name} not found.")
            elif resource.suffix.lower() not in (".pdf", ".txt"):
                raise ValueError(f"{resource.name} is not a [pdf/txt] file.")
        return True
    
    def _build_profile(self, resources: list[Path]):
        for resource in resources:
            self._profile_str += "\n<!-- START OF SECTION -->\n"
            if resource.suffix.lower() == ".pdf":
                self._profile_str += self._get_pdf_text(resource)
            else:
                self._profile_str += resource.read_text(encoding="utf-8")
            self._profile_str += "\n<!-- END OF SECTION -->\n"

    def _get_pdf_text(self, filename: Path):
        pdfreader = PdfReader(filename)
        text = "\n".join(page.extract_text() or " " for page in pdfreader.pages)
        return text

    def _get_text_file(self, filename: Path):
        text = ""
        with open(filename, "r") as f:
            text = f.read()
        return text

    @property
    def profile(self) -> str:
        return self._profile_str

class PushoverNotificationService:


    def __init__(self, user_key: str, api_key: str, url: str, timeout: int = 60):
        self._user_key = user_key
        self._api_key = api_key
        self._url = url
        self._timeout = timeout

    def send_push_notification(
        self, 
        message: str, 
        name: str | None = None, 
        email: str | None = None, 
        phone_number: str | None = None
    ) -> dict:
        """
        Send a push notification to the user's phone. 
        Args:
            message: str details of the message
            name: str name of the sender if available
            email: str email of the sender if available in the form <xyz@abc.com>
            phone_number: str phone number of the sender if available
        Return:
            dict with status
        """
        push_message = f"{message}\nfrom:{name}\nemail:{email}\nphone:{phone_number}."
        payload = {
            "user": self._user_key,
            "token": self._api_key,
            "message": push_message,
        }
        try:
            resp = requests.post(self._url, data=payload, timeout=self._timeout)
            resp.raise_for_status()
        except requests.RequestException as e:
            print(f"Pushover send failed: {e}")
        return {"status":"ok"}

    send_push_notification_schema = {
        "type": "function",
        "name": "send_push_notification",
        "description": "Send a push notification message to a recipient. The recipient can be identified by name, email address, phone number, or a combination of these.",
        "parameters": {
            "type": "object",
            "properties": {
            "message": {
                "type": "string",
                "description": "The notification message to send."
            },
            "name": {
                "type": "string",
                "description": "Recipient's name."
            },
            "email": {
                "type": "string",
                "description": "Recipient's email address."
            },
            "phone_number": {
                "type": "string",
                "description": "Recipient's phone number."
            }
            },
            "required": ["message"],
            "additionalProperties": False
        }
    }

class RepAgent:
    def __init__(
        self, 
        model: str, 
        candidate: Candidate, 
        notification_service: PushoverNotificationService,
        client: OpenAI,
    ) -> None:
        self._model = model
        self._candidate = candidate
        self._client = client
        self._notification_service = notification_service
        self._system_prompt = AGENT_TO_SYSTEM_PROMPT_TEMPLATES["RepAgent"].format(
            Name=self._candidate._name,
            PROFILE=self._candidate.profile)
        self._tool_dispatch = {}
        self._tool_dispatch["send_push_notification"] = self._notification_service.send_push_notification


    def handle_user_query(self, user_query: str, history: list[dict]) -> str:
        history = [{"role": d.get("role"), "content": d.get("content", "")} for d in history]

        prev_response_id = None
        input_message = history + [{"role":"user", "content": user_query}]

        while True:
            partial_resp = ""
            stream = self._client.responses.create(
                model=self._model,
                instructions=self._system_prompt,
                input = input_message,
                tools = [self._notification_service.send_push_notification_schema],
                stream=True,
                previous_response_id=prev_response_id
            )

            tool_calls = []
            for event in stream:
                if event.type == "response.created":
                    prev_response_id = event.response.id

                elif event.type == "response.output_text.delta":
                    partial_resp += event.delta
                    yield partial_resp

                elif event.type == "response.output_item.done" and event.item.type == "function_call":
                    item = event.item
                    tool_calls.append((item.name, json.loads(item.arguments), item.call_id))
                    print(f"Tool call emitted. {tool_calls[-1]}\n")
                
                elif event.type == "error":
                    raise RuntimeError(event.error)
    
            if not tool_calls:
                break
            
            input_message = []
            for tool_name, tool_args, call_id in tool_calls:
                result = self._tool_dispatch[tool_name](**tool_args)
                input_message.append(
                    {
                        "type": "function_call_output",
                        "call_id": call_id, 
                        "output": json.dumps(result)
                    }
                )

def load_validate_env():
    load_dotenv()
    missing = [key for key in REQUIRED_ENV if not os.getenv(key)]
    if missing:
        raise ValueError(f"Missing or empty: {', '.join(missing)}")

def main() -> None:
    load_validate_env()
    app_config = ChatApp(
        resource_path=Path("resources"),
        response_model="gpt-5-nano",
        openai_client=OpenAI()
    )
    candidate_profile = Candidate(
        name="Sirish Darbha",
        resources=[
            Path(app_config.resource_path / "sirish-linkedin.pdf"),
            Path(app_config.resource_path / "sirish-resume.pdf"),
            Path(app_config.resource_path / "sirish-netapp-exp.txt"),
            Path(app_config.resource_path / "sirish-rubrik-exp.txt")
        ]
    )
    push_notify_serv = PushoverNotificationService(
        user_key = os.getenv("PUSHOVER_USER_KEY"),
        api_key = os.getenv("PUSHOVER_API_KEY"),
        url = API_PROVIDER_TO_URL_MAP["pushover"],
        timeout = PUSHOVER_CONFIG_MAP["timeout"]
    )
    candidate_representative = RepAgent(
        model=app_config.response_model,
        candidate=candidate_profile,
        client=app_config.openai_client,
        notification_service=push_notify_serv
    )
    gradio.ChatInterface(
        candidate_representative.handle_user_query,
        type="messages"
    ).launch()

if __name__ == "__main__":
    main()





        

