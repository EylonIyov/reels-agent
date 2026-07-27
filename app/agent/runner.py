"""Builds and runs the identification agent."""

from __future__ import annotations

import asyncio
import logging

from agents import Agent, Runner, set_default_openai_key
from agents.exceptions import UserError

from app.agent.context import RunContext
from app.agent.prompts import SYSTEM_PROMPT, build_user_message
from app.agent.tools import ALL_TOOLS
from app.config import get_settings
from app.errors import AgentTimeoutError, AnalyzerError, ConfigurationError
from app.models import AgentFindings, PostMetadata, Status

logger = logging.getLogger(__name__)


def _unwrap_analyzer_error(exc: BaseException) -> AnalyzerError | None:
    """Walk the __cause__/__context__ chain looking for one of our typed errors."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, AnalyzerError):
            return current
        current = current.__cause__ or current.__context__
    return None

_credentials_configured = False


def configure_sdk_credentials() -> None:
    """Hand our key to the Agents SDK.

    The SDK builds its own default client straight from ``os.environ``, but we load
    config through pydantic-settings from ``.env`` — so without this the SDK sees no
    credentials even though ``settings.openai_api_key`` is populated.
    """
    global _credentials_configured
    if _credentials_configured:
        return

    api_key = get_settings().openai_api_key
    if not api_key:
        raise ConfigurationError("OPENAI_API_KEY is not set.")

    set_default_openai_key(api_key)
    _credentials_configured = True


def build_agent() -> Agent[RunContext]:
    settings = get_settings()
    configure_sdk_credentials()
    return Agent[RunContext](
        name="Attraction Identifier",
        instructions=SYSTEM_PROMPT,
        model=settings.agent_model,
        tools=ALL_TOOLS,
        output_type=AgentFindings,
    )


async def run_agent(metadata: PostMetadata, run_context: RunContext) -> AgentFindings:
    """Run the agent loop and return its structured findings.

    Never raises on a failed identification — an unidentifiable video is a legitimate
    outcome, so it comes back as ``status: not_identified`` rather than an exception.
    """
    settings = get_settings()
    agent = build_agent()

    try:
        async with asyncio.timeout(settings.agent_timeout_seconds):
            result = await Runner.run(
                agent,
                build_user_message(metadata),
                context=run_context,
                max_turns=settings.max_agent_turns,
            )
    except TimeoutError as exc:
        raise AgentTimeoutError(
            f"Analysis exceeded {settings.agent_timeout_seconds}s."
        ) from exc
    except UserError as exc:
        # The SDK rewraps anything a tool raises as UserError, which would flatten our
        # typed errors into a generic 500. Recover the original so the API still returns
        # the right status code and error code.
        original = _unwrap_analyzer_error(exc)
        if original is not None:
            raise original from exc
        raise

    findings = result.final_output
    if not isinstance(findings, AgentFindings):
        logger.error("agent returned unexpected output type: %r", type(findings))
        return AgentFindings(
            status=Status.NOT_IDENTIFIED,
            reason="The agent did not return a structured result.",
        )
    return findings
