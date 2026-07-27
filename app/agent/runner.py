"""Builds and runs the identification agent."""

from __future__ import annotations

import asyncio
import logging

from agents import Agent, Runner

from app.agent.context import RunContext
from app.agent.prompts import SYSTEM_PROMPT, build_user_message
from app.agent.tools import ALL_TOOLS
from app.config import get_settings
from app.errors import AgentTimeoutError
from app.models import AgentFindings, PostMetadata, Status

logger = logging.getLogger(__name__)


def build_agent() -> Agent[RunContext]:
    settings = get_settings()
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

    findings = result.final_output
    if not isinstance(findings, AgentFindings):
        logger.error("agent returned unexpected output type: %r", type(findings))
        return AgentFindings(
            status=Status.NOT_IDENTIFIED,
            reason="The agent did not return a structured result.",
        )
    return findings
