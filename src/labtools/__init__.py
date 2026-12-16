"""Agentic Lab's tools: plain Python functions, no agent framework imports.

Each function's signature and docstring are its tool definition. Any harness can use them:
the MolAgent runtime (runtime.agent) binds them directly, and the desk harness reaches them
through the MCP server (labtools.mcp_server).

    CORE_TOOLS    always visible to the agent: lab state (protocols, projects, memory, bench), search over
                  the lab's information sources (labtools.sources), and code
    SKILL_TOOLS   visible only after a skill that lists them (SKILL.md metadata.include_tools)
                  has been read
    HUMAN_TOOLS   decisions reserved for the researcher; never given to an agent
"""

from labtools.bench import get_observer_vision_state
from labtools.evolution import list_skill_proposals, propose_skill_update, review_skill_proposal
from labtools.execution import run_python, run_skill_script
from labtools.figures import generate_figure
from labtools.literature import fetch_pubmed_abstracts
from labtools.memory import capture_ar_session, compare_to_lab, search_lab_memory, store_lab_memory, sync_lab_memory
from labtools.projects import create_project, list_projects, read_project, update_project_protocol
from labtools.protocols import activate_protocol, list_protocols, read_protocol, save_protocol
from labtools.sources import search_sources
from labtools.web import fetch_url, read_document

CORE_TOOLS = [
    list_protocols, read_protocol, save_protocol, activate_protocol,
    list_projects, read_project, create_project, update_project_protocol,
    search_lab_memory, store_lab_memory,
    search_sources, fetch_pubmed_abstracts, read_document, fetch_url,
    run_python,
    get_observer_vision_state,
]
SKILL_TOOLS = [
    run_skill_script,
    sync_lab_memory, capture_ar_session, compare_to_lab,
    generate_figure,
    propose_skill_update, list_skill_proposals,
]
HUMAN_TOOLS = [review_skill_proposal]

__all__ = ["CORE_TOOLS", "SKILL_TOOLS", "HUMAN_TOOLS",
           *(f.__name__ for f in CORE_TOOLS + SKILL_TOOLS + HUMAN_TOOLS)]
