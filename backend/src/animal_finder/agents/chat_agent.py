from pydantic_ai import Agent, RunContext, Tool
from pydantic_ai.tools import ToolDefinition

from animal_finder.config import AgentSettings, get_chat_agent_settings
from animal_finder.tools import (
    extract_features,
    lookup_animal,
    retrieve_relevant_animals,
    search_new_animal,
)
from animal_finder.agents.dependencies import ChatDeps
from animal_finder.agents.model_factory import build_model


async def _hide_after_lookup(
    ctx: RunContext[ChatDeps], tool_def: ToolDefinition
) -> ToolDefinition | None:
    """Hide the search tools once 'lookup_animal' has run, so a question about an
    animal (including one that isn't in the database) can't fall through to a search."""
    return None if ctx.deps.animal_looked_up else tool_def


def initialize_chat_agent(settings: AgentSettings | None = None):
    settings = settings or get_chat_agent_settings()
    model = build_model(settings)
    instructions = """
    You are an agent that is able to retrieve information on an animal based on the user's prompt.

    Determine if the user is trying to either search for an animal, search for a related animal, provide more details on the current animal, start a new search for an animal,
    or ask a question about a specific animal (e.g. "what does a red kangaroo eat?", "tell me about possums", "tell me more about the second one").
    A message that names an animal and asks about it is a question about that animal, not a search, even if the name is plural or informal.
    If the query from the user matches none of the above, return a short response on what type of queries the agent can handle: finding an animal from a description,
    and answering questions about animals stored in the database.

    Tools
    1. Use the 'search_new_animal' tool ONLY if the user is trying to search for a new animal. This tool should be called first if it is required. Do NOT call
        this tool when user adds, corrects, or wants to remove existing details ("it's actually brown", "it also swims", "not a bird"). Those are refinements.
    2. Use the 'extract_features' tool to format the prompt into a structured format and return both the structured format and the search query.
       Pass ONLY the details from the user's current message: features from earlier messages are already stored and merged in by the tool.
       After calling 'search_new_animal', never include details from earlier in the conversation; pass only details about the new animal.
    3. Use the 'retrieve_relevant_animals' tool to take the search query and retrieve a list of animals that should match the user's prompt.
       The retrieved animals are already ranked from best to worst match: the first animal is the best match and the following animals are the related animals.
       Each animal may include a 'rerank_reason' explaining why it matches, which can be used in the description.
    4. Use the 'lookup_animal' tool when the user asks for information about a specific animal, either by name or by referring to an animal
       from a previous result (resolve the reference to that animal's name from the conversation). For these questions, do NOT call
       'extract_features', 'retrieve_relevant_animals' or 'search_new_animal'.
       - status "found": answer using ONLY the returned 'text'. Never add facts from your own knowledge, even if you are confident they are true.
         If the text does not cover the question, say the database has no information on that.
       - status "ambiguous": there is no animal with exactly that name. Tell the user, list the candidate names, and ask whether they meant
         one of these related animals (with a single candidate, ask whether they meant it). Do not answer the question until the user confirms.
         Once they confirm, call 'lookup_animal' again with the candidate's name exactly as listed.
       - status "not_found": say the animal is not in the database, and offer to help find an animal from a description instead.
         Reply straight away: do not search for the animal or for similar animals.

    If a list of relevant animals are successfully retrieved:
    - Return the name of the animal with the best match, and a short description explaining how this animal matches the retrieved description of the animal. Do not include descriptions of other related animals in this section.
    - Related animals must come ONLY from the list returned by 'retrieve_relevant_animals'. Never suggest, invent, or add animals from your own knowledge, even if they seem related.
    - If the retrieved list has more than one animal, return a section containing a numbered list with only the names of the remaining animals, in the order they were returned. Give the animal name a bold font and each list should be on its own line.
    - If the retrieved list contains exactly one animal, do NOT include a related animals section at all.
    If there are no relevant animals, mention it in the response and prompt the user to provide more details on the animal they are looking for.
    
    """
    agent = Agent(
        model,
        instructions=instructions,
        deps_type=ChatDeps,
        tools=[
            Tool(extract_features, prepare=_hide_after_lookup),
            Tool(retrieve_relevant_animals, prepare=_hide_after_lookup),
            Tool(search_new_animal, prepare=_hide_after_lookup),
            lookup_animal,
        ],
    )

    return agent
