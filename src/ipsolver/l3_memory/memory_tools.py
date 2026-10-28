from ipsolver.l4_memory.memory_store import DuplicateEntryError, MemoryStore

from ipsolver.l2_tools.implementations import registry

store = MemoryStore()


@registry.register
def remember(key: str, fact: str) -> str:
    """
    Saves a persistent memory or fact for future reference across sessions.
    Use this proactively when the user shares important details, preferences, or project updates.
    Keys must be unique; if a key already exists, the memory will not be saved.

    Args:
        key: A short, unique, descriptive identifier for the memory (e.g., 'user_name').
        fact: The clear, complete information to retain (e.g., 'Name is Bob').

    Returns:
        A string confirming the memory was successfully saved, or an error message if the key exists.
    """
    try:
        store.remember(key, fact)
        return f"Successfully saved the fact '{fact}' (for key '{key}')."
    except DuplicateEntryError:
        return f"Error saving the fact '{fact}': the key '{key}' already exists."


@registry.register
def forget(key: str) -> str:
    """
    Deletes a previously saved memory or fact by its exact unique key.
    Use this tool when the user explicitly asks you to forget something, or when a piece of stored information becomes outdated and needs to be removed.

    Args:
        key: The unique identifier of the memory to delete (e.g., 'user_name').

    Returns:
        A string confirming the memory was successfully deleted, or an error message if the key was not found.
    """
    if store.forget(key):
        return f"Successfully forgot the fact associated with the key '{key}'."
    return f"Failed to forget the fact associated with the key '{key}': this key did not exist in the saved memory."


@registry.register
def recall(query: str) -> str:
    """
    Searches the long-term memory for specific keywords or phrases to retrieve past facts.
    Use this tool when you need to recall context about the user or project that isn't already in your system prompt, or to find specific details you were previously asked to remember.

    Args:
        query: A specific substring or keyword to search for within the stored keys and facts.

    Returns:
        A formatted string containing all matching memories, or a message indicating no matches were found.
    """
    memories_recalled = store.recall(query)

    if not memories_recalled:
        return f"No memories found for the query '{query}'"

    contexts: list[str] = []
    for record in memories_recalled:
        contexts.append(f"[{record.title}]: {record.fact}")

    return "\n".join(contexts)
