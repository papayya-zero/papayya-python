"""`uvx papayya-wizard` — plan 73.

The wizard has no AI of its own. It installs papayya into the user's project,
connects to the user's own Papayya install, installs the agent skill, and hands
off to the user's coding agent; then it asks the server whether an item ran.
"""

__version__ = "0.1.0"

# The floor the wizard installs. It must be the first release that carries the
# agent skill, device login, and plan 72's skill text (plan 73 §Gate).
PAPAYYA_REQUIREMENT = "papayya>=0.3.0"
