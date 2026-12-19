"""Error taxonomy: transient errors are retried by the engine, everything else fails the node."""


class AgentflowError(Exception):
    """Base class."""


class TransientError(AgentflowError):
    """A failure that may succeed on retry (rate limit, timeout, flaky tool, injected chaos)."""


class AgentError(AgentflowError):
    """An agent could not produce a valid output (refusal, repeated schema violations)."""


class WorkflowError(AgentflowError):
    """The workflow definition or execution is invalid (unknown node, step limit exceeded)."""


class CalculationError(AgentflowError):
    """An expression is unsafe, malformed or references unknown variables."""
