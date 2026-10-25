"""DRUID reproduction (Shaw et al. 2025). See README.md."""


class NotYetImplemented(NotImplementedError):
    """Raised by functions that are still TODO."""


def todo(what: str):
    """Placeholder body for unimplemented functions. The pipeline shows the
    stage as TODO and the tests skip instead of failing."""
    raise NotYetImplemented(what)
