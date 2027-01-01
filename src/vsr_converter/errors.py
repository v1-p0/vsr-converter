# ABOUTME: Error type for problems that the user can understand and fix.
# ABOUTME: The command line prints these as one short message, without a traceback.


class ConversionError(Exception):
    """The conversion cannot start or continue. The message tells the user why."""
