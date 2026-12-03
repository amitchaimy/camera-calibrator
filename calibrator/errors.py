class CalibrationError(Exception):
    """A problem the user must fix (no tags in view, unknown camera, ...). Shown as a message,
    never a traceback. (Not SystemExit: that would stop the UI server's event loop.)"""
