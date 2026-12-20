import os

# Tests run real commands. Without this they would fill the desktop app of whoever runs them.
os.environ["THROTTLE_APP"] = "off"
