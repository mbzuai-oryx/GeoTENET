"""Start one Earth-Agent tool server (agent/tools/X.py) without its tools' declared output schemas."""
import os
import runpy
import sys

script = sys.argv[1]
sys.argv = [script] + sys.argv[2:]
sys.path.insert(0, os.path.dirname(os.path.abspath(script)))     # the server modules import their siblings (utils)
module = runpy.run_path(script, run_name="earth_tool_server")    # defines the tools; its __main__ block does not run
mcp = module["mcp"]
for tool in mcp._tool_manager._tools.values():
    tool.output_schema = None
mcp.run()
