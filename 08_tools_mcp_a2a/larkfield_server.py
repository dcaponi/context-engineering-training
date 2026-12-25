"""An MCP server for the Larkfield tools: stdio transport, revision 2026-07-28."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import ctx.larkfield as shop

VERSION = "2026-07-28"
PREFIX = "io.modelcontextprotocol/"
READ_ONLY = [t["function"] for t in shop.TOOLS if t["function"]["name"] != "create_return"]


class RpcError(Exception):
    def __init__(self, code, message, data=None): self.body = dict(code=code, message=message, **({"data": data} if data else {}))


def handle(method, params):
    meta = params.get("_meta", {})
    if PREFIX + "protocolVersion" not in meta or PREFIX + "clientCapabilities" not in meta:
        raise RpcError(-32602, "_meta needs protocolVersion and clientCapabilities")
    if meta[PREFIX + "protocolVersion"] != VERSION:
        raise RpcError(-32022, "Unsupported protocol version", dict(supported=[VERSION], requested=meta[PREFIX + "protocolVersion"]))

    if method == "server/discover":
        return dict(resultType="complete", supportedVersions=[VERSION], capabilities=dict(tools={}),
                    _meta={PREFIX + "serverInfo": dict(name="larkfield", version="1.0.0")},
                    instructions="Read-only access to products, orders and the handbook.", ttlMs=3600000, cacheScope="public")
    if method == "tools/list":
        return dict(resultType="complete", ttlMs=3600000, cacheScope="public", tools=[
            dict(name=f["name"], description=f["description"], inputSchema=f["parameters"],
                 annotations=dict(readOnlyHint=True)) for f in READ_ONLY])
    if method == "tools/call":
        name = params.get("name")
        if name not in [f["name"] for f in READ_ONLY]: raise RpcError(-32602, f"Unknown tool: {name}")
        try:
            out = shop.FUNCTIONS[name](**params.get("arguments", {}))
            return dict(resultType="complete", content=[dict(type="text", text=json.dumps(out))], structuredContent=out, isError=False)
        except (shop.ToolError, TypeError) as e:
            return dict(resultType="complete", content=[dict(type="text", text=f"Error: {e}")], isError=True)
    raise RpcError(-32601, f"Method not found: {method}")


for line in sys.stdin:                       # the end of the input is the signal to stop
    msg = json.loads(line)
    if "id" not in msg: continue             # a notification gets no answer
    try: body = dict(result=handle(msg["method"], msg.get("params", {})))
    except RpcError as e: body = dict(error=e.body)
    print(json.dumps(dict(jsonrpc="2.0", id=msg["id"], **body)), flush=True)
    print("handled", msg["method"], file=sys.stderr)     # logs go to stderr, never to stdout
