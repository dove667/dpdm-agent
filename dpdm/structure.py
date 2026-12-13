"""Extract numeric features from the same visible input as the frozen encoder."""

import json

# Zero-based positions of the two top-level argument counts in pair_counts.
ARGUMENT_COLUMNS = (4, 7)


def action_counts(action):
    # BFCL and ToolSandbox use different containers for tool arguments.
    call = action.get("tool", action)
    name = call.get("name") or call.get("tool_name")
    args = call.get("arguments", call.get("parameters", {}))
    return [int(bool(name)), len(args), len(action.get("content") or "")]


def pair_counts(prompt):
    context, choices = prompt.rsplit("\nWhich next assistant action", 1)
    conversation = json.loads(context.rsplit("\nConversation: ", 1)[1])
    actions = choices.split("\nA: ", 1)[1].rsplit("\nAnswer with", 1)[0]
    a, b = map(json.loads, actions.split("\nB: "))
    roles = [turn["role"] for turn in conversation]
    return [
        roles.count("user"),
        roles.count("assistant"),
        roles.count("tool"),
        *action_counts(a),
        *action_counts(b),
    ]


def request_counts(prompt):
    # The JSON array is followed by ToolACE formatting instructions.
    schema, text = prompt.removeprefix("Available tools: ").split("\nRequest: ", 1)
    tools, _ = json.JSONDecoder().raw_decode(schema)
    request = text.rsplit("\nWhat should the assistant", 1)[0]
    params = [tool["parameters"] for tool in tools]
    return [
        len(tools),
        sum(len(p["properties"]) for p in params),
        sum(len(p.get("required") or []) for p in params),
        len(request),
        len(request.split()),
        request.count("?"),
    ]


EXTRACTORS = {
    "bfcl": pair_counts,
    "ToolSandbox": pair_counts,
    "ToolACE": request_counts,
}
