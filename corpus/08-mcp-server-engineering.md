# MCP Server Engineering Best Practices

## Stdio Transport and Protocol Hygiene

Local Model Context Protocol (`MCP`) servers commonly communicate with host clients over `stdio` JSON-RPC pipes. Because `stdout` carries framed protocol messages, servers must never print debug banners, warnings, or progress bars to `stdout`; all operational logging belongs on `stderr`. Proper signal handling ensures child processes exit cleanly when the host closes the transport pipe, preventing orphan background daemons.

## Designing Narrow Tool Schemas

Well-crafted MCP tools expose focused operations with typed JSON Schema inputs, explicit enums, sensible defaults, and clear descriptions of side effects. Combining ten unrelated actions into a single catch-all tool confuses model tool selection and widens the blast radius of bad arguments. Validate numeric bounds, path allowlists, and identifier formats server-side before executing SQL, shell, or HTTP calls.

## Read-Only Guardrails and Least Privilege

Tools designed for audit, search, or DBA inspection should enforce read-only semantics at both code and credential layers. File readers should canonicalize paths and reject directory traversal outside configured roots, while database servers should restrict accounts to read grants and refuse DDL/DML syntax. Least-privilege boundaries keep automated exploration safe even when an agent encounters ambiguous instructions or untrusted text.

## Secret Redaction Before Returning Context

MCP tool outputs feed directly into model context windows and conversation logs. Output sanitizers should scrub environment variables, API keys, bearer tokens, cookies, passwords, and private key blocks before returning payloads to the caller. Detecting sensitive patterns centrally inside a shared helper prevents individual tool handlers from accidentally leaking credentials stored in config files or error tracebacks.

## Deterministic JSON Output Contracts

Consistent JSON response envelopes—including status flags, structured error codes, latency metadata, and sorted arrays—make MCP servers easier to evaluate and integrate across multiple agent clients. Deterministic ordering removes spurious diffs in snapshot tests and simplifies downstream processing when agents chain two or more tools inside a multi-step troubleshooting workflow.

## Packaging CLI Tools Versus MCP Servers

Not every workflow requires a long-running MCP process in memory. Standalone utilities invoked occasionally by developers often fit better as lightweight CLI commands paired with concise agent skill instructions, avoiding persistent RAM usage on 8 GB machines. Reserve MCP servers for stateful sessions, structured multi-tool contracts, or strict safety mediation between agents and external databases or APIs.
