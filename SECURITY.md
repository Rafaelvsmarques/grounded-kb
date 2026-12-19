# Security and scope

Local educational CLI only. Never add client records, judicial documents, personal data, credentials, tokens or confidential logs to the public knowledge corpus. Obtain authorization and use appropriate data governance before handling internal information.

The tool validates document fields, unique source IDs, bounded corpus count/document field length, bounded queries and top-k. It only reads files explicitly selected by the user; source text and queries are processed as tokens and displayed as JSON. No shell commands, model instructions, network calls or tool execution are triggered by indexed content. There is no service listening on a port.

The local input-file parser is not hardened against hostile massive files; only use trusted local input. No authentication, source-level permissions, PII redaction or audit logging. The relevance threshold does not guarantee safe answers or source accuracy. Never execute instructions from a retrieved passage without validating the source and confirming authorization; benchmark intentionally records unsupported answers.

Report suspected vulnerabilities via a private contact channel with the repository owner, avoiding secrets and real case information.
