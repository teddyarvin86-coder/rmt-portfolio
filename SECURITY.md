# Security Policy

## Supported versions

This is a research project. Only the latest commit on `main` receives fixes.

| Version | Supported |
|---------|-----------|
| `main`  | ✅        |
| < 1.0   | ❌        |

## Reporting a vulnerability

Please **do not** open a public issue for a security problem.

Report it privately to **teddyarvin86@gmail.com** with:

- a description of the issue and its impact,
- steps to reproduce (a minimal example is ideal),
- the commit hash you tested.

You should receive a response within 72 hours. If the report is confirmed, a fix
will be prepared privately and released together with an advisory.

## Scope

The realistic attack surface of this repository is small: it is an offline
research package with no server component. Still in scope:

- dependency confusion / supply-chain issues in `pyproject.toml`,
- arbitrary code execution through a malicious data file loaded by the data
  pipeline,
- leaked credentials in the repository or its history.

## Out of scope

- The accuracy of financial results (that is a methodology question — open a
  normal issue).
- Anything related to a fork or a third-party deployment of this code.
