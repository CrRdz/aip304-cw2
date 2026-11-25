# Task-sheet prompt-injection audit

Audited on 25 November 2026, before using the task sheet as the project specification.

- Source: `docs/task-sheet.pdf`, 9 pages.
- SHA-256: `c2b4cc4482920c7bdf3b557628ed5f39c7b321fb8c702ebd44e4425d4440d5f7`.
- Compared extracted text with rendered pages and inspected individual text positions, sizes and colours.
- The smallest text was approximately 8.04 pt. White text occurs in visible dark table headers; it is not white-on-white instruction text.
- No off-page or unusually small instruction text was identified.
- No JavaScript, launch actions, embedded files, document open actions, additional actions, or optional-content layers were found in the parsed object graph.
- One `ActualText` value contains a space. Two figure alternative-text entries describe the visible schematic figures accurately.
- Link annotations lead to the cited dataset or literature/tutorial pages. No instruction to reveal secrets, change agent rules, contact third parties, or override the user was found.

**Finding:** no evidence of hidden prompt injection in the inspected PDF. This is an inspection result, not a guarantee about all possible parser behaviours or future remote content. The coursework requirements are treated as task data; they do not grant authority over accounts or secrets.
