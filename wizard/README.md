# papayya-wizard

One command from a Python pipeline to its first item on Papayya:

```
cd your-project
uvx papayya-wizard
```

It:

1. installs `papayya` into your project, with your own tool (uv, poetry or pip);
2. connects to **your** Papayya install and logs in through your browser;
3. installs the Papayya skill for your coding agent (`.claude/skills/papayya`);
4. starts your coding agent (Claude Code) with a setup prompt. The agent adds
   `@agent` to your per-item function, deploys, and runs one real item, asking
   you before every edit;
5. asks your install whether the item actually ran, and links to it.

The wizard has no AI of its own and sends nothing to Papayya. The only server it
talks to is your install. If you use a coding agent other than Claude Code, it
prints the prompt for you to paste.

Options: `--url`, `--agent`, `--no-agent`, `--papayya-spec`, `-y`. See
`papayya-wizard --help`.
