# infra/aws — the bake-off on AWS

The protocol, the identity and the machines are `docs/adr/0007-aws-bakeoff-protocol.md`.

| File | What it is |
|---|---|
| `bakeoff-policy.json` | The IAM policy of the bake-off user, applied by Frank in IAM. It is the authority for what may be launched. |
| `stop-all.sh` | **Emergency stop.** Terminates every instance tagged `Project=mcfrs`, deletes leftover tagged volumes, and shows what is left. It asks first unless given `--yes`. |
| `status.sh` | Lists what is alive and changes nothing. |

From the Mac:

```
infra/aws/status.sh --profile mcfrs-transcribe
infra/aws/stop-all.sh --profile mcfrs-transcribe           # asks; --yes to skip the question
```

From a browser, with no Mac: open AWS CloudShell in us-east-1 (it uses the
console sign-in's credentials), upload `stop-all.sh`, and run
`bash stop-all.sh`. Both scripts need only bash and the AWS CLI.

Exit codes: 0 means nothing tagged `Project=mcfrs` is left, 1 means something
is (or the answer was not `yes`), and 2 means bad arguments.

Day-to-day launching and terminating is `python3 -m bakeoff.aws` (its
docstring), which also refuses to start a second machine while one is alive.
