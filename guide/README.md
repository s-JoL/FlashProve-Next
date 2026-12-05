# Guide

Short pages in plain language. Each takes two to three minutes. Byte-level definitions live in
[`specs/`](../specs/README.md).

| Page | Question it answers |
|---|---|
| [Getting started](getting-started.md) | What can I run on a laptop, and what needs a GPU? |
| [How it works](how-it-works.md) | Who does what, and in which order? |
| [What is proved](what-is-proved.md) | What does an accepted proof tell me? |
| [Zero knowledge](zero-knowledge.md) | What stays secret, and how sure are we? |
| [Serving](serving.md) | How does the provider run it, and how does a client check a reply? |
| [Performance](performance.md) | What does it cost? |
| [Known limits](known-limits.md) | What can go wrong, and what is not covered yet? |

Read [What is proved](what-is-proved.md) and [Known limits](known-limits.md) before you rely on a
proof.

## Words used here

| Word | Meaning |
|---|---|
| **commitment**, `model_id` | A 32-byte salted hash that fixes one set of weights and private settings. |
| **receipt**, `C_pre` | The small record the server returns with a reply, before it knows what will be checked. |
| **challenge**, `c_ext` | 32 random bytes that the client draws after it has the receipt. |
| **draw** | One unit of work (a position, layer, head and weight tile) picked by the challenge and checked. |
| **pool**, **stratum** | The set a draw is taken from. Attention and FFN draws come from separate prompt and decode strata; output draws form their own pool. |
| **spoiled fraction** `σ` | The share of a pool's units where the committed trace falls outside the circuit's bands, so a draw landing there rejects. |
| **development budget** | `8 + 8 + 8` draws (attention / FFN / output, attention and FFN split 4 prompt + 4 decode), used in the benchmark receipts. |
| **FPN2** | The fixed-size binary proof container ([Spec 11](../specs/11-wire-format.md)). |
| **welded circuit** | The constraint system in which each stage's input is the previous stage's committed output. |
| **profile** | The public capacity limits (context length, token counts) that fix one circuit. |
