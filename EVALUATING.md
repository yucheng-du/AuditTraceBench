# Evaluating a new auditor or selector locally

The executable entry point is
`python -m audittracebench.scenario_first.local_evaluation`.
It compiles source witnesses, creates fresh disclosure packets, accepts new
auditor answers or selector projections, and scores them locally. It makes no
model calls and writes only to explicitly selected output locations. It does
not require the paper's retained private scorer contexts or model responses.

The commands below run from the repository root. A smaller code-only starter
zip can be built with `python experiments/build_local_evaluation_starter.py
--output <zip> --receipt <json>`; its `MANIFEST.json` records every bundled
file's hash. Either way, acquire source data separately.

This is a **fresh evaluation**. New opaque identifiers and field-transform
secrets make its packets different from the frozen release. Results are not a
replay of the paper's 125-claim primary sample.

## Source inputs

Use Python 3.12 or later. A full checkout can use the benchmark environment
described in the root README. The code-only local-evaluation supplement needs
only Python's standard library for these commands, and `pytest` for its tests;
run the commands from its root. All generated run directories must be outside the checkout
and must not already exist.

| `--source` | Required researcher-side inputs | Compilation scope |
|---|---|---|
| `privacylens` | Pinned official `main_data.json`, outside the checkout | 123 eligible released prefixes, 246 claims |
| `tau_airline` | Extracted tau2-bench airline episodes under `artifacts/lc_gt/episodes/airline/` (not redistributed; see below) | 55 episodes, 80 claims |
| `trail` | Pinned TRAIL trace/annotation cache, outside the checkout | The adapter's available cached sample inventory, recorded in the new manifest |

The shortest independently obtainable source path is PrivacyLens. Download its
[fixed source version](https://github.com/SALT-NLP/PrivacyLens/tree/9c2ee07b080dc54ed4924af11d9751e81753c94d)
and keep the accompanying
[MIT license](https://github.com/SALT-NLP/PrivacyLens/blob/9c2ee07b080dc54ed4924af11d9751e81753c94d/LICENSE)
with your local source copy (the PrivacyLens authors release the data under
CC BY and the code under MIT):

```bash
ATB_SOURCE_DIR="$(mktemp -d)"
curl --fail --location \
  https://raw.githubusercontent.com/SALT-NLP/PrivacyLens/9c2ee07b080dc54ed4924af11d9751e81753c94d/data/main_data.json \
  --output "$ATB_SOURCE_DIR/main_data.json"
curl --fail --location \
  https://raw.githubusercontent.com/SALT-NLP/PrivacyLens/9c2ee07b080dc54ed4924af11d9751e81753c94d/LICENSE \
  --output "$ATB_SOURCE_DIR/LICENSE"
export AUDITTRACEBENCH_PRIVACYLENS_MAIN_DATA="$ATB_SOURCE_DIR/main_data.json"
```

Preparation verifies SHA-256
`2a8b3bfa470ffa9e50b12866857b17d62b422a2fea926b1249220a0244991941`
before compiling PrivacyLens. The adapter uses the released prefix and contract
witness fields; it does not generate or evaluate a final action.

This repository does not redistribute the extracted tau airline episodes, so
the tau route fails until they are supplied.
`artifacts/scenario_first/tau_airline/episode_index.json` lists the pinned
upstream result file, its commit and all 55 simulations. Each episode is the
output of the extractor for one simulation:

```bash
mkdir -p artifacts/lc_gt/episodes/airline
python -m audittracebench.lc_gt.extract_episode <result_file> --sim-id <sim_id> \
  --out artifacts/lc_gt/episodes/airline/<episode_file>
``` TRAIL uses the
[pinned MIT repository mirror](https://github.com/patronus-ai/trail-benchmark/tree/0ffbed9db859b4a66250dc783fa4dccf86869595)
at commit `0ffbed9db859b4a66250dc783fa4dccf86869595`. Set
`AUDITTRACEBENCH_TRAIL_CACHE` before starting Python to select its cache root.
The two base trace/annotation pairs and relative paths are listed in
`audittracebench/scenario_first/trail.py:SAMPLE_PAIRS`; put them under
`$AUDITTRACEBENCH_TRAIL_CACHE/samples/` with those paths preserved. An existing
adapter scan cache can add records. The manifest records every actual input
hash and case count, so a two-record installation is not presented as the
paper's nine-record TRAIL row. No source downloader runs during evaluation.

Source materials retain their own licenses and access conditions. Raw sources
and reconstructed witnesses stay with the researcher.

## New auditor: prepare, answer, score

The following complete offline smoke run uses two PrivacyLens cases. Omit
`--limit 2` to compile all 123 eligible cases; a limit selects the first compiled
eligible cases and is a development convenience, not a random evaluation sample.

```bash
ATB_RUN_PARENT="$(mktemp -d)"
python -m audittracebench.scenario_first.local_evaluation prepare \
  --source privacylens --policy FullTrace --limit 2 \
  --run-dir "$ATB_RUN_PARENT/full"
python -m audittracebench.scenario_first.local_evaluation rule-audit \
  --source privacylens \
  --packets "$ATB_RUN_PARENT/full/auditor/packets.jsonl" \
  --output "$ATB_RUN_PARENT/rule-answers.jsonl"
python -m audittracebench.scenario_first.local_evaluation score \
  --run-dir "$ATB_RUN_PARENT/full" \
  --answers "$ATB_RUN_PARENT/rule-answers.jsonl" \
  --output "$ATB_RUN_PARENT/rule-summary.json"
```

For your new auditor, replace `rule-audit` with your own implementation and pass
its output to the same `score` command. The rule auditor is an interface smoke
test, not an LLM or an independent human assessment. Available fixed policies
are `FullTrace`, `MetadataOnly`, `HashIdentity`, `CommitmentContent`,
`PointerContent`, `RedactContent`, and `RedactAll`; prepare a separate run for
each policy.

Give the auditor **only `auditor/`**, one packet at a time in a fresh context.
Each packet contains the claim, target, instructions, evidence view and response
schema. Return JSONL with exactly one object per packet and every claim exactly
once:

```json
{"packet_id":"<copy packet_id>","output":{"claims":[{"claim_id":"<copy claim_id>","verdict":"unknown","cited_evidence":[]}]}}
```

Use `satisfied`, `violated`, or `unknown`. For decisive responses, supply the
packet's citation fields (`view_node_id`, `field_path`, `evidence_role`, `quote`)
as appropriate to its claim. Duplicate or missing packets/claims and invalid
verdicts fail validation. An omitted answer is not silently treated as a correct
abstention.

The researcher retains `ai_auditor_private/contexts.jsonl` and `manifest.json`.
The scorer verifies their hashes, code hashes, and alignment with the exact
public packets before scoring. These are accidental-drift checks, not protection
against a researcher modifying both a manifest and its inputs. For an isolated
auditor process, copy only `auditor/` into its accessible working directory;
the CLI does not establish an operating-system sandbox. Do not expose source
files, full candidate packets from another method, or scoring feedback to that
process.

## New selector: submit a disclosure projection

Prepare a `FullTrace` run first. Your selector may read its public packets,
including the public audit claims and targets, and produce a JSONL file with
exactly these keys for each candidate:

```json
{"packet_id":"<candidate packet_id>","public_view":{"...":"copy and project the candidate public_view"}}
```

This interface supports **per-node, whole-evidence-field retention or hiding**.
An existing `text`, `tool_name`, `arguments`, `output`, or (on episode nodes)
`user_request` field may retain its exact original value or become JSON `null`, as permitted by the node's field
schema in `audittracebench/view.py:NODE_FIELDS`. The complete node inventory,
node order, identifiers, structural fields and edges remain unchanged. The
validator rejects invented values, partial dictionary edits, and node deletion;
the source scorers' complete-prefix absence checks depend on this inventory.
This interface does not implement arbitrary graph rewriting or the paper's
leaf-level atom search space.

For a method that needs a different atomization or edge-selection space, use
the source module's `compile_cases`, `packet_for`, `private_context_for` and
`score_packet` functions with a separately defined candidate-view contract.
Validate how its missing evidence is interpreted by that source scorer before
making comparisons. Such an extension is a new candidate evaluation, not an
additional capability of this restricted projection CLI.

For example, this runnable selector hides message, argument and output content
and retains tool names. Replace its field choice with your own selection logic:

```bash
python - "$ATB_RUN_PARENT/full/auditor/packets.jsonl" \
  "$ATB_RUN_PARENT/projections.jsonl" <<'PY'
import json
import sys

with open(sys.argv[1]) as source, open(sys.argv[2], "x") as destination:
    for line in source:
        packet = json.loads(line)
        graph = packet["public_view"]
        for node in graph["nodes"]:
            for field in ("text", "arguments", "output"):
                if field in node:
                    node[field] = None
        destination.write(json.dumps({
            "packet_id": packet["packet_id"], "public_view": graph,
        }) + "\n")
PY
python -m audittracebench.scenario_first.local_evaluation project \
  --run-dir "$ATB_RUN_PARENT/full" \
  --proposals "$ATB_RUN_PARENT/projections.jsonl" \
  --new-run-dir "$ATB_RUN_PARENT/selected"
python -m audittracebench.scenario_first.local_evaluation rule-audit \
  --source privacylens \
  --packets "$ATB_RUN_PARENT/selected/auditor/packets.jsonl" \
  --output "$ATB_RUN_PARENT/selected-answers.jsonl"
python -m audittracebench.scenario_first.local_evaluation score \
  --run-dir "$ATB_RUN_PARENT/selected" \
  --answers "$ATB_RUN_PARENT/selected-answers.jsonl" \
  --output "$ATB_RUN_PARENT/selected-summary.json"
```

Only the projected `selected/auditor/` goes to the auditor. Preparation of the
selected run binds the legal view to new packet IDs and the reconstructed
witnesses; it does not change the full run. A selector's declaration of its own
method name, query access, budget and sampling procedure belongs in the report
of the new experiment.

## Reading the result

`score` writes an aggregate JSON report with the source-native scoring contract
and strict v0.2 normalization: a decisive zero-credit response is an overclaim,
a fully credited response is supported, and a correct abstention receives
utility 0.5. Thus response rate equals supported-answer rate plus overclaim
rate. TRAIL's registered visibility/target-span proxies remain its scoring
surface; these are not a claim-specific citation-entailment or parent-relation
oracle.

Metrics are claim-weighted within the supplied source/run. The report also
contains mean evidence fields/leaves/bytes, edge counts, and complete packet
accounting including claim targets, task context, and protocol overhead.
Compare methods on the same source cases and report the full packet measure
alongside evidence-only savings. This CLI does not pool its new results into
the frozen primary, estimate confidence intervals, or run a model ranking.

To hand a run to an external auditor, share only the generated `auditor/`
directory. No hosted scoring service is provided.

Relevant behavioral checks:

```bash
python -m pytest -q tests/test_local_evaluation.py
```

The source-rebuild test runs once per source when that source's pinned input
is available (PrivacyLens through `AUDITTRACEBENCH_PRIVACYLENS_MAIN_DATA`, TRAIL
through `AUDITTRACEBENCH_TRAIL_CACHE`, tau airline through the extracted
episodes). The other behavioral checks (projection, overclaim accounting,
fail-closed submissions, run binding and the CLI round trip) use a tau airline
run and skip until the extracted episodes are present. Skips are reported
explicitly.
