# Toolicorn

[![CI](https://github.com/wizmoAI/Toolicorn/actions/workflows/ci.yml/badge.svg)](https://github.com/wizmoAI/Toolicorn/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/toolicorn)](https://pypi.org/project/toolicorn/)
[![Python](https://img.shields.io/pypi/pyversions/toolicorn)](https://pypi.org/project/toolicorn/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

**Toolicorn** (TOOL-Intent Calibrated Open Routing Network) picks the right tool for an AI agent. It is a
cross-encoder that reads the request together with each tool's name and description, and gives every tool a
calibrated probability that it fits. A decision rule on top says which tool
to call, or that none fits well enough. Because it reads descriptions instead of learning fixed tool ids, it can
route to tools it was not trained on, and you can fine-tune and recalibrate it on your own tools.

## Install

```bash
pip install toolicorn
```

Python 3.10 to 3.14. PyTorch is installed as a dependency; for a GPU build see [pytorch.org](https://pytorch.org).

## Route

```python
from toolicorn import Toolicorn

router = Toolicorn.from_pretrained("wizmoAI/toolicorn-router", revision="v0.1.0")  # Hub repo id or local folder
tools = {
    "get_weather": "Current weather and forecast for a city.",
    "web_search": "Search the public internet for current information.",
    "send_email": "Send an email to a recipient.",
}
decision = router.decide("What's the weather in Vienna?", tools)
print(decision.tool_name or "no tool", round(decision.confidence, 2))
for route in decision.ranking:
    print(route.name, round(route.probability, 2))
```

`tools` can be `{name: description}`, a list of MCP / Anthropic `{"name", "description", ...}` tools, OpenAI
`{"type": "function", "function": {...}}` tools, JSON schemas or a `tools/list` result. To route many requests with
the same tools, convert them once: `toolset = router.prepare_tools(tools)`; for many requests at once use
`router.decide_many(queries, tools)`. `Toolicorn.from_pretrained(..., device="cpu")` picks the device (default:
cuda, then mps, then cpu); every command has `--device auto|cpu|mps|cuda|cuda:N`.

## How it decides

For every offered tool the router gives a calibrated probability that it fits, independent of how many tools are
offered. `decide()` takes the most probable tool and a calibrated decision confidence (from its score and its lead
over the next tools); below the router's threshold (chosen in calibration) the decision is **no tool**. So "none
of these fits" needs no special candidate.

**Direct-answer tools.** Tools with `"category": "direct_answer"` (small talk, general questions, writing, advice)
are requests the language model answers itself. They are ordinary candidates: offered with every tool set (the
router stores them), never held out in training, and if one wins it is a real pick: `decision.tool` is that tool
and `decision.direct` is `True`. "No tool" is only the decision when nothing is likely enough. To never answer
directly, pass `decide(..., direct=False)` (`toolicorn route --no-direct`), or store it in the router with
`toolicorn calibrate --no-direct` or `toolicorn train --no-direct`; their requests then need no tool.

Temperature and bias are fitted on the top 3 candidates of every row, so the probabilities of tools far down a
ranking are extrapolated: rank by them, but read only the top ones as calibrated.

**K** below is the number of real tools offered with a request (`n_candidates`); the direct-answer tools come on
top.

The design and the reasons behind it (cross-encoder, calibration, decision calibration, evaluation protocol) are in
[docs/design.md](docs/design.md).

## Results

**Routing among closely related tools.** The benchmark has 64 tools in 8 groups of 8 tools that differ only in the
action, scope or time (e.g. `reschedule_meeting`, `cancel_meeting`, `decline_meeting_invite`); none of them is in
Toolicorn's training data. All methods get the same 2,193 training and 320 validation requests and are tested on the
same 1,664 held-out requests (26 per tool) with the same candidate lists: 8 candidate tools per request, 3 of them hard
negatives; in 151 requests the correct tool is withheld, so abstaining is the correct decision. The data is on the Hub
in [wizmoAI/toolicorn-dataset](https://huggingface.co/datasets/wizmoAI/toolicorn-dataset) (configs `validation_queries`
and `validation_tools`).

- **Toolicorn**: [wizmoAI/toolicorn-router](https://huggingface.co/wizmoAI/toolicorn-router) (DeBERTa-v3-base),
  fine-tuned on the training requests (3 epochs) and calibrated on the validation requests.
- **bge-reranker**: [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) (568M parameters),
  fine-tuned on the same requests with the same candidate sampling and loss (2 epochs; word embeddings frozen to fit
  into memory), plus a decision model on its best score and its lead over the runner-up, fitted on the validation
  requests.
- **semantic-router** ([aurelio-labs/semantic-router](https://github.com/aurelio-labs/semantic-router) 1.4, encoder
  `bge-base-en-v1.5`): the training requests and the description of each tool as utterances, calibrated with its own
  `fit` on the validation requests.

| Method | Accuracy | Recall: a tool fits | Recall: no tool fits |
|---|---|---|---|
| **Toolicorn** | **95.0%** [93.8, 95.9] | **96.4%** [95.3, 97.2] | 80.8% [73.8, 86.3] |
| bge-reranker | 93.7% [92.4, 94.8] | 95.8% [94.6, 96.7] | 72.8% [65.3, 79.3] |
| semantic-router | 89.5% [87.9, 90.9] | 90.0% [88.3, 91.4] | 84.8% [78.2, 89.6] |

In brackets and as error bars: 95% Wilson score intervals.

![Accuracy of Toolicorn, bge-reranker and semantic-router](docs/figures/accuracy.png)

*Accuracy: share of correct decisions on all 1,664 test requests (the correct tool is called, or no tool when none
fits).*

![Recall when a tool fits](docs/figures/recall_tool_fits.png)

*Recall, a tool fits: of the 1,513 requests whose correct tool is among the candidates, the share where it is
called.*

![Recall when no tool fits](docs/figures/recall_no_tool_fits.png)

*Recall, no tool fits: of the 151 requests without a fitting candidate, the share where the method abstains.*

All methods answered the same requests, so they are compared request by request with the exact McNemar test (only
the requests where exactly one of the two is right count):

| Toolicorn vs. | Only Toolicorn right | Only the other right | McNemar p |
|---|---|---|---|
| semantic-router | 148 | 57 | 1.6 × 10⁻¹⁰ |
| bge-reranker | 69 | 48 | 0.064 |

Toolicorn is clearly more accurate than semantic-router. It is ahead of bge-reranker by 1.3 points, but in this run
the difference is not significant at the 5% level. Additional testing will be done to explore the statistical
significance: a larger, independent test set and repeated runs with different seeds. The other limits of this
benchmark: a single training run (seed 0) and the no-tool recall
rests on only 151 requests.

## Fine-tune on your tools

```bash
toolicorn format github_mcp.json slack_mcp.json --out my_tools.json      # MCP / OpenAI / Anthropic -> Toolicorn tools
toolicorn dataset --tools my_tools.json --requests my_requests.jsonl --out my_data   # -> train / val / test files
toolicorn mine --tools my_data/tools.json \
    --requests my_data/train.jsonl my_data/validation.jsonl my_data/test.jsonl     # similar wrong tools
toolicorn train --init-router wizmoAI/toolicorn-router --tools my_data/tools.json \
    --train my_data/train.jsonl --val my_data/validation.jsonl \
    --hard-negatives ~/.cache/toolicorn/hard_negatives.json --out runs/my_router
toolicorn validate --router runs/my_router/router --test my_data/test.jsonl
```

`github_mcp.json` is the answer of an MCP server to `tools/list`, saved as it is (OpenAI and Anthropic tool lists work
the same way):

```json
{
  "tools": [
    {
      "name": "create_issue",
      "description": "Create a new issue in a GitHub repository.",
      "inputSchema": {"type": "object", "properties": {"repo": {"type": "string"}, "title": {"type": "string"}, "body": {"type": "string"}}, "required": ["repo", "title"]}
    },
    {
      "name": "list_pull_requests",
      "description": "List open or closed pull requests of a GitHub repository.",
      "inputSchema": {"type": "object", "properties": {"repo": {"type": "string"}, "state": {"type": "string", "enum": ["open", "closed", "all"]}}, "required": ["repo"]}
    },
    {
      "name": "merge_pull_request",
      "description": "Merge a pull request into its base branch.",
      "inputSchema": {"type": "object", "properties": {"repo": {"type": "string"}, "number": {"type": "integer"}}, "required": ["repo", "number"]}
    }
  ]
}
```

The router reads the name and the description; the `inputSchema` is added to the description only with
`--with-params` (`with_params=True` in Python).

`my_requests.jsonl` holds one request per line: `{"query": "...", "tool_id": "<a tool id or null>"}` (optional
`"also_fits"`, `"candidates"` and `"split"`: train / val / test; requests without one are assigned at random). You can
also write the three request files yourself; `toolicorn dataset` only checks and splits. Without `toolicorn mine`,
the router only sees random wrong tools, which are easy, and calibration cannot see the hard cases.

The same in Python (every function takes a settings object and keyword overrides; a dict changes only the named fields
of a settings group). Long-running calls report their progress after `toolicorn.enable_logging()`:

```python
import toolicorn
from toolicorn import build_dataset, convert_tool_files, mine_hard_negatives, report_text, save_tools, train, validate

toolicorn.enable_logging()
tools, warnings = convert_tool_files(["github_mcp.json", "slack_mcp.json"])  # format
save_tools(tools, "my_tools.json")
files = build_dataset("my_tools.json", "my_requests.jsonl", out="my_data")  # dataset
hard = mine_hard_negatives(tools=files.tools, requests=[files.train, files.val, files.test])  # mine: the file
router = train(
    tools=files.tools,
    train=files.train,
    val=files.val,
    hard_negatives=hard,
    init_router="wizmoAI/toolicorn-router",
    out="runs/my_router",
)  # train
report = validate(router.path, test=files.test)  # validate
print(report_text(report))  # what `toolicorn validate` prints; saved to report["path"]
```

**Data in a pandas DataFrame.** Keep all requests in one DataFrame with the columns `query`, `tool_id` (`None` or
`NaN`: no tool fits), optionally `also_fits` and `split` (`"train"`, `"val"` or `"test"`; rows without one are assigned
at random), and pass it to `build_dataset` as records (`to_dict("records")`, not `to_dict()`):

```python
import pandas as pd

df = pd.DataFrame(
    [
        {"query": "Open a bug report in acme/web", "tool_id": "create_issue", "split": "train"},
        {"query": "What's the weather in Vienna tomorrow?", "tool_id": None, "split": "train"},
        {"query": "Show me all closed pull requests of acme/api", "tool_id": "list_pull_requests", "split": "val"},
        {"query": "Go ahead and merge pull request #7 in acme/api", "tool_id": "merge_pull_request", "split": "test"},
        # ...
    ]
)
files = build_dataset("my_tools.json", df.to_dict("records"), out="my_data")  # then mine, train and validate as above
```

`train` and `validate` also take the records directly (`train=..., val=..., test=...`, without `build_dataset`), but
then `mine_hard_negatives` cannot run, because it reads request files: training sees only random wrong tools, which are
easy, and the calibration misses the hard cases. `training_info.json` also stores `in-memory:<sha256>` instead of a
path, so validating or recalibrating that router later needs `test=` / `val=` and `tools=` again. Use this for quick
experiments, `build_dataset` for a real fine-tune.

**Without validation requests**, 10% of the training requests are held out at random (by `--seed`) for the best
epoch and the calibration, with a warning.

**Direct-answer tools when fine-tuning.** The router keeps its direct-answer tools: they are added to your data and
offered with every training row, also when your data does not list them. Whether your data has requests for them is
your choice:

- With direct-answer requests (e.g. some small talk and writing requests), the router keeps the balance between
  "answer myself" and "call a tool".
- Without them, every training row shows the direct-answer tools only as wrong candidates. The router does not
  forget them (it was trained on them before), but it picks them less often than before. Use this if your agent
  should call a tool for almost every request.

Recalibrate afterwards in either case (see below): the threshold depends on how often a direct answer is right in
your setting.

## Calibrate for your setting

The confidence depends on how many tools you offer and how often none of them fits; the right threshold on what a
wrong call costs you. Recalibrate on your own requests without retraining (default: the router's own validation
requests):

```bash
toolicorn calibrate --router runs/my_router/router --tools my_data/tools.json --val my_data/validation.jsonl \
    --n-candidates 20 --p-missing 0.1 --out runs/my_router_k20                       # cost rule
toolicorn calibrate --router runs/my_router/router --max-wrong-call 0.02 \
    --out runs/my_router_strict                                                      # at most 2% wrong calls
toolicorn calibrate --router runs/my_router/router --threshold 0.8 --out runs/my_router_fixed   # a fixed threshold
```

In Python: `result = recalibrate("runs/my_router/router", tools=..., val=..., out="runs/my_router_k20")`, and
`print(result.summary())` shows what the command prints: before / after and what other thresholds would do on your
requests. Per call: `router.decide(query, tools, threshold=0.8)`. `--in-place` overwrites a local router instead of
writing a copy; `--threshold-none-share none` weighs the rows as they are. Fewer than about 200 calibration rows, or
none where nothing fits, give a warning.

## Train from scratch

The published router was trained on [wizmoAI/toolicorn-dataset](https://huggingface.co/datasets/wizmoAI/toolicorn-dataset).
Every input can be a local file, a Hub file (`owner/name/file`) or a list of records; there is no default dataset.

```bash
D=wizmoAI/toolicorn-dataset
toolicorn mine --tools $D/tools.json --requests $D/train.jsonl $D/validation.jsonl $D/test.jsonl --out hard_negatives.json
toolicorn train --tools $D/tools.json --train $D/train.jsonl --val $D/validation.jsonl \
    --hard-negatives hard_negatives.json --out runs/base
toolicorn validate --router runs/base/router --test $D/test.jsonl
```

```python
from toolicorn import mine_hard_negatives, report_text, train, validate

D = "wizmoAI/toolicorn-dataset"
hard = mine_hard_negatives(
    tools=f"{D}/tools.json",
    out="hard_negatives.json",
    requests=[f"{D}/train.jsonl", f"{D}/validation.jsonl", f"{D}/test.jsonl"],
)
router = train(
    tools=f"{D}/tools.json",
    train=f"{D}/train.jsonl",
    val=f"{D}/validation.jsonl",
    hard_negatives=str(hard),
    out="runs/base",
)
print(report_text(validate(str(router.path), test=f"{D}/test.jsonl")))
```

- **Long runs:** `--save-checkpoints` saves after every epoch, `--resume` continues from there. `training_info.json`
  records the settings, the input files with their fingerprints, the versions and the device.
- **Unbalanced data:** `--max-queries-per-tool 50` caps every tool at 50 training requests, so a few frequent tools
  do not dominate; `--max-queries 2000` trains on a sample for a quick first run.
- **Options:** `toolicorn <command> --help` lists them all. In Python, settings groups are dicts, e.g.
  `train(..., sampling={"n_candidates": 16}, eval={"n_candidates": 50})`.

## Validation report

`toolicorn validate` (Python: `validate`) prints one row per set and K and saves `validation.json`, plus
`validation_predictions.jsonl` with one line per request: the offered tools, their probabilities, the decision and
its outcome.

| Column | Meaning |
|---|---|
| `acc` | share decided right: the fitting tool, or no tool when none fits |
| `missed` | a tool fits, but the router called none |
| `wrong` | a tool fits, but the router called another one |
| `recall` | nothing fits, and the router called none |
| `false` | nothing fits, but the router called a tool (= 1 − recall) |
| `rank` | a tool fits and it is ranked first (threshold ignored) |
| `ece` | calibration error of the confidence (0: "80%" is right 80% of the time) |

The test follows a fixed protocol: K offered tools per request (`--eval-n-candidates`, default 8), the share of
requests whose correct tool is withheld (`--eval-p-missing`) and the number of hard negatives. Compare routers only
on the same protocol; `--eval-n-candidates 50` shows how a router does with 50 tools.

## Data format

A **tools file** (what `toolicorn format` writes; every format it accepts works too) and one **request file** per
purpose (train, validation, test) as JSON lines, a JSON list or Parquet (`pip install "toolicorn[parquet]"`):

```json
{"tools": [{"tool_id": "web_search", "name": "web_search", "descriptions": ["Search the web ..."]},
           {"tool_id": "small_talk", "name": "small_talk", "descriptions": ["Casual conversation."],
            "category": "direct_answer"}]}
```

```json
{"query": "weather in Vienna?", "tool_id": "web_search", "also_fits": [], "candidates": ["send_email"]}
{"query": "fix the bug in this function: ...", "tool_id": null}
```

- `descriptions[0]` is used for evaluation and inference; further descriptions are extra wordings for training.
- `tool_id: null`: no tool fits. `also_fits`: tools that would do the job as well; `candidates`: plausible but wrong
  tools (hard negatives). Other keys are ignored.
- Checked before any model is loaded: every tool id must exist, and a request text may occur only once.

## Files and environment

Inputs are local paths or Hub repos (`owner/name` or `owner/name/file`); a local-looking path that does not exist is
an error, never a Hub lookup. Generated files go to `$TOOLICORN_HOME` (default `~/.cache/toolicorn`); `HF_TOKEN` is
used for private Hub repos.

## Layout

```
src/toolicorn/
├── cli.py         the command line: train, mine, validate, calibrate, push, route, format, dataset
├── config/        settings for every command, constants, environment
├── data/          tools and request files, checks, candidate sampling, hard-negative mining
├── model/         the router, calibration, decision rules, tool formats
├── evaluation/    scoring and metrics
├── training/      training loop, losses, calibration, recalibration
├── validation/    the validation report and the predictions file
└── hub.py         local paths or the Hugging Face Hub, uploads
tests/             pytest (`-m "not network"` runs offline)
docs/design.md     why it is built this way
```

## Limitations

- One tool per request: a request that needs several tools at once is not supported.
- The confidence is calibrated for one setting (number of tools, share of requests where none fits); recalibrate for
  yours.
- Training runs on one device (one GPU, MPS or CPU).

## Citation

See [CITATION.cff](CITATION.cff).

## License

Apache-2.0
