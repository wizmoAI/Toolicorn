# Design

Why Toolicorn is built the way it is. The code documents *what* each part does; this page explains *why*.

## A cross-encoder over (request, tool) pairs

An agent's tool set changes: tools are added, renamed or described differently, and every user has other tools.
A classifier over fixed tool ids would have to be retrained for every change. Toolicorn instead reads the request
together with one tool's name and description and scores the pair. A tool it has never seen is just a new
description.

Bi-encoders (embedding similarity) are faster, but they compare two separately computed vectors; a cross-encoder
lets every word of the request attend to every word of the description, which separates similar tools much better.

The model is a standard Hugging Face `AutoModelForSequenceClassification` with one output. A saved router is that
model plus `toolicorn_config.json` (calibration and direct-answer tools), so it loads with plain `transformers` too.

## Per-tool probabilities, not a softmax

A softmax over the offered tools always sums to 1: with 8 offered tools of which none fits, it still puts most of
its mass somewhere. Toolicorn gives every tool an independent probability, `p = sigmoid(z / temperature + bias)`,
that does not depend on how many tools are offered. "No tool" is then not a candidate but a decision: nothing is
likely enough.

Training combines two losses. The per-tool yes/no loss (sigmoid) teaches "this fits / this does not", including
rows where nothing fits. The softmax loss on rows with a correct tool teaches a clean ranking.

## Calibration

Raw logits are not probabilities. After training, a few numbers are fitted on held-out rows; the weights stay as they
are.

1. **Temperature and bias** of `sigmoid(z / temperature + bias)`, on the top 3 candidates of every row. The many
   clearly wrong candidates (near 0%) are left out: they would dominate the fit and say nothing about the decision.
2. **Decision calibration.** Whether the best tool is right depends not only on its score but on its lead over the
   next ones: two tools with 0.7 each are a coin flip. So `q = sigmoid(a * z(1) + sum_j c_j * (z(1) - z(j)) + d)`
   is fitted with target "the best tool fits", using the best score and its lead over the next m-1 scores.
3. **The threshold**: call the best tool if `q >= threshold`. Three rules: the lowest *cost*, where a wrong call (a
   wrong tool, or a tool when none fits) costs `wrong_tool_cost` missed calls; *at most a share of wrong calls*
   (for tools that send, pay or delete); or a fixed threshold.

The confidence depends on the setting: how many tools are offered, and how often none of them fits. That is why
`toolicorn calibrate` refits these numbers on your own requests and setting.

## Training data

- **Hard negatives.** Random wrong tools are easy. `toolicorn mine` finds, per request, the tools whose descriptions
  are most similar to it (embedding similarity, maximum over a tool's descriptions). A tool that is almost as similar
  to the request as the correct tool (above `margin` x its similarity, default 0.95) is not used as a hard negative,
  because it is often a valid alternative, not a wrong answer; it can still appear as a random wrong candidate.
- **Tools that do the same job.** Some requests fit more than one tool (`get_weather(city)` and
  `weather_forecast(location)`). The request says so with `also_fits`: those tools are never its wrong candidates.
  This is decided per request, not per tool pair, so similar but different tools still learn to tell each other apart.
- **Missing tools.** With `p_missing` the correct tool of a request is left out, so that nothing fits: this teaches
  "no tool".
- **Names.** The encoder reads "name: description", in training as at inference.
- **Direct-answer tools** (small talk, writing, advice) are offered with every tool set and never held out: they are
  part of every agent.

## The evaluation protocol

Training settings are levers for learning; the evaluation protocol describes the situation the router is measured
in ("8 tools offered, and in 10% of the requests none of them fits"). The two are separate, so a change to a
training setting never silently changes the test, and runs stay comparable. The protocol is stored with every router
and printed in every report.

## Candidate lists are nested and scored once

Each request has one candidate list in draw order: the correct tool, hard negatives, then a random order of the
pool. The tools offered at K are the first K of that list, so a validation at K=64 (`--eval-n-candidates 64`) holds
the K=8 tools of the same request, and the difference between the two reports measures only the 56 extra tools,
not a new random draw. Every distinct (request, tool) pair is scored once.

The same sampler builds training rows, validation rows, the test requests and any extra set; every request has its
own random generator, seeded by the row set and the request text (see `toolicorn.config.seeds`), so adding,
removing or reordering requests never changes another request's candidates.

## Data files instead of split rules

You decide which requests are used for what, as with `Trainer(train_dataset=..., eval_dataset=...)` or the splits of
a Hub dataset: a tools file plus one request file per purpose. `train()` takes `train` and `val`, `validate()` takes
`test`, `recalibrate()` takes `val`. Nothing is split inside the package, so a test set stays the same file whatever
the training settings are; the fingerprints stored with every router warn when its files changed since training.

- Without `val`, 10% of the training requests are held out at random (by the training seed, so validation and
  recalibration rebuild exactly the same requests).
- Without `test`, `validate()` scores the validation requests and labels the numbers optimistic.
- **Unseen tools** (`unseen_tool_share`): a share of the tools that have validation requests is held out of
  training, and training never shows them even as wrong candidates. Validation then holds seen and unseen tools, and
  every report shows them apart. The tools are drawn with their own seed (`unseen_seed`) and stored with the router,
  so changing the training seed does not change them.
- The files are checked before any model is loaded: unknown tool ids are an error, a request text in two files is an
  error (nothing leaks from training into a test), and evaluation tools without training requests are warned about.

## Choosing the best epoch

After every epoch the model scores the fixed validation rows, before calibration. The epoch with the lowest
validation loss (`nll`, the mean yes/no loss over all request-tool pairs) is kept, and its weights become the
router. Then calibration is fitted on the same validation rows.

This is the usual way: keep the checkpoint with the best score on held-out data, as `load_best_model_at_end` does
in the Hugging Face `Trainer` (its default metric is also the validation loss). The loss is used, not the
accuracy, for two reasons:

- It does not depend on a threshold. The threshold is only chosen after training, so the accuracy at a fixed 0.5
  would judge each epoch by a decision rule the router will not use.
- It is a proper scoring rule: it is lowest when the probabilities are right. Accuracy only counts whether the best
  tool wins and moves in steps of 1/n on a small validation set.

Things to know:

- The loss covers every offered tool, so the many clearly wrong tools make up most of it.
- The validation rows are used three times: to pick the epoch, to fit the calibration and to choose the threshold.
  So the validation numbers after calibration are optimistic. Only the test requests are clean.
- With few epochs (the default is 3) the choice rarely matters. `training_info.json` stores the metrics of every
  epoch (`epochs`, `kept`).
