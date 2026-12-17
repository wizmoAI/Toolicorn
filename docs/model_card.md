---
library_name: toolicorn
license: apache-2.0
tags: [tool-routing, cross-encoder, agents]
---

# Toolicorn router: <!-- TODO: name and version -->

A cross-encoder that picks the right tool for an AI agent, or none, with calibrated probabilities
([Toolicorn](https://github.com/wizmoAI/Toolicorn)).

## Use

```python
from toolicorn import Toolicorn

router = Toolicorn.from_pretrained("<!-- TODO: repo id -->", revision="<!-- TODO: tag -->")
decision = router.decide("What's the weather in Vienna?", {"get_weather": "Weather forecast for a city."})
```

## Intended use

<!-- TODO: what it is for (choosing among an agent's tools), what it is not for -->

## Training data

<!-- TODO: dataset repo and commit, sources and licences, how requests were written, the split (query / tool) -->

## Results

<!-- TODO: on the test split, the unseen-tool split and the labelled set, against the embedding baseline:
     acc, missed_call, wrong_tool, false_call, no_tool_recall, ece, with confidence intervals; K = 8 and more.
     The validation numbers after calibration are optimistic: the same rows chose the epoch and the calibration. -->

## Calibration and threshold

<!-- TODO: temperature, bias, decision calibration, threshold and the rule that chose it; the protocol
     (K, p_missing); recalibrate for your setting with `toolicorn calibrate` -->

## Limitations

<!-- TODO: languages, one decision per request, extrapolated probabilities of low-ranked tools, ... -->

## Environment

<!-- TODO: from training_info.json: versions, device, minutes, git commit -->
