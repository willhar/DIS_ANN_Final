# Hearts Engine

A four-player, single-hand Hearts engine for bot and human-controlled clients.
It uses stable card IDs from `0` to `51`, exposes legal actions through a
framework-free step API, and is suitable for later batched `tf.keras`
inference.

Rules differ from standard Hearts in two ways:

- J♦ scores -10 and may be played on the first trick when otherwise legal.
- Shooting the moon gives each opponent 26 points. The shooter scores -10 if
  they also captured J♦, otherwise 0.

```python
from hearts_gym import HeartsEngine

engine = HeartsEngine(seed=1)
observation = engine.reset()

while True:
    result = engine.step(observation.legal_actions[0])
    if result.done:
        print(result.final_scores)
        break
    observation = result.observation
```

Install for development and run the tests:

```text
python -m pip install -e ".[dev]"
python -m pytest
```

The vendored game logic in `hearts_gym/envs` derives from
[HelmholtzAI-FZJ/hearts-gym](https://github.com/HelmholtzAI-FZJ/hearts-gym).
This project is distributed under GPLv2; see `LICENSE.md`.
