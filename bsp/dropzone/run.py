"""CLI glue for N2/N3: fit the physics baseline on TRAIN seeds, then score train and held-out TEST, wind unknown and known."""
from __future__ import annotations
import json
from dataclasses import asdict

from . import physics
from .evaluate import Dataset, evaluate, render_markdown, split_of


def run(data_dir: str, fit: bool, out: str | None, params_path: str = physics.PARAMS_FILE, predictor: str = "physics") -> str:
    data = Dataset(data_dir)
    train, test = data.seeds("train"), data.seeds("test")
    parts = [f"# Drop-zone physics baseline ({physics.PhysicsParams().name})", "",
             f"Dataset `{data_dir}`: {len(data.seeds())} seeds. Split BY SEED: seed % 10 in 7,8,9 = TEST ({len(test)} seeds), "
             f"rest TRAIN ({len(train)}). Parameters are fitted on TRAIN only; TEST is the headline.", ""]
    if fit:
        params, table = physics.fit(data)
        with open(params_path, "w") as f:
            json.dump(asdict(params), f, indent=1)
        parts += ["## Fit (train only; best 5 of the grid by cost)", "", "```", *[json.dumps(r) for r in table[:5]], "```", ""]
    params = physics.load_params(params_path)
    parts += [f"Parameters `{params.digest()}`: `{json.dumps(asdict(params))}`", ""]
    make = physics.factory(params)
    if predictor == "learned":
        from . import learned
        make, gate = learned.shipped()
        parts += [f"Predictor: learned gate `{gate.model_id}` (p_star {gate.d['meta']['p_star']}, k {gate.d['meta']['k_consec']}) on the loose physics trigger.", ""]
    for split, seeds in (("TEST (held-out, headline)", test), ("TRAIN (fitted on; optimistic)", train)):
        for known in (False, True):
            res = evaluate(make, data, seeds, known_wind=known)
            parts.append(render_markdown(f"{split}", res))
    text = "\n".join(parts)
    if out:
        with open(out, "w", encoding="utf-8") as f:
            f.write(text)
    return text
