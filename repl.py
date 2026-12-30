#!/usr/bin/env -S uv run --locked python
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

from compiler import MODEL, words
from model import Model, combine

HELP = "Enter a prompt, /inspect TEXT, /length 1..512, /seed N, /arch W, /event W, /help or /exit."


def inspect(model, prompt):
    prefix = [model.index.get(w, 0) for w in prompt]
    base, reads = model.inspect(prefix)
    routed = combine(base, reads, model.routed)
    final = model.predict(prefix)
    print("+", " ".join(model.terms[prefix]))
    for name, p in zip(
        (
            "forecast",
            "pointer",
            "direct1",
            "follow1",
            "direct2",
            "follow2",
            "event",
            "routed",
            "output",
        ),
        (base, *reads, routed, final),
    ):
        top = [f"{model.terms[i]} {p[i]:.2%}" for i in p.argsort()[:-6:-1] if p[i]]
        print(f"+ {name:9}", ", ".join(top) or "abstains")


def chat(path):
    if not path.exists():
        raise SystemExit("Run just build first.")
    with np.load(path) as bank:
        model = Model(bank)
    seed, length = 97, 48
    print("+ Whitman ·", HELP)
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        command, _, arg = line.partition(" ")
        if line == "/exit":
            break
        if command == "/seed" and arg.isdecimal() and len(arg) <= 18:
            seed = int(arg)
            print("+ Seed", seed)
        elif (
            command == "/length"
            and arg.isdecimal()
            and len(arg) <= 3
            and 1 <= int(arg) <= 512
        ):
            length = int(arg)
            print("+ Length", length)
        elif command == "/arch":
            try:
                w = float(arg)
                if 0.0 <= w <= 2.0:
                    model.forward.arch_weight = w
                    print(f"+ Arch weight {w:g}")
                else:
                    print("+", HELP)
            except ValueError:
                print("+", HELP)
        elif command == "/event":
            try:
                w = float(arg)
                if np.isfinite(w) and 0.0 <= w <= 0.80:
                    model.event_weight = w
                    model.routed[-1] = w
                    print(f"+ Event weight {w:g}")
                else:
                    print("+", HELP)
            except ValueError:
                print("+", HELP)
        elif command == "/inspect" and words(arg):
            inspect(model, words(arg))
        elif line.startswith("/") or not words(line):
            print("+", HELP)
        else:
            prompt = words(line)
            print("+", " ".join(prompt), model.generate(prompt, length, seed))


if __name__ == "__main__":
    chat(MODEL)
