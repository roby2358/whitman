export OPENBLAS_NUM_THREADS := "1"
export OMP_NUM_THREADS := "1"
corpus := "../agi2/samples/whitman.txt"

build:
    uv run --locked python compiler.py {{corpus}}

repl:
    ./repl.py

check:
    uv run --locked python -m unittest discover -s test

evaluate:
    uv run --locked python evaluate.py {{corpus}}

invention step:
    uv run --locked python -m experiments.invention.study {{corpus}} {{step}}

invention-samples:
    uv run --locked python -m experiments.invention.samples {{corpus}}

analogy step:
    uv run --locked python -m experiments.analogy.study {{corpus}} {{step}}
