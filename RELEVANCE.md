# A computational definition of relevance

**A distinction is predictively relevant within a context if knowing which
alternative holds changes the distribution of a specified consequence.**

Suppose we see a red circle ring a bell and a blue square sound a drum.
What will a red square do? The two demonstrations leave the question
open. In a world where color predicts the sound, we should keep *red*.
In a world where shape predicts the sound, we should keep *square*.
The object hasn't changed. What we need to remember about it has.

Relevance belongs to a distinction, a context and a question together.
Even in the first world, shape might matter if we ask which objects roll.

## Definition

Let $C=c$ specify what we already know, $X$ the feature in question,
and $Y$ the consequence we want to predict. In Whitman, $X$ might be
the word occupying a particular position. $Y$ might be the next word,
a later event or the answer to a query.

For an observed value $x$ with positive support, define its relevance as
the total variation distance between the forecast with that information
and the forecast before we learn it.

$$
r(x;c,Y)=\frac12\sum_y
\left|P(Y=y\mid C=c,X=x)-P(Y=y\mid C=c)\right|.
$$

A score of 0 means that learning $x$ leaves every outcome probability
unchanged. A score of 0.3 means that some set of outcomes gains 30
percentage points of probability and no set gains more. The most likely
outcome may stay the same.

To ask about the feature as a whole, average over its possible values.

$$
R(X;c,Y)=\sum_x P(X=x\mid C=c)\,r(x;c,Y).
$$

For discrete variables, $R=0$ exactly when $X$ and $Y$ are independent
within this context. Each term is nonnegative, so the average can vanish
only if every supported value leaves the forecast unchanged. An unobserved
alternative remains unresolved.

## Which distinctions can an abstraction discard?

Suppose we know the object is red and are considering replacing *red*
with *blue*. Compare those two forecasts directly.

$$
d_c(x,x')=\frac12\sum_y
\left|P(Y=y\mid c,x)-P(Y=y\mid c,x')\right|.
$$

When $d_c(x,x')=0$, an abstraction can merge those values without losing
predictive information about this outcome in this context. Grouping all
values with identical forecasts gives the coarsest such partition.
If red and orange always ring the bell, the processor can remember
*bell color* and forget which shade it saw.

For several contexts and questions, require agreement on each supported
comparison and record missing evidence. A positive tolerance needs care.
Two small differences in succession can add up to a large one.

This connects relevance to [operational meaning](ONTOLOGY.md#meaning-as-a-distinction-that-can-matter-later).
The probes specify which consequences matter. Relevance measures how
much a particular distinction matters to one of them. Preserving those
forecasts at one step still leaves the intertwiner question open. Do
the abstract and concrete updates continue to agree after another input?

## What Whitman calculates

The [distinction head](writer.py) estimates
a local version of the first score. It collects construction windows
matching at least three of five known positions. For slot $j$ let $N$
be the neighborhood size, $n_j$ the number matching the current slot
value, $P$ the neighborhood's ending distribution, and $k_j(y)$ the
count of matching windows ending in $y$.

$$
Q_j(y)=\frac{k_j(y)+4P(y)}{n_j+4},
\qquad
\hat r_j=\frac12\sum_y|Q_j(y)-P(y)|.
$$

The [writer](writer.py) admits a history when it has at least eight
other matching occurrences and some estimated shift is positive.
It splits a unit vote evenly among known positions. In the current
combined corpus, 36,632 histories have enough support and 33,008 pass
the shift test. The test applies to the window. It cannot establish
which individual word caused the change in likely endings.

The neighborhood is selected using the visible prefix, which can include
the very slot being scored. This makes the head a heuristic estimator.
For a clean comparison, specify the reference context independently of
the distinction under test.

## Where the definition needs care

- **Evidence can be redundant.** If shape already tells us the color,
  learning the color adds nothing to a forecast conditioned on shape.
- **A combination can matter when its parts appear irrelevant.** If
  the bell rings exactly when two fair coins agree, either coin alone
  scores zero. The pair determines the outcome. A head that only scores
  individual positions will miss this relationship.
- **Predictive relevance does not establish causation.** A wet street
  can predict an open umbrella. Drying the street need not close it.

The next question for Whitman is whether it can discover the right
unit of comparison. Sometimes the smallest relevant thing is a relationship.
