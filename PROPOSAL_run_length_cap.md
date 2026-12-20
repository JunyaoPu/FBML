# Proposal: capping run length ("popcorn" cutoff)

Status: **superseded.** A fixed, configurable cap was built instead (`max_pipes`);
the death-rate cutoff below was not. Written alongside the compaction work
(see "Relationship to the compaction fix" below), which is already in.

## The problem

A training run ends only when *every* bird is dead:

```python
# main_flappy_bird.py, run loop
if num_alive == 0:
    ...
    break
```

There is no upper bound on frames. So a generation costs
`runs_per_bird x (lifetime of the single luckiest bird)`, and that lifetime
grows without limit as the population improves.

From `outputs/2026-09-09/221102_WIP-SEP-9.csv` (pop=1000, runs=10, fitness=avg):

| gen | best_raw (distance) | frames/gen |
|----:|--------------------:|-----------:|
|   1 |                 663 |        442 |
|  10 |              16,209 |     10,806 |
|  20 |              25,812 |     17,208 |
|  41 |             175,086 |    116,724 |

**Generation 41 simulates 264x the frames of generation 1.** Wall-clock per
generation is not converging on anything; it is growing roughly in step with
how good the birds are getting.

Two further consequences:

- **Training can hang outright.** `Population.evolve()` injects the unmutated
  best-ever bird into slot 0 every generation. The moment that bird can survive
  indefinitely — which `models/45kGOLD.npz` shows is reachable — the run never
  terminates and training stops producing generations, silently.
- **`run_diagnostic_solo()` has the same unbounded loop** and would hang on the
  same bird. It is a separate loop and needs its own cap.

## Relationship to the compaction fix

The compaction work already landed reclaims the cost of carrying *dead* birds.
What it does not remove is the cost of one bird flying alone for a very long
time. Measured on a 1000-bird population seeded from `45kGOLD.npz`, one run:

- 211,354 frames total
- before compaction: 20.4 s
- after compaction: 3.77 s
- cost of a frame with a single bird alive, post-compaction: 17.7 us

`211,354 x 17.7us = 3.74 s`. In other words, **after compaction essentially the
entire remaining cost of that run is one immortal bird flying solo.** That is
precisely what a cap removes, and it is the honest case for doing this.

So the cap is no longer mainly a speed optimisation — compaction took that.
Its remaining jobs are: bound the growth shown in the table above, and make the
hang impossible.

## The popcorn technique (preferred)

Birds die in a burst early on and then the death rate tails off — the same
shape as popcorn popping. Rather than picking a fixed distance in advance, stop
the run when the popping has died down.

Sketch:

```
W          = 200            # window, in frames
QUIET      = 0.005          # deaths per window, as a fraction of starting pop
deaths_in_window < QUIET * num_birds  ->  stop the run
```

Guards this needs:

1. **Warm-up.** Nothing dies before the first pipe arrives (~70 frames), so the
   rule would fire immediately on an empty window. Require either a minimum
   frame count or that cumulative deaths have passed some fraction (say 50%)
   before the rule is allowed to fire.
2. **Mid-run lulls.** The gap between pipes is ~67 frames; deaths cluster at
   pipes. `W` must span several pipes or the rule will trip in a normal gap.
3. **Parent-set floor.** Do not let it fire while `num_alive > parent_count`
   (`parent_fraction x population`, so 100 of 1000 today). Below that line every
   surviving bird is already guaranteed a parent slot, so stopping can only
   blur the *ordering within* the parent set, never *which* birds breed. That
   is a much weaker effect and is the main reason this rule is safer than a
   fixed distance cap.

Still worth a hard ceiling on top of it as a backstop, so a pathological death
curve cannot defeat the rule.

## The fitness question

Selection only ever uses the *order* of fitness values, never the magnitudes.
So a cutoff does damage exactly where it creates ties among birds that needed
ranking, and nowhere else:

- birds that died before the cutoff — ordering untouched
- birds alive at the cutoff — all tie

With the parent-set floor above, a tie only scrambles the pecking order inside
the parent group. That still has an effect: `Population.breed()` weights parent
selection by rank (`weights = [num_parents - i ...]`) and scales mutation
strength by rank (0.5x for the best, 1.5x for the worst), so rank is not purely
cosmetic.

**Tie-breaking is an open detail.** `Population.sort()` uses
`np.argsort(-distances)`, which defaults to quicksort and is *not* stable, so
tied birds land in an arbitrary order. If a large block of birds ties at the
cutoff, whichever ones happen to sort first inherit both the breeding advantage
and the gentlest mutation — and slot 0 also drives the best-ever/elitism path.
Either sort stably, or give survivors a genuine tiebreaker.

Note also that the fitness method changes how much any of this matters. With
`fitness_method='min'` (the current `training_settings.json`), a bird's fitness
is its *worst* run, so the long lucky run that sets the wall-clock cost barely
influences fitness at all — capping is nearly free. With `avg` or `geo` the
tail carries real weight.

## Alternatives considered

| option | bounds growth | fitness fidelity | notes |
|---|---|---|---|
| Fixed frame cap, configurable | yes | good if set above the parent cutoff | predictable, easy to reason about, but the right value drifts as birds improve |
| Popcorn (death-rate cutoff) | yes | good, with the parent-set floor | self-scaling; needs the three guards above |
| Adaptive: `2 x median lifetime of previous gen` | yes | good | simple, but the cap moves every generation so fitness is not comparable across generations |
| Stop at a fixed % dead | yes | poor if aggressive | can cut into the parent set and randomise selection there |

## If this gets built

- Cap `run_diagnostic_solo()` too — separate loop, same failure.
- Record whether a run ended by cutoff or by everyone dying; without it the
  training graphs silently flatten and look like convergence.
- `gen_best_raw` becomes bounded by the cutoff. It is currently the clearest
  signal of real progress in the logs, so it may need a companion metric.
- Decide the tie-break question above before, not after.
