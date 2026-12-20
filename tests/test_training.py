"""Headless checks of the training simulation. Run from the repository root:

    uv run python -m unittest discover tests
"""
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main_flappy_bird as game
from Genetics.birdnetclass import BirdNet
from Genetics.populationclass import Population

NO_CAP = 10 ** 9
RUNS = 4


def setUpModule():
    game._init_sim_worker(34, 24, 52, 320)  # sprite sizes


def gold_bird():
    return game.load_model('45kGOLD')


def simulate(birds, looks_ahead, max_pipes=NO_CAP, stop_at_first_death=False, seed=1):
    population = Population(len(birds))
    population.individuals = birds
    population.stack_tensors(repeats=RUNS)
    return game.simulate_generation(population.batch_net, len(birds), RUNS, seed,
                                    stop_at_first_death, max_pipes, looks_ahead)


def fly_alone(bird, gaps):
    """Distance flown by one bird in the scalar game through the given gaps."""
    gaps = iter(gaps)
    bird.x, bird.y, bird.birdVelY = game.BIRD_X, game.SCREENHEIGHT / 2, 0
    start = game.SCREENWIDTH + 200
    pipes = [{'x': x, 'gap': next(gaps)} for x in (start, start + game.PIPE_SPACING)]
    frames = 0
    while True:
        frames += 1
        game.move_bird(bird, game.wants_flap(bird, pipes))
        for pipe in pipes:
            pipe['x'] += game.PIPE_SPEED
        if pipes[-1]['x'] < game.SCREENWIDTH - game.PIPE_SPACING:
            pipes.append({'x': game.PIPE_SPAWN_X, 'gap': next(gaps)})
        if pipes[0]['x'] < -game.PIPE_WIDTH:
            pipes.pop(0)
        if game.has_crashed(bird, pipes):
            return frames * abs(game.PIPE_SPEED)


class FitnessCredit(unittest.TestCase):
    def test_every_bird_keeps_its_own_fitness_through_ties(self):
        population = Population(100)
        rng = np.random.default_rng(0)
        for _ in range(20):
            flew = list(population.individuals)
            fitness = rng.integers(0, 4, len(flew)).astype(float)  # mostly ties
            order = population.rank(fitness)
            for bird, value in zip(flew, fitness):
                self.assertEqual(bird.distance, value)
            self.assertEqual([flew[i] for i in order], population.individuals)
            self.assertTrue(np.all(np.diff(fitness[order]) <= 0))
            population.evolve()


class Elitism(unittest.TestCase):
    def test_best_ever_and_current_best_both_survive(self):
        population = Population(20)
        population.rank(np.arange(20) + 100.0)
        best_ever = [t.copy() for t in population.individuals[0].tensors]
        self.assertTrue(population.evolve())

        fitness = np.zeros(20)
        fitness[5] = 50.0  # best of this generation, short of the record
        current = [t.copy() for t in population.individuals[5].tensors]
        population.rank(fitness)
        self.assertFalse(population.evolve())

        for kept, slot in ((current, 0), (best_ever, -1)):
            for a, b in zip(kept, population.individuals[slot].tensors):
                np.testing.assert_array_equal(a, b)


class Simulation(unittest.TestCase):
    def test_batched_and_scalar_games_agree(self):
        for looks_ahead in (False, True):
            birds = [gold_bird() for _ in range(12)]
            for bird in birds[1:]:
                bird.mutate(0.3)  # spread out how far they get
            for bird in birds:
                bird.looks_ahead = looks_ahead
            result = simulate(birds, looks_ahead, max_pipes=60)
            compared = 0
            for i, bird in enumerate(birds):
                for run in range(RUNS):
                    instance = i * RUNS + run
                    if result['scores'][instance] >= 60:
                        continue  # stopped by the cap, not by a crash
                    flown = fly_alone(bird, result['gap_log'][:, run].tolist())
                    self.assertEqual(flown, result['distances'][instance])
                    compared += 1
            self.assertGreater(compared, 0)

    def test_cap_ends_runs_of_birds_that_do_not_die(self):
        result = simulate([gold_bird()], looks_ahead=False, max_pipes=5)
        self.assertEqual(result['scores'].tolist(), [5] * RUNS)
        self.assertEqual(result['death_kind'].tolist(), [game.CRASH_STOPPED] * RUNS)


class PipeView(unittest.TestCase):
    def test_switch_to_next_pipe_once_cleared(self):
        pipes = [{'x': 5, 'gap': 220}, {'x': 218, 'gap': 300}]
        self.assertEqual(game.pipe_view(pipes, game.BIRD_X, True)[1], 300)
        self.assertEqual(game.pipe_view(pipes, game.BIRD_X, False)[1], 220)


class ModelFiles(unittest.TestCase):
    def test_round_trip_and_filtering(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(game, 'models_dir', folder):
            bird = BirdNet([6])
            game.save_model(bird, 'new')
            np.savez(os.path.join(folder, 'before_look_ahead.npz'), *bird.tensors)
            np.savez(os.path.join(folder, 'three_inputs.npz'), np.zeros((2, 3)), np.zeros((1, 2)))
            np.savez(os.path.join(folder, 'dump.npz'), array_0=np.zeros(5))

            names, hidden = game.get_saved_models()
            self.assertEqual(set(names), {'new', 'before_look_ahead'})
            self.assertEqual(hidden, 2)
            self.assertTrue(game.load_model('new').looks_ahead)
            self.assertFalse(game.load_model('before_look_ahead').looks_ahead)
            for a, b in zip(bird.tensors, game.load_model('new').tensors):
                np.testing.assert_array_equal(a, b)


if __name__ == '__main__':
    unittest.main()
