import numpy as np

# Pre-computed reciprocals for faster input normalization (multiplication > division)
INV_144 = 1.0 / 144.0
INV_200 = 1.0 / 200.0
INV_8 = 1.0 / 8.0

# PCG64 via Generator - roughly 3x faster than the legacy global RandomState
# for the Gaussian draws in mutate().
rng = np.random.default_rng()


def sigmoid(x):
    """Squashed 0-1 activation. Only the visualiser needs this form - the game
    compares the raw pre-activation against 0, which is equivalent and cheaper.
    """
    return 1 / (1 + np.exp(-x))


def sigmoid_inplace(z):
    """sigmoid(z), written back into z without allocating a temporary."""
    np.negative(z, out=z)
    np.exp(z, out=z)
    z += 1.0
    np.reciprocal(z, out=z)


class BirdNet:
    # Network structure (can be overridden in __init__)
    inputNodeNum = 5      # dx1, dy1, dx2, dy2, velocity (both pipes visible)
    outputNodeNum = 1     # Single output: flap when the pre-activation is > 0

    def __init__(self, hidden_structure=None):
        if hidden_structure is None:
            hidden_structure = [4]

        self.tensors = []

        # Whether this net was trained to switch to the next pipe as soon as it
        # clears one (see pipe_view). Models saved before that rule are False.
        self.looks_ahead = True

        # Fitness
        self.distance = 0
        self.score = 0

        # Position
        self.x = 0
        self.y = 0

        # Game parameters
        self.birdVelY = 0
        self.output = None

        # Build network: input → hidden layers → output
        networkStructure = [self.inputNodeNum] + hidden_structure + [self.outputNodeNum]

        for i in range(len(networkStructure) - 1):
            columns = int(networkStructure[i])  # fan_in
            rows = int(networkStructure[i + 1])  # fan_out
            # Xavier uniform initialization: scales with layer size
            limit = np.sqrt(6.0 / (columns + rows))
            self.tensors.append(rng.uniform(-limit, limit, (rows, columns)))

        self.alloc_buffers()

    def alloc_buffers(self):
        """(Re)allocate the scratch used by process(). Call after replacing tensors."""
        # 1-D activations, one buffer per layer, reused every frame. Column
        # vectors (n, 1) cost an extra dimension in every dot() for nothing.
        self.inputs = np.zeros(self.tensors[0].shape[1])
        self.activations = [np.empty(t.shape[0]) for t in self.tensors]

    def set_input(self, dx1, dy1, dx2, dy2, velocity):
        """
            Sets values of input nodes (both pipes visible to network).
        """
        v0 = self.inputs
        # Normalize all to symmetric -1 to +1 range (using pre-computed reciprocals)
        v0[0] = (dx1 - 144) * INV_144   # Pipe 1: horizontal distance
        v0[1] = dy1 * INV_200           # Pipe 1: vertical distance to gap
        v0[2] = (dx2 - 144) * INV_144   # Pipe 2: horizontal distance
        v0[3] = dy2 * INV_200           # Pipe 2: vertical distance to gap
        v0[4] = velocity * INV_8        # Bird velocity

    def process(self):
        """
            Given input values, this updates the rest of the node values.
            Leaves the output layer's pre-activation in self.output.
        """
        tensors = self.tensors
        activations = self.activations
        last = len(tensors) - 1
        x = self.inputs
        for i in range(last + 1):
            out = activations[i]
            np.dot(tensors[i], x, out=out)
            x = out
            if i != last:
                sigmoid_inplace(x)

        # Left un-squashed: sigmoid is monotonic, so the flap test below is
        # exactly equivalent to sigmoid(output) > 0.5 and saves an exp().
        self.output = x[0]

    def flush_distance(self):

        self.distance = 0
        self.score = 0

    def mutate(self, mutation_strength=0.1, mutation_rate=0.1):
        """
            Mutates weights using vectorized numpy operations.
            mutation_rate: probability each weight is mutated (default 10%)
            mutation_strength: std dev of normal distribution for mutations
        """
        for tensor in self.tensors:
            mask = rng.random(tensor.shape) < mutation_rate
            num_mutations = int(mask.sum())
            if num_mutations > 0:
                tensor[mask] += rng.normal(0, mutation_strength, num_mutations)
                # Prevent unbounded weight drift (keeps sigmoid from saturating)
                np.clip(tensor, -2.0, 2.0, out=tensor)

    def fly_up(self):
        self.process()
        return self.output > 0.0
