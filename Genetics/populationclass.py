from Genetics.birdnetclass import BirdNet, INV_144, INV_200, INV_8, rng
import numpy as np

# Below this many simulated birds a frame is dominated by NumPy's per-call
# overhead rather than arithmetic and the dtype makes no difference. Above it
# float32 wins outright: float64 exp/tanh go through scalar libm on arm64
# (~3.5x slower per element) and the arrays are half the size.
FLOAT32_MIN_INSTANCES = 64


def clone_weights(parent, child):
    """Copy parent's weights to child (in-place to avoid allocation)."""
    for i in range(len(parent.tensors)):
        np.copyto(child.tensors[i], parent.tensors[i])
    return child


def fold_sigmoid_into_tanh(layers):
    """Rewrite stacked sigmoid layers into an equivalent tanh net.

    sigmoid(z) = 1/2 + tanh(z/2)/2, so a sigmoid hidden layer is a tanh layer
    on half the pre-activation, and the 1/2 offset it feeds forward folds into
    the next layer as a bias of half that layer's row sums. Applied through
    every layer this gives, for weights W_i and hidden outputs t_i = tanh(z_i):

        z_0 = (W_0 / 2) x
        z_i = (W_i / 4) t_{i-1} + rowsum(W_i) / 4        hidden i > 0
        z_L =  W_L      t_{L-1} + rowsum(W_L)            output (sign only)

    The output keeps the sign of the original pre-activation, so the flap
    decision is unchanged and saved models keep their behaviour. The bias is
    carried as an extra fan-in column paired with a constant-1 row in the
    previous activation buffer, so the forward pass is one einsum and one
    tanh per layer - the sigmoid's four ufunc passes become one.

    `layers` is the node-major (fan_out, fan_in, birds) stack; returns the
    transformed stack, biased layers one column wider.
    """
    last = len(layers) - 1
    folded = [layers[0] * 0.5]
    for i in range(1, last + 1):
        W = layers[i]
        scale = 1.0 if i == last else 0.25
        bias = W.sum(axis=1, keepdims=True) * scale
        folded.append(np.concatenate([W * scale, bias], axis=1))
    return folded


class BatchNet:
    """Every bird's weights in one array, laid out for batched inference.

    Stored node-major - (fan_out, fan_in, birds) - so the population is the
    contiguous axis and a layer reduces as a few full-length FMA passes, which
    fills the vector unit. Bird-major (birds, fan_out, fan_in) leaves a
    reduction only as long as the layer's fan-in, which cannot.

    Layers are in the folded tanh form from fold_sigmoid_into_tanh(): every
    layer after the first reads one extra input, a constant 1 kept as the last
    row of the previous layer's buffer, which carries the folded bias.
    """

    def __init__(self, layers):
        self.layers = layers
        self.n = layers[0].shape[2]
        self.dtype = layers[0].dtype
        self.inputs = np.empty((BirdNet.inputNodeNum, self.n), dtype=self.dtype)
        # Hidden buffers get the constant-1 bias row; the output buffer doesn't.
        self.buffers = [np.ones((W.shape[0] + 1, self.n), dtype=self.dtype) for W in layers[:-1]]
        self.buffers.append(np.empty((layers[-1].shape[0], self.n), dtype=self.dtype))
        # Activation views: everything but the bias row.
        self.acts = [b[:W.shape[0]] for b, W in zip(self.buffers, layers)]

    def subset(self, idx):
        """Restrict to `idx` (bird indices, in compact order)."""
        return BatchNet([np.ascontiguousarray(W[:, :, idx]) for W in self.layers])

    def forward(self, dx1, dy1, dx2, dy2, vel):
        """Batched forward pass over the birds still in play.

        Every bird sits at the same x, so the horizontal distances dx1/dx2 are
        scalars; dy1, dy2 and vel are (n,) arrays. Returns (n,) bool - which of
        them should flap.
        """
        x = self.inputs
        x[0] = (dx1 - 144) * INV_144      # Pipe 1: horizontal distance
        np.multiply(dy1, INV_200, out=x[1])  # Pipe 1: vertical distance to gap
        x[2] = (dx2 - 144) * INV_144      # Pipe 2: horizontal distance
        np.multiply(dy2, INV_200, out=x[3])  # Pipe 2: vertical distance to gap
        np.multiply(vel, INV_8, out=x[4])    # Bird velocity

        last = len(self.layers) - 1
        for i, W in enumerate(self.layers):
            out = self.acts[i]
            np.einsum('ijn,jn->in', W, x, out=out)
            if i != last:
                np.tanh(out, out=out)
            x = self.buffers[i]

        # The folded output keeps the sign of the original sigmoid
        # pre-activation, and sigmoid(z) > 0.5 is exactly z > 0.
        return x[0] > 0.0


class Population:

    def __init__(self, bird_num=50, parent_fraction=0.3, mutation_rate=0.1, hidden_structure=None):
        if hidden_structure is None:
            hidden_structure = [4]

        self.bird_num = bird_num
        self.parent_fraction = parent_fraction
        self.mutation_rate = mutation_rate
        self.hidden_structure = hidden_structure

        self.individuals = [BirdNet(hidden_structure=hidden_structure) for _ in range(bird_num)]
        self.best_ever_weights = None
        self.best_ever_distance = 0

    def population_divide(self):
        """Separates population into parents and unfit."""
        parent_num = int(self.parent_fraction * len(self.individuals))
        # Ensure at least 1 parent (needed for breeding)
        parent_num = max(1, parent_num)
        parents = self.individuals[:parent_num]
        unfit = self.individuals[parent_num:]
        return parents, unfit

    def breed(self, parents, unfit):
        """Clone parents into unfit slots, then mutate.
        Higher-ranked parents are more likely to be selected."""
        num_parents = len(parents)
        if num_parents == 0 or len(unfit) == 0:
            return unfit  # Nothing to breed

        # Rank weights (parent 0 gets num_parents, parent 1 gets num_parents-1,
        # ...) as one normalised CDF, sampled in a single draw. random.choices()
        # re-accumulates the whole weight list on every call, which makes the
        # per-child loop O(children x parents) in Python.
        cdf = np.cumsum(np.arange(num_parents, 0, -1, dtype=np.float64))
        cdf /= cdf[-1]
        parent_ids = np.searchsorted(cdf, rng.random(len(unfit)))
        # Scale mutation: best parent = 0.5x, worst parent = 1.5x
        scales = 0.5 + parent_ids / max(1, num_parents - 1)

        for child, parent_idx, scale in zip(unfit, parent_ids, scales):
            clone_weights(parents[parent_idx], child)
            child.mutate(mutation_strength=self.mutation_rate * scale, mutation_rate=0.1)
        return unfit

    def rank(self, fitness):
        """Credit fitness[i] to individuals[i], then sort best first.

        Returns the order applied, so callers can line their own per-bird
        arrays up with the ranking.
        """
        for bird, value in zip(self.individuals, fitness):
            bird.distance = value
        order = np.argsort(-np.asarray(fitness), kind='stable')
        self.individuals = [self.individuals[i] for i in order]
        return order

    def evolve(self):
        """Advances to next generation, inserting children into population.
        Call rank() first."""
        # Track best-ever bird
        current_best = self.individuals[0]
        is_new_best = current_best.distance > self.best_ever_distance
        if is_new_best:
            self.best_ever_distance = current_best.distance
            self.best_ever_weights = [t.copy() for t in current_best.tensors]
            print(f"New best ever! Distance: {self.best_ever_distance}")

        parents, unfit = self.population_divide()
        children = self.breed(parents, unfit)

        self.individuals = parents + children

        # Elitism: parents carry over unmutated, so a new best is already in
        # slot 0. Otherwise the best-ever takes the last child's slot, leaving
        # this generation's best alone.
        if not is_new_best and self.best_ever_weights is not None:
            for i, tensor in enumerate(self.best_ever_weights):
                self.individuals[-1].tensors[i] = tensor.copy()

        fitness_list = [x.distance for x in self.individuals]
        std_fitness = np.std(fitness_list)
        average_fitness = np.average(fitness_list)
        print("Mean: ", average_fitness)
        print("Sigma:", std_fitness)

        for x in self.individuals:
            x.flush_distance()

        return is_new_best

    def stack_tensors(self, repeats=1):
        """Build this generation's BatchNet. Call once after evolve().

        `repeats` tiles every bird that many times so several independent runs
        can share one forward pass; instance index is bird_idx * repeats + run.
        """
        num_instances = len(self.individuals) * repeats
        dtype = np.float32 if num_instances >= FLOAT32_MIN_INSTANCES else np.float64

        layers = []
        for layer_idx in range(len(self.individuals[0].tensors)):
            # (birds, fan_out, fan_in)
            stacked = np.stack([bird.tensors[layer_idx] for bird in self.individuals])
            if repeats > 1:
                stacked = np.repeat(stacked, repeats, axis=0)
            layers.append(np.ascontiguousarray(stacked.transpose(1, 2, 0), dtype=dtype))
        self.batch_net = BatchNet(fold_sigmoid_into_tanh(layers))
