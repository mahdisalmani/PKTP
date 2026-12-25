# Representations

- **The quality map is linear on purpose.** With a few hundred training problems, a larger network
  memorizes them and does not rank held-out rollouts better.
- **Unit length matters in the correlation term.** With free norms, a rollout's norm leaks into its
  marginal success probability and changes even the k = 1 pick.
- **RepExp gets the standardized, unnormalized vectors**, with tau = 1.
- **Short rollouts keep their last state.** A rollout that ends before T uses all its tokens, so every
  pool has 128 members at every cutoff.
