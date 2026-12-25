# Generation

- **Stopping vLLM**: killing the driver can orphan the engine process, which keeps the GPU full. Find
  it with `nvidia-smi --query-compute-apps=pid`, check that it is yours, then stop it.
- **Chunks**: with one chunk for all 128 rollouts, a crash loses everything. We used 32.
- **Shards** must produce distinct `rollout_idx`. `generate --shard` handles it; do not merge by hand.
- **Never mix sampling settings in one file.** `generate` sends any non-default run to a separate
  `.trial.jsonl` file for this reason.
- **Downloads**: many jobs fetching one model at the same time corrupted the cache. Fetch it once first.
- **Datasets move.** MathArena reworded three 2026 questions after our rollouts were made, so
  `problems.py` pins revisions.
- **Long tail**: some rollouts run to 32,768 tokens, so a chunk takes as long as its slowest one.
