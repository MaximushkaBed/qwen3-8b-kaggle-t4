static Params p0;
static void call_thread() {
  t4_paged_prefill_fwd(p0);
  done[current] = true;
}
extern "C" void host_run(Params p, int total) {
  p0 = p;
  const int n = NUM_THREADS;
  for (int y = 0; y < p.num_kv_heads; ++y)
    for (int x = 0; x < total / BLOCK_Q + p.num_seqs; ++x) {
      blockIdx = {x, y};
      for (int t = 0; t < n; ++t) {
        done[t] = false;
        getcontext(&fibers[t]);
        fibers[t].uc_stack.ss_sp = stacks[t];
        fibers[t].uc_stack.ss_size = sizeof(stacks[t]);
        fibers[t].uc_link = &mainctx;
        makecontext(&fibers[t], call_thread, 0);
      }
      while (!done[0]) {
        for (int t = 0; t < n; ++t) {
          if (done[t])
            std::abort();
          current = t;
          threadIdx = {t, 0};
          swapcontext(&mainctx, &fibers[t]);
        }
      }
      for (int t = 0; t < n; ++t)
        if (!done[t])
          std::abort();
    }
}
