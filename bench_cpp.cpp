#include <torch/torch.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <chrono>
#include <cstdio>
#include <vector>

using Clock = std::chrono::high_resolution_clock;

std::vector<std::pair<int64_t, int64_t>> make_shapes() {
  std::vector<std::pair<int64_t, int64_t>> shapes;
  // Scaled to ~1.1B params: a realistic per-GPU footprint for a 4.4B model
  // FSDP-sharded across 2 GPUs, leaving headroom for foreach's extra
  // full-size temporary tensors (sqrt/add intermediates across all params).
  int64_t hidden = 2560, inter = 9728;
  for (int i = 0; i < 10; i++) {
    for (int j = 0; j < 4; j++) shapes.push_back({hidden, hidden});
    shapes.push_back({inter, hidden});
    shapes.push_back({inter, hidden});
    shapes.push_back({hidden, inter});
  }
  shapes.push_back({151936, hidden});  // embedding (tied with lm_head, one copy)
  return shapes;
}

std::vector<torch::Tensor> make_params(const std::vector<std::pair<int64_t,int64_t>>& shapes, torch::Device device) {
  std::vector<torch::Tensor> params;
  for (auto& s : shapes) {
    auto t = torch::randn({s.first, s.second}, torch::dtype(torch::kFloat32).device(device)).set_requires_grad(true);
    params.push_back(t);
  }
  return params;
}

void set_grads(std::vector<torch::Tensor>& params) {
  torch::NoGradGuard no_grad;
  for (auto& p : params) {
    p.mutable_grad() = torch::randn_like(p);
  }
}

double bench(const std::string& name, const std::vector<std::pair<int64_t,int64_t>>& shapes,
             torch::Device device, bool foreach, bool fused, bool capturable) {
  double ms_per_step;
  {
    auto params = make_params(shapes, device);
    torch::optim::AdamWOptions options(1e-6);
    options.foreach(foreach);
    options.fused(fused);
    options.capturable(capturable);
    torch::optim::AdamW opt(params, options);
    set_grads(params);

    for (int i = 0; i < 3; i++) {
      opt.step();
      set_grads(params);
    }
    torch::cuda::synchronize();

    const int N = 20;
    auto t0 = Clock::now();
    for (int i = 0; i < N; i++) {
      opt.step();
      set_grads(params);
    }
    torch::cuda::synchronize();
    auto t1 = Clock::now();
    ms_per_step = std::chrono::duration<double, std::milli>(t1 - t0).count() / N;
    std::printf("%-30s %8.3f ms/step\n", name.c_str(), ms_per_step);
    // params and opt destruct here, at end of scope, before emptyCache()
  }
  c10::cuda::CUDACachingAllocator::emptyCache();
  return ms_per_step;
}

double bench_capturable_graph(const std::vector<std::pair<int64_t,int64_t>>& shapes, torch::Device device,
                               bool use_fused, const std::string& label) {
  auto params = make_params(shapes, device);
  torch::optim::AdamWOptions options(1e-6);
  options.foreach(!use_fused);
  options.fused(use_fused);
  options.capturable(true);
  torch::optim::AdamW opt(params, options);
  set_grads(params);

  // warmup required before CUDA graph capture (allocator needs to settle)
  for (int i = 0; i < 3; i++) {
    opt.step();
    set_grads(params);
  }
  torch::cuda::synchronize();

  at::cuda::CUDAGraph graph;
  {
    at::cuda::CUDAStream capture_stream = at::cuda::getStreamFromPool();
    at::cuda::CUDAStreamGuard guard(capture_stream);
    graph.capture_begin();
    opt.step();
    graph.capture_end();
  }
  torch::cuda::synchronize();

  const int N = 20;
  auto t0 = Clock::now();
  for (int i = 0; i < N; i++) {
    graph.replay();
  }
  torch::cuda::synchronize();
  auto t1 = Clock::now();
  double ms_per_step = std::chrono::duration<double, std::milli>(t1 - t0).count() / N;
  std::printf("%-30s %8.3f ms/step\n", label.c_str(), ms_per_step);
  params.clear();
  c10::cuda::CUDACachingAllocator::emptyCache();
  return ms_per_step;
}

int main() {
  torch::manual_seed(0);
  auto device = torch::kCUDA;
  auto shapes = make_shapes();
  int64_t total = 0;
  for (auto& s : shapes) total += s.first * s.second;
  std::printf("num tensors: %zu, total params: %.2fB\n", shapes.size(), total / 1e9);
  std::printf("\n");

  bench("C++ eager (foreach=false)", shapes, device, false, false, false);
  bench("C++ foreach=true", shapes, device, true, false, false);
  bench("C++ fused=true", shapes, device, false, true, false);
  bench_capturable_graph(shapes, device, false, "capturable+foreach (graph replay)");
  bench_capturable_graph(shapes, device, true, "capturable+fused (graph replay)");

  return 0;
}
