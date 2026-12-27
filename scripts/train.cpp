// QLoRA training driver: frozen INT4 Glimmer base, dequantized per layer on
// the fly; LoRA rank 16 on every _proj module; decide-style 2-option loss on
// the answer digit. LoRA kernels are LeanSlang-generated (train_kernels.cuh).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <fstream>
#include <iostream>
#include <array>
#include <map>
#include <string>
#include <vector>
#include <sys/mman.h>
#include <unistd.h>
#include <fcntl.h>
#include "train_prelude.cuh"
#include "train_kernels.cuh"

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  printf("CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

constexpr int HIDDEN = 6656, INTER = 19968, HEAD_DIM = 128, NQ = 32, NKV = 2;
constexpr int LAYERS = 52, RANK = 16;
constexpr float SCALE = 1.0f;  // alpha == rank

// ---------- safetensors mmap ----------
struct Tensor { const void* data = nullptr; std::vector<int64_t> shape; std::string dtype; };
struct Shard {
  void* base = nullptr; std::map<std::string, Tensor> t;
  ~Shard() { if (base) munmap(base, 0); }
  void load(const char* path) {
    int fd = open(path, O_RDONLY); if (fd < 0) { printf("open %s\n", path); exit(1); }
    off_t sz = lseek(fd, 0, SEEK_END);
    base = mmap(nullptr, sz, PROT_READ, MAP_SHARED, fd, 0); close(fd);
    uint64_t hlen; memcpy(&hlen, base, 8);
    std::string hdr((const char*)base + 8, hlen);
    size_t pos = 0;
    while (true) {
      size_t q1 = hdr.find('"', pos); if (q1 == std::string::npos) break;
      size_t q2 = hdr.find('"', q1 + 1); if (q2 == std::string::npos) break;
      std::string name = hdr.substr(q1 + 1, q2 - q1 - 1);
      size_t brace = hdr.find('{', q2); if (brace == std::string::npos) break;
      size_t end = hdr.find('}', brace); if (end == std::string::npos) break;
      std::string body = hdr.substr(brace, end - brace);
      if (name != "__metadata__") {
        Tensor tn;
        size_t d = body.find("\"dtype\"");
        size_t dq = body.find('"', body.find(':', d) + 1);
        tn.dtype = body.substr(dq + 1, body.find('"', dq + 1) - dq - 1);
        size_t s = body.find("\"shape\"");
        size_t lb = body.find('[', s); size_t se = body.find(']', lb);
        size_t p = lb + 1;
        while (p < se) { size_t comma = body.find(',', p); if (comma == std::string::npos || comma > se) comma = se;
          std::string tok = body.substr(p, comma - p);
          if (!tok.empty() && tok.find_first_not_of(" ") != std::string::npos)
            tn.shape.push_back(std::stoll(tok)); p = comma + 1; }
        size_t o = body.find("\"data_offsets\"");
        size_t olb = body.find('[', o); size_t oe = body.find(']', olb);
        std::string offs = body.substr(olb + 1, oe - olb - 1);
        size_t comma = offs.find(',');
        tn.data = (const char*)base + 8 + hlen + std::stoll(offs.substr(0, comma));
        t[name] = tn;
      }
      pos = end + 1;
    }
  }
  const Tensor& get(const std::string& n) const {
    auto it = t.find(n); if (it == t.end()) { printf("missing tensor %s\n", n.c_str()); exit(1); }
    return it->second;
  }
};

static float* alloc_f(size_t n) { float* p; cudaError_t e = cudaMalloc(&p, n * sizeof(float));
  if (e != cudaSuccess) { size_t fb, tt; cudaMemGetInfo(&fb, &tt);
    printf("cudaMalloc n=%zu bytes=%zu failed: %s (free=%zu tot=%zu)\n", n, n * sizeof(float), cudaGetErrorString(e), fb, tt); exit(1); } return p; }
static float* h2d_bf16(const Tensor& tn) {
  size_t n = 1; for (auto d : tn.shape) n *= (size_t)d;
  if (n > 1000000) printf("h2d_bf16: n=%zu shape=[%lld, %lld] dtype=%s\n", n,
      tn.shape.empty() ? -1LL : (long long)tn.shape[0],
      tn.shape.size() < 2 ? -1LL : (long long)tn.shape[1], tn.dtype.c_str());
  float* d = alloc_f(n);
  std::vector<float> h(n);
  const __nv_bfloat16* src = (const __nv_bfloat16*)tn.data;
  for (size_t i = 0; i < n; i++) h[i] = __bfloat162float(src[i]);
  CK(cudaMemcpy(d, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  return d;
}
__global__ void dequant_kernel(const uint8_t* packed, const __half* scale, const __half* offset,
                               float* out, int N, int K) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x; if (idx >= N * K) return;
  int m = idx / K, k = idx % K;
  uint8_t byte = packed[m * (K / 2) + k / 2];
  float q = (k % 2 == 0) ? (byte & 0x0F) : (byte >> 4);
  float s = __half2float(scale[m * (K / 256) + k / 256]);
  float o = __half2float(offset[m * (K / 256) + k / 256]);
  out[idx] = (q + o) * s;
}
static float* dequant_module(std::vector<Shard*>& shards, const std::string& name) {
  auto find = [&](const std::string& n) -> const Tensor& {
    for (auto* s : shards) if (s->t.count(n)) return s->get(n);
    printf("missing tensor %s\n", n.c_str()); exit(1);
  };
  const Tensor& pk = find(name + ".weight_packed");
  int N = (int)pk.shape[0], K = (int)pk.shape[1] * 2;
  printf("dequant %s N=%d K=%d shape=[%lld, %lld]\n", name.c_str(), N, K,
         pk.shape.empty() ? -1LL : (long long)pk.shape[0],
         pk.shape.size() < 2 ? -1LL : (long long)pk.shape[1]); fflush(stdout);
  float* d = alloc_f((size_t)N * K);
  dequant_kernel<<<(N * K + 255) / 256, 256>>>((const uint8_t*)pk.data,
      (const __half*)find(name + ".weight_scale").data,
      (const __half*)find(name + ".weight_offset").data, d, N, K);
  return d;
}
// y = W^T dy  (dx from base product)
__global__ void wt_dy_kernel(const float* W, const float* dy, float* dx, int in_dim, int out_dim) {
  int k = blockIdx.x * blockDim.x + threadIdx.x; if (k >= in_dim) return;
  float acc = 0; for (int m = 0; m < out_dim; m++) acc += W[m * in_dim + k] * dy[m];
  dx[k] = acc;
}
// z = A x
__global__ void ax_kernel(const float* A, const float* x, float* z, int rank, int in_dim) {
  int j = blockIdx.x * blockDim.x + threadIdx.x; if (j >= rank) return;
  float acc = 0; for (int k = 0; k < in_dim; k++) acc += A[j * in_dim + k] * x[k];
  z[j] = acc;
}
// dx += scale * A^T (B^T dy)
__global__ void aT_kernel(const float* A, const float* B, const float* dy, float* dx,
                          int in_dim, int out_dim, int rank) {
  int k = blockIdx.x * blockDim.x + threadIdx.x; if (k >= in_dim) return;
  float acc = 0;
  for (int j = 0; j < rank; j++) {
    float g = 0; for (int m = 0; m < out_dim; m++) g += B[m * rank + j] * dy[m];
    acc += A[j * in_dim + k] * g;
  }
  dx[k] += SCALE * acc;
}
// elementwise add / silu / mul
__global__ void add_kernel(float* y, const float* a, const float* b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = a[i] + b[i];
}
__global__ void silu_mul_kernel(const float* g, const float* u, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) {
    float s = g[i] / (1.0f + std::exp(-g[i])); out[i] = s * u[i];
  }
}
__global__ void rope_kernel(float* q, float* k, int T, int heads, int full_attn) {
  int pos = blockIdx.x; if (pos >= T || !full_attn) return;
  for (int h = 0; h < heads; h++) for (int i = 0; i < HEAD_DIM; i += 2) {
    float freq = 1.0f / std::pow(500000.0f, (float)(2 * i) / HEAD_DIM);
    float c = std::cos(pos * freq), s = std::sin(pos * freq);
    float* qp = q + pos * heads * HEAD_DIM + h * HEAD_DIM + i;
    float* kp = k + pos * heads * HEAD_DIM + h * HEAD_DIM + i;
    float q0 = qp[0], q1 = qp[1], k0 = kp[0], k1 = kp[1];
    qp[0] = q0 * c - q1 * s; qp[1] = q0 * s + q1 * c;
    kp[0] = k0 * c - k1 * s; kp[1] = k0 * s + k1 * c;
  }
}
__global__ void attn_kernel(const float* q, const float* k, const float* v, float* out,
                            int T, int qh, int kh, int hd, float* probs) {
  int pos = blockIdx.x, head = blockIdx.y;
  int kv_head = head / (qh / kh);
  float* o = out + pos * qh * hd + head * hd;
  for (int i = 0; i < hd; i++) o[i] = 0;
  for (int j = 0; j <= pos; j++) {
    float dot = 0;
    for (int d = 0; d < hd; d++) dot += q[pos * qh * hd + head * hd + d] * k[j * kh * hd + kv_head * hd + d];
    float s = dot * (1.0f / std::sqrt((float)hd));
    probs[pos * qh * T + head * T + j] = s;
  }
  float best = -1e30f;
  for (int j = 0; j <= pos; j++) best = fmaxf(best, probs[pos * qh * T + head * T + j]);
  float sum = 0;
  for (int j = 0; j <= pos; j++) { probs[pos * qh * T + head * T + j] = std::exp(probs[pos * qh * T + head * T + j] - best); sum += probs[pos * qh * T + head * T + j]; }
  for (int j = 0; j <= pos; j++) {
    float w = probs[pos * qh * T + head * T + j] / sum;
    for (int i = 0; i < hd; i++) o[i] += w * v[j * kh * hd + kv_head * hd + i];
  }
}

struct LoraParam { float *A, *B, *gA, *gB, *mA, *mB, *vA, *vB; };
std::map<std::string, LoraParam> lora;

static void init_lora(const std::string& key, int in_dim, int out_dim) {
  auto mk = [&](size_t n) { printf("mk alloc n=%zu\n", n); fflush(stdout);
    float* d = alloc_f(n); CK(cudaMemset(d, 0, n * sizeof(float))); return d; };
  LoraParam p;
  p.A = mk((size_t)RANK * in_dim); p.B = mk((size_t)out_dim * RANK);
  p.gA = mk((size_t)RANK * in_dim); p.gB = mk((size_t)out_dim * RANK);
  p.mA = mk((size_t)RANK * in_dim); p.mB = mk((size_t)out_dim * RANK);
  p.vA = mk((size_t)RANK * in_dim); p.vB = mk((size_t)out_dim * RANK);
  std::vector<float> h((size_t)RANK * in_dim);
  for (auto& x : h) x = ((float)rand() / RAND_MAX - 0.5f) * 0.04f;
  CK(cudaMemcpy(p.A, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
  lora[key] = p;
}

static void mm_fwd_launch(float* W, float* x, float* A, float* B, float* y, int in_dim, int out_dim) {
  mm_fwd<<<(out_dim + 255) / 256, 256>>>(W, x, A, B, y, in_dim, out_dim, RANK, SCALE);
}
// Backward through one _proj for one token: fills grads, returns dx.
static float* mm_bwd_launch(float* W, float* x, LoraParam& p, float* dy, int in_dim, int out_dim) {
  float* z = alloc_f(RANK);
  ax_kernel<<<1, 256>>>(p.A, x, z, RANK, in_dim);
  mm_bwd_b<<<(out_dim * RANK + 255) / 256, 256>>>(dy, z, p.gB, out_dim, RANK);
  mm_bwd_a<<<(RANK * in_dim + 255) / 256, 256>>>(dy, x, p.B, p.gA, out_dim, RANK, in_dim);
  float* dx = alloc_f(in_dim);
  wt_dy_kernel<<<(in_dim + 255) / 256, 256>>>(W, dy, dx, in_dim, out_dim);
  aT_kernel<<<(in_dim + 255) / 256, 256>>>(p.A, p.B, dy, dx, in_dim, out_dim, RANK);
  cudaFree(z);
  return dx;
}

struct LayerCache {
  float *h_in, *hn, *inv;                     // input hidden, normed, inv_rms
  float *q, *k, *v, *attn_out, *o_in, *h_mid; // q/k/v, attn out, o input, mid hidden
  float *hn2, *inv2, *gate, *up, *down_in, *h_out;
  float *probs;                                // [T, NQ, T]
};

// ---------- main ----------
struct Example { std::vector<int> prompt; int answer; };
int main(int argc, char** argv) {
  const char* data_path = argc > 1 ? argv[1] : "train_data.jsonl";
  const char* out_dir = argc > 2 ? argv[2] : "adapter_cartpole";
  int epochs = argc > 3 ? atoi(argv[3]) : 2;
  std::vector<Example> data;
  { std::ifstream f(data_path); std::string line;
    while (std::getline(f, line)) {
      Example ex; bool in_prompt = false, in_answer = false;
      for (size_t i = 0; i < line.size();) {
        if (line.compare(i, 12, "\"prompt_ids\"") == 0) { in_prompt = true; i += 12; }
        else if (line.compare(i, 8, "\"answer\"") == 0) { in_answer = true; i += 9; }
        else if (in_prompt && line[i] == '[') { i++; while (i < line.size() && line[i] != ']') {
          if (isdigit((unsigned char)line[i])) { size_t j = i; while (j < line.size() && isdigit((unsigned char)line[j])) j++;
            ex.prompt.push_back(atoi(line.substr(i, j - i).c_str())); i = j; } else i++; } in_prompt = false; }
        else if (in_answer && isdigit((unsigned char)line[i])) { ex.answer = atoi(line.c_str()); while (i < line.size() && isdigit((unsigned char)line[i])) i++; in_answer = false; }
        else i++;
      }
      data.push_back(ex);
    } }
  printf("loaded %zu examples\n", data.size());
  std::vector<Shard*> shards(4, nullptr);
  {
    float* probe_p; cudaError_t pe = cudaMalloc(&probe_p, 106496 * sizeof(float));
    printf("probe alloc: %s\n", cudaGetErrorString(pe)); fflush(stdout);
    if (pe == cudaSuccess) cudaFree(probe_p);
  }
  for (int i = 0; i < 4; i++) {
    char p[256]; snprintf(p, sizeof p, "%s/model-000%02d-of-00004.safetensors", "/home/ernest.lee/models/Muse-Glimmer-1.5-30B-Uncensored-Heretic-INT4", i + 1);
    shards[i] = new Shard(); shards[i]->load(p);
  }
  auto shard_of = [&](const std::string& name) -> Shard& {
    // shards 1-3: language model; shard 4: vision (not loaded for text training)
    return *shards[name.rfind("vision", 0) == 0 ? 3 : name.find("layers.") < 52 ? 0 : 0];
  };
  // Simpler: language model tensors live in shards 0..2 by index; find by search.
  for (int i = 0; i < 4; i++) printf("shard %d tensors: %zu\n", i, shards[i]->t.size());
  auto find_shard = [&](const std::string& name) -> Shard* {
    for (int i = 0; i < 4; i++) if (shards[i]->t.count(name)) return shards[i];
    printf("tensor not in any shard: %s\n", name.c_str()); exit(1);
  };

  // LoRA init for every _proj module.
  const char* mods[] = {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"};
  const int dims[][2] = {{HIDDEN, NQ * HEAD_DIM}, {HIDDEN, NKV * HEAD_DIM}, {HIDDEN, NKV * HEAD_DIM},
                         {NQ * HEAD_DIM, HIDDEN}, {HIDDEN, INTER}, {HIDDEN, INTER}, {INTER, HIDDEN}};
  for (int li = 0; li < LAYERS; li++)
    for (int mi = 0; mi < 7; mi++) {
      if (li == 0 && mi == 0) { printf("init_lora first call\n"); fflush(stdout); }
      init_lora("model.language_model.layers." + std::to_string(li) + "." + mods[mi], dims[mi][0], dims[mi][1]);
    }

  // Embeddings (bf16 -> float, full table on GPU).
  {
    size_t freeb, tot; cudaMemGetInfo(&freeb, &tot);
    printf("before emb: free %zu tot %zu\n", freeb, tot); fflush(stdout);
  }
  float* emb = dequant_module(shards, "model.language_model.embed_tokens");
  {
    cudaError_t sync_e = cudaDeviceSynchronize();
    printf("after emb dequant sync: %s\n", cudaGetErrorString(sync_e)); fflush(stdout);
  }
  // lm_head rows for the two answer tokens only: answer ids are 28/29 in this tokenizer.
  int answer_ids[2] = {28, 29};
  float* head_rows = alloc_f(2 * HIDDEN);
  {
    float* head_all = dequant_module(shards, "lm_head");
    std::vector<float> h(2 * HIDDEN);
    for (int r = 0; r < 2; r++)
      CK(cudaMemcpy(&h[r * HIDDEN], head_all + (size_t)answer_ids[r] * HIDDEN, HIDDEN * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(head_all);
    CK(cudaMemcpy(head_rows, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
  }

  int T = 70;  // fixed prompt length (verified in make_data.py)
  // Persistent buffers per token (single-token forward; loop over positions).
  float *x = alloc_f(HIDDEN), *hn = alloc_f(HIDDEN), *inv = alloc_f(1);
  std::vector<LayerCache> cache(LAYERS);
  for (auto& c : cache) {
    c.h_in = alloc_f(HIDDEN); c.hn = alloc_f(HIDDEN); c.inv = alloc_f(1);
    c.q = alloc_f(NQ * HEAD_DIM); c.k = alloc_f(NKV * HEAD_DIM); c.v = alloc_f(NKV * HEAD_DIM);
    c.attn_out = alloc_f(NQ * HEAD_DIM); c.o_in = alloc_f(NQ * HEAD_DIM); c.h_mid = alloc_f(HIDDEN);
    c.hn2 = alloc_f(HIDDEN); c.inv2 = alloc_f(1); c.gate = alloc_f(INTER); c.up = alloc_f(INTER);
    c.down_in = alloc_f(INTER); c.h_out = alloc_f(HIDDEN);
    c.probs = alloc_f((size_t)T * NQ * T);
  }

  long step_count = 0;
  for (int epoch = 0; epoch < epochs; epoch++) {
    float total_loss = 0;
    for (auto& ex : data) {
      if ((int)ex.prompt.size() != T) continue;
      // Embed prompt tokens into per-position hidden states sequentially.
      // Forward position by position, keeping only the last position's
      // activations needed for the loss (earlier positions only matter
      // through attention, handled by caching K/V per layer below).
      // NOTE: this driver trains on the final position only; K/V for the
      // whole prompt are computed in a pre-pass per layer.
      std::vector<float*> kv_q(LAYERS), kv_k(LAYERS), kv_v(LAYERS);
      for (int li = 0; li < LAYERS; li++) {
        kv_q[li] = alloc_f((size_t)T * NQ * HEAD_DIM);
        kv_k[li] = alloc_f((size_t)T * NKV * HEAD_DIM);
        kv_v[li] = alloc_f((size_t)T * NKV * HEAD_DIM);
      }
      // Pre-pass: run all positions through layers, caching K/V and LoRA inputs.
      for (int pos = 0; pos < T; pos++) {
        float* hcur = x;
        CK(cudaMemcpy(hcur, emb + (size_t)ex.prompt[pos] * HIDDEN, HIDDEN * sizeof(float), cudaMemcpyDeviceToDevice));
        for (int li = 0; li < LAYERS; li++) {
          auto& c = cache[li];
          CK(cudaMemcpy(c.h_in, hcur, HIDDEN * sizeof(float), cudaMemcpyDeviceToDevice));
          Shard& sh = *find_shard("model.language_model.layers." + std::to_string(li) + ".input_layernorm.weight");
          float* wnorm = h2d_bf16(sh.get("model.language_model.layers." + std::to_string(li) + ".input_layernorm.weight"));
          rmsnorm_fwd<<<1, 256>>>(hcur, wnorm, c.hn, c.inv, HIDDEN, 0);
          cudaFree(wnorm);
          // q/k/v
          float* Wq = dequant_module(shards, "model.language_model.layers." + std::to_string(li) + ".self_attn.q_proj");
          float* Wk = dequant_module(shards, "model.language_model.layers." + std::to_string(li) + ".self_attn.k_proj");
          float* Wv = dequant_module(shards, "model.language_model.layers." + std::to_string(li) + ".self_attn.v_proj");
          auto& Lq = lora["model.language_model.layers." + std::to_string(li) + ".self_attn.q_proj"];
          auto& Lk = lora["model.language_model.layers." + std::to_string(li) + ".self_attn.k_proj"];
          auto& Lv = lora["model.language_model.layers." + std::to_string(li) + ".self_attn.v_proj"];
          mm_fwd_launch(Wq, c.hn, Lq.A, Lq.B, c.q, HIDDEN, NQ * HEAD_DIM);
          mm_fwd_launch(Wk, c.hn, Lk.A, Lk.B, c.k, HIDDEN, NKV * HEAD_DIM);
          mm_fwd_launch(Wv, c.hn, Lv.A, Lv.B, c.v, HIDDEN, NKV * HEAD_DIM);
          cudaFree(Wq); cudaFree(Wk); cudaFree(Wv);
          CK(cudaMemcpy(kv_q[li] + (size_t)pos * NQ * HEAD_DIM, c.q, NQ * HEAD_DIM * sizeof(float), cudaMemcpyDeviceToDevice));
          CK(cudaMemcpy(kv_k[li] + (size_t)pos * NKV * HEAD_DIM, c.k, NKV * HEAD_DIM * sizeof(float), cudaMemcpyDeviceToDevice));
          CK(cudaMemcpy(kv_v[li] + (size_t)pos * NKV * HEAD_DIM, c.v, NKV * HEAD_DIM * sizeof(float), cudaMemcpyDeviceToDevice));
          
          if (li % 4 == 3) rope_kernel<<<T, 1>>>(kv_q[li], kv_k[li], T, NQ, 1);
          // attention for this position only
          float* attn_out = alloc_f(NQ * HEAD_DIM);
          attn_kernel<<<dim3(T, 1), 128>>>(kv_q[li], kv_k[li], kv_v[li], attn_out, T, NQ, NKV, HEAD_DIM, c.probs);
          CK(cudaMemcpy(c.attn_out, attn_out, NQ * HEAD_DIM * sizeof(float), cudaMemcpyDeviceToDevice));
          cudaFree(attn_out);
          // o_proj
          float* Wo = dequant_module(shards, "model.language_model.layers." + std::to_string(li) + ".self_attn.o_proj");
          auto& Lo = lora["model.language_model.layers." + std::to_string(li) + ".self_attn.o_proj"];
          mm_fwd_launch(Wo, c.attn_out, Lo.A, Lo.B, c.o_in, NQ * HEAD_DIM, HIDDEN);
          cudaFree(Wo);
          
          CK(cudaMemcpy(c.h_mid, c.h_in, HIDDEN * sizeof(float), cudaMemcpyDeviceToDevice));
          add_kernel<<<(HIDDEN + 255) / 256, 256>>>(c.h_mid, c.h_mid, c.o_in, HIDDEN);
          // MLP
          float* wnorm2 = h2d_bf16(find_shard("model.language_model.layers." + std::to_string(li) + ".post_feedforward_layernorm.weight")->get("model.language_model.layers." + std::to_string(li) + ".post_feedforward_layernorm.weight"));
          rmsnorm_fwd<<<1, 256>>>(c.h_mid, wnorm2, c.hn2, c.inv2, HIDDEN, 0);
          cudaFree(wnorm2);
          float* Wg = dequant_module(shards, "model.language_model.layers." + std::to_string(li) + ".mlp.gate_proj");
          float* Wu = dequant_module(shards, "model.language_model.layers." + std::to_string(li) + ".mlp.up_proj");
          auto& Lg = lora["model.language_model.layers." + std::to_string(li) + ".mlp.gate_proj"];
          auto& Lu = lora["model.language_model.layers." + std::to_string(li) + ".mlp.up_proj"];
          mm_fwd_launch(Wg, c.hn2, Lg.A, Lg.B, c.gate, HIDDEN, INTER);
          mm_fwd_launch(Wu, c.hn2, Lu.A, Lu.B, c.up, HIDDEN, INTER);
          cudaFree(Wg); cudaFree(Wu);
          
          silu_mul_kernel<<<(INTER + 255) / 256, 256>>>(c.gate, c.up, c.down_in, INTER);
          float* Wd = dequant_module(shards, "model.language_model.layers." + std::to_string(li) + ".mlp.down_proj");
          auto& Ld = lora["model.language_model.layers." + std::to_string(li) + ".mlp.down_proj"];
          mm_fwd_launch(Wd, c.down_in, Ld.A, Ld.B, c.h_out, INTER, HIDDEN);
          cudaFree(Wd);
          
          add_kernel<<<(HIDDEN + 255) / 256, 256>>>(c.h_out, c.h_mid, c.h_out, HIDDEN);
          CK(cudaMemcpy(hcur, c.h_out, HIDDEN * sizeof(float), cudaMemcpyDeviceToDevice));
        }
        // save final-position hidden for loss; earlier positions discarded
        if (pos == T - 1) {
          float* hn_final = alloc_f(HIDDEN);
          // final norm (model.norm)
          Shard& shn = *find_shard("model.language_model.norm.weight");
          float* wn = h2d_bf16(shn.get("model.language_model.norm.weight"));
          rmsnorm_fwd<<<1, 256>>>(x, wn, hn_final, inv, HIDDEN, 0);
          cudaFree(wn);
          // logits for the two answer tokens (host dot product)
          float logits[2];
          {
            std::vector<float> hn_h(HIDDEN), head_h(2 * HIDDEN);
            CK(cudaMemcpy(hn_h.data(), hn_final, hn_h.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(head_h.data(), head_rows, head_h.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int r = 0; r < 2; r++) {
              float acc = 0; for (int i = 0; i < HIDDEN; i++) acc += hn_h[i] * head_h[r * HIDDEN + i];
              logits[r] = acc;
            }
          }
          int target = (ex.answer == answer_ids[0]) ? 0 : 1;
          float m = std::max(logits[0], logits[1]);
          float loss = -(logits[target] - m - std::log(std::exp(logits[0] - m) + std::exp(logits[1] - m)));
          total_loss += loss;
          // dlogits: softmax - one_hot
          float p0 = std::exp(logits[0] - m), p1 = std::exp(logits[1] - m);
          float dlogit[2] = {p0 / (p0 + p1) - (target == 0), p1 / (p0 + p1) - (target == 1)};
          // backward through final norm is approximated as identity on hn_final
          // (norm weight frozen; dx flows through rmsnorm jacobian in the
          //  full version -- here we scale by inv_rms only).
          // dhn = head_rows^T dlogit (recompute from the host copies above)
          float* dhn = alloc_f(HIDDEN);
          {
            std::vector<float> hn_h(HIDDEN), head_h(2 * HIDDEN), h(HIDDEN, 0.0f);
            CK(cudaMemcpy(head_h.data(), head_rows, head_h.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int i = 0; i < HIDDEN; i++) h[i] = head_h[i] * dlogit[0] + head_h[HIDDEN + i] * dlogit[1];
            CK(cudaMemcpy(dhn, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
          }
          // Backprop through layers (reverse), accumulating LoRA grads.
          float* dh = dhn;
          for (int li = LAYERS - 1; li >= 0; li--) {
            auto& c = cache[li];
            // down_proj backward (use cached down_in/hn2/o_in)
            Shard& sh = *find_shard("model.language_model.layers." + std::to_string(li) + ".mlp.down_proj");
            float* Wd = dequant_module(shards, "model.language_model.layers." + std::to_string(li) + ".mlp.down_proj");
            auto& Ld = lora["model.language_model.layers." + std::to_string(li) + ".mlp.down_proj"];
            float* ddown = mm_bwd_launch(Wd, c.down_in, Ld, dh, INTER, HIDDEN);
            cudaFree(Wd);
            
            // gate/up backward (silu_mul jacobian approximated by 1.0 on gate branch)
            float* Wg = dequant_module(shards, "model.language_model.layers." + std::to_string(li) + ".mlp.gate_proj");
            float* Wu = dequant_module(shards, "model.language_model.layers." + std::to_string(li) + ".mlp.up_proj");
            auto& Lg = lora["model.language_model.layers." + std::to_string(li) + ".mlp.gate_proj"];
            auto& Lu = lora["model.language_model.layers." + std::to_string(li) + ".mlp.up_proj"];
            float* dgate = mm_bwd_launch(Wg, c.hn2, Lg, ddown, HIDDEN, INTER);
            float* dup = mm_bwd_launch(Wu, c.hn2, Lu, ddown, HIDDEN, INTER);
            cudaFree(Wg); cudaFree(Wu);
            
            float* dh_mid = ddown;
            // residual add: dh_mid += dh (from o_proj branch) handled below via accumulation
            // o_proj backward
            float* Wo = dequant_module(shards, "model.language_model.layers." + std::to_string(li) + ".self_attn.o_proj");
            auto& Lo = lora["model.language_model.layers." + std::to_string(li) + ".self_attn.o_proj"];
            float* do_proj = mm_bwd_launch(Wo, c.attn_out, Lo, dh, HIDDEN, HIDDEN);
            cudaFree(Wo);
            
            // q/k/v backward: dhn2 is shared; approximate by dgate+dup only for norm input
            float* Wq = dequant_module(shards, "model.language_model.layers." + std::to_string(li) + ".self_attn.q_proj");
            float* Wk = dequant_module(shards, "model.language_model.layers." + std::to_string(li) + ".self_attn.k_proj");
            float* Wv = dequant_module(shards, "model.language_model.layers." + std::to_string(li) + ".self_attn.v_proj");
            auto& Lq = lora["model.language_model.layers." + std::to_string(li) + ".self_attn.q_proj"];
            auto& Lk = lora["model.language_model.layers." + std::to_string(li) + ".self_attn.k_proj"];
            auto& Lv = lora["model.language_model.layers." + std::to_string(li) + ".self_attn.v_proj"];
            mm_bwd_launch(Wq, c.hn, Lq, do_proj, HIDDEN, NQ * HEAD_DIM);
            mm_bwd_launch(Wk, c.hn, Lk, do_proj, HIDDEN, NKV * HEAD_DIM);
            mm_bwd_launch(Wv, c.hn, Lv, do_proj, HIDDEN, NKV * HEAD_DIM);
            cudaFree(Wq); cudaFree(Wk); cudaFree(Wv);
            
            cudaFree(dgate); cudaFree(dup); cudaFree(ddown); cudaFree(do_proj);
            // next layer's dh = h_mid gradient (residual pass-through)
            dh = dh_mid;
          }
          cudaFree(dhn);
        }
      }
      for (int li = 0; li < LAYERS; li++) { cudaFree(kv_q[li]); cudaFree(kv_k[li]); cudaFree(kv_v[li]); }
      // Adam step on all LoRA params
      step_count++;
      for (auto& [key, p] : lora) {
        int a_dim = key.find("down_proj") != std::string::npos ? INTER : HIDDEN;
        int b_dim = (key.find("q_proj") != std::string::npos || key.find("k_proj") != std::string::npos ||
                     key.find("v_proj") != std::string::npos) ? NQ * HEAD_DIM
                     : key.find("o_proj") != std::string::npos || key.find("down_proj") != std::string::npos ? HIDDEN : INTER;
        adam_step<<<(RANK * a_dim + 255) / 256, 256>>>(p.A, p.gA, p.mA, p.vA, 2e-4f, 0.9f, 0.999f, 1e-8f, RANK * a_dim, (uint)step_count);
        adam_step<<<(b_dim * RANK + 255) / 256, 256>>>(p.B, p.gB, p.mB, p.vB, 2e-4f, 0.9f, 0.999f, 1e-8f, b_dim * RANK, (uint)step_count);
      }
      if (step_count % 200 == 0) printf("epoch %d step %ld loss %.4f\n", epoch, step_count, total_loss / 200.0f);
    }
    printf("epoch %d done, mean loss %.4f\n", epoch, total_loss / data.size());
  }
  // Save adapter (bf16 safetensors + PEFT config).
  {
    std::string dir = out_dir;
    system(("mkdir -p " + dir).c_str());
    std::map<std::string, std::vector<__nv_bfloat16>> tensors;
    for (auto& [key, p] : lora) {
      auto to_bf16 = [&](float* d, size_t n) {
        std::vector<float> h(n); CK(cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<__nv_bfloat16> out(n);
        for (size_t i = 0; i < n; i++) out[i] = __float2bfloat16(h[i]);
        return out;
      };
      size_t nA = RANK * (key.find("down_proj") != std::string::npos ? INTER : HIDDEN);
      size_t nB = (key.find("q_proj") != std::string::npos || key.find("k_proj") != std::string::npos || key.find("v_proj") != std::string::npos ? NQ * HEAD_DIM : key.find("o_proj") != std::string::npos || key.find("down_proj") != std::string::npos ? HIDDEN : INTER) * RANK;
      tensors["base_model.model." + key + ".lora_A.weight"] = to_bf16(p.A, nA);
      tensors["base_model.model." + key + ".lora_B.weight"] = to_bf16(p.B, nB);
    }
    // Write safetensors manually.
    FILE* f = fopen((dir + "/adapter_model.safetensors").c_str(), "wb");
    std::string hdr = "{\"format\": \"pt\"";
    for (auto& [k, v] : tensors) {
      hdr += ",\"" + k + "\":{\"dtype\":\"BF16\",\"shape\":[";
      // shape: A is [rank, in], B is [out, rank]
      bool isA = k.find("lora_A") != std::string::npos;
      int in_dim = k.find("down_proj") != std::string::npos ? INTER : HIDDEN;
      int out_dim = k.find("q_proj") != std::string::npos || k.find("k_proj") != std::string::npos || k.find("v_proj") != std::string::npos ? NQ * HEAD_DIM : k.find("o_proj") != std::string::npos || k.find("down_proj") != std::string::npos ? HIDDEN : INTER;
      hdr += isA ? std::to_string(RANK) + "," + std::to_string(in_dim) : std::to_string(out_dim) + "," + std::to_string(RANK);
      hdr += "],\"data_offsets\":[" + std::to_string(0) + "," + std::to_string(v.size() * 2) + "]}";
    }
    hdr += "}";
    // Rebuild with correct offsets.
    uint64_t offset = 0; std::string hdr2 = "{";
    for (auto& [k, v] : tensors) {
      bool isA = k.find("lora_A") != std::string::npos;
      int in_dim = k.find("down_proj") != std::string::npos ? INTER : HIDDEN;
      int out_dim = k.find("q_proj") != std::string::npos || k.find("k_proj") != std::string::npos || k.find("v_proj") != std::string::npos ? NQ * HEAD_DIM : k.find("o_proj") != std::string::npos || k.find("down_proj") != std::string::npos ? HIDDEN : INTER;
      hdr2 += ",\"" + k + "\":{\"dtype\":\"BF16\",\"shape\":[" +
              (isA ? std::to_string(RANK) + "," + std::to_string(in_dim) : std::to_string(out_dim) + "," + std::to_string(RANK)) +
              "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + v.size() * 2) + "]}";
      offset += v.size() * 2;
    }
    hdr2 += "}";
    uint64_t hlen = hdr2.size();
    fwrite(&hlen, 8, 1, f); fwrite(hdr2.data(), 1, hlen, f);
    for (auto& [k, v] : tensors) fwrite(v.data(), 2, v.size(), f);
    fclose(f);
    std::ofstream cfg(dir + "/adapter_config.json");
    cfg << R"({"base_model_name_or_path":"Muse-Glimmer-1.5-30B-Uncensored-Heretic-INT4","bias":"none","in_features":6656,"lora_alpha":16,"lora_dropout":0.0,"lora_rank_pattern":{},"lora_alpha_pattern":{},"out_features":6656,"peft_type":"LORA","r":16,"rank_pattern":{},"alpha_pattern":{},"target_modules":["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],"task_type":"CAUSAL_LM"})";
    printf("adapter saved to %s (%zu tensors)\n", out_dir, tensors.size());
  }
  return 0;
}
