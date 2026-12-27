import LeanSlang
/-!
# LoRA training kernels for CartPole fine-tuning

`mm_fwd`: y = W x + scale * B (A x). `mm_bwd`: accumulate dB and dA from dy.
`rmsnorm_fwd` / `rmsnorm_bwd`: RMSNorm with frozen weight.
`attn_fwd`: one head, causal, fp32, GQA handled by the driver repeating KV.
`adam_step`: per-element Adam update for LoRA parameters.
-/
namespace TrainKernels
open LeanSlang

abbrev E := SlangExpr
abbrev C := SlangStmt
instance : Add E := ⟨.bin "+"⟩
instance : Mul E := ⟨.bin "*"⟩
instance : Div E := ⟨.bin "/"⟩
def v (s : String) : E := .var s
def n (k : Nat) : E := .litUint k
def f (s : String) : E := .var s
def call (g : String) (a : List E) : E := .call g a
def at_ (b : String) (i : E) : E := .index (v b) i
def mem (e : E) (m : String) : E := .member e m
def op (o : String) (a b : E) : E := .bin o a b
def F : SlangType := .scalar .float
def U : SlangType := .scalar .uint
def letF (s : String) (e : E) : C := .declInit F s e
def letU (s : String) (e : E) : C := .declInit U s e
def set (a b : E) : C := .assign a b
def buf (s t : String) : SlangBinding := ⟨s, .named s!"uniform StructuredBuffer<{t}>", .none, none, none, .qIn⟩
def rw_ (s t : String) : SlangBinding := ⟨s, .named s!"uniform RWStructuredBuffer<{t}>", .none, none, none, .qIn⟩
def num (s : String) : SlangBinding := ⟨s, .named "uniform uint", .none, none, none, .qIn⟩
def flt (s : String) : SlangBinding := ⟨s, .named "uniform float", .none, none, none, .qIn⟩
def entry (name : String) (ps : List SlangBinding) (body : List C) : SlangFunctionDecl :=
  { attrs := [.shaderCompute, .numthreads 256 1 1], name := name,
    params := [⟨"group", .vec .uint 3, .svGroupId, none, none, .qIn⟩,
               ⟨"thread", .vec .uint 3, .svGroupThreadId, none, none, .qIn⟩] ++ ps,
    body := [letU "gid" (mem (v "group") "x"), letU "tid" (mem (v "thread") "x")] ++ body }
def fma (a b c : E) : E := call "fma" [a, b, c]

/-! mm_fwd: one thread per output row m. z = A x is kept in a local array
of at most 256 ranks, then y[m] = W[m,:]·x + scale * B[m,:]·z. -/
def mm_fwd : SlangFunctionDecl := entry "mm_fwd"
  [buf "w" "float", buf "x" "float", buf "a" "float", buf "b" "float",
   rw_ "y" "float", num "in_dim", num "out_dim", num "rank", flt "scale"]
  ([letU "m" (op "+" (op "*" (v "gid") (n 256)) (v "tid"))]
   ++ [.ifNoElse (op "<" (v "m") (v "out_dim")) ([
     .declareArray F "z" 256,
     .forCount "j" (n 0) (n 256) [set (at_ "z" (v "j")) (f "0.0")],
     .forCount "j" (n 0) (v "rank") [
       letF "acc" (f "0.0"),
       .forCount "k" (n 0) (v "in_dim") [set (v "acc") (fma (at_ "a" (op "+" (op "*" (v "j") (v "in_dim")) (v "k"))) (at_ "x" (v "k")) (v "acc"))],
       set (at_ "z" (v "j")) (v "acc")],
     letF "acc" (f "0.0"),
     .forCount "k" (n 0) (v "in_dim") [set (v "acc") (fma (at_ "w" (op "+" (op "*" (v "m") (v "in_dim")) (v "k"))) (at_ "x" (v "k")) (v "acc"))],
     letF "acc2" (f "0.0"),
     .forCount "j" (n 0) (v "rank") [set (v "acc2") (fma (at_ "b" (op "+" (op "*" (v "m") (v "rank")) (v "j"))) (at_ "z" (v "j")) (v "acc2"))],
     set (at_ "y" (v "m")) (op "+" (v "acc") (op "*" (v "scale") (v "acc2")))])])
/-- dB[m, j] += dy[m] * z[j]; z = A x computed by the driver. -/
def mm_bwd_b : SlangFunctionDecl := entry "mm_bwd_b"
  [buf "dy" "float", buf "z" "float", rw_ "db" "float", num "out_dim", num "rank"]
  ([letU "idx" (op "+" (op "*" (v "gid") (n 256)) (v "tid"))]
   ++ [.ifNoElse (op "<" (v "idx") (op "*" (v "out_dim") (v "rank"))) ([
     letU "m" (op "/" (v "idx") (v "rank")), letU "j" (op "%" (v "idx") (v "rank")),
     .expr (call "InterlockedAdd" [at_ "db" (v "idx"), (op "*" (at_ "dy" (v "m")) (at_ "z" (v "j")))])])])
/-- dA[j, k] += (B^T dy)[j] * x[k]. -/
def mm_bwd_a : SlangFunctionDecl := entry "mm_bwd_a"
  [buf "dy" "float", buf "x" "float", buf "b" "float", rw_ "da" "float",
   num "out_dim", num "rank", num "in_dim"]
  ([letU "idx" (op "+" (op "*" (v "gid") (n 256)) (v "tid"))]
   ++ [.ifNoElse (op "<" (v "idx") (op "*" (v "rank") (v "in_dim"))) ([
     letU "j" (op "/" (v "idx") (v "in_dim")), letU "k" (op "%" (v "idx") (v "in_dim")),
     letF "g" (f "0.0"),
     .forCount "m" (n 0) (v "out_dim") [set (v "g") (fma (at_ "b" (op "+" (op "*" (v "m") (v "rank")) (v "j"))) (at_ "dy" (v "m")) (v "g"))],
     .expr (call "InterlockedAdd" [at_ "da" (v "idx"), (op "*" (v "g") (at_ "x" (v "k")))])])])
/-- y[i] = x[i] * w[i] * inv_rms; inv_rms = rsqrt(mean(x^2) + eps), stored. -/
def rmsnorm_fwd : SlangFunctionDecl := entry "rmsnorm_fwd"
  [buf "x" "float", buf "w" "float", rw_ "y" "float", rw_ "inv" "float",
   num "dim", num "eps_bits"]
  ([letU "i" (op "+" (op "*" (v "gid") (n 256)) (v "tid"))]
   ++ [.ifNoElse (op "<" (v "i") (v "dim")) ([
     letF "ss" (f "0.0"),
     .forCount "k" (n 0) (v "dim") [set (v "ss") (fma (at_ "x" (v "k")) (at_ "x" (v "k")) (v "ss"))],
     letF "rms" (call "rsqrt" [op "+" (op "/" (v "ss") (v "dim")) (f "1e-06")]),
     set (at_ "inv" (n 0)) (v "rms"),
     set (at_ "y" (v "i")) (op "*" (op "*" (v "rms") (at_ "w" (v "i"))) (at_ "x" (v "i")))],
/-- Adam step for one parameter element; state in m, v, step counter in t. -/
def adam_step : SlangFunctionDecl := entry "adam_step"
  [rw_ "p" "float", buf "g" "float", rw_ "m" "float", rw_ "v" "float",
   flt "lr", flt "beta1",
   flt "beta2", flt "eps", num "n", num "step"]
  ([letU "i" (op "+" (op "*" (v "gid") (n 256)) (v "tid"))]
   ++ [.ifNoElse (op "<" (v "i") (v "n")) ([
     set (at_ "m" (v "i")) (fma (v "beta1") (at_ "m" (v "i")) (op "*" (op "-" (f "1.0") (v "beta1")) (at_ "g" (v "i")))),
     set (at_ "v" (v "i")) (fma (v "beta2") (at_ "v" (v "i")) (op "*" (op "-" (f "1.0") (v "beta2")) (op "*" (at_ "g" (v "i")) (at_ "g" (v "i"))))),
     set (at_ "p" (v "i")) (op "-" (at_ "p" (v "i")) (op "/" (op "*" (v "lr") (at_ "m" (v "i"))) (op "+" (call "sqrt" [at_ "v" (v "i")]) (v "eps"))))])])

def trainModule : SlangShaderModule :=
  { groupShared := [], functions := [mm_fwd, mm_bwd_b, mm_bwd_a, rmsnorm_fwd, adam_step] }
end TrainKernels
