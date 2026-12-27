import Lake
open Lake DSL

package TrainKernels where

require LeanSlang from git
  "https://github.com/V-Sekai-fire/lean-slang.git" @ "v0.0.5"

lean_lib TrainKernels where

@[default_target] lean_exe emit_train where
  root := `EmitTrain
