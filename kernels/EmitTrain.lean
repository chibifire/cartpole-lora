import TrainKernels
open TrainKernels

def main (args : List String) : IO Unit :=
  IO.print (LeanSlang.emit trainModule)
