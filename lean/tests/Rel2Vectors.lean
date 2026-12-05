import FlashProveNext.Fpn2Rel2
import tests.FpnTestLib

open FlashProveNext FpnTest

def main (args : List String) : IO UInt32 := do
  let (proof, desc, circuit, statement, pubPath) ← match args with
    | [p, d, c, s] => pure (p, d, c, s, "-")
    | [p, d, c, s, pubp] => pure (p, d, c, s, pubp)
    | _ => return 2
  let pin := fun s => if s == "-" then none else some (toBytes (fromHex s))
  let oracle : Rel2.Oracles := { oracles with hDesc := blake2b 32 "FPN2-CDESC-v2".toUTF8 }
  let raw ← IO.FS.readBinFile proof
  let descriptor ← IO.FS.readBinFile desc
  let pubBytes ← if pubPath == "-" then pure ByteArray.empty else IO.FS.readBinFile pubPath
  let policy : Rel2.Policy := { circuit := pin circuit, statement := pin statement }
  match Rel2.verifyBytesRel2WithPublic oracle policy raw descriptor pubBytes with
  | .ok _ => IO.println "VERIFIED"
  | .error e => IO.println s!"REJECTED: {e.toString}"
  return 0
