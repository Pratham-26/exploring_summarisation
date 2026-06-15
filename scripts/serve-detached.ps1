<#
.SYNOPSIS
  Launch the llama.cpp server FULLY detached so the calling shell returns immediately.

.DESCRIPTION
  The opencode bash tool waits for the spawned process's stdout/stderr handles to
  reach EOF. If we launch llama-server directly with Start-Process -RedirectStandardOutput,
  the daemon inherits the tool's pipe handles -> the tool never sees EOF -> the call
  hangs open (the "server running locks the chat" problem).

  Fix: dispatch a HIDDEN, DETACHED pwsh whose console is NOT the tool's, and have THAT
  pwsh run the python launcher (which runs llama-server) with internal redirection (*>).
  The tool's shell holds no handle to the daemon, so the call returns at once.

  The python launcher (scripts/serve_llamacpp.py) reads the rest of the config from .env
  (LLAMA_SERVER_BIN, repo, quant, KV, reasoning, etc.). Only LLAMA_PARALLEL is overridden
  here (in the inner env, which load_dotenv will NOT clobber), to drive the slot sweep.

.PARAMETER Phase
  Launcher phase: "baseline" (no MTP) or "mtp" (speculative decoding on).

.PARAMETER Parallel
  Number of slots (--parallel). Overrides LLAMA_PARALLEL for this launch.

.PARAMETER Log
  File the detached server writes its output to.

.EXAMPLE
  .\scripts\serve-detached.ps1 -Phase mtp -Parallel 3 -Log runs\server-upscale-3.log
#>
param(
    [ValidateSet("baseline", "mtp")][string]$Phase = "mtp",
    [int]$Parallel = 2,
    [string]$Log = "runs\server-detached.log"
)

$ErrorActionPreference = "Stop"

# Build the INNER command run by the detached hidden pwsh.
# `$env:LLAMA_PARALLEL is set first so the launcher picks it up (load_dotenv won't override an existing env var).
$py = ".\.venv\Scripts\python.exe"
$inner = "`$env:LLAMA_PARALLEL='$Parallel'; Set-Location '$PWD'; & '$py' 'scripts\serve_llamacpp.py' --phase $Phase *> '$Log' 2>&1"

# Hidden + detached: separate console, tool holds no handle to it.
Start-Process pwsh -ArgumentList '-NoProfile','-Command',$inner -WindowStyle Hidden

"detached server dispatched: phase=$Phase parallel=$Parallel at $(Get-Date -Format HH:mm:ss); log=$Log"
"To check status:  Invoke-WebRequest http://127.0.0.1:8080/health ;  Get-Content $Log -Tail 20"
