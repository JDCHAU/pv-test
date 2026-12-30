# Running DINOv2 on Goethe-NHR

Goethe's December 4, 2026 update replaced the ROCm/amdgpu stack, removed ROCm 6.2.4 and added the shared partitions `sgeneral1` and `gpu-shared`. We used the first for setup and verification and the second for training and evaluation. The [CSC guide](https://wiki.csc.uni-frankfurt.de/wiki/doku.php?id=public:usage:goethe) also describes full-node jobs. Check the current limits with Slurm before submitting.

## SSH from Windows

From the project root in PowerShell, replace `<cluster-username>` with your Goethe username. If SSH shows a new or changed host fingerprint, confirm it with CSC through a trusted channel before accepting it.

```powershell
.\scripts\setup-goethe-key.ps1 -Username <cluster-username>
```

The script reuses the dedicated Ed25519 key if it exists. Otherwise, it creates one in your Windows SSH directory. Choose a nonempty passphrase for a new key. At the cluster password prompt, enter your current Goethe account password. The script adds the public key alongside any existing keys and tests the login. For accounts with centrally managed keys or MFA, follow CSC's instructions.

For unattended transfers, start the [Windows OpenSSH agent](https://learn.microsoft.com/en-us/windows-server/administration/openssh/openssh_keymanagement). In administrator PowerShell, run `Set-Service ssh-agent -StartupType Manual` and `Start-Service ssh-agent`. Then run the commands below in your regular PowerShell session. If the key works, SSH prints your Goethe username.

```powershell
$key = "$env:USERPROFILE\.ssh\id_ed25519_goethe"
ssh-add $key
ssh -i $key -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=yes <cluster-username>@goethe.hhlr-gu.de id -un
```

## Storage and partitions

On the login node, check your group, storage quota and partition limits. Run the image checks in a CPU allocation on `sgeneral1`.

```bash
id
quota
sinfo -o '%P %a %l %D %G'
for part in gpu-shared sgeneral1 gpu; do scontrol show partition "$part"; done
command -v python3.12
```

Keep the code in your home directory. Use a private checkout or transfer the tracked files with `git archive`. With an archive, export `PV_GIT_SHA` as the full commit hash so each run records the correct version.

Export `PV_WORK` as your project directory in work storage and `PV_ENV` as the path to the Python environment. Put the extracted datasets and pretrained weights under `PV_WORK` as shown below. Work storage has no backup, and job-local files disappear when the job ends.

```bash
mkdir -p "$PV_WORK"/{logs,cache,smoke,runs}
export PV_RAW_DIR="$PV_WORK/raw"   # contains ism/ and pvf/
export PV_WEIGHTS="$PV_WORK/cache/model.safetensors"
printf '%s  %s\n' 04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081 "$PV_WEIGHTS" | sha256sum -c -
```

## Python and ROCm

On December 11, the GPU node reported an AMD Instinct MI210 (`gfx90a`), driver series 31.70 and the module `rocm/7.2.4`. [AMD's compatibility table](https://instinct.docs.amd.com/projects/amdgpu-docs/en/develop/compatibility/compatibility-matrix.html) lists ROCm 7.2 for this driver. The ROCm wheels for the project's usual PyTorch 2.7.1 build target ROCm 6.3.

On Goethe we used PyTorch 2.11.0 and torchvision 0.26.0 for ROCm 7.2. The [Goethe requirements file](../configs/dinov2/goethe-wheels.txt) specifies those wheels and their hashes. The other dependencies use the usual project versions.

The login node had Python 3.9. To install Python 3.12.10, run the commands below in a `sgeneral1` allocation with network access. Use a new directory for `PV_ENV`. The PyTorch wheel alone takes 6.22 GB, so the example keeps the download cache in work storage.

```bash
export PV_ROCM_MODULE=rocm/7.2.4
python3 -m venv "$PV_WORK/tools"
"$PV_WORK/tools/bin/python" -m pip install uv==0.9.18
export UV_PYTHON_INSTALL_DIR="$PV_WORK/python" UV_CACHE_DIR="$PV_WORK/cache/uv"
uv="$PV_WORK/tools/bin/uv"
"$uv" python install 3.12.10
"$uv" venv --seed --python 3.12.10 "$PV_ENV"
base=https://download.pytorch.org/whl/rocm7.2
"$uv" pip install --python "$PV_ENV/bin/python" --overrides configs/dinov2/goethe-wheels.txt \
  --find-links "$base/triton-rocm/" --find-links "$base/pytorch-triton-rocm/" -r requirements-dinov2.txt
"$PV_ENV/bin/python" -m pip check
sbatch --qos=sgeneral1 --output="$PV_WORK/logs/verify-%j.out" scripts/slurm/dinov2-verify.sh
```

## Testing one GPU

From the repository root, submit the smoke test with `PV_WORK`, `PV_ENV`, `PV_ROCM_MODULE`, `PV_RAW_DIR` and `PV_WEIGHTS` exported. Add your Slurm account if required. The job requests one GPU on `gpu-shared`. It trains each method for one epoch per stage, then reloads the selected checkpoint to check its validation predictions.

```bash
sbatch --qos=gpu-shared --output="$PV_WORK/logs/smoke-%j.out" scripts/slurm/dinov2-smoke.sh
# After smoke verification, profile all three methods at physical batch size 32.
PV_PROFILE=1 sbatch --qos=gpu-shared --output="$PV_WORK/logs/profile-%j.out" scripts/slurm/dinov2-smoke.sh
```

After the smoke test passes, run the profile with `PV_PROFILE=1`. At batch size 32 it uses 32 crops per class per dataset in each split, giving 128 training and 128 validation crops. The resulting `history.json` records views, crops per second and peak GPU memory.

For a rough estimate of training time, divide the number of crops per epoch by the measured throughput and multiply by the epoch count. Estimate the two SupCon stages separately. Allow extra time for startup, validation and checkpoint writes. The [recorded job times](../outputs/dinov2/allocations.csv) include these costs.

## Submitting a run

Each row of the manifest specifies a training source, method, seed and image encoding. The job checks the manifest and configuration hashes before starting. Its output path combines the configuration hash with those four settings.

The example below selects row 0. The dry run prints the training command. Only the final `sbatch` line submits a job.

```bash
export PV_CONFIG="$PWD/configs/dinov2/binary.json"
export PV_MANIFEST="$PWD/configs/dinov2/draft-runs.csv"
export PV_CONFIG_SHA256="$(sha256sum "$PV_CONFIG" | cut -d' ' -f1)"
export PV_MANIFEST_SHA256="$(sha256sum "$PV_MANIFEST" | cut -d' ' -f1)"
export PV_OUTPUT="$PV_WORK/runs/dino-campaign"
export PV_OFFSET=0 PV_ACTION=train
"$PV_ENV/bin/python" -m scripts.dino_dispatch run --dry-run --offset "$PV_OFFSET" --rank 0 \
  --manifest "$PV_MANIFEST" --manifest-sha256 "$PV_MANIFEST_SHA256" \
  --config "$PV_CONFIG" --config-sha256 "$PV_CONFIG_SHA256" \
  --weights "$PV_WEIGHTS" --output-root "$PV_OUTPUT"
sbatch --qos=gpu-shared --time=01:45:00 --output="$PV_WORK/logs/train-%j.out" scripts/slurm/dinov2-node.sh
```

By default, one row uses one GPU, four CPUs and 3 GiB of host memory per CPU. Goethe uses Slurm's `select/cons_res` plugin. On `gpu-shared`, the limit was 3,700 MiB per CPU. Include `--qos=gpu-shared` when submitting.

For eight consecutive runs on a full node, accounts with access to `gpu` can use `sbatch --partition=gpu --qos=gpu --ntasks-per-node=8 --gres=gpu:8 --cpus-per-task=8 ...` with the same script. Each task adds its rank to `PV_OFFSET` to select a row. It checks that it sees one HIP device, runs a forward and backward calculation and prints the device's PCI address. The script checks that the addresses are unique. Use shared GPUs for smaller groups.

### Choosing a row

The offsets in `draft-runs.csv` start at zero. Each range covers seeds 42, 43 and 44 in that order. Keep `PV_OUTPUT` fixed and change `PV_OFFSET` to select the next run. During these experiments, the account allowed up to ten running and twenty submitted shared GPU jobs at once. Check your current limits before submitting several jobs.

| Method | ISM | PVF-10 | Combined |
|---|---|---|---|
| Linear probe | 0–2 | 3–5 | 6–8 |
| CE fine-tuning | 9–11 | 12–14 | 15–17 |
| SupCon and classifier | 18–20 | 21–23 | 24–26 |

For example, row 24 trains SupCon on both datasets with seed 42. Run the two commands separately. Wait until training and validation checks are complete and the protocol is final before starting test evaluation.

```bash
export PV_OFFSET=24
PV_ACTION=train sbatch --qos=gpu-shared --time=01:45:00 \
  --output="$PV_WORK/logs/train-%j.out" scripts/slurm/dinov2-node.sh
# Run separately once checkpoint selection is complete.
PV_ACTION=evaluate sbatch --qos=gpu-shared --time=00:20:00 \
  --output="$PV_WORK/logs/evaluate-%j.out" scripts/slurm/dinov2-node.sh
```

For the RGB runs, set `PV_MANIFEST` to `"$PWD/configs/dinov2/pvf-encoding.csv"`, recalculate and export `PV_MANIFEST_SHA256`, then use offsets 0–2. The base configuration stays the same. The colour in the run directory name distinguishes RGB from gray3.

The original PVF-10 validation pilot also served as row 12, so run that row only once. The smoke and profile jobs write to separate directories.

## Checking job status and retrying a run

Use `squeue -u "$USER"` for pending and running jobs. For completed jobs, `sacct -j "$job_id" --format=JobID,State,Elapsed,AllocTRES,MaxRSS,ExitCode` shows the exit code and resource use. If a job fails, check the batch log and `$PV_WORK/logs/<job>-<rank>.out`.

| Files present | Next step |
|---|---|
| No `run.json` | Keep any partial files for diagnosis and retry training in a new directory. |
| `run.json` only | Training finished. Check the saved model and rerun only the evaluation if needed. |
| Both `run.json` and `evaluation/metrics.json` | Training and evaluation finished. Include the run in the report. |

Back up the run directories, including settings, histories, selected checkpoints and predictions, before the cluster removes them. See [training and evaluation](DINOV2.md) for the file formats.
