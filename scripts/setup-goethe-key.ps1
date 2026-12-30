param([Parameter(Mandatory)][string]$Username)

$ErrorActionPreference = 'Stop'
if ($Username -notmatch '^[a-zA-Z0-9][a-zA-Z0-9_.-]*$') { throw 'Invalid cluster username' }
$login = "$Username@goethe.hhlr-gu.de"
$keyDirectory = Join-Path $env:USERPROFILE '.ssh'
$keyFile = Join-Path $keyDirectory 'id_ed25519_goethe'
$sshOptions = @('-o', 'StrictHostKeyChecking=yes', '-o', 'ForwardAgent=no', '-o', 'NumberOfPasswordPrompts=1')

New-Item -ItemType Directory -Force -Path $keyDirectory | Out-Null
if (!(Test-Path -LiteralPath $keyFile) -and !(Test-Path -LiteralPath "$keyFile.pub")) {
    Write-Host 'Choose a nonempty passphrase at the ssh-keygen prompt.'
    ssh-keygen -t ed25519 -a 100 -f $keyFile -C 'goethe-nhr'
    if ($LASTEXITCODE -ne 0) { throw 'Key generation did not finish' }
}
if (!(Test-Path -LiteralPath $keyFile) -or !(Test-Path -LiteralPath "$keyFile.pub")) {
    throw "Incomplete key pair at $keyFile. Check your existing files before continuing."
}
$publicKey = (Get-Content -Raw -LiteralPath "$keyFile.pub").Trim()
if ($publicKey -notmatch '^ssh-ed25519 ([A-Za-z0-9+/]+=*)(?: [^\r\n]*)?$') {
    throw 'Expected a single Ed25519 public key'
}
# Send only the algorithm and public payload. Dropping the comment keeps shell input literal.
$publicPayload = $Matches[1]
$install = @'
set -eu
umask 077
cd
mkdir -p .ssh
chmod 700 .ssh
cd .ssh
touch authorized_keys
chmod 600 authorized_keys
present=$(awk -v key='PUBLIC_PAYLOAD' -v alg=ssh-ed25519 '{for (i=1;i<NF;i++) if ($i==alg && $(i+1)==key) seen=1} END {print seen+0}' authorized_keys)
if [ $present -eq 0 ]; then
    printf '\nssh-ed25519 %s goethe-nhr\n' 'PUBLIC_PAYLOAD' >> authorized_keys
fi
'@
$remoteCommand = $install.Replace('PUBLIC_PAYLOAD', $publicPayload).Replace("`r", '')
Write-Host 'At the cluster Password prompt, enter the current account password. Typing is hidden.'
# Pass the installer as the remote command so SSH keeps the terminal for input.
ssh @sshOptions $login $remoteCommand
if ($LASTEXITCODE -eq 255) { throw 'SSH connection or account login failed. Try an ordinary SSH login in Windows Terminal.' }
if ($LASTEXITCODE -ne 0) { throw 'Public key registration failed' }
Write-Host 'Registration finished. If SSH asks for the key passphrase, enter the one chosen for your local Goethe key.'
ssh @sshOptions -i $keyFile -o IdentitiesOnly=yes -o PreferredAuthentications=publickey $login 'id -un'
if ($LASTEXITCODE -ne 0) { throw 'Key-only login failed. Check the account key or MFA policy with CSC.' }
Write-Host "Key login verified. To enable batch access, unlock this key with ssh-add $keyFile in your Windows session."
