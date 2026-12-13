# Installs the lidar command-line tool from its GitHub release, on Windows:
#
#     powershell -ExecutionPolicy ByPass -c "irm https://lidar-rs.opengeos.org/install.ps1 | iex"
#
# Settings, from the environment:
#   LIDAR_VERSION         the release to install (0.2.0 or v0.2.0); the latest by default
#   LIDAR_INSTALL_DIR     where to put the binary; %USERPROFILE%\.local\bin by default
#   LIDAR_DOWNLOAD_URL    the directory the archives are downloaded from, for a mirror; the
#                         GitHub release by default
#   LIDAR_NO_MODIFY_PATH  set to leave the user's PATH as it is
#
# On Linux and macOS, use install.sh.

function Install-Lidar {
    $ErrorActionPreference = "Stop"
    $ProgressPreference = "SilentlyContinue"
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

    $repo = "opengeos/lidar-rs"
    $arch = $env:PROCESSOR_ARCHITECTURE
    try { $arch = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString() } catch {}
    switch ($arch) {
        { $_ -in "X64", "AMD64" } { $target = "x86_64-pc-windows-msvc" }
        "ARM64" { $target = "aarch64-pc-windows-msvc" }
        default { throw "No lidar binary for $arch; install it with pip install lidar-rs or cargo install lidar-cli" }
    }

    $version = $env:LIDAR_VERSION
    if (-not $version) {
        try {
            $req = [System.Net.HttpWebRequest]::Create("https://github.com/$repo/releases/latest")
            $req.AllowAutoRedirect = $false
            $resp = $req.GetResponse()
            try {
                $loc = $resp.Headers["Location"]
            } finally {
                $resp.Close()
            }
            if ($loc -match '/tag/(v[0-9][0-9A-Za-z._+-]*)$') {
                $version = $Matches[1]
            }
        } catch {}
        if (-not $version) {
            try {
                $version = (Invoke-RestMethod "https://api.github.com/repos/$repo/releases/latest").tag_name
            } catch {
                throw "Could not find the latest release of $repo; set LIDAR_VERSION to the version to install"
            }
        }
    }
    $version = "v" + $version.TrimStart("v")
    if ($version -notmatch '^v[0-9][0-9A-Za-z._+-]*$') {
        throw "Invalid version: $version"
    }

    $installDir = $env:LIDAR_INSTALL_DIR
    if (-not $installDir) { $installDir = Join-Path $env:USERPROFILE ".local\bin" }
    $base = $env:LIDAR_DOWNLOAD_URL
    if (-not $base) { $base = "https://github.com/$repo/releases/download/$version" }
    $base = $base.TrimEnd("/")
    if ($base -notmatch '^https://') {
        throw "Refusing insecure download URL '$base': HTTPS is required"
    }
    $name = "lidar-cli-$version-$target"

    function Invoke-HttpsDownload([string]$Url, [string]$OutFile) {
        $current = $Url
        for ($hop = 0; $hop -le 5; $hop++) {
            if ($current -notmatch '^https://') {
                throw "Refusing redirect to non-HTTPS URL '$current'"
            }
            $req = [System.Net.HttpWebRequest]::Create($current)
            $req.AllowAutoRedirect = $false
            $resp = $req.GetResponse()
            try {
                $code = [int]$resp.StatusCode
                if ($code -ge 300 -and $code -lt 400) {
                    $loc = $resp.Headers["Location"]
                    if (-not $loc) { throw "Redirect without Location header from $current" }
                    $current = ([System.Uri]::new([System.Uri]$current, $loc)).AbsoluteUri
                    continue
                }
                $inStream = $resp.GetResponseStream()
                $outStream = [System.IO.File]::Create($OutFile)
                try { $inStream.CopyTo($outStream) } finally { $outStream.Dispose(); $inStream.Dispose() }
                return
            } finally {
                $resp.Close()
            }
        }
        throw "Too many redirects while downloading $Url"
    }

    $tmp = Join-Path ([System.IO.Path]::GetTempPath()) ([System.IO.Path]::GetRandomFileName())
    New-Item -ItemType Directory -Path $tmp | Out-Null
    try {
        Write-Host "lidar-installer: downloading lidar $version for $target"
        $zip = Join-Path $tmp "$name.zip"
        try {
            Invoke-HttpsDownload "$base/$name.zip" $zip
            Invoke-HttpsDownload "$base/$name.zip.sha256" "$zip.sha256"
        } catch {
            throw "Could not download lidar $version for $target ($($_.Exception.Message)); install it with pip install lidar-rs or cargo install lidar-cli"
        }
        $expected = ((Get-Content "$zip.sha256" -Raw).Trim() -split "\s+")[0]
        if ($expected -notmatch '^[0-9a-fA-F]{64}$') {
            throw "Invalid checksum format in $name.zip.sha256"
        }
        if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $expected.ToUpper()) {
            throw "Checksum mismatch for $name.zip"
        }

        Expand-Archive $zip -DestinationPath $tmp
        New-Item -ItemType Directory -Path $installDir -Force | Out-Null
        $dst = Join-Path $installDir "lidar.exe"
        $stage = Join-Path $installDir ("lidar." + [System.IO.Path]::GetRandomFileName() + ".exe")
        $old = Join-Path $installDir "lidar.exe.old"
        try {
            Copy-Item (Join-Path $tmp "$name\lidar.exe") $stage -Force
            try {
                & $stage --version | Out-Null
                if ($LASTEXITCODE -ne 0) { throw "exit code $LASTEXITCODE" }
            } catch {
                throw "The downloaded lidar.exe does not run ($($_.Exception.Message))"
            }
            if (Test-Path $old) { Remove-Item $old -Force -ErrorAction SilentlyContinue }
            if (Test-Path $dst) { Move-Item $dst $old -Force }
            try {
                Move-Item $stage $dst -Force
            } catch {
                if (Test-Path $old) { Move-Item $old $dst -Force -ErrorAction SilentlyContinue }
                throw
            }
            if (Test-Path $old) { Remove-Item $old -Force -ErrorAction SilentlyContinue }
            Write-Host "lidar-installer: installed $dst"
        } finally {
            if (Test-Path $stage) { Remove-Item $stage -Force -ErrorAction SilentlyContinue }
        }
    } finally {
        Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
    }

    if ($env:LIDAR_NO_MODIFY_PATH) {
        if (-not (($env:Path -split ";") -contains $installDir)) {
            Write-Host "lidar-installer: $installDir is not on your PATH"
        }
    } else {
        $envKey = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey("Environment", $true)
        try {
            $userPath = $envKey.GetValue("Path", "", [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
            $kind = if ($envKey.GetValueNames() -contains "Path") { $envKey.GetValueKind("Path") } else { [Microsoft.Win32.RegistryValueKind]::ExpandString }
            $entries = @($userPath -split ";" | Where-Object { $_ })
            if (-not ($entries -contains $installDir)) {
                $newPath = (@($installDir) + $entries) -join ";"
                $envKey.SetValue("Path", $newPath, $kind)
                Write-Host "lidar-installer: added $installDir to your PATH (open a new terminal to pick it up in other shells)"
            }
        } finally {
            $envKey.Close()
        }
        if (-not (($env:Path -split ";") -contains $installDir)) { $env:Path = "$installDir;$env:Path" }
    }
    & (Join-Path $installDir "lidar.exe") --version
}

Install-Lidar
