<#
.SYNOPSIS
    Zero-touch production deployment script for musicidentify on a Windows Self-Hosted Runner.
.DESCRIPTION
    Pulls a verified GHCR image, updates docker-compose.yml in the host deploy directory,
    deploys web (Streamlit), api (FastAPI), and cloudflared (Cloudflare Tunnel),
    verifies local health endpoints, and automatically rolls back if healthchecks fail.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$NewImage,

    [string]$DeployDir = "D:\test\musicidentify",

    [string]$ComposeSource = "",

    [string]$GhcrUser = "",

    [string]$GhcrToken = "",

    [int]$HealthRetries = 20,

    [int]$HealthIntervalSeconds = 3,

    [switch]$SkipRollback
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Write-Log {
    param([string]$Message, [string]$Level = "INFO")
    $timestamp = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
    Write-Host "[$timestamp] [$Level] $Message"
}

function Test-EndpointHealthy {
    param([string]$Url)
    try {
        $response = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 5
        return ($response.StatusCode -eq 200)
    }
    catch {
        return $false
    }
}

function Test-ContainerRunning {
    param([string]$ContainerName)
    try {
        $state = & docker inspect --format "{{.State.Running}}" $ContainerName 2>$null
        return ($LASTEXITCODE -eq 0 -and "$state".Trim() -eq "true")
    }
    catch {
        return $false
    }
}

Write-Log "Starting deployment of image: $NewImage"
Write-Log "Target deploy directory: $DeployDir"

# 1. Verify Docker daemon is reachable
& docker info *> $null
if ($LASTEXITCODE -ne 0) {
    throw "Docker daemon is not running on this Windows host. Start Docker Desktop and retry."
}

# 2. Verify deploy directory and required host .env file
if (-not (Test-Path -Path $DeployDir -PathType Container)) {
    throw "Deploy directory does not exist: $DeployDir"
}

$envFilePath = Join-Path $DeployDir ".env"
if (-not (Test-Path -Path $envFilePath -PathType Leaf)) {
    throw "Required .env file not found at: $envFilePath"
}

# 3. Capture currently running image for automatic rollback
$prevImage = ""
try {
    $inspected = & docker inspect --format "{{.Config.Image}}" musicidentify-web 2>$null
    if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace($inspected)) {
        $prevImage = "$inspected".Trim()
        Write-Log "Captured previous running image for rollback: $prevImage"
    }
}
catch {
    Write-Log "No existing musicidentify-web container found (fresh deploy)." "WARN"
}

# 4. Sync docker-compose.yml from repository workspace if provided
if (-not [string]::IsNullOrWhiteSpace($ComposeSource) -and (Test-Path -Path $ComposeSource -PathType Leaf)) {
    $targetCompose = Join-Path $DeployDir "docker-compose.yml"
    $srcResolved = (Resolve-Path $ComposeSource).Path
    $dstResolved = if (Test-Path $targetCompose) { (Resolve-Path $targetCompose).Path } else { $targetCompose }
    if ($srcResolved -ne $dstResolved) {
        Write-Log "Syncing docker-compose.yml to $targetCompose"
        Copy-Item -Path $srcResolved -Destination $targetCompose -Force
    }
}

# 5. Authenticate to GHCR (if credentials provided) and pull the verified image
if (-not [string]::IsNullOrWhiteSpace($GhcrUser) -and -not [string]::IsNullOrWhiteSpace($GhcrToken)) {
    Write-Log "Logging in to ghcr.io as $GhcrUser"
    $GhcrToken | & docker login ghcr.io -u $GhcrUser --password-stdin
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to authenticate with ghcr.io"
    }
}

Write-Log "Pulling image $NewImage..."
& docker pull $NewImage
if ($LASTEXITCODE -ne 0) {
    throw "Failed to pull Docker image: $NewImage"
}

# 6. Deploy all 3 services (web, api, cloudflared)
Push-Location $DeployDir
try {
    $env:APP_IMAGE = $NewImage
    Write-Log "Running docker compose up -d --remove-orphans web api cloudflared"
    & docker compose up -d --remove-orphans web api cloudflared
    if ($LASTEXITCODE -ne 0) {
        throw "docker compose up failed with exit code $LASTEXITCODE"
    }

    # 7. Post-deploy healthcheck loop
    $allHealthy = $false
    for ($attempt = 1; $attempt -le $HealthRetries; $attempt++) {
        $webOk = Test-EndpointHealthy -Url "http://127.0.0.1:8501/_stcore/health"
        $apiOk = Test-EndpointHealthy -Url "http://127.0.0.1:8000/health"
        $tunnelOk = Test-ContainerRunning -ContainerName "musicidentify-cloudflared"

        Write-Log "Healthcheck attempt $attempt/$HealthRetries -> web=$webOk, api=$apiOk, cloudflared=$tunnelOk"

        if ($webOk -and $apiOk -and $tunnelOk) {
            $allHealthy = $true
            break
        }

        Start-Sleep -Seconds $HealthIntervalSeconds
    }

    if (-not $allHealthy) {
        Write-Log "Post-deploy healthcheck FAILED! Collecting container logs..." "ERROR"
        foreach ($svc in @("musicidentify-web", "musicidentify-api", "musicidentify-cloudflared")) {
            Write-Log "--- Last 30 log lines for $svc ---" "ERROR"
            & docker logs --tail 30 $svc 2>&1 | Out-Host
        }

        if (-not $SkipRollback -and -not [string]::IsNullOrWhiteSpace($prevImage) -and $prevImage -ne $NewImage) {
            Write-Log "Initiating AUTO-ROLLBACK to previous image: $prevImage" "WARN"
            $env:APP_IMAGE = $prevImage
            & docker compose up -d web api cloudflared
            Write-Log "Rollback command completed. Please verify service status." "WARN"
        }

        throw "Deployment failed post-deploy healthcheck for image $NewImage"
    }

    # 8. Prune old unused images to prevent disk exhaustion on Windows host
    Write-Log "All services healthy! Pruning unused Docker images older than 72h..."
    & docker image prune -f --filter "until=72h" | Out-Host

    Write-Log "Deployment SUCCEEDED for image: $NewImage"
}
finally {
    Pop-Location
}
