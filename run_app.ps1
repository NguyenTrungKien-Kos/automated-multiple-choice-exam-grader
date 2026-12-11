param(
    [int]$Port = 8501
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$VenvActivate = Join-Path $RepoRoot ".venv\Scripts\Activate.ps1"

if (-not (Test-Path $VenvPython)) {
    Write-Error "Khong tim thay moi truong ao tai '$VenvPython'. Vui long tao .venv va cai requirements.txt truoc."
    exit 1
}

if (Test-Path $VenvActivate) {
    . $VenvActivate
}

function Get-LanIPv4Addresses {
    $ips = @()
    try {
        $ips = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction Stop |
            Where-Object {
                $_.IPAddress -ne "127.0.0.1" -and
                $_.IPAddress -notlike "169.254.*" -and
                $_.InterfaceAlias -notlike "*Loopback*" -and
                $_.InterfaceAlias -notlike "*vEthernet*"
            } |
            Sort-Object -Property InterfaceMetric |
            Select-Object -ExpandProperty IPAddress -Unique
    } catch {
        $ips = [System.Net.Dns]::GetHostAddresses([System.Net.Dns]::GetHostName()) |
            Where-Object {
                $_.AddressFamily -eq [System.Net.Sockets.AddressFamily]::InterNetwork -and
                $_.IPAddressToString -ne "127.0.0.1" -and
                $_.IPAddressToString -notlike "169.254.*"
            } |
            Select-Object -ExpandProperty IPAddressToString -Unique
    }
    return @($ips)
}

$LanIps = Get-LanIPv4Addresses

Write-Host ""
Write-Host "==============================================================" -ForegroundColor Cyan
Write-Host "  OMR Exam Grader - Khoi chay giao dien Web (PC & Dien thoai)" -ForegroundColor Cyan
Write-Host "==============================================================" -ForegroundColor Cyan
Write-Host "  Local URL (PC)       : http://localhost:$Port" -ForegroundColor Green

if ($LanIps.Count -gt 0) {
    foreach ($ip in $LanIps) {
        Write-Host "  LAN Network URL      : http://${ip}:$Port" -ForegroundColor Yellow
    }
} else {
    Write-Host "  LAN Network URL      : (Khong do duoc IP LAN - kiem tra ket noi Wi-Fi)" -ForegroundColor DarkYellow
}

Write-Host ""
Write-Host "  Huong dan dung tren dien thoai:" -ForegroundColor White
Write-Host "   1. Cung mang Wi-Fi: mo LAN Network URL o tren." -ForegroundColor Gray
Write-Host "      -> Che do 'Tai anh / PDF' cho phep chup anh truc tiep qua HTTP." -ForegroundColor Gray
Write-Host "   2. Neu dung live 'Quet bang Camera' (st.camera_input) tren iOS/Android," -ForegroundColor Gray
Write-Host "      trinh duyet di dong yeu cau HTTPS. Chay 1 trong 2 lenh tunnel sau" -ForegroundColor Gray
Write-Host "      o mot cua so terminal khac:" -ForegroundColor Gray
Write-Host "        cloudflared tunnel --url http://localhost:$Port" -ForegroundColor Magenta
Write-Host "        ngrok http $Port" -ForegroundColor Magenta
Write-Host "==============================================================" -ForegroundColor Cyan
Write-Host ""

& $VenvPython -m streamlit run (Join-Path $RepoRoot "app.py") --server.address 0.0.0.0 --server.port $Port
