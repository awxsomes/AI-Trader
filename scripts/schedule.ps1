# Creates one Windows scheduled task per strategy. Times are US Eastern, so the
# computer's clock must be on Eastern time.
#   powershell -ExecutionPolicy Bypass -File scripts\schedule.ps1                 dry-run, sends no orders
#   powershell -ExecutionPolicy Bypass -File scripts\schedule.ps1 -Mode paper     places paper orders automatically
#   powershell -ExecutionPolicy Bypass -File scripts\schedule.ps1 -Remove         deletes the tasks
# Paper mode uses config\paper.yaml, which enables the strategies. The first run is always
# the next scheduled time, never the middle of a session.
param([ValidateSet('dry-run', 'paper')][string]$Mode = 'dry-run', [switch]$Remove)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if ((Get-TimeZone).Id -ne 'Eastern Standard Time') { throw 'Set Windows to Eastern time first, or the tasks start at the wrong hour.' }
$python = (Get-Command python).Source
$plan = @(
    @{ Id = 'dm'; Name = 'QTP deep momentum';         At = '09:00' }   # trades at 9:35
    @{ Id = 'sa'; Name = 'QTP statistical arbitrage'; At = '09:00' }   # trades 10:01 to 15:31
    @{ Id = 'orb'; Name = 'QTP opening range breakout'; At = '09:00' }  # trades 9:35 to 15:58
    @{ Id = 'im'; Name = 'QTP intraday momentum';     At = '15:00' }   # trades at 15:30, flat by 15:58
)
foreach ($p in $plan) {
    if ($Remove) {
        Unregister-ScheduledTask -TaskName $p.Name -Confirm:$false -ErrorAction SilentlyContinue
        "removed $($p.Name)"
        continue
    }
    $arg = if ($p.Id -eq 'orb') { "orb --mode $Mode --sessions 1" } else { "run --mode $Mode --strategies $($p.Id) --sessions 1" }
    if ($Mode -eq 'paper') { $arg = "--config config\paper.yaml $arg --confirm `"SUBMIT PAPER ORDERS`"" }
    $first = (Get-Date).Date + [TimeSpan]$p.At
    if ($first -le (Get-Date)) { $first = $first.AddDays(1) }
    $action = New-ScheduledTaskAction -Execute $python -Argument "-m qtp $arg" -WorkingDirectory $root
    $trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday, Tuesday, Wednesday, Thursday, Friday -At $first
    # normal priority: the Windows default is low and made start-up take three minutes
    $set = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -WakeToRun `
        -StartWhenAvailable -Priority 4 -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Days 5)
    Register-ScheduledTask -TaskName $p.Name -Action $action -Trigger $trigger -Settings $set -Force `
        -Description "AI-Trader, mode: $Mode" | Out-Null
    "$($p.Name): weekdays at $($p.At), $Mode"
}
# The archived monthly momentum strategy has its own task. Give it the same power settings,
# so that it also starts on battery, from sleep, or late.
$old = Get-ScheduledTask -TaskName 'Momentum_Acct2' -ErrorAction SilentlyContinue
if ($old -and -not $Remove) {
    $old.Settings.DisallowStartIfOnBatteries = $false
    $old.Settings.StopIfGoingOnBatteries = $false
    $old.Settings.WakeToRun = $true
    $old.Settings.StartWhenAvailable = $true
    $old.Settings.Priority = 4
    Set-ScheduledTask -InputObject $old | Out-Null
    'Momentum_Acct2: power settings updated'
}
