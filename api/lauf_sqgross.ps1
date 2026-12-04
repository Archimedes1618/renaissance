# 03.12.2026: SmoothQuant-Reihe "sqgross" (test_referenz.py) auf einer Karte, Groesse fuer Groesse erst Gold (fp32),
# dann die Stufen v7_w8a8/speed/v7_voll/superspeed/hd/quality (mixed). 2048 px mixed ueber test_referenz_tausch.py
# (SmoothQuant-Satz getauscht + Stuecke, pixelgleich zum Server, ohne den Speichereinbruch).
# Aufruf: powershell -File api\lauf_sqgross.ps1 -Karte 0 -Teil 0/2
param([int]$Karte = 0, [string]$Teil = "0/2", [string]$Groessen = "1024,1280,1536,1664,2048")
$aus = "C:\flux-train\api\test_output\referenz"
$tag = $Teil.Replace("/", "v")
foreach ($g in $Groessen.Split(",")) {
    $env:FT_SAETZE = "sqgross"; $env:FT_TEIL = $Teil; $env:FT_GROESSEN = $g
    Remove-Item Env:FT_VARIANTE -ErrorAction SilentlyContinue
    & C:\flux-train\scripts\profil_schritt.ps1 -Karte $Karte -Praezision fp32 -Skript ..\api\test_referenz.py *> "$aus\lauf_sqgross_${tag}_${g}_gold.txt"
    $skript = if ($g -eq "2048") { "..\api\test_referenz_tausch.py" } else { "..\api\test_referenz.py" }
    & C:\flux-train\scripts\profil_schritt.ps1 -Karte $Karte -Praezision mixed -Skript $skript *> "$aus\lauf_sqgross_${tag}_${g}_mixed.txt"
}
"fertig"
