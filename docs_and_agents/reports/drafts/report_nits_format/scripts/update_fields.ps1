# Fill the TOC / lists / "Page x of N" fields in Word, save the .docx and export the PDF.
$f = Join-Path (Split-Path $PSScriptRoot -Parent) "FYP_Report_NITS_Format.docx"
$pdf = $f -replace '\.docx$', '.pdf'
$w = New-Object -ComObject Word.Application; $w.Visible = $false; $w.DisplayAlerts = 0
$d = $w.Documents.Open($f)
$d.Fields.Update() | Out-Null
foreach ($t in $d.TablesOfContents) { $t.Update() }
$d.Repaginate()
$d.Fields.Update() | Out-Null
foreach ($t in $d.TablesOfContents) { $t.UpdatePageNumbers() }
$d.Save()
$d.ExportAsFixedFormat($pdf, 17)
$n = $d.ComputeStatistics(2)
$d.Close(); $w.Quit()
"pages: $n"
