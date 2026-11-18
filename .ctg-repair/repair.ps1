$ErrorActionPreference = 'Stop'
$root = 'C:\Users\user\Documents\ChatGPT\임산부 AI'
$original = Join-Path $root '.ctg-repair\original-copy.pptx'
$appendix = Join-Path $root '.ctg-appendix\appendix.pptx'
$destination = Join-Path $root 'output\CTG_final_no_notes.pptx'
$preview = Join-Path $root '.ctg-repair\native-preview'
$app = New-Object -ComObject PowerPoint.Application
$deck = $null
$check = $null
try {
    $deck = $app.Presentations.Open($original, 0, 0, 0)
    $inserted = $deck.Slides.InsertFromFile($appendix, $deck.Slides.Count)
    if ($deck.Slides.Count -ne 22) { throw "Unexpected slide count: $($deck.Slides.Count)" }
    for ($i = 1; $i -le $deck.Slides.Count; $i++) {
        $slide = $deck.Slides.Item($i)
        foreach ($shape in $slide.NotesPage.Shapes) {
            if ($shape.HasTextFrame -eq -1) { $shape.TextFrame.TextRange.Text = '' }
        }
        if ($i -gt 16) {
            foreach ($shape in $slide.Shapes) {
                if ($shape.HasTextFrame -eq -1 -and $shape.TextFrame.HasText -eq -1) {
                    $content = $shape.TextFrame.TextRange.Text
                    if ($content.Contains('링크는 발표자 노트')) {
                        $shape.TextFrame.TextRange.Text = $content.Replace('링크는 발표자 노트', '논문·공식 자료 기준')
                    }
                    if ($content.Contains('아래 항목을 확정한 뒤')) {
                        $shape.TextFrame.TextRange.Text = $content.Replace('아래 항목을 확정한 뒤', '표의 항목을 확정한 뒤')
                    }
                }
            }
        }
    }
    # Preserve source links on the relevant table rows instead of speaker notes.
    $urls = @('https://people.ciirc.cvut.cz/~spilkjir/data.html', 'https://doi.org/10.3349/ymj.2022.63.7.692', 'https://doi.org/10.1038/s41598-025-02849-4', 'https://doi.org/10.3389/fped.2023.1190441')
    foreach ($slideIndex in @(18,19)) {
        foreach ($shape in $deck.Slides.Item($slideIndex).Shapes) {
            if ($shape.HasTable -eq -1) {
                for ($r = 2; $r -le 5; $r++) {
                    $shape.Table.Cell($r,1).Shape.TextFrame.TextRange.ActionSettings.Item(1).Hyperlink.Address = $urls[$r-2]
                }
            }
        }
    }
    foreach ($pair in @(@(17,'https://www.nice.org.uk/guidance/ng229/chapter/Recommendations'),@(20,'https://people.ciirc.cvut.cz/~spilkjir/data.html'))) {
        foreach ($shape in $deck.Slides.Item([int]$pair[0]).Shapes) {
            if ($shape.HasTextFrame -eq -1 -and $shape.TextFrame.TextRange.Text.StartsWith('근거:')) {
                $shape.TextFrame.TextRange.ActionSettings.Item(1).Hyperlink.Address = [string]$pair[1]
            }
        }
    }
    $deck.SaveAs($destination, 24)
    $deck.Close()
    $deck = $null
    $check = $app.Presentations.Open($destination, -1, 0, 0)
    $noteChars = 0
    foreach ($slide in $check.Slides) {
        foreach ($shape in $slide.NotesPage.Shapes) {
            if ($shape.HasTextFrame -eq -1 -and $shape.TextFrame.HasText -eq -1) { $noteChars += $shape.TextFrame.TextRange.Text.Trim().Length }
        }
    }
    if ($noteChars -ne 0) { throw "Notes remain: $noteChars characters" }
    $check.Export($preview, 'PNG', 1920, 1080)
    [pscustomobject]@{PowerPointVersion=$app.Version;InsertedSlides=$inserted;FinalSlides=$check.Slides.Count;SpeakerNoteCharacters=$noteChars;ReopenedSuccessfully=$true;Output=$destination} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $root '.ctg-repair\native-verification.json') -Encoding utf8
    Get-Content -LiteralPath (Join-Path $root '.ctg-repair\native-verification.json')
} finally {
    if ($null -ne $check) { $check.Close() }
    if ($null -ne $deck) { $deck.Close() }
    [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($app)
}
