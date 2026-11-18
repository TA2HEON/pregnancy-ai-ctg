$ErrorActionPreference='Stop'
$root='C:\Users\user\Documents\ChatGPT\임산부 AI'
$source=Join-Path $root 'output\CTG_clinical_discussion_updated_no_notes.pptx'
$order=@(1,23,2,9,11,10,8,16,13,14,15,17,18,20,12,21,3,4,5,19,6,7,24,25,22,26)
$app=New-Object -ComObject PowerPoint.Application
$d=$null
try{
 $d=$app.Presentations.Open($source,0,0,0)
 $ids=@{};for($i=1;$i -le 26;$i++){$ids[$i]=$d.Slides.Item($i).SlideID}
 for($i=0;$i -lt $order.Count;$i++){$d.Slides.FindBySlideID($ids[$order[$i]]).MoveTo($i+1)}
 $log=@()
 for($i=1;$i -le 26;$i++){
  $s=$d.Slides.Item($i)
  $texts=@()
  foreach($sh in $s.Shapes){
   if($sh.HasTextFrame -eq -1){
    $t=$sh.TextFrame.TextRange.Text
    if($t -match '^\d{2} / 26$'){$sh.TextFrame.TextRange.Text=('{0:D2} / 26' -f $i)}else{if($t.Trim()){$texts+=$t}}
   }
  }
  foreach($sh in $s.NotesPage.Shapes){if($sh.HasTextFrame -eq -1){$sh.TextFrame.TextRange.Text=''}}
  $log+=[pscustomobject]@{New=$i;Previous=$order[$i-1];Text=($texts -join ' / ')}
 }
 $d.SaveAs((Join-Path $root '.ctg-latest\reordered-candidate.pptx'),24)
 $d.Export((Join-Path $root '.ctg-latest\reordered-preview'),'PNG',1280,720)
 $log|ConvertTo-Json -Depth 3|Set-Content -LiteralPath (Join-Path $root '.ctg-latest\reordered-order.json') -Encoding utf8
 Write-Output ('Slides: '+$d.Slides.Count)
}finally{if($null -ne $d){$d.Close()};[void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($app)}
