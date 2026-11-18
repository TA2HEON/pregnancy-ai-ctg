$ErrorActionPreference='Stop'
$root='C:\Users\user\Documents\ChatGPT\임산부 AI'
$app=New-Object -ComObject PowerPoint.Application
$d=$null
$order=@(1,27,3,4,5,28,2,11,8,16,13,14,15,29,18,20,30,31,32,33,34,9,10,17,21,19,6)
try{
 $d=$app.Presentations.Open((Join-Path $root 'output\CTG_clinical_discussion_updated_no_notes.pptx'),0,0,0)
 [void]$d.Slides.InsertFromFile((Join-Path $root '.ctg-story\new-slides.pptx'),26)
 $ids=@{};for($i=1;$i -le 34;$i++){$ids[$i]=$d.Slides.Item($i).SlideID}
 for($i=0;$i -lt $order.Count;$i++){$d.Slides.FindBySlideID($ids[$order[$i]]).MoveTo($i+1)}
 while($d.Slides.Count -gt $order.Count){$d.Slides.Item($d.Slides.Count).Delete()}
 $titles=@{3='선행연구 1: 5분 CTG의 정상·비정상 분류';4='5분별 판독 정답을 만들고 외부 병원에서 검증';5='선행연구 2: 30분 CTG로 산증 위험 예측';7='우리 입력도 FHR와 UC 두 신호입니다';8='두 신호의 시간 관계를 함께 봅니다';9='우리 정답은 Step별 전문의 판독입니다';10='정답을 합치는 방식에 따라 분류도 달라집니다';11='시험할 기록은 학습에서 제외합니다';12='실제 파형에서 정상과 의심 사례를 비교했습니다';13='병적을 맞힌 사례와 놓친 사례도 확인했습니다';15='정상과 확인 필요를 나누면 어느 정도 구별할까요?';16='놓침과 오경보를 줄이기 위해 네 방향을 시도했습니다'}
 $scale=$d.PageSetup.SlideWidth/1920
 for($i=1;$i -le $d.Slides.Count;$i++){
  $s=$d.Slides.Item($i)
  if($titles.ContainsKey($i)){
   foreach($sh in $s.Shapes){if($sh.HasTextFrame -eq -1 -and $sh.Top -lt 120*$scale -and $sh.TextFrame.TextRange.Text.Trim().Length -gt 4){$sh.TextFrame.TextRange.Text=$titles[$i];$sh.TextFrame.TextRange.Font.Size=50*$scale;break}}
  }
  if($i -eq 1){foreach($sh in $s.Shapes){if($sh.HasTextFrame -eq -1){$t=$sh.TextFrame.TextRange.Text;if($t.Contains('판독 기준과 실제 파형 사례')){$sh.TextFrame.TextRange.Text="선행연구와 현재 연구 결과`r의료진과 함께 정할 임상 기준"}}}}
  foreach($sh in $s.NotesPage.Shapes){if($sh.HasTextFrame -eq -1){$sh.TextFrame.TextRange.Text=''}}
  for($j=$s.Shapes.Count;$j -ge 1;$j--){$sh=$s.Shapes.Item($j);if($sh.HasTextFrame -eq -1 -and $sh.TextFrame.TextRange.Text -match '^\d{2} / \d{2}$'){$sh.Delete()}}
  $num=$s.Shapes.AddTextbox(1,1610*$scale,1020*$scale,210*$scale,40*$scale)
  $num.TextFrame.TextRange.Text=if($i -le 21){'{0:D2} / 21' -f $i}else{'참고 {0} / 6' -f ($i-21)}
  $num.TextFrame.TextRange.Font.Name='Gmarket Sans Medium';$num.TextFrame.TextRange.Font.NameFarEast='Gmarket Sans Medium';$num.TextFrame.TextRange.Font.Size=22*$scale;$num.TextFrame.TextRange.Font.Color.RGB=7561042
  if($i -gt 21){$s.SlideShowTransition.Hidden=-1}else{$s.SlideShowTransition.Hidden=0}
 }
 $d.SaveAs((Join-Path $root '.ctg-story\candidate.pptx'),24)
 $d.Export((Join-Path $root '.ctg-story\preview'),'PNG',1920,1080)
 Write-Output ('Saved '+$d.Slides.Count+' slides; 21 main, 6 hidden reference')
}finally{if($null -ne $d){$d.Close()};[void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($app)}


