$ErrorActionPreference='Stop'
$root='C:\Users\user\Documents\ChatGPT\임산부 AI'
$src=Join-Path $root 'ctg_ml\reports\presentation_revision_20261107\output\CTG_AI_20slides_20261108.pptx'
$new=Join-Path $root '.ctg-latest\additions.pptx'
$candidate=Join-Path $root '.ctg-latest\candidate.pptx'
$app=New-Object -ComObject PowerPoint.Application
$d=$null
try {
 $d=$app.Presentations.Open($src,0,0,0)
 $replacements=@{
 '판독 기준과 실제 파형 사례'='현재 연구 결과와 의료진 협의사항'
 'CTU-UHB 분석 결과 및 후속 검증'='예측 목표·관찰 시간·판독 기준 논의'
 '기본 심박수와 작은 흔들림은 다릅니다'='기저 심박수와 변이도를 함께 확인합니다'
 '우리 AUROC와 논문 수치를 함께 비교'='논문과 우리 결과는 평가 조건이 다릅니다'
 '기존 방식 외에 진행한 네 가지 실험'='현재까지 시도한 개선 방법'
 '다음 단계는 판독 자료와 검증 기준을 갖추는 것'='다음 단계: 기준 합의 후 판독 자료와 외부 검증'
 '2. 향후 5분 라벨 확보'='2. 구간별 판독 확보'
 '의료진이 구간별로 판독'='합의한 시간 길이로 판독'
 '5분별 의료진 판독을 확보한 뒤 시간별 평가'='관찰 시간과 판독 기준 합의 후 시간별 평가'
 '실시간 알림의 임상 성능은 아직 검증하지 않았습니다. 5분 단위 판독은 향후 연구 계획입니다.'='실시간 알림의 임상 성능은 아직 검증하지 않았습니다. 5분은 관찰 시간 후보이며 의료진 협의가 필요합니다.'
 '현재는 Step별 평가입니다. 논문은 향후 5분 단위 연구의 근거이며, 실시간 알림 효과를 검증한 결과는 아닙니다.'='현재는 Step별 평가입니다. 관찰 시간은 의료진과 합의하며, 실시간 알림 효과는 후속 검증이 필요합니다.'
 '수치상 0.031 높지만, 동일 조건에서 더 우수하다고 입증한 결과는 아닙니다.'='대상 자료·정답·평가 방식이 달라 두 수치로 모델의 우열을 판단할 수 없습니다.'
 }
 foreach($s in $d.Slides){foreach($sh in $s.Shapes){if($sh.HasTextFrame -eq -1){$t=$sh.TextFrame.TextRange.Text;if($replacements.ContainsKey($t)){$sh.TextFrame.TextRange.Text=$replacements[$t]};if($t -match '자궁경부가'){$sh.TextFrame.TextRange.Text='자궁경부 완전 개대'} }} }
 [void]$d.Slides.InsertFromFile($new,2,1,1)
 $d.Slides.Item(4).Delete()
 [void]$d.Slides.InsertFromFile($new,4,2,4)
 [void]$d.Slides.InsertFromFile($new,$d.Slides.Count,5,7)
 if($d.Slides.Count -ne 26){throw 'Unexpected count'}
 $scale=$d.PageSetup.SlideWidth/1920
 for($i=1;$i -le $d.Slides.Count;$i++){
  $s=$d.Slides.Item($i)
  foreach($sh in $s.NotesPage.Shapes){if($sh.HasTextFrame -eq -1){$sh.TextFrame.TextRange.Text=''}}
  for($j=$s.Shapes.Count;$j -ge 1;$j--){$sh=$s.Shapes.Item($j);if($sh.HasTextFrame -eq -1 -and $sh.TextFrame.TextRange.Text -match '^\d{2} / \d{2}$'){$sh.Delete()}}
  $num=$s.Shapes.AddTextbox(1,1660*$scale,1020*$scale,160*$scale,40*$scale)
  $num.TextFrame.TextRange.Text=('{0:D2} / 26' -f $i)
  $num.TextFrame.TextRange.Font.Name='Gmarket Sans Medium';$num.TextFrame.TextRange.Font.Size=24*$scale
  $num.TextFrame.TextRange.Font.Color.RGB=7561042
 }
 $d.SaveAs($candidate,24)
 $d.Export((Join-Path $root '.ctg-latest\preview'),'PNG',1920,1080)
 Write-Output ('Saved '+$d.Slides.Count+' slides')
}finally{if($null -ne $d){$d.Close()};[void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($app)}

