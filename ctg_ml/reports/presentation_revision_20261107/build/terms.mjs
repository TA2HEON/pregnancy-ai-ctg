import fs from 'node:fs/promises';
import {PresentationFile,FileBlob} from 'file:///C:/Users/user/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
const p=await PresentationFile.importPptx(await FileBlob.load('../output/CTG_AI_visual_guide_detailed_criteria_20261107.pptx'));
const s=p.slides.items[1];
let count=0;
for(const sh of s.shapes.items){
 const t=sh.text.toString();
 if(t==='아기의 심박수\n1분에 몇 번 뛰는가?'){sh.text='Fetal Heart Rate\n태아 심박수\n1분에 몇 번 뛰는가?';sh.text.style={typeface:'Gmarket Sans Medium',fontSize:33,color:'#245E83',verticalAlignment:'middle'};count++;}
 if(t==='자궁수축 신호\n언제 수축하고 쉬는가?'){sh.text='Uterine Contractions\n자궁수축\n언제 수축하고 쉬는가?';sh.text.style={typeface:'Gmarket Sans Medium',fontSize:33,color:'#8260A9',verticalAlignment:'middle'};count++;}
}
if(count!==2)throw new Error('Expected two introductory descriptions, found '+count);
s.speakerNotes.text+='\n첫 등장 시 약어 설명: FHR = Fetal Heart Rate(태아 심박수), UC = Uterine Contractions(자궁수축). 이후 슬라이드에서는 약어를 사용합니다.';
await fs.writeFile('terms-preview.png',new Uint8Array(await(await p.export({slide:s,format:'png',scale:.75})).arrayBuffer()));
await(await PresentationFile.exportPptx(p)).save('terms-candidate.pptx');
