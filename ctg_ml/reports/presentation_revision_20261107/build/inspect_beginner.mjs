import fs from 'node:fs/promises';
import {PresentationFile,FileBlob} from 'file:///C:/Users/user/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
const p=await PresentationFile.importPptx(await FileBlob.load('../output/CTG_AI_step_binary_AUROC_20261108.pptx'));
await fs.mkdir('beginner-before',{recursive:true});
for(let i=0;i<p.slides.items.length;i++)await fs.writeFile(`beginner-before/${String(i+1).padStart(2,'0')}.png`,new Uint8Array(await(await p.export({slide:p.slides.items[i],format:'png',scale:.3})).arrayBuffer()));
await fs.writeFile('beginner-inspect.ndjson',(await p.inspect({select:'$.slides[*]',include:['id','index','elements.id','elements.kind','elements.text','elements.position']})).ndjson);
